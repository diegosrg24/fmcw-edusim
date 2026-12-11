"""Extension E2 - Antenna radiation patterns, orientation, and their effect on the EXISTING scalar engine. SYNTHETIC.

WHAT THIS MODULE DOES. Stage 2 (`antenna.AntennaConfig`) and Stage 4.1 (`receiver.ReceiveAntennaConfig`) are scalar,
boresight-only, gain-only antennas. They are NOT changed. This module computes the ANGULAR FACTORS that the scalar
engine lacks and hands them to it through quantities the engine already accepts:
    pattern  ->  F(u) (normalized power pattern, F = 1 at the peak)  ->  f_t, f_r toward one target
    f_t, f_r, PLF (`polarization.py`)  ->  Gamma_eff = Gamma sqrt(f_t f_r PLF)  ->  stage3.TargetSpec.reflection
    pattern  ->  D (independent quadrature)  ->  AntennaModel (eta, G = eta D, EIRP)  ->  AntennaConfig / ReceiveAntennaConfig

FRAMES AND ANGLES (PROJECT CONVENTION; DERIVED, rotation-matrix properties tested).
  * Radar frame R and antenna frame A are right-handed: x forward, y left, z up. The boresight (pattern peak) is +x_A.
  * Direction angles: azimuth psi in (-pi, pi] positive from +x toward +y (counterclockwise seen from +z), elevation
    eps in [-pi/2, pi/2] positive toward +z; u = (cos eps cos psi, cos eps sin psi, sin eps). Angle off boresight
    theta_b = arccos(u_x). All angles are RADIANS.
  * `Orientation(azimuth, elevation, roll)`: R_AR = Rz(az) Ry(-el) Rx(roll) maps antenna-frame vectors to radar-frame
    vectors (v_R = R_AR v_A). The boresight maps to (cos el cos az, cos el sin az, sin el): az turns the boresight
    toward +y, el > 0 raises it, roll is a right-handed turn about the boresight (y_A toward z_A). R_AR is a proper
    rotation: R^T R = I, det R = +1 (tested). The direction toward a target in the antenna frame is u_A = R_AR^T u_R.

IDEALIZATIONS, each with its status (never a physically validated model; a tabulated pattern is UNKNOWN unless
the user declares its provenance, and even then it is only declared, never verified here):
  * `RectangularAperturePattern`: F = [sinc(a u_y / lambda) sinc(b u_z / lambda)]^2, sinc(x) = sin(pi x)/(pi x),
    u_y, u_z the direction cosines; uniform illumination of an a x b rectangle (a along y_A = azimuth, b along z_A =
    elevation). Radiates into the front half-space only (no back radiation; no obliquity factor). Far field, main
    lobe and near sidelobes, one polarization. Status: ANALYTIC IDEALIZATION, DERIVED (Fourier transform of a uniform
    aperture; scalar theory). Equation sources: Richards (1.8)-(1.9) PDF p. 47-48 and Skolnik (9.13)-(9.14), status CONFIRMED in
    build_ext/lit_a (read by the literature agent); the numbers used as test oracles are DERIVED independently.
  * `CircularAperturePattern`: F = [2 J1(v)/v]^2, v = pi d sin(theta_b)/lambda; same idealization, status and domain.
  * `ShortDipolePattern` (F = 1 - u_z^2, axis z_A, D = 3/2) and `HalfWaveDipolePattern`
    (F = [cos(pi u_z/2)]^2 / (1 - u_z^2)): ANALYTIC IDEALIZATIONS of thin, lossless current distributions; far field.
    They imply a linear polarization along the projection of z_A (not enforced; the polarization state is the
    user's input). Source: the analytic pattern formulas are NOT FOUND in the library; DERIVED + independent numerical oracle in the tests.
  * `CosinePowerPattern`: F = cos^n(theta_b), theta_b <= pi/2: a smooth empirical TAPER MODEL, no aperture implied.
    Its solid angle is the CLOSED FORM 2 pi / (n + 1) (exact relation, no quadrature).
  * `TabulatedPattern`: user data on an (azimuth, elevation) grid with a DECLARED provenance; bilinear interpolation
    (numerical discretization, declared); queries outside the grid are refused; directivity is evaluated only when the
    grid covers the whole sphere, the azimuth seam is consistent and the grid RESOLVES the beam (at least
    `MIN_SAMPLES_PER_HPBW` grid steps per half-power beamwidth in each principal plane), otherwise NOT_EVALUATED with the
    reason. D is the NODAL trapezoid (cos(elevation) weights) of the table: this is the integral of the samples, NOT the
    integral of the bilinear interpolant that `power_pattern` evaluates; the latter is available exactly as
    `TabulatedPattern.interpolant_solid_angle` and the two differ by O(h^2).
  The patterns have NO phase: the phase centre and the phase pattern are NOT modelled (a target at an angle sees the
  same echo phase as one on boresight). Distinguish: exact relation (closed forms, D = 4 pi / Omega), model
  approximation (the idealized patterns), numerical discretization (quadrature, interpolation), educational
  simplification (collocated TX and RX phase centres, one direction for both).

POWER BOOKKEEPING (definitions as in Stage 2, `antenna.py`): eta = P_rad / P_t in (0, 1]; D = 4 pi / Omega,
Omega = integral F dOmega; G = eta D; P_rad = eta P_t = integral U dOmega with U = EIRP F / (4 pi) and EIRP = G P_t;
the average of G over the sphere is eta. The directional gain is G(u) = eta D F(u).

ENGINE COUPLING. `effective_target_reflection` returns Gamma_eff = Gamma sqrt(f_t f_r PLF) with |Gamma_eff| <= |Gamma| <= 1.
Because Stage 3 uses sigma = |Gamma|^2 sigma_ref and Stage 4.1 uses the scalar peak gains, the engine then evaluates
EXACTLY (to rounding) P = P_t G_t G_r f_t f_r PLF lambda^2 sigma / ((4 pi)^3 R^4): the radar range equation with the
angle-dependent gains G_t(theta) = G_t f_t, G_r(theta) = G_r f_r (verified in the tests against an independent
evaluation). Consequences, stated rather than hidden: (i) the angular loss appears in the engine as a smaller
cross-section, so Stage 3 aperture-plane quantities (power density at the radar) are scaled by f_t f_r PLF; only the
port power and the quantities derived from it are physically meaningful; (ii) the polarization factor must not be put
in `ReceiveAntennaConfig.polarization` as well (`AntennaModel.receive_config` fixes it at 1); (iii) pattern phase is not
modelled; (iv) TX and RX are evaluated toward the same direction (collocated phase centres; the baseline between them is
ignored) and the far field of both apertures is assumed (`far_field_indicator`, the rule of `receiver.py`).
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from scipy import interpolate, optimize, special

from . import antenna as an
from . import radar_equation as rq
from . import receiver as rcv
from . import stage3 as s3

LABEL = "SYNTHETIC"
SCOPE = ("angular factors, directivity and gain of IDEALIZED antenna patterns feeding the scalar engine; far field, one "
         "polarization, no pattern phase; NOT a validated antenna model and NOT a hardware statement")
UNIT_TOL = 1e-9                    # |norm - 1| allowed for a direction vector (a few thousand eps; arithmetic of normalization)
_BACK_TOL = 1e-12                  # u_x >= -_BACK_TOL counts as the grazing plane of a front-half-space pattern
D_FLOOR_TOL = 1e-9                 # D within this of 1 from below is quadrature rounding of an isotropic-like pattern
MIN_APERTURE_WAVELENGTHS = 1.0     # PROJECT CONVENTION: the scalar uniform-aperture idealization is refused below 1 lambda
# PROJECT CONVENTION (threshold) with a MODEL justification: a tabulated beam must span at least this many grid steps per
# half-power width in each principal plane for D to be evaluated. For a Gaussian beam of standard deviation s = HPBW /
# (2 sqrt(2 ln 2)) sampled with step h, the aliasing error of the trapezoid integral is ~ exp(-2 pi^2 (s/h)^2) (Poisson
# summation; DERIVED for the Gaussian MODEL): 3e-4 at 1.5 steps per HPBW, 3e-2 at 1. The errors observed for cos^n tables
# in this module's tests are 2 times that proxy at 1.87 steps per HPBW and 7 times at 1.05 (EMPIRICAL; the cos(elevation)
# weights and the non-Gaussian shape are not in the proxy); no bound is claimed.
MIN_SAMPLES_PER_HPBW = 1.5
_SEAM_TOL = 1e-12                  # azimuth -pi and +pi columns of a full-azimuth table must agree to this (normalized power)
PLANES = ("azimuth", "elevation")
PROVENANCES = ("UNKNOWN", "MEASURED", "COMPUTED_EXTERNAL")
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


class PatternRefusal(ValueError):
    """An unsupported case or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _real(x, name, *, positive=False, nonneg=False):
    if isinstance(x, (bool, np.bool_)):
        raise PatternRefusal(name, "must be a real scalar, not bool")
    a = np.asarray(x)
    if a.ndim != 0 or a.dtype.kind not in "iuf":
        raise PatternRefusal(name, f"must be a real scalar (got {type(x).__name__})")
    v = float(a)
    if not math.isfinite(v):
        raise PatternRefusal(name, f"must be finite (got {v})")
    if positive and not v > 0.0:
        raise PatternRefusal(name, f"must be > 0 (got {v})")
    if nonneg and v < 0.0:
        raise PatternRefusal(name, f"must be >= 0 (got {v})")
    return v


def unit_vectors(u, name="direction") -> np.ndarray:
    """float64 array (..., 3) of finite UNIT vectors (|norm - 1| <= UNIT_TOL); anything else is refused."""
    a = np.asarray(u)
    if a.dtype.kind not in "iuf" or a.ndim < 1 or a.shape[-1] != 3:
        raise PatternRefusal(name, "must be a real array whose last axis has length 3")
    a = a.astype(float)
    if not np.all(np.isfinite(a)):
        raise PatternRefusal(name, "must be finite")
    if np.any(np.abs(np.linalg.norm(a, axis=-1) - 1.0) > UNIT_TOL):
        raise PatternRefusal(name, f"must be unit vectors (|norm - 1| <= {UNIT_TOL}); normalize the direction first")
    return a


def direction_from_angles(azimuth_rad, elevation_rad) -> np.ndarray:
    """u = (cos el cos az, cos el sin az, sin el); elevation must lie in [-pi/2, pi/2]."""
    az = np.asarray(azimuth_rad, dtype=float)
    el = np.asarray(elevation_rad, dtype=float)
    if not (np.all(np.isfinite(az)) and np.all(np.isfinite(el))):
        raise PatternRefusal("angles", "must be finite")
    if np.any(np.abs(el) > math.pi / 2 + 1e-12):
        raise PatternRefusal("elevation_rad", "must lie in [-pi/2, pi/2]")
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el) + 0 * az], axis=-1)


def angles_from_direction(u):
    """(azimuth, elevation) [rad] of a unit vector: az = atan2(u_y, u_x), el = arcsin(u_z)."""
    u = unit_vectors(u)
    return np.arctan2(u[..., 1], u[..., 0]), np.arcsin(np.clip(u[..., 2], -1.0, 1.0))


# --------------------------------------------------------------------------------------------- orientation
@dataclass(frozen=True, eq=False)
class Orientation:
    """Rotation of the antenna frame relative to the radar frame (see module docstring): azimuth, elevation of the
    boresight and roll about it [rad]. `matrix` = R_AR (antenna -> radar), a proper rotation."""
    azimuth_rad: float = 0.0
    elevation_rad: float = 0.0
    roll_rad: float = 0.0

    def __post_init__(self):
        for n in ("azimuth_rad", "elevation_rad", "roll_rad"):
            object.__setattr__(self, n, _real(getattr(self, n), n))
        if abs(self.elevation_rad) > math.pi / 2 + 1e-12:
            raise PatternRefusal("elevation_rad", "boresight elevation must lie in [-pi/2, pi/2]")

    @property
    def matrix(self) -> np.ndarray:
        ca, sa = math.cos(self.azimuth_rad), math.sin(self.azimuth_rad)
        ce, se = math.cos(self.elevation_rad), math.sin(self.elevation_rad)
        cr, sr = math.cos(self.roll_rad), math.sin(self.roll_rad)
        rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[ce, 0.0, -se], [0.0, 1.0, 0.0], [se, 0.0, ce]])   # Ry(beta) with beta = -el
        rx_ = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        return _ro(rz @ ry @ rx_)

    @property
    def boresight(self) -> np.ndarray:
        """Boresight direction in the radar frame."""
        return _ro(self.matrix @ np.array([1.0, 0.0, 0.0]))

    def to_antenna_frame(self, v_radar) -> np.ndarray:
        """u_A = R^T u_R for vectors (..., 3)."""
        return np.asarray(v_radar, dtype=float) @ self.matrix

    def to_radar_frame(self, v_antenna) -> np.ndarray:
        return np.asarray(v_antenna, dtype=float) @ self.matrix.T


@dataclass(frozen=True, eq=False)
class TargetGeometry:
    """Direction and range from a position vector in the radar frame. direction: unit vector; range_m = |position|."""
    direction: np.ndarray
    range_m: float
    azimuth_rad: float
    elevation_rad: float
    units: dict = field(default_factory=lambda: {"direction": "1 (unit vector, radar frame)", "range_m": "m",
                                                 "azimuth_rad": "rad", "elevation_rad": "rad"})
    kinds: dict = field(default_factory=lambda: {"direction": "coordinate", "range_m": "coordinate",
                                                 "azimuth_rad": "coordinate", "elevation_rad": "coordinate"})
    label: str = LABEL


def target_direction(position_m) -> TargetGeometry:
    """Unit direction, range and angles of a target at `position_m` = (x, y, z) [m] in the radar frame. A zero or
    non-finite position is refused (the direction is undefined)."""
    p = np.asarray(position_m)
    if p.dtype.kind not in "iuf" or p.shape != (3,):
        raise PatternRefusal("position_m", "must be a real vector of length 3")
    p = p.astype(float)
    if not np.all(np.isfinite(p)):
        raise PatternRefusal("position_m", "must be finite")
    m = float(np.max(np.abs(p)))
    if not m > 0.0:
        raise PatternRefusal("position_m", "the direction toward a target at the origin is undefined")
    q = p / m                                                  # scaled: no overflow of the norm for large coordinates
    r = m * float(np.linalg.norm(q))
    if not math.isfinite(r):
        raise PatternRefusal("position_m", "the range overflows float64")
    u = q / float(np.linalg.norm(q))
    az, el = angles_from_direction(u)
    return TargetGeometry(direction=_ro(u), range_m=r, azimuth_rad=float(az), elevation_rad=float(el))


# --------------------------------------------------------------------------------------------- patterns
@dataclass(frozen=True, eq=False)
class PatternCharacteristics:
    """Numerical characteristics of one pattern. Quantities that could not be evaluated are None and named in
    `not_evaluated` with their reason (never silently absent). Beamwidths are the FULL angular width between the two
    half-power points of the principal-plane cut through the boresight; sidelobe levels are the highest local maximum
    of that cut beyond its first minimum (dB below the peak, <= 0), restricted to the front half-space. SYNTHETIC."""
    kind: str
    status: str
    source: str
    validity: str
    directivity: float | None
    directivity_dbi: float | None
    solid_angle_sr: float | None
    quadrature_refinement_difference: float | None
    beamwidth_azimuth_rad: float | None
    beamwidth_elevation_rad: float | None
    sidelobe_azimuth_db: float | None
    sidelobe_elevation_db: float | None
    not_evaluated: dict
    units: dict = field(default_factory=lambda: {
        "directivity": "1 (linear, peak)", "directivity_dbi": "dBi", "solid_angle_sr": "sr",
        "quadrature_refinement_difference": "1 (relative)", "beamwidth_azimuth_rad": "rad",
        "beamwidth_elevation_rad": "rad", "sidelobe_azimuth_db": "dB", "sidelobe_elevation_db": "dB",
        "samples_per_hpbw_azimuth": "1 (grid steps per half-power width)",
        "samples_per_hpbw_elevation": "1 (grid steps per half-power width)"})
    kinds: dict = field(default_factory=lambda: {
        "directivity": "deterministic_value", "directivity_dbi": "deterministic_value",
        "solid_angle_sr": "deterministic_value", "quadrature_refinement_difference": "estimate",
        "beamwidth_azimuth_rad": "deterministic_value", "beamwidth_elevation_rad": "deterministic_value",
        "sidelobe_azimuth_db": "deterministic_value", "sidelobe_elevation_db": "deterministic_value",
        "samples_per_hpbw_azimuth": "indicator", "samples_per_hpbw_elevation": "indicator"})
    conventions: dict = field(default_factory=lambda: {
        "directivity": "D = 4 pi / integral F dOmega, composite Gauss-Legendre (theta_b) x periodic trapezoid (phi) for the "
                       "analytic patterns (closed form for cos^n; nodal trapezoid of the samples for a table); NUMERICAL "
                       "DISCRETIZATION; the refinement difference is an ESTIMATE, not a bound",
        "quadrature_refinement_difference": "analytic patterns: |Omega(refine=2) - Omega(1)| / Omega(2); tabulated: "
                                            "|Omega(every second node) - Omega(all nodes)| / Omega(all nodes) (the error of the "
                                            "COARSE grid; no bound); None for a closed form",
        "samples_per_hpbw": "tabulated only: half-power width of the principal-plane cut divided by the largest grid step "
                            "within +-HPBW of the boresight; INDICATOR (principal planes only); D needs >= MIN_SAMPLES_PER_HPBW",
        "beamwidth": "full width between the half-power points of the principal-plane cut (brentq on F = 1/2)",
        "sidelobe": "highest local maximum beyond the first minimum of the principal-plane cut, front half-space",
        "angles": "radians; azimuth from +x toward +y, elevation toward +z; boresight +x"})
    validity_note: str = ("far field, one polarization, idealized pattern WITHOUT phase; principal-plane cuts only; "
                          "values of an analytic idealization are not measurements")
    label: str = LABEL
    scope: str = SCOPE
    samples_per_hpbw_azimuth: float | None = None
    samples_per_hpbw_elevation: float | None = None


def _check_refine(refine) -> int:
    if int(refine) != refine or refine < 1:
        raise PatternRefusal("refine", "must be a positive integer")
    return int(refine)


class AntennaPattern(ABC):
    """Normalized power pattern F(u) <= 1 (F = 1 at the peak, boresight +x_A) of an antenna, for unit vectors u in the
    ANTENNA frame. Subclasses implement `_f` (raw, assumes valid unit vectors), `_valid` and the descriptive fields."""

    kind: str = "abstract"
    status: str = "UNKNOWN"
    source: str = "UNKNOWN"
    validity: str = "UNKNOWN"
    theta_support: float = math.pi          # largest off-boresight angle of the quadrature (radians)
    resolution_rad: float = 0.3             # smallest angular feature, for the quadrature panels and the scans
    n_phi: int = 128                        # trapezoid points in phi

    @abstractmethod
    def _f(self, u: np.ndarray) -> np.ndarray:
        ...

    def _valid(self, u: np.ndarray) -> np.ndarray:
        return np.ones(u.shape[:-1], dtype=bool)

    @property
    def aperture_size_m(self):
        """Largest DECLARED aperture dimension [m] for the far-field indicator, or None (not evaluated)."""
        return None

    # ---- evaluation
    def power_pattern(self, direction):
        """F(u) for unit vectors in the antenna frame. Non-unit vectors and directions outside the validity of the
        pattern are REFUSED (parameter 'direction'). Returns a float for one vector, else an array of shape (...)."""
        u = unit_vectors(direction)
        if not np.all(self._valid(u)):
            raise PatternRefusal("direction", f"outside the validity of the pattern ({self.validity})")
        f = self._f(u)
        if np.any(f > 1.0 + 1e-12) or np.any(f < 0.0):
            raise PatternRefusal("pattern", "internal consistency: F outside [0, 1]")
        f = np.minimum(f, 1.0)                                     # removes only rounding above 1
        return float(f) if f.ndim == 0 else f

    def is_valid_direction(self, direction):
        return self._valid(unit_vectors(direction))

    # ---- integrals and numbers
    def _quadrature(self, refine: int) -> float:
        npan = max(8, math.ceil(self.theta_support / min(self.resolution_rad, 0.3))) * refine
        edges = np.linspace(0.0, self.theta_support, npan + 1)
        lo, hi = edges[:-1, None], edges[1:, None]
        th = (0.5 * (hi - lo) * _GL_X + 0.5 * (hi + lo)).ravel()
        wt = (0.5 * (hi - lo) * _GL_W).ravel()
        nphi = self.n_phi * refine
        phi = (np.arange(nphi) + 0.5) * (2.0 * math.pi / nphi)
        st, ct = np.sin(th), np.cos(th)
        u = np.empty((th.size, nphi, 3))
        u[..., 0] = ct[:, None]
        u[..., 1] = st[:, None] * np.cos(phi)[None, :]
        u[..., 2] = st[:, None] * np.sin(phi)[None, :]
        f = self._f(u)
        return float(np.sum(f * (wt * st)[:, None]) * (2.0 * math.pi / nphi))

    def quadrature_solid_angle(self, refine: int = 1) -> float:
        """Omega [sr] by the generic composite Gauss-Legendre (off-boresight angle) x periodic trapezoid (azimuth about
        the boresight) rule, `refine` times denser in both. NUMERICAL DISCRETIZATION. Available for every pattern, also
        those whose `solid_angle_integral` is a closed form (cross-check of the quadrature itself)."""
        return self._quadrature(_check_refine(refine))

    def solid_angle_integral(self, refine: int = 1):
        """Omega = integral F dOmega [sr] (numerical quadrature; None when not evaluable)."""
        return self.quadrature_solid_angle(refine)

    def _discretization_difference(self, om):
        """ESTIMATE of the discretization error of Omega (relative; not a bound) or None."""
        om2 = self.solid_angle_integral(refine=2)
        return abs(om2 - om) / om2 if om2 else None

    def _why_no_difference(self) -> str:
        return "not evaluable"

    def _resolution_indicator(self):
        """(samples per half-power width in azimuth, in elevation); (None, None) for analytic patterns."""
        return None, None

    def directivity(self):
        """Peak directivity D = 4 pi / Omega (linear) or None."""
        om = self.solid_angle_integral()
        return None if om is None else 4.0 * math.pi / om

    # ---- principal-plane cuts
    @staticmethod
    def _cut(plane, alpha):
        alpha = np.asarray(alpha, dtype=float)
        c, s, z = np.cos(alpha), np.sin(alpha), np.zeros_like(alpha)
        if plane == "azimuth":
            return np.stack([c, s, z], axis=-1)
        if plane == "elevation":
            return np.stack([c, z, s], axis=-1)
        raise PatternRefusal("plane", f"must be one of {PLANES} (got {plane!r})")

    def _scan(self, plane, sign):
        """(alphas, F) along the cut from the boresight to sign * pi/2 (front half-space), truncated at the first
        invalid direction."""
        step = min(self.resolution_rad, 0.3) / 50.0
        n = int(math.ceil((math.pi / 2) / step))
        alpha = sign * np.minimum(np.arange(0, n + 1) * step, math.pi / 2)
        u = self._cut(plane, alpha)
        ok = self._valid(u)
        if not ok.all():
            n_ok = int(np.argmin(ok))
            alpha, u = alpha[:n_ok], u[:n_ok]
        return alpha, self._f(u)

    def beamwidth_3db(self, plane):
        """Full 3 dB beamwidth [rad] of the cut through the boresight in `plane` ('azimuth' or 'elevation'), or None when
        the pattern does not fall to 1/2 on both sides within the front half-space (e.g. a dipole's azimuth cut)."""
        half = []
        for sign in (+1, -1):
            alpha, f = self._scan(plane, sign)
            below = np.nonzero(f < 0.5)[0]
            if below.size == 0 or below[0] == 0:
                return None
            i = int(below[0])
            g = lambda a: float(self._f(self._cut(plane, np.array([a])))[0]) - 0.5
            root = optimize.brentq(g, alpha[i - 1], alpha[i], xtol=1e-14, rtol=1e-14)
            half.append(abs(root))
        return float(half[0] + half[1])

    def sidelobe_level_db(self, plane):
        """Peak sidelobe level [dB, <= 0] of the principal-plane cut, or None if the cut has no minimum followed by a
        higher value (no sidelobes in that cut within the front half-space)."""
        best = None
        for sign in (+1, -1):
            alpha, f = self._scan(plane, sign)
            if f.size < 3:
                continue
            inc = np.nonzero((f[1:-1] <= f[:-2]) & (f[2:] > f[1:-1]))[0]
            if inc.size == 0:
                continue
            m = int(inc[0]) + 1
            pk = np.nonzero((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:]))[0] + 1
            pk = pk[pk > m]
            if pk.size == 0:
                continue
            k = int(pk[np.argmax(f[pk])])
            lo, hi = alpha[max(k - 1, 0)], alpha[min(k + 1, alpha.size - 1)]
            res = optimize.minimize_scalar(lambda a: -float(self._f(self._cut(plane, np.array([a])))[0]),
                                           bounds=(min(lo, hi), max(lo, hi)), method="bounded",
                                           options={"xatol": 1e-12})
            peak = max(-float(res.fun), float(f[k]))
            best = peak if best is None else max(best, peak)
        return None if best is None else float(10.0 * math.log10(best))

    def characterize(self) -> PatternCharacteristics:
        ne = {}
        spb = self._resolution_indicator()
        om = self.solid_angle_integral()
        d = dbi = diff = None
        if om is None:
            ne["directivity"] = self._why_no_directivity()
        else:
            d = 4.0 * math.pi / om
            dbi = 10.0 * math.log10(d)
            diff = self._discretization_difference(om)
            if diff is None:
                ne["quadrature_refinement_difference"] = self._why_no_difference()
        out = {}
        for plane in PLANES:
            bw = self.beamwidth_3db(plane)
            sl = self.sidelobe_level_db(plane)
            if bw is None:
                ne[f"beamwidth_{plane}"] = "no half-power points on both sides within the front half-space"
            if sl is None:
                ne[f"sidelobe_{plane}"] = "no minimum followed by a higher lobe within the front half-space"
            out[plane] = (bw, sl)
        return PatternCharacteristics(
            kind=self.kind, status=self.status, source=self.source, validity=self.validity, directivity=d,
            directivity_dbi=dbi, solid_angle_sr=om, quadrature_refinement_difference=diff,
            beamwidth_azimuth_rad=out["azimuth"][0], beamwidth_elevation_rad=out["elevation"][0],
            sidelobe_azimuth_db=out["azimuth"][1], sidelobe_elevation_db=out["elevation"][1], not_evaluated=ne,
            samples_per_hpbw_azimuth=spb[0], samples_per_hpbw_elevation=spb[1])

    def _why_no_directivity(self) -> str:
        return "not evaluable"


_SRC_APERTURE = ("uniform-aperture far field = Fourier transform of the illumination: Richards (1.5)-(1.9) PDF p. 45-48, Skolnik "
                 "(9.10)-(9.18) pr. 546-551 (status CONFIRMED in build_ext/lit_a/LITERATURE_STATUS.md, read there by the literature "
                 "agent, NOT re-read by this module's author); the exact numbers used as oracles are DERIVED, not the printed rounded ones")
_SRC_DIPOLE = ("analytic dipole PATTERN formulas are NOT FOUND in the library (lit_a); the half-wave dipole gain 1.64 is printed in "
               "Mahafza PDF p. 89 (text); the patterns are DERIVED in-project and checked by independent numerical oracles")

@dataclass(frozen=True, eq=False)
class RectangularAperturePattern(AntennaPattern):
    """Uniform rectangular aperture, width_m (along y_A, azimuth) x height_m (along z_A, elevation), at wavelength_m.
    F = [sinc(width u_y / lambda) sinc(height u_z / lambda)]^2 in the front half-space, 0 behind (no back radiation).
    A pattern of a scalar field with no obliquity factor: accurate for the main lobe and near sidelobes only.
    Each dimension must be >= MIN_APERTURE_WAVELENGTHS wavelengths (PROJECT CONVENTION)."""
    width_m: float
    height_m: float
    wavelength_m: float
    kind = "rectangular_aperture"
    status = "ANALYTIC IDEALIZATION (uniform aperture, scalar theory; equation CONFIRMED per lit_a, numbers DERIVED)"
    source = _SRC_APERTURE
    validity = "front half-space, far field, main lobe and near sidelobes, one polarization, no phase"
    theta_support = math.pi / 2

    def __post_init__(self):
        for n in ("width_m", "height_m", "wavelength_m"):
            object.__setattr__(self, n, _real(getattr(self, n), n, positive=True))
        for n in ("width_m", "height_m"):
            if getattr(self, n) < MIN_APERTURE_WAVELENGTHS * self.wavelength_m:
                raise PatternRefusal(n, f"below {MIN_APERTURE_WAVELENGTHS} wavelength: the scalar uniform-aperture "
                                        "idealization is not supported")

    @property
    def resolution_rad(self):
        return self.wavelength_m / max(self.width_m, self.height_m)

    @property
    def n_phi(self):
        return 64 + int(math.ceil(8.0 * math.pi * (self.width_m + self.height_m) / self.wavelength_m))

    @property
    def aperture_size_m(self):
        return max(self.width_m, self.height_m)

    def _valid(self, u):
        return u[..., 0] >= -_BACK_TOL

    def _f(self, u):
        f = (np.sinc(self.width_m * u[..., 1] / self.wavelength_m) * np.sinc(self.height_m * u[..., 2] / self.wavelength_m)) ** 2
        return np.where(u[..., 0] >= -_BACK_TOL, f, 0.0)

    @classmethod
    def from_frequency(cls, width_m, height_m, frequency_hz, c=299792458.0):
        return cls(width_m, height_m, _real(c, "c", positive=True) / _real(frequency_hz, "frequency_hz", positive=True))


@dataclass(frozen=True, eq=False)
class CircularAperturePattern(AntennaPattern):
    """Uniform circular aperture of diameter_m at wavelength_m: F = [2 J1(v)/v]^2, v = pi d sin(theta_b) / lambda, in the
    front half-space, 0 behind. Same idealization and validity as the rectangular one; axisymmetric about +x_A."""
    diameter_m: float
    wavelength_m: float
    kind = "circular_aperture"
    status = "ANALYTIC IDEALIZATION (uniform aperture, scalar theory; equation CONFIRMED per lit_a, numbers DERIVED)"
    source = _SRC_APERTURE
    validity = "front half-space, far field, main lobe and near sidelobes, one polarization, no phase"
    theta_support = math.pi / 2
    n_phi = 16

    def __post_init__(self):
        for n in ("diameter_m", "wavelength_m"):
            object.__setattr__(self, n, _real(getattr(self, n), n, positive=True))
        if self.diameter_m < MIN_APERTURE_WAVELENGTHS * self.wavelength_m:
            raise PatternRefusal("diameter_m", f"below {MIN_APERTURE_WAVELENGTHS} wavelength: not supported")

    @property
    def resolution_rad(self):
        return self.wavelength_m / self.diameter_m

    @property
    def aperture_size_m(self):
        return self.diameter_m

    def _valid(self, u):
        return u[..., 0] >= -_BACK_TOL

    def _f(self, u):
        s = np.sqrt(np.clip(u[..., 1] ** 2 + u[..., 2] ** 2, 0.0, None))
        v = math.pi * self.diameter_m * s / self.wavelength_m
        safe = np.where(v < 1e-8, 1.0, v)
        f = np.where(v < 1e-8, 1.0, (2.0 * special.j1(safe) / safe) ** 2)
        return np.where(u[..., 0] >= -_BACK_TOL, f, 0.0)

    @classmethod
    def from_frequency(cls, diameter_m, frequency_hz, c=299792458.0):
        return cls(diameter_m, _real(c, "c", positive=True) / _real(frequency_hz, "frequency_hz", positive=True))


@dataclass(frozen=True, eq=False)
class ShortDipolePattern(AntennaPattern):
    """Short (Hertzian) dipole along z_A: F = 1 - u_z^2 = sin^2(angle from the axis). D = 3/2 exactly (DERIVED).
    The peak is the whole horizontal ring (boresight +x_A included); omnidirectional in the azimuth cut."""
    kind = "short_dipole"
    status = "ANALYTIC IDEALIZATION (thin short current element; DERIVED)"
    source = _SRC_DIPOLE
    validity = "far field, one polarization (along the projection of z_A), no phase, lossless current element"
    resolution_rad = 0.6

    def _f(self, u):
        return 1.0 - u[..., 2] ** 2


@dataclass(frozen=True, eq=False)
class HalfWaveDipolePattern(AntennaPattern):
    """Thin half-wave dipole along z_A: F = cos^2(pi u_z / 2) / (1 - u_z^2) (0 on the axis). Peak ring as above."""
    kind = "half_wave_dipole"
    status = "ANALYTIC IDEALIZATION (thin sinusoidal current; DERIVED)"
    source = _SRC_DIPOLE
    validity = "far field, one polarization (along the projection of z_A), no phase, thin lossless wire"
    resolution_rad = 0.6

    def _f(self, u):
        z2 = u[..., 2] ** 2
        den = np.where(z2 > 1.0 - 1e-12, 1.0, 1.0 - z2)
        return np.where(z2 > 1.0 - 1e-12, 0.0, np.cos(0.5 * math.pi * u[..., 2]) ** 2 / den)


@dataclass(frozen=True, eq=False)
class CosinePowerPattern(AntennaPattern):
    """Taper model F = cos^n(theta_b) for theta_b <= pi/2 (n > 0), 0 behind. D = 2 (n + 1) exactly (DERIVED), the half-
    power full width is 2 arccos(2^(-1/n)). A smooth EMPIRICAL model: no aperture, no sidelobes, no physical claim.

    EXACT RELATION: Omega = 2 pi int_0^{pi/2} cos^n(t) sin(t) dt = 2 pi / (n + 1) is returned in closed form by
    `solid_angle_integral` (no discretization). The generic quadrature (`quadrature_solid_angle`) agrees to ~1e-15 for
    n >= 1 but only to ~1e-5 (relative) for 0 < n < 1, because the integrand's (pi/2 - theta)^n end-point singularity
    makes Gauss-Legendre converge only algebraically (measured: 1.7e-5 at n = 0.2, 3e-6 at n = 0.5)."""
    n: float
    kind = "cosine_power"
    status = "ANALYTIC IDEALIZATION (empirical taper model; DERIVED integrals)"
    source = "no source claimed: a smooth model function chosen for its closed-form integrals"
    validity = "front half-space only, main-lobe-like shape, no sidelobes, no aperture implied"
    theta_support = math.pi / 2
    n_phi = 16

    def __post_init__(self):
        object.__setattr__(self, "n", _real(self.n, "n", positive=True))

    @property
    def resolution_rad(self):
        return min(0.3, 1.0 / math.sqrt(self.n))

    def _valid(self, u):
        return u[..., 0] >= -_BACK_TOL

    def _f(self, u):
        return np.where(u[..., 0] >= 0.0, np.clip(u[..., 0], 0.0, 1.0) ** self.n, 0.0)

    def solid_angle_integral(self, refine: int = 1):
        _check_refine(refine)
        return 2.0 * math.pi / (self.n + 1.0)

    def _discretization_difference(self, om):
        return None

    def _why_no_difference(self) -> str:
        return "not applicable: Omega = 2 pi / (n + 1) is a closed form (no quadrature, no discretization)"


@dataclass(frozen=True, eq=False)
class TabulatedPattern(AntennaPattern):
    """User-supplied POWER pattern on a rectilinear (azimuth, elevation) grid. `power[i, j]` is the pattern at
    (elevation_rad[i], azimuth_rad[j]); it is normalized by its maximum, which must sit at the node (0, 0) (the boresight).
    provenance in PROVENANCES: 'UNKNOWN' (default) or, when the user declares it, 'MEASURED' / 'COMPUTED_EXTERNAL' with a
    non-empty `provenance_note`; this project never verifies it. Interpolation: bilinear in (azimuth, elevation) (a
    declared numerical choice; between nodes the pattern is a model). Queries outside the grid are refused. The
    directivity is evaluated only if the grid covers the whole sphere (azimuth -pi..pi with equal values in the first and
    last column, elevation -pi/2..pi/2 with equal values along each pole row) AND resolves the beam (>=
    MIN_SAMPLES_PER_HPBW grid steps per half-power width in both principal planes); otherwise it is NOT_EVALUATED
    (with the reason) and `AntennaModel` needs a declared directivity. D = 4 pi / Omega with Omega the NODAL trapezoid
    of the samples (cos(elevation) weights): the integral of the data, not of the bilinear interpolant used by
    `power_pattern` (see `interpolant_solid_angle`, difference O(h^2)). `characterize()` reports the coarse-grid
    difference (every second node) as the discretization ESTIMATE; it is not a bound, and narrow features between nodes
    or off the principal planes are invisible to every indicator here."""
    azimuth_rad: np.ndarray
    elevation_rad: np.ndarray
    power: np.ndarray
    provenance: str = "UNKNOWN"
    provenance_note: str = ""
    kind = "tabulated"
    validity = "inside the tabulated grid only, far field, one polarization, no phase; interpolation is a model"
    theta_support = math.pi

    def __post_init__(self):
        az, el, p = (np.asarray(self.azimuth_rad), np.asarray(self.elevation_rad), np.asarray(self.power))
        for n, a in (("azimuth_rad", az), ("elevation_rad", el), ("power", p)):
            if a.dtype.kind not in "iuf" or not np.all(np.isfinite(a)):
                raise PatternRefusal(n, "must be a finite real array")
        az, el, p = az.astype(float), el.astype(float), p.astype(float)
        if az.ndim != 1 or el.ndim != 1 or az.size < 3 or el.size < 3:
            raise PatternRefusal("azimuth_rad", "axes must be 1-D with at least 3 points")
        if np.any(np.diff(az) <= 0) or np.any(np.diff(el) <= 0):
            raise PatternRefusal("azimuth_rad", "axes must be strictly increasing")
        if az[0] < -math.pi - 1e-12 or az[-1] > math.pi + 1e-12 or el[0] < -math.pi / 2 - 1e-12 or el[-1] > math.pi / 2 + 1e-12:
            raise PatternRefusal("azimuth_rad", "grid must lie within azimuth [-pi, pi] and elevation [-pi/2, pi/2]")
        if p.shape != (el.size, az.size):
            raise PatternRefusal("power", f"shape must be (n_elevation, n_azimuth) = {(el.size, az.size)}")
        if np.any(p < 0.0) or not p.max() > 0.0:
            raise PatternRefusal("power", "must be >= 0 with a positive maximum")
        i0, j0 = int(np.argmin(np.abs(el))), int(np.argmin(np.abs(az)))
        if abs(el[i0]) > 1e-12 or abs(az[j0]) > 1e-12:
            raise PatternRefusal("azimuth_rad", "the grid must contain the boresight node (azimuth 0, elevation 0)")
        pn = p / p.max()
        if pn[i0, j0] < 1.0 - 1e-12:
            raise PatternRefusal("power", "the maximum must be attained at the boresight node (0, 0)")
        if self.provenance not in PROVENANCES:
            raise PatternRefusal("provenance", f"must be one of {PROVENANCES}")
        if self.provenance != "UNKNOWN" and not str(self.provenance_note).strip():
            raise PatternRefusal("provenance_note", "a declared provenance needs a non-empty note (what, who, when)")
        object.__setattr__(self, "azimuth_rad", _ro(az))
        object.__setattr__(self, "elevation_rad", _ro(el))
        object.__setattr__(self, "power", _ro(pn))
        object.__setattr__(self, "_interp", interpolate.RegularGridInterpolator((el, az), pn, method="linear",
                                                                                   bounds_error=False, fill_value=np.nan))
        full = bool(az[0] <= -math.pi + 1e-9 and az[-1] >= math.pi - 1e-9 and el[0] <= -math.pi / 2 + 1e-9
                    and el[-1] >= math.pi / 2 - 1e-9)
        if az[0] <= -math.pi + 1e-9 and az[-1] >= math.pi - 1e-9:
            # azimuth -pi and +pi are the same meridian: the table must give one value there (otherwise F would depend on
            # the sign of a zero y-component, since arctan2(+-0, -1) = +-pi)
            if np.max(np.abs(pn[:, 0] - pn[:, -1])) > _SEAM_TOL:
                raise PatternRefusal("power", "azimuth seam: the columns at azimuth -pi and +pi are the same meridian and "
                                              f"must agree to {_SEAM_TOL}")
        if full:
            for row in (0, -1):
                if np.ptp(pn[row]) > 1e-12:
                    raise PatternRefusal("power", "the pole rows (elevation +-pi/2) must be constant along azimuth")
        object.__setattr__(self, "_full", full)
        object.__setattr__(self, "_cache", {})

    @property
    def status(self):
        if self.provenance == "UNKNOWN":
            return "UNKNOWN: tabulated data of undeclared provenance; not a validated model"
        return (f"TABULATED, provenance {self.provenance} DECLARED by the user ({self.provenance_note}); "
                "not verified by this project")

    @property
    def source(self):
        return f"user data; provenance {self.provenance}"

    @property
    def resolution_rad(self):
        return float(min(np.min(np.diff(self.azimuth_rad)), np.min(np.diff(self.elevation_rad)), 0.3))

    def _coords(self, u):
        return np.arcsin(np.clip(u[..., 2], -1.0, 1.0)), np.arctan2(u[..., 1], u[..., 0])

    def _valid(self, u):
        el, az = self._coords(u)
        return ((az >= self.azimuth_rad[0] - 1e-12) & (az <= self.azimuth_rad[-1] + 1e-12)
                & (el >= self.elevation_rad[0] - 1e-12) & (el <= self.elevation_rad[-1] + 1e-12))

    def _f(self, u):
        el, az = self._coords(u)
        pts = np.stack([np.clip(el, self.elevation_rad[0], self.elevation_rad[-1]),
                        np.clip(az, self.azimuth_rad[0], self.azimuth_rad[-1])], axis=-1)
        # RegularGridInterpolator returns shape (1,) for a single point: evaluate on a flat (N, 2) list and restore the
        # shape of the query, so one vector gives a 0-d result (a float after `power_pattern`)
        return self._interp(pts.reshape(-1, 2)).reshape(pts.shape[:-1])

    # ---- directivity of a table
    @staticmethod
    def _nodal_omega(az, el, p) -> float:
        """Trapezoid of the NODE values with weight cos(elevation): the integral of the samples (NOT of the interpolant)."""
        row = np.trapezoid(p, az, axis=1)
        return float(np.trapezoid(row * np.cos(el), el))

    @staticmethod
    def _interpolant_omega(az, el, p) -> float:
        """EXACT integral over the sphere of the bilinear interpolant of the table (DERIVED): linear in azimuth between
        nodes (trapezoid is exact) and, with t = (el - e0) / h on a strip, linear in elevation: int cos = 2 cos(m) sin(h/2),
        int t cos = [h sin(e1) - 2 sin(m) sin(h/2)] / h, m = (e0 + e1) / 2 (cancellation-free form)."""
        g = np.trapezoid(p, az, axis=1)
        e0, e1 = el[:-1], el[1:]
        h, m = e1 - e0, 0.5 * (e0 + e1)
        s = np.sin(0.5 * h)
        a = 2.0 * np.cos(m) * s
        b = (h * np.sin(e1) - 2.0 * np.sin(m) * s) / h
        return float(np.sum(g[:-1] * (a - b) + g[1:] * b))

    def interpolant_solid_angle(self):
        """Omega [sr] of the bilinear interpolant used by `power_pattern` (exact for that model), or None when the grid does
        not cover the whole sphere. Differs from `solid_angle_integral` (nodal trapezoid of the samples) by O(h^2)."""
        if not self._full:
            return None
        return self._interpolant_omega(self.azimuth_rad, self.elevation_rad, self.power)

    def _coarse(self):
        """(azimuth, elevation, power) of every second node, keeping the first and last (the poles and the seam)."""
        ia = np.unique(np.append(np.arange(0, self.azimuth_rad.size, 2), self.azimuth_rad.size - 1))
        ie = np.unique(np.append(np.arange(0, self.elevation_rad.size, 2), self.elevation_rad.size - 1))
        return self.azimuth_rad[ia], self.elevation_rad[ie], self.power[np.ix_(ie, ia)]

    def _resolution_indicator(self):
        if "spb" not in self._cache:
            out = []
            for plane, axis in (("azimuth", self.azimuth_rad), ("elevation", self.elevation_rad)):
                bw = self.beamwidth_3db(plane)
                if bw is None:
                    out.append(None)
                    continue
                lo, hi = axis[:-1], axis[1:]
                near = (hi > -bw) & (lo < bw)
                out.append(float(bw / np.max((hi - lo)[near])))
            self._cache["spb"] = tuple(out)
        return self._cache["spb"]

    def samples_per_halfpower_beamwidth(self) -> dict:
        """{'azimuth': x, 'elevation': y}: half-power width of each principal-plane cut divided by the largest grid step
        within +-HPBW of the boresight (None where the cut has no half-power points). INDICATOR of the grid resolution of
        the main beam; narrow features off the principal planes are not seen."""
        a, e = self._resolution_indicator()
        return {"azimuth": a, "elevation": e}

    def _unevaluable_reason(self):
        if not self._full:
            return "NOT_EVALUATED: the grid does not cover the whole sphere, so the radiated power is unknown"
        low = {pl: x for pl, x in self.samples_per_halfpower_beamwidth().items() if x is not None and x < MIN_SAMPLES_PER_HPBW}
        if low:
            return ("NOT_EVALUATED: the grid does not resolve the beam (grid steps per half-power width " +
                    ", ".join(f"{pl} {x:.3g}" for pl, x in low.items()) + f" < {MIN_SAMPLES_PER_HPBW}); refine the table or "
                    "declare the directivity")
        return None

    def solid_angle_integral(self, refine: int = 1):
        """Omega [sr] = nodal trapezoid of the table with cos(elevation) weights, or None (NOT_EVALUATED: grid not
        covering the sphere, or not resolving the beam: see `_why_no_directivity`). A table has fixed samples, so only
        refine = 1 exists."""
        if _check_refine(refine) != 1:
            raise PatternRefusal("refine", "a tabulated pattern cannot be refined (its samples are fixed); the coarse-grid "
                                           "difference is reported by characterize()")
        if self._unevaluable_reason() is not None:
            return None
        return self._nodal_omega(self.azimuth_rad, self.elevation_rad, self.power)

    def _discretization_difference(self, om):
        az, el, p = self._coarse()
        oc = self._nodal_omega(az, el, p)
        return abs(oc - om) / om

    def _why_no_directivity(self):
        return self._unevaluable_reason() or "not evaluable"


# --------------------------------------------------------------------------------------------- antenna model
@dataclass(frozen=True, eq=False)
class AntennaModel:
    """A pattern plus its radiation efficiency eta in (0, 1]: D from the pattern's independent quadrature (or a DECLARED
    linear `directivity` when the pattern cannot give one: tabulated data without full coverage), G = eta D (same
    definition as `antenna.AntennaConfig`), EIRP = G P_t, directional gain G(u) = eta D F(u). Refused: eta outside
    (0, 1], D < 1 (isotropic floor: a maximum is >= the mean), a declared D when the pattern already gives one."""
    pattern: AntennaPattern
    efficiency: float = 1.0
    directivity: float | None = None

    def __post_init__(self):
        if not isinstance(self.pattern, AntennaPattern):
            raise PatternRefusal("pattern", "must be an AntennaPattern")
        eta = _real(self.efficiency, "efficiency")
        if not 0.0 < eta <= 1.0:
            raise PatternRefusal("efficiency", f"radiation efficiency must be in (0, 1] (got {eta})")
        object.__setattr__(self, "efficiency", eta)
        d_pat = self.pattern.directivity()
        if d_pat is None:
            if self.directivity is None:
                raise PatternRefusal("directivity", "the pattern cannot give a directivity (" +
                                     self.pattern._why_no_directivity() + "); declare one (linear, >= 1)")
            d, src = _real(self.directivity, "directivity"), "DECLARED by the user (not derived from the pattern)"
        else:
            if self.directivity is not None:
                raise PatternRefusal("directivity", "the pattern already gives the directivity; do not declare another")
            d, src = d_pat, "COMPUTED by quadrature of the pattern (numerical discretization)"
        if d < 1.0 - D_FLOOR_TOL:
            raise PatternRefusal("directivity", f"D = {d!r} < 1: a maximum cannot be below the mean (isotropic floor)")
        object.__setattr__(self, "_D", max(d, 1.0))
        object.__setattr__(self, "directivity_source", src)

    @property
    def D(self) -> float:
        """Peak directivity (linear)."""
        return self._D

    @property
    def directivity_dbi(self) -> float:
        return 10.0 * math.log10(self._D)

    @property
    def gain(self) -> float:
        """G = eta D (linear)."""
        return self.efficiency * self._D

    @property
    def gain_dbi(self) -> float:
        return 10.0 * math.log10(self.gain)

    def gain_toward(self, direction):
        """G(u) = eta D F(u) for unit vectors in the antenna frame."""
        return self.gain * self.pattern.power_pattern(direction)

    def radiated_power(self, P_t) -> float:
        """P_rad = eta P_t [W]."""
        return self.efficiency * _real(P_t, "P_t", nonneg=True)

    def eirp(self, P_t) -> float:
        """Peak EIRP = G P_t [W]."""
        return self.gain * _real(P_t, "P_t", nonneg=True)

    def eirp_toward(self, P_t, direction):
        return self.gain_toward(direction) * _real(P_t, "P_t", nonneg=True)

    def radiated_power_from_pattern(self, P_t) -> float:
        """integral of U dOmega, U = EIRP F / (4 pi) [W] by the pattern's quadrature: equals eta P_t (a consistency check of
        the bookkeeping; for a DECLARED directivity it uses the pattern's own integral and so exposes the declaration)."""
        om = self.pattern.solid_angle_integral()
        if om is None:
            raise PatternRefusal("pattern", "the pattern's solid-angle integral is not evaluable")
        return self.eirp(P_t) * om / (4.0 * math.pi)

    def antenna_config(self) -> an.AntennaConfig:
        """The Stage 2 scalar `antenna.AntennaConfig` of the PEAK (boresight) values: same D, same eta, so the same G."""
        return an.AntennaConfig(directivity_dbi=self.directivity_dbi, efficiency=self.efficiency)

    def receive_config(self, f_ref_hz, **kw) -> rcv.ReceiveAntennaConfig:
        """Stage 4.1 `ReceiveAntennaConfig` of the peak gain G (law 'constant_gain' at f_ref_hz; the pattern was evaluated at
        ONE wavelength, so the frequency law is the user's responsibility), polarization fixed at 1 (the PLF belongs in
        `effective_target_reflection`; passing 'polarization' is refused to prevent double counting) and the aperture size
        of the pattern (largest declared dimension, source 'ASSUMED') when it has one."""
        if "polarization" in kw:
            raise PatternRefusal("polarization", "fixed at 1 here: use the PLF in effective_target_reflection instead")
        kw.setdefault("aperture_size_m", self.pattern.aperture_size_m)
        return rcv.ReceiveAntennaConfig(gain=self.gain, f_ref_hz=f_ref_hz, law="constant_gain", polarization=1.0, **kw)


@dataclass(frozen=True, eq=False)
class PlacedAntenna:
    """A pattern with an orientation in the radar frame; evaluates the pattern toward radar-frame directions."""
    pattern: AntennaPattern
    orientation: Orientation = field(default_factory=Orientation)

    def __post_init__(self):
        if not isinstance(self.pattern, AntennaPattern):
            raise PatternRefusal("pattern", "must be an AntennaPattern")
        if not isinstance(self.orientation, Orientation):
            raise PatternRefusal("orientation", "must be an Orientation")

    def direction_in_antenna_frame(self, direction_radar) -> np.ndarray:
        return self.orientation.to_antenna_frame(unit_vectors(direction_radar))

    def pattern_factor(self, direction_radar):
        """F toward a radar-frame unit direction (refused if not unit or outside the pattern's validity)."""
        u = self.direction_in_antenna_frame(direction_radar)
        u = u / np.linalg.norm(u, axis=-1, keepdims=True)           # rotation keeps |u| = 1; this removes only rounding
        return self.pattern.power_pattern(u)

    def off_boresight_angle(self, direction_radar):
        """theta_b = arccos(u_A . x_A) [rad] toward a radar-frame unit direction."""
        u = self.direction_in_antenna_frame(direction_radar)
        return np.arccos(np.clip(u[..., 0], -1.0, 1.0))


def _placed(a, name) -> PlacedAntenna:
    if isinstance(a, PlacedAntenna):
        return a
    if isinstance(a, AntennaPattern):
        return PlacedAntenna(a)
    raise PatternRefusal(name, "must be a PlacedAntenna or an AntennaPattern")


# --------------------------------------------------------------------------------------------- far field, coupling
@dataclass(frozen=True, eq=False)
class FarFieldIndicator:
    """R >= max(2 d^2 / lambda, N_LAMBDA lambda) (the rule of `receiver.py`, built from `radar_equation.far_field_distance`
    and `receiver.N_LAMBDA`). An INDICATOR, not a proof of far-field validity; d is a DECLARED aperture size."""
    threshold_m: float
    range_m: float
    in_far_field: bool
    units: dict = field(default_factory=lambda: {"threshold_m": "m", "range_m": "m", "in_far_field": "bool"})
    kinds: dict = field(default_factory=lambda: {"threshold_m": "indicator", "range_m": "coordinate", "in_far_field": "indicator"})
    label: str = LABEL


def far_field_indicator(aperture_size_m, wavelength_m, range_m) -> FarFieldIndicator:
    d = _real(aperture_size_m, "aperture_size_m", positive=True)
    lam = _real(wavelength_m, "wavelength_m", positive=True)
    r = _real(range_m, "range_m", positive=True)
    thr = max(rq.far_field_distance(d, lam), rcv.N_LAMBDA * lam)
    return FarFieldIndicator(threshold_m=thr, range_m=r, in_far_field=bool(r >= thr))


EXACT_STATEMENT = (
    "Gamma_eff = Gamma sqrt(f_t f_r PLF). With the Stage 2 scalar peak gain G_t, the Stage 4.1 scalar peak gain G_r "
    "(polarization q_p = 1) and sigma = |Gamma_eff|^2 sigma_ref, the engine's port power is EXACTLY (to rounding) "
    "P = P_t G_t G_r f_t f_r PLF lambda^2 |Gamma|^2 sigma_ref / ((4 pi)^3 R^4) = P_t G_t(theta) G_r(theta) PLF sigma "
    "lambda^2 / ((4 pi)^3 R^4), the radar range equation with the angle-dependent gains G(theta) = G f. The angular "
    "loss is carried by sigma, so Stage 3 aperture-plane power densities are scaled by f_t f_r PLF; the pattern PHASE "
    "is not modelled; arg(Gamma_eff) = arg(Gamma).")


@dataclass(frozen=True, eq=False)
class EffectiveReflection:
    """Result of `effective_target_reflection`. gamma_eff is a valid `stage3.TargetSpec.reflection`. SYNTHETIC."""
    gamma: complex
    gamma_eff: complex
    pattern_factor_tx: float
    pattern_factor_rx: float
    polarization_loss_factor: float
    power_factor: float
    direction: np.ndarray
    off_boresight_tx_rad: float
    off_boresight_rx_rad: float
    statement: str = EXACT_STATEMENT
    units: dict = field(default_factory=lambda: {
        "gamma": "1", "gamma_eff": "1", "pattern_factor_tx": "1 (power)", "pattern_factor_rx": "1 (power)",
        "polarization_loss_factor": "1 (power)", "power_factor": "1 (power)", "direction": "1 (unit vector, radar frame)",
        "off_boresight_tx_rad": "rad", "off_boresight_rx_rad": "rad"})
    kinds: dict = field(default_factory=lambda: {
        "gamma": "parameter", "gamma_eff": "model_prediction", "pattern_factor_tx": "model_prediction",
        "pattern_factor_rx": "model_prediction", "polarization_loss_factor": "parameter", "power_factor": "model_prediction",
        "direction": "coordinate", "off_boresight_tx_rad": "coordinate", "off_boresight_rx_rad": "coordinate"})
    conventions: dict = field(default_factory=lambda: {
        "gamma_eff": "Gamma sqrt(f_t f_r PLF): power factor, zero phase (arg preserved)",
        "directions": "TX and RX patterns evaluated toward the same radar-frame unit direction (collocated phase centres)",
        "pattern_phase": "NOT modelled"})
    validity_note: str = ("far field of both apertures (see far_field_indicator), one polarization, pattern phase not "
                          "modelled, collocated phase centres, idealized patterns")
    label: str = LABEL
    scope: str = SCOPE

    def target_spec(self, range_m, velocity_mps=0.0, rcs_ref_m2=1.0, t_ref_s=0.0) -> s3.TargetSpec:
        """The accepted `stage3.TargetSpec` carrying gamma_eff (its own validation applies)."""
        return s3.TargetSpec(range_m=range_m, velocity_mps=velocity_mps, reflection=self.gamma_eff,
                             rcs_ref_m2=rcs_ref_m2, t_ref_s=t_ref_s)


def effective_target_reflection(gamma, tx_pattern, rx_pattern, direction, pol_factor=1.0) -> EffectiveReflection:
    """Gamma_eff = Gamma sqrt(f_t f_r PLF) for a target toward the radar-frame unit vector `direction`.

    tx_pattern, rx_pattern: `PlacedAntenna` or bare `AntennaPattern` (identity orientation). pol_factor: PLF in [0, 1]
    (a float, or a `polarization.PolarizationLinkResult`). Refused: |Gamma| > 1 or non-finite, non-unit direction,
    direction outside either pattern's validity, PLF outside [0, 1]. See `EXACT_STATEMENT` for what it reproduces."""
    g = complex(gamma) if not isinstance(gamma, (bool, np.bool_)) else None
    if g is None or not (math.isfinite(g.real) and math.isfinite(g.imag)):
        raise PatternRefusal("gamma", "must be a finite real or complex scalar")
    if abs(g) > 1.0:
        raise PatternRefusal("gamma", f"|Gamma| must be <= 1 (got {abs(g)})")
    plf = getattr(pol_factor, "plf", pol_factor)
    plf = _real(plf, "pol_factor")
    if not 0.0 <= plf <= 1.0:
        raise PatternRefusal("pol_factor", f"must be in [0, 1] (got {plf})")
    u = unit_vectors(direction)
    if u.shape != (3,):
        raise PatternRefusal("direction", "must be one unit vector of shape (3,)")
    tx_a, rx_a = _placed(tx_pattern, "tx_pattern"), _placed(rx_pattern, "rx_pattern")
    ft, fr = float(tx_a.pattern_factor(u)), float(rx_a.pattern_factor(u))
    pf = ft * fr * plf
    ge = g * math.sqrt(pf)
    if abs(ge) > abs(g) + 1e-15:
        raise PatternRefusal("pattern", "internal consistency: |Gamma_eff| exceeds |Gamma| (a pattern factor above 1)")
    return EffectiveReflection(gamma=g, gamma_eff=ge, pattern_factor_tx=ft, pattern_factor_rx=fr,
                               polarization_loss_factor=plf, power_factor=pf, direction=_ro(u),
                               off_boresight_tx_rad=float(tx_a.off_boresight_angle(u)),
                               off_boresight_rx_rad=float(rx_a.off_boresight_angle(u)))


