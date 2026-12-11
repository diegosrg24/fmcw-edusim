"""Extension E3a -- physical target motion, kinematics and retarded time. SYNTHETIC.

Scope. A family of radial-motion TRAJECTORIES R(t) of ONE point target (static, constant velocity = the Stage 3.3 case,
sinusoidal oscillation), the RETARDED-TIME solver for the reception instant t, and the quantities that follow from it
(two-way delay, echo-frequency factor, instantaneous Doppler, delay phase and echo phase of a Stage 1 waveform).
It builds ON the accepted Stage 1 waveforms / Stage 2 transmitter / Stage 3 target modules and does not modify them.
Everything is SYNTHETIC; amplitudes, frequencies and ranges of the laboratory case are EXAMPLES; nothing here is a
hardware claim. It contains NO receiver, mixer, noise, clutter, estimator or detector, and NO ground-truth consumer:
the trajectory objects are the SIMULATION side; estimators of later extensions must never receive them.

SIGNED CONVENTIONS (project, as Stage 3.3). The radar is at rest at the origin (monostatic); R(t) >= 0 is the
radar-target range, v = dR/dt, v > 0 RECEDING. Oscillation:
    R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m),   x_r >= 0 [m], f_m [Hz], phi_m [rad]
    d(t) = R(t) - R_mean (displacement),  v(t) = 2 pi f_m x_r cos(.),  a(t) = -(2 pi f_m)^2 x_r sin(.)
For the static and constant-velocity trajectories the displacement is R(t) - R_ref (R_ref = R at t_ref).

RETARDED TIME (exact relations, DERIVED here; the constant-velocity closed form is Richards 2nd ed. eq. (2.87)-(2.90),
PDF p. 148-149, as already read in Stage 3.3). The wave received at t was reflected at t_r and transmitted at t_tx:
    c (t - t_r) = R(t_r),     c (t_r - t_tx) = R(t_r)          (both legs end at the SAME point at the reflection instant)
Write delta = t - t_r = tau / 2 (one-way delay of the return leg). Then
    tau(t) = t - t_tx = 2 delta,  c delta = R(t - delta),  R(t_r) = c tau / 2,  t_tx = t - tau.
EXISTENCE AND UNIQUENESS (proof). Let beta_max = sup |v| / c < 1 (refused otherwise). g(s) = s + R(s)/c is C^1 with
g'(s) = 1 + v(s)/c >= 1 - beta_max > 0, hence |g(s1) - g(s2)| >= (1 - beta_max) |s1 - s2|: g is a strictly increasing
bijection of the real line, so g(t_r) = t has exactly one root. Equivalently, s -> t - R(s)/c is a CONTRACTION with
Lipschitz constant beta_max < 1 (mean value theorem): Banach's theorem gives the unique fixed point and the
convergence of the plain iteration, with error <= beta_max^k |s_1 - s_0| / (1 - beta_max). Causality: R >= 0 gives
delta >= 0 (t_r <= t).
SOLVER (numerical discretization). In the unknown delta the equation is F(delta) = c delta - R(t - delta) = 0 with
F' = c + v(t - delta) >= c (1 - beta_max) > 0 (F strictly increasing) and F(0) = -R(t) <= 0,
F(R(t) / (c - vmax)) >= 0 (because R(t - delta) <= R(t) + vmax delta): the root is BRACKETED in
[0, R(t) / (c - vmax)]. The solver is a vectorised Newton iteration safeguarded by bisection on that bracket
(fixed-point iteration would also converge but at the rate beta_max, which is slow for fast targets). Constant velocity
and static targets use the closed form delta = R(t) / (c + v) (the Stage 3.3 'exact' model, same operations).
Stopping rule: |Newton step| <= tol_eps * eps * max(delta, range_scale / c); the achieved residual
|delta - R(t - delta) / c| (doubled: in tau units) is REPORTED per instant (`residual_s`); not converged within
`max_iter` iterations -> MotionRefusal('solver'). The unknown is delta, not t_r, so the delay keeps full relative
precision at large |t|; the mechanical phase is reduced with error-free transformations (Dekker two-product and
two-sum, on f_m (t - t_ref) in CYCLES) before any sin/cos, so the phase error does not grow with |t| (checked
against 60-digit mpmath out to |t| = 1e8 s). Error budget (DERIVED, tested): |delta - delta_exact| <=
32 eps range_scale / (c - vmax) [range_scale = R_mean + x_r for the oscillation], i.e. a few eps of tau when
R(t) ~ range_scale; valid for |phase_rad| <= 2**50 (the initial mechanical phase is reduced modulo 2 pi exactly, Cody-Waite
with a two-term 2 pi; a larger |phase_rad| is refused, MotionRefusal('phase_rad')). Instants are exact float64 inputs: the delay of the model OF THE INSTANT GIVEN is computed, not of
the real number the user meant.
ECHO-FREQUENCY FACTOR (exact, DERIVED). Differentiate the two retarded-time equations with v_r = v(t_r), beta_r = v_r/c:
    1 - dt_r/dt = (v_r/c) dt_r/dt        =>   dt_r/dt = 1 / (1 + beta_r)
    t_tx = t_r - R(t_r)/c                =>   dt_tx/dt = dt_r/dt (1 - beta_r)
    kappa(t) = dt_tx/dt = (1 - beta_r) / (1 + beta_r),     d tau / dt = 1 - kappa = 2 beta_r / (1 + beta_r)
(formed without cancellation as 2 beta_r / (1 + beta_r)). With phi_echo(t) = phi_TX(t_tx(t)) + arg Gamma the echo
frequency is f_echo = kappa f(t_tx) and the instantaneous Doppler shift
    f_D(t) = f_echo - f(t_tx) = (kappa - 1) f(t_tx) = -(2 beta_r / (1 + beta_r)) f(t_tx)  ~  -2 v / lambda   (first order).
For constant v this is the Stage 3.3 'exact' model. The Doppler of a CONTINUOUS waveform is DERIVED here (Richards
derives it for a pulse). First-order relation: |f_D + 2 v_r f / c| = 2 beta_r^2 f / (1 + beta_r).
DELAY PHASE. psi(t) = phi_TX(t) - phi_TX(t - tau(t)) is computed in REPETITION-LOCAL time exactly as
moving_target.MovingEcho.delay_phase (Stage 3.3 NUMERICAL FORMULATION): t = n T_rep + x, psi = P(x) - P(x - tau),
P = the Stage 1 phase at the small arguments; absolute RF phases are never subtracted. The relative echo phase is
phi_echo - phi_TX = arg Gamma - psi; for CW psi = 2 pi f0 tau = 4 pi f0 R(t_r) / c = 4 pi R(t_r) / lambda (exact), so
the echo phase carries the displacement at the REFLECTION instant, -4 pi d(t_r) / lambda, not at the reception instant.
QUASI-STATIC APPROXIMATION (model approximation, NOT used by default): tau_qs = 2 R(t) / c. Exactly
tau - tau_qs = (2/c) [R(t_r) - R(t)] = -2 v(t) delta / c + a(xi) delta^2 / c (Taylor-Lagrange), so
|tau - tau_qs| <= 2 vmax delta / c and |tau - tau_qs + 2 v(t) delta / c| <= amax delta^2 / c; for constant v
tau - tau_qs = -tau_qs beta / (1 + beta).
INFERENCE CONDITIONS (stated here, in every result, not enforced): frequency resolution 1/T_obs; several periods of the
motion for amplitude/frequency fits; slow-time phase increment below pi, 4 pi |v|max T_s / lambda < pi, i.e.
|v|max T_s < lambda / 4, before any unwrapping. Nothing in this module estimates anything.

NOT in this module: amplitude (power) of the echo, the receiver chain, multipath, clutter (DEFERRED, not authorized),
non-radial motion, multiple targets, the relativistic Doppler beyond the exact timing of the radar frame, the
`uncertain` masking of instants near segment boundaries of Stage 3.4/3.6 (see moving_target for that domain; this
module returns the unmasked repetition-local result and documents the same domain), noise.

Non-finite instants give NaN outputs (project rule), never an interpolated or substituted value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import moving_target as mv
from . import target as tg
from . import transmitter as tx
from . import tx_chain as ch
from . import waveform as wf

C0 = tg.C0
EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
LABEL = "SYNTHETIC"
ROLE = ("SIMULATION side (ground truth): kinematics of the simulated scene; an estimator must be given digitalized "
        "signals only, never an object of this module")
DELAY_MODELS = ("exact",)
_MAX_CYCLES = 2.0 ** 50           # beyond this many mechanical cycles the fractional part is not representable

INFERENCE_CONDITIONS = (
    "frequency resolution of any spectral inference is 1/T_obs (zero padding does not improve it); "
    "amplitude/frequency fits need several periods of the motion; "
    "unwrapping the slow-time phase needs a phase increment per sample below pi, i.e. |v|max T_s < lambda/4; "
    "these are conditions on the sampling and observation time, NOT checked or enforced by this module")

CONVENTIONS = (
    "radar at rest, monostatic; R(t) >= 0 radar-target range; v = dR/dt, v > 0 RECEDING; "
    "f_D = f_echo - f_TX = -2 v / lambda (first order); echo phase = -4 pi R / lambda; "
    "R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m); retarded time c (t - t_r) = R(t_r); "
    "tau(t) = t - t_tx referred to the RECEPTION instant t; kappa = d t_tx / dt")

SCOPE = ("kinematics of ONE radial point target and the delay / Doppler / phase it imposes on a Stage 1 waveform; "
         "no amplitude, noise, receiver, clutter, estimator or detector")


class MotionRefusal(ValueError):
    """A case this module does not support or an invalid parameter. `parameter` names the offending parameter
    (same pattern as stage7.Stage7Refusal)."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _real(x, name, *, positive=False, nonneg=False):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise MotionRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise MotionRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise MotionRefusal(name, f"must be > 0, got {v}")
    if nonneg and v < 0.0:
        raise MotionRefusal(name, f"must be >= 0, got {v}")
    return v + 0.0                                              # -0.0 -> +0.0


def _speed(c):
    return _real(c, "c", positive=True)


def _times(t):
    """Real instants as a float64 array (Stage 1 time rule T1: real numbers only)."""
    try:
        wf.sampling_guard(t, None, 1.0, False)
    except (ValueError, TypeError) as e:
        raise MotionRefusal("t_s", str(e)) from e
    return np.asarray(t, dtype=float)


# --------------------------------------------------------------------------- error-free transformations
_SPLIT = 134217729.0                                            # 2**27 + 1 (Veltkamp)


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _two_prod(a, b):
    """p + e = a b EXACTLY (Dekker; no FMA needed; valid while no overflow)."""
    p = a * b
    ca = _SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


_TWO_PI_LO = 2.4492935982947064e-16                             # 2 pi - fl(2 pi) (verified against 60-digit mpmath in the tests)
_MAX_PHASE_RAD = 2.0 ** 50                                      # beyond this |k| the reduction below loses its error-free property


def _reduced_phase_cycles(phase_rad: float) -> float:
    """phase_rad / (2 pi) reduced to [-1/2, 1/2] cycles with the multiple of 2 pi removed EXACTLY (Cody-Waite with the
    two-term 2 pi = fl(2 pi) + _TWO_PI_LO, k fl(2 pi) formed by the Dekker two-product): the error is a few eps of the REDUCED
    phase whatever |phase_rad| <= 2**50 (a plain phase_rad / 2 pi loses eps |phase_rad| / 2 pi cycles). Bit-identical to
    phase_rad / TWO_PI for |phase_rad| < pi (k = 0). NUMERICAL DISCRETIZATION; the float phase_rad is taken as the exact
    mechanical phase (the same convention as the exact float instants)."""
    k = math.floor(phase_rad / TWO_PI + 0.5)
    p, e = _two_prod(float(k), TWO_PI)
    r = ((phase_rad - p) - e) - k * _TWO_PI_LO
    return r / TWO_PI


def _cycles_fraction(f_hz: float, t, t_ref: float, phase_cycles: float):
    """frac(f (t - t_ref) + phase_cycles) in [0, 1), with the product formed EXACTLY (error independent of |t|)."""
    with np.errstate(invalid="ignore", over="ignore"):
        d_hi, d_lo = _two_sum(t, -t_ref)
        p1, e1 = _two_prod(f_hz, d_hi)
        q0 = p1 - np.floor(p1)                                  # exact for |p1| < 2**52
        q = q0 + (e1 + f_hz * d_lo + phase_cycles)
        q = q - np.floor(q)
    return q


# --------------------------------------------------------------------------- trajectories
class _TrajectoryBase:
    """Common interface. Trajectories are SIMULATION objects (the physical truth of the scene); a later estimator must
    never be given one. All methods accept scalars or arrays of reception instants t [s] and return arrays."""

    kind: str = ""

    # --- to be provided by the concrete classes ---
    def _prep(self, t):                                          # pragma: no cover
        raise NotImplementedError

    def _at(self, prep, delay):                                  # pragma: no cover
        """(R, d, v, a) of the trajectory at the instants (t - delay) [m, m, m/s, m/s^2]."""
        raise NotImplementedError

    def _closed_delay(self, prep, c):
        """One-way delay delta [s] from a closed form, or None when only the iteration applies."""
        return None

    max_speed: float
    max_acceleration: float
    range_scale: float

    # --- public interface ---
    def _eval(self, t):
        t = _times(t)
        return self._at(self._prep(t), 0.0)

    def range(self, t):
        """R(t) [m] at the reception instants t (NaN for non-finite instants; not checked for sign here)."""
        return self._eval(t)[0]

    def displacement(self, t):
        """R(t) - R_mean (oscillation) or R(t) - R_ref (static, constant velocity) [m]."""
        return self._eval(t)[1]

    def velocity(self, t):
        """v(t) = dR/dt [m/s] (analytic; > 0 receding)."""
        return self._eval(t)[2]

    def acceleration(self, t):
        """a(t) = d^2 R / dt^2 [m/s^2] (analytic)."""
        return self._eval(t)[3]

    def validate(self, c=C0, t=None):
        """Refuse |v|max >= c (MotionRefusal 'velocity') and, when instants are given, R(t) < 0 at any finite instant
        (MotionRefusal 't_s'). R(t) >= 0 for ALL t holds by construction for the static and oscillating trajectories
        (checked at construction); a constant-velocity target reaches the radar at some time, so its range is checked
        at the instants used."""
        c = _speed(c)
        if not self.max_speed < c:
            raise MotionRefusal("velocity", f"|v|max = {self.max_speed} m/s must be < c = {c} m/s: the retarded-time "
                                            "equation has no unique root otherwise")
        if t is not None:
            R = self.range(t)
            Rf = R[np.isfinite(R)]
            if Rf.size and float(np.min(Rf)) < 0.0:
                raise MotionRefusal("t_s", "the target range R(t) is negative at some instant (the target has "
                                           "reached the radar, or the instants are out of scale)")
        return True


@dataclass(frozen=True)
class StaticTrajectory(_TrajectoryBase):
    """Stationary target at R = range_m >= 0 [m] (the Stage 3.1 case): v = 0, a = 0, displacement 0."""
    range_m: float
    t_ref_s: float = 0.0
    kind = "static"

    def __post_init__(self):
        object.__setattr__(self, "range_m", _real(self.range_m, "range_m", nonneg=True))
        object.__setattr__(self, "t_ref_s", _real(self.t_ref_s, "t_ref_s"))

    max_speed = property(lambda self: 0.0)
    max_acceleration = property(lambda self: 0.0)
    range_scale = property(lambda self: self.range_m)

    def _prep(self, t):
        return (t,)

    def _at(self, prep, delay):
        t = prep[0]
        R = np.where(np.isfinite(t), self.range_m, np.nan)
        z = np.where(np.isfinite(t), 0.0, np.nan)
        return R, z, z.copy(), z.copy()

    def _closed_delay(self, prep, c):
        t = prep[0]
        return np.where(np.isfinite(t), self.range_m / c, np.nan)


@dataclass(frozen=True)
class ConstantVelocityTrajectory(_TrajectoryBase):
    """R(t) = R_ref + v (t - t_ref): the Stage 3.3 case (same operations as moving_target.MovingPointTarget.range_at).
    range_ref_m >= 0 [m] at t_ref_s; velocity_mps = dR/dt (> 0 receding)."""
    range_ref_m: float
    velocity_mps: float
    t_ref_s: float = 0.0
    kind = "constant_velocity"

    def __post_init__(self):
        object.__setattr__(self, "range_ref_m", _real(self.range_ref_m, "range_ref_m", nonneg=True))
        object.__setattr__(self, "velocity_mps", _real(self.velocity_mps, "velocity_mps"))
        object.__setattr__(self, "t_ref_s", _real(self.t_ref_s, "t_ref_s"))

    max_speed = property(lambda self: abs(self.velocity_mps))
    max_acceleration = property(lambda self: 0.0)
    range_scale = property(lambda self: self.range_ref_m)        # replaced per call by _scale (instants matter)

    def _prep(self, t):
        with np.errstate(invalid="ignore"):
            return (t - self.t_ref_s,)

    def _at(self, prep, delay):
        s = prep[0]
        fin = np.isfinite(s)
        with np.errstate(invalid="ignore"):
            dsp = np.where(fin, self.velocity_mps * (s - delay), np.nan)
            R = self.range_ref_m + dsp
        v = np.where(fin, self.velocity_mps, np.nan)
        return R, dsp, v, np.where(fin, 0.0, np.nan)

    def _closed_delay(self, prep, c):
        R = self._at(prep, 0.0)[0]
        with np.errstate(invalid="ignore"):
            return R / (c + self.velocity_mps)                    # 'exact' of Stage 3.3: tau = 2 R / (c + v)


@dataclass(frozen=True)
class SinusoidalTrajectory(_TrajectoryBase):
    """R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m) (the OSCILLATION CONVENTION of the module docstring).
    range_mean_m [m] >= amplitude_m (so R >= 0 for all t); amplitude_m = x_r >= 0 [m]; frequency_hz = f_m [Hz]
    (> 0 when x_r > 0; f_m = 0 is allowed only with x_r = 0); phase_rad = phi_m (initial mechanical phase) [rad];
    t_ref_s [s]. Refuses non-finite parameters."""
    range_mean_m: float
    amplitude_m: float
    frequency_hz: float
    phase_rad: float = 0.0
    t_ref_s: float = 0.0
    kind = "sinusoidal"

    def __post_init__(self):
        Rm = _real(self.range_mean_m, "range_mean_m", nonneg=True)
        xr = _real(self.amplitude_m, "amplitude_m", nonneg=True)
        fm = _real(self.frequency_hz, "frequency_hz")
        if fm < 0.0 or (fm == 0.0 and xr > 0.0):
            raise MotionRefusal("frequency_hz", f"must be > 0 for an oscillation with amplitude_m > 0 (got {fm})")
        if xr > Rm:
            raise MotionRefusal("range_mean_m", f"R(t) >= 0 for all t requires range_mean_m >= amplitude_m "
                                                f"(got {Rm} < {xr})")
        object.__setattr__(self, "range_mean_m", Rm)
        object.__setattr__(self, "amplitude_m", xr)
        object.__setattr__(self, "frequency_hz", fm)
        ph = _real(self.phase_rad, "phase_rad")
        if abs(ph) > _MAX_PHASE_RAD:
            raise MotionRefusal("phase_rad", f"|phase_rad| must be <= 2**50 rad (got {ph}): beyond it the exact reduction "
                                             "modulo 2 pi is not available")
        object.__setattr__(self, "phase_rad", ph)
        object.__setattr__(self, "t_ref_s", _real(self.t_ref_s, "t_ref_s"))
        mx = TWO_PI * fm * xr
        if not math.isfinite(mx) or not math.isfinite(TWO_PI * TWO_PI * fm * fm * xr):
            raise MotionRefusal("amplitude_m", "peak velocity / acceleration are not representable")

    omega_rad_s = property(lambda self: TWO_PI * self.frequency_hz, doc="2 pi f_m [rad/s]")
    period_s = property(lambda self: math.inf if self.frequency_hz == 0.0 else 1.0 / self.frequency_hz)
    max_speed = property(lambda self: TWO_PI * self.frequency_hz * self.amplitude_m, doc="2 pi f_m x_r [m/s]")
    max_acceleration = property(lambda self: (TWO_PI * self.frequency_hz) ** 2 * self.amplitude_m)
    range_scale = property(lambda self: self.range_mean_m + self.amplitude_m)

    def _prep(self, t):
        if self.amplitude_m == 0.0:
            return (t, np.zeros_like(t))
        tf = t[np.isfinite(t)]
        if tf.size and float(np.max(np.abs(tf - self.t_ref_s))) * self.frequency_hz > _MAX_CYCLES:
            raise MotionRefusal("t_s", "more than 2**50 mechanical cycles from t_ref: the phase is not representable")
        q = _cycles_fraction(self.frequency_hz, t, self.t_ref_s, _reduced_phase_cycles(self.phase_rad))
        return (t, TWO_PI * q)                                   # reduced mechanical phase [rad] in [0, 2 pi)

    def _at(self, prep, delay):
        t, arg0 = prep
        if self.amplitude_m == 0.0:
            fin = np.isfinite(t)
            z = np.where(fin, 0.0, np.nan)
            return np.where(fin, self.range_mean_m, np.nan), z, z.copy(), z.copy()
        w = self.omega_rad_s
        arg = arg0 - w * delay
        s, co = np.sin(arg), np.cos(arg)
        d = self.amplitude_m * s
        return self.range_mean_m + d, d, w * self.amplitude_m * co, -(w * w) * self.amplitude_m * s

    def _closed_delay(self, prep, c):
        if self.amplitude_m == 0.0:
            t = prep[0]
            return np.where(np.isfinite(t), self.range_mean_m / c, np.nan)
        return None


TRAJECTORIES = (StaticTrajectory, ConstantVelocityTrajectory, SinusoidalTrajectory)


@dataclass(frozen=True)
class MotionTargetSpec:
    """Trajectory + complex reflection factor Gamma (|Gamma| <= 1, as Stage 3.1) + rcs_ref_m2 >= 0 [m^2]
    (mirrors stage3.TargetSpec; the RCS enters nothing in this module: it is carried for the later amplitude stage)."""
    trajectory: object
    reflection: complex = 1.0
    rcs_ref_m2: float = 1.0

    def __post_init__(self):
        if not isinstance(self.trajectory, TRAJECTORIES):
            raise MotionRefusal("trajectory", "must be a StaticTrajectory, ConstantVelocityTrajectory or "
                                              "SinusoidalTrajectory")
        try:
            p = tg.PointTarget(0.0, self.reflection)             # validation of Gamma as in 3.1 (reuse)
        except (ValueError, TypeError) as e:
            raise MotionRefusal("reflection", str(e)) from e
        object.__setattr__(self, "reflection", p.reflection)
        object.__setattr__(self, "rcs_ref_m2", _real(self.rcs_ref_m2, "rcs_ref_m2", nonneg=True))

    @property
    def reflection_phase(self) -> float:
        """arg(Gamma) [rad] in (-pi, pi] (0 for Gamma = 0), from target.PointTarget."""
        return tg.PointTarget(0.0, self.reflection).reflection_phase

    def as_moving_point_target(self) -> mv.MovingPointTarget:
        """The Stage 3.3 `MovingPointTarget` of a static or constant-velocity spec (for comparison with / reuse of the
        accepted Stage 3 modules). Refused for the oscillation (no constant-velocity equivalent)."""
        tr = self.trajectory
        if isinstance(tr, StaticTrajectory):
            return mv.MovingPointTarget(tr.range_m, 0.0, self.reflection, tr.t_ref_s)
        if isinstance(tr, ConstantVelocityTrajectory):
            return mv.MovingPointTarget(tr.range_ref_m, tr.velocity_mps, self.reflection, tr.t_ref_s)
        raise MotionRefusal("trajectory", "an oscillation has no constant-velocity Stage 3.3 equivalent")


# --------------------------------------------------------------------------- retarded-time solution
SOLUTION_UNITS = {
    "t_s": "s", "range_m": "m", "displacement_m": "m", "velocity_mps": "m/s", "acceleration_mps2": "m/s^2",
    "delay_s": "s", "delay_one_way_s": "s", "reflection_range_m": "m", "reflection_displacement_m": "m",
    "reflection_velocity_mps": "m/s", "reflection_lag_s": "s", "reflection_time_s": "s", "transmit_time_s": "s",
    "kappa": "1", "delay_rate": "1", "delay_quasi_static_s": "s", "delay_minus_quasi_static_s": "s",
    "residual_s": "s", "tolerance_s": "s", "iterations": "1", "last_step_s": "s", "range_scale_m": "m",
}
SOLUTION_KINDS = {
    "t_s": "coordinate", "range_m": "deterministic_value", "displacement_m": "deterministic_value",
    "velocity_mps": "deterministic_value", "acceleration_mps2": "deterministic_value",
    "delay_s": "deterministic_value", "delay_one_way_s": "deterministic_value",
    "reflection_range_m": "deterministic_value", "reflection_displacement_m": "deterministic_value",
    "reflection_velocity_mps": "deterministic_value", "reflection_lag_s": "deterministic_value",
    "reflection_time_s": "coordinate", "transmit_time_s": "coordinate", "kappa": "deterministic_value",
    "delay_rate": "deterministic_value", "delay_quasi_static_s": "model_prediction",
    "delay_minus_quasi_static_s": "deterministic_value", "residual_s": "indicator", "tolerance_s": "parameter",
    "iterations": "indicator", "last_step_s": "indicator", "range_scale_m": "parameter",
}


@dataclass(frozen=True, eq=False)
class RetardedSolution:
    """Kinematics of ONE target at the reception instants t (read-only arrays of the shape of t).
    EXACT relations (module docstring) evaluated by a numerical solver with the achieved residual reported.
    range_m / displacement_m / velocity_mps / acceleration_mps2: the trajectory at the RECEPTION instant t.
    delay_one_way_s = t - t_r = delta; delay_s = tau = 2 delta (referred to the reception instant, Stage 3.3
    convention); reflection_range_m = R(t_r) = c tau / 2; reflection_displacement_m / reflection_velocity_mps: at t_r.
    kappa = d t_tx / dt; delay_rate = d tau / dt = 1 - kappa = 2 beta_r / (1 + beta_r) (formed without cancellation).
    delay_quasi_static_s = 2 R(t) / c (MODEL approximation, for comparison only) and delay_minus_quasi_static_s.
    reflection_time_s / transmit_time_s = t - delta, t - tau: absolute instants, ROUNDED to the spacing of t (use the
    delays, not these, when precision at large |t| matters). residual_s = 2 |delta - R(t - delta)/c| achieved;
    tolerance_s the stopping tolerance used; iterations: Newton iterations (0 for the closed forms); last_step_s: 2 |F / F'|
    of the ACCEPTED iterate (the stopping-rule quantity; <= tolerance_s by construction, 0 for the closed forms)."""
    trajectory: object
    c: float
    method: str
    t_s: np.ndarray
    range_m: np.ndarray
    displacement_m: np.ndarray
    velocity_mps: np.ndarray
    acceleration_mps2: np.ndarray
    delay_s: np.ndarray
    delay_one_way_s: np.ndarray
    reflection_range_m: np.ndarray
    reflection_displacement_m: np.ndarray
    reflection_velocity_mps: np.ndarray
    reflection_lag_s: np.ndarray
    reflection_time_s: np.ndarray
    transmit_time_s: np.ndarray
    kappa: np.ndarray
    delay_rate: np.ndarray
    delay_quasi_static_s: np.ndarray
    delay_minus_quasi_static_s: np.ndarray
    residual_s: np.ndarray
    tolerance_s: np.ndarray
    iterations: np.ndarray
    last_step_s: np.ndarray
    range_scale_m: float
    units: dict = field(default_factory=lambda: dict(SOLUTION_UNITS))
    kinds: dict = field(default_factory=lambda: dict(SOLUTION_KINDS))
    conventions: str = CONVENTIONS
    validity_note: str = ("exact retarded-time relations for |v|max < c and R >= 0; delay accurate to "
                          "32 eps range_scale / (c - vmax) (DERIVED budget, tested; |phase_rad| <= 2**50, |t - t_ref| f_m <= "
                          "2**50 cycles); quasi-static delay is a MODEL "
                          "approximation shown for comparison. " + INFERENCE_CONDITIONS)
    label: str = LABEL
    scope: str = SCOPE
    role: str = ROLE


def _scale(traj, prep, t):
    """Magnitude of the terms summed in R (for the noise floor of the stopping rule)."""
    if isinstance(traj, ConstantVelocityTrajectory):
        s = prep[0]
        sf = s[np.isfinite(s)]
        return traj.range_ref_m + traj.max_speed * (float(np.max(np.abs(sf))) if sf.size else 0.0)
    return traj.range_scale


def solve_retarded_time(trajectory, t, c=C0, *, tol_eps: float = 8.0, max_iter: int = 200) -> RetardedSolution:
    """Solve c (t - t_r) = R(t_r) for the reception instants t [s] (see the module docstring for the proof of
    uniqueness and the bracketed Newton solver). Vectorised; the stopping tolerance is tol_eps * eps * max(delta,
    range_scale / c) and the achieved residual is returned. Refusals (MotionRefusal): unknown trajectory, |v|max >= c,
    R(t) < 0 at an instant, non-real instants, non-convergence ('solver'). Non-finite instants give NaN."""
    if not isinstance(trajectory, TRAJECTORIES):
        raise MotionRefusal("trajectory", "must be a StaticTrajectory, ConstantVelocityTrajectory or SinusoidalTrajectory")
    c = _speed(c)
    tol_eps = _real(tol_eps, "tol_eps", positive=True)
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise MotionRefusal("max_iter", "must be a positive integer")
    trajectory.validate(c)
    t = _times(t)
    shape = t.shape
    tf = t.reshape(-1)
    fin = np.isfinite(tf)
    n = tf.size
    prep = trajectory._prep(tf)
    R_t, d_t, v_t, a_t = trajectory._at(prep, 0.0)
    Rf = R_t[fin]
    if Rf.size and float(np.min(Rf)) < 0.0:
        raise MotionRefusal("t_s", "the target range R(t) is negative at some instant (the target has reached the "
                                   "radar, or the instants are out of scale)")
    scale = _scale(trajectory, prep, tf)
    floor = scale / c

    delta = np.full(n, np.nan)
    iters = np.zeros(n, dtype=np.int64)
    last_step = np.zeros(n)
    closed = trajectory._closed_delay(prep, c)
    if closed is not None:
        method = "closed_form"
        delta[:] = closed
    else:
        method = "newton_bisection"
        vmax = trajectory.max_speed
        idx = np.nonzero(fin)[0]
        lo = np.zeros(idx.size)
        hi = R_t[idx] / (c - vmax)
        d = np.clip(R_t[idx] / (c + v_t[idx]), lo, hi)
        sub = tuple(p[idx] for p in prep)
        active = np.ones(idx.size, dtype=bool)
        for it in range(1, int(max_iter) + 1):
            if not active.any():
                break
            a = np.nonzero(active)[0]
            subp = tuple(p[a] for p in sub)
            R_r, _, v_r, _ = trajectory._at(subp, d[a])
            F = c * d[a] - R_r
            Fp = c + v_r
            lo[a] = np.where(F < 0.0, d[a], lo[a])
            hi[a] = np.where(F > 0.0, d[a], hi[a])
            step = F / Fp
            last_step[idx[a]] = np.abs(step)
            dn = d[a] - step
            bad = ~((dn >= lo[a]) & (dn <= hi[a]))
            # |step| = |F| / F' is the residual of the CURRENT iterate in delay units: below the stopping tolerance it
            # is accepted as it is (a step that leaves the bracket is then only rounding noise of F and is not taken)
            conv = np.abs(step) <= tol_eps * EPS * np.maximum(d[a], floor)
            dn = np.where(conv, np.where(bad, d[a], dn), np.where(bad, 0.5 * (lo[a] + hi[a]), dn))
            d[a] = dn
            iters[idx[a]] = it
            active[a[conv]] = False
        if active.any():
            raise MotionRefusal("solver", f"retarded-time iteration did not converge in {max_iter} iterations at "
                                          f"{int(active.sum())} instants")
        delta[idx] = d

    # state at the reflection instant and the residual actually achieved
    R_r, d_r, v_r, _ = trajectory._at(prep, np.where(fin, delta, 0.0))
    with np.errstate(invalid="ignore"):
        resid = 2.0 * np.abs(delta - R_r / c)
        beta = v_r / c
        kappa = (1.0 - beta) / (1.0 + beta)
        rate = 2.0 * beta / (1.0 + beta)
        tau = 2.0 * delta
        tau_qs = 2.0 * R_t / c
        tol = np.where(fin, 2.0 * tol_eps * EPS * np.maximum(delta, floor), np.nan)
        r_ref = tf - delta
        t_tx = tf - tau
    resid = np.where(fin, resid, np.nan)

    def shp(a):
        return _ro(np.asarray(a).reshape(shape))

    return RetardedSolution(
        trajectory=trajectory, c=c, method=method, t_s=shp(tf), range_m=shp(R_t), displacement_m=shp(d_t),
        velocity_mps=shp(v_t), acceleration_mps2=shp(a_t), delay_s=shp(tau), delay_one_way_s=shp(delta),
        reflection_range_m=shp(c * delta), reflection_displacement_m=shp(d_r), reflection_velocity_mps=shp(v_r),
        reflection_lag_s=shp(delta), reflection_time_s=shp(r_ref), transmit_time_s=shp(t_tx), kappa=shp(kappa),
        delay_rate=shp(rate), delay_quasi_static_s=shp(tau_qs), delay_minus_quasi_static_s=shp(tau - tau_qs),
        residual_s=shp(resid), tolerance_s=shp(tol), iterations=shp(iters),
        last_step_s=shp(np.where(fin, 2.0 * last_step, np.nan)), range_scale_m=float(scale))


# --------------------------------------------------------------------------- echo of a Stage 1 waveform
EVAL_UNITS = {
    "t_s": "s", "tx_frequency_hz": "Hz", "tx_frequency_at_transmit_hz": "Hz", "echo_frequency_hz": "Hz",
    "doppler_hz": "Hz", "frequency_offset_hz": "Hz", "delay_phase_rad": "rad", "relative_echo_phase_rad": "rad",
    "doppler_first_order_hz": "Hz",
}
EVAL_KINDS = {
    "t_s": "coordinate", "tx_frequency_hz": "deterministic_value", "tx_frequency_at_transmit_hz": "deterministic_value",
    "echo_frequency_hz": "deterministic_value", "doppler_hz": "deterministic_value",
    "frequency_offset_hz": "deterministic_value", "delay_phase_rad": "deterministic_value",
    "relative_echo_phase_rad": "deterministic_value", "doppler_first_order_hz": "model_prediction",
}


@dataclass(frozen=True, eq=False)
class MotionEvaluation:
    """Kinematics + the quantities a Stage 1 waveform acquires from the motion, at the reception instants t.
    delay_phase_rad = psi(t) = phi_TX(t) - phi_TX(t - tau) (repetition-local, NOT wrapped);
    relative_echo_phase_rad = arg Gamma - psi = phi_echo - phi_TX; tx_frequency_hz = f(t);
    tx_frequency_at_transmit_hz = f(t_tx); echo_frequency_hz = kappa f(t_tx); doppler_hz = f_D = (kappa - 1) f(t_tx);
    frequency_offset_hz = f(t) - f_echo(t) (= [f(t) - f(t_tx)] + (d tau/dt) f(t_tx); delay term + Doppler term);
    doppler_first_order_hz = -2 v(t_r) f(t_tx) / c (MODEL approximation of doppler_hz)."""
    kinematics: RetardedSolution
    delay_model: str
    phase_model: object
    t_s: np.ndarray
    tx_frequency_hz: np.ndarray
    tx_frequency_at_transmit_hz: np.ndarray
    echo_frequency_hz: np.ndarray
    doppler_hz: np.ndarray
    frequency_offset_hz: np.ndarray
    delay_phase_rad: np.ndarray
    relative_echo_phase_rad: np.ndarray
    doppler_first_order_hz: np.ndarray
    units: dict = field(default_factory=lambda: dict(EVAL_UNITS))
    kinds: dict = field(default_factory=lambda: dict(EVAL_KINDS))
    conventions: str = CONVENTIONS
    validity_note: str = ("delay phase in repetition-local time (Stage 3.3 formulation): accurate to the Stage 3.3 "
                          "budget at the instants given, farther than the Stage 1 coincidence tolerance from segment "
                          "boundaries (not masked here). " + INFERENCE_CONDITIONS)
    label: str = LABEL
    scope: str = SCOPE
    role: str = ROLE


@dataclass(frozen=True, eq=False)
class QuasiStaticComparison:
    """Retarded-time delay against the quasi-static approximation tau_qs = 2 R(t)/c (MODEL approximation).
    delay_difference_s = tau - tau_qs (exact); first_order_s = -2 v(t) delta / c; second_order_bound_s =
    amax delta^2 / c bounds |delay_difference_s - first_order_s|; difference_bound_s = 2 vmax delta / c bounds
    |delay_difference_s|; phase_difference_rad = psi - psi_qs (delay phases of the two delays, same waveform)."""
    t_s: np.ndarray
    delay_s: np.ndarray
    delay_quasi_static_s: np.ndarray
    delay_difference_s: np.ndarray
    first_order_s: np.ndarray
    second_order_bound_s: np.ndarray
    difference_bound_s: np.ndarray
    phase_difference_rad: np.ndarray
    units: dict = field(default_factory=lambda: {
        "t_s": "s", "delay_s": "s", "delay_quasi_static_s": "s", "delay_difference_s": "s", "first_order_s": "s",
        "second_order_bound_s": "s", "difference_bound_s": "s", "phase_difference_rad": "rad"})
    kinds: dict = field(default_factory=lambda: {
        "t_s": "coordinate", "delay_s": "deterministic_value", "delay_quasi_static_s": "model_prediction",
        "delay_difference_s": "deterministic_value", "first_order_s": "model_prediction",
        "second_order_bound_s": "bound", "difference_bound_s": "bound", "phase_difference_rad": "deterministic_value"})
    conventions: str = CONVENTIONS
    validity_note: str = ("tau - tau_qs = -2 v(t) delta / c + a(xi) delta^2 / c exactly (Taylor-Lagrange); the bounds "
                          "use sup|v| and sup|a| of the trajectory. " + INFERENCE_CONDITIONS)
    label: str = LABEL
    scope: str = SCOPE
    role: str = ROLE


class MotionEcho:
    """Echo of a Stage 2 `Transmitter` / `TransmitChain` from a `MotionTargetSpec` (lossless delayed replica with the
    retarded-time delay). Read-only: transmitter, spec, c, delay_model. Mirrors moving_target.MovingEcho for the
    constant-velocity case ('exact' model). Only delay_model 'exact' exists (others: MotionRefusal('delay_model'))."""

    def __init__(self, source, spec: MotionTargetSpec, c=C0, delay_model: str = "exact"):
        if isinstance(source, ch.TransmitChain):
            source = source.transmitter
        if not isinstance(source, tx.Transmitter):
            raise TypeError("source must be a Transmitter or a TransmitChain")
        if not isinstance(spec, MotionTargetSpec):
            raise TypeError("spec must be a MotionTargetSpec")
        if delay_model not in DELAY_MODELS:
            raise MotionRefusal("delay_model", f"only {DELAY_MODELS} is supported (got {delay_model!r})")
        w = source.waveform
        if not isinstance(w, (wf.CWWaveform, wf.SteppedFrequencyWaveform, wf.LinearFMWaveform)):
            raise MotionRefusal("waveform", "the repetition-local formulation is defined for the Stage 1 waveforms "
                                            "only (CW, sawtooth, triangle, SFCW)")
        self._c = _speed(c)
        spec.trajectory.validate(self._c)
        self._transmitter, self._spec, self._model = source, spec, delay_model

    transmitter = property(lambda self: self._transmitter)
    spec = property(lambda self: self._spec)
    c = property(lambda self: self._c, doc="Propagation speed [m/s].")
    delay_model = property(lambda self: self._model)

    # ---- repetition-local labels: the only use of the absolute instant (as MovingEcho._labels) ----
    def _labels(self, t):
        w = self._transmitter.waveform
        if isinstance(w, wf.CWWaveform):
            return np.zeros(t.shape, np.int64), np.where(np.isfinite(t), 0.0, np.nan)
        if isinstance(w, wf.SteppedFrequencyWaveform):
            n, u, k = w.segment(t)
            return n, k * w.T_step + u
        n, x, _ = w.segment(t)
        return n, x

    def kinematics(self, t) -> RetardedSolution:
        """The retarded-time solution at the reception instants t."""
        return solve_retarded_time(self._spec.trajectory, t, self._c)

    def _psi(self, t, n, x, tau, **kw):
        T = self._transmitter
        xd = x - tau
        lag = T.phase(x, **kw) - T.phase(xd, **kw)
        w = T.waveform
        if isinstance(w, wf.SteppedFrequencyWaveform) and kw.get("model") == "coherent":
            k, kd = w.segment(x)[2], w.segment(xd)[2]
            lag = lag + TWO_PI * ((k - kd) * w.df * (n * w.T_rep))
        return lag

    def _core(self, t):
        sol = self.kinematics(t)
        tt = np.asarray(sol.t_s, dtype=float)
        n, x = self._labels(tt)
        return sol, n, x

    def delay(self, t):
        """tau(t) [s] (retarded time, referred to the reception instant)."""
        return self.kinematics(t).delay_s

    def delay_phase(self, t, **kw):
        """psi(t) = phi_TX(t) - phi_TX(t - tau(t)) [rad] (not wrapped), repetition-local (module docstring). Keyword
        arguments (model, phi0) go to the generator; phi0 cancels."""
        sol, n, x = self._core(t)
        return self._psi(sol.t_s, n, x, np.asarray(sol.delay_s), **kw)

    def delay_phase_quasi_static(self, t, **kw):
        """The same delay phase with the quasi-static delay 2 R(t)/c (MODEL approximation, for comparison)."""
        sol, n, x = self._core(t)
        return self._psi(sol.t_s, n, x, np.asarray(sol.delay_quasi_static_s), **kw)

    def phase_lag(self, t, **kw):
        """phi_TX(t) - phi_echo(t) = psi(t) - arg(Gamma) [rad] (as MovingEcho.phase_lag)."""
        return self.delay_phase(t, **kw) - self._spec.reflection_phase

    def relative_echo_phase(self, t, **kw):
        """phi_echo(t) - phi_TX(t) = arg(Gamma) - psi(t) [rad]."""
        return -self.phase_lag(t, **kw)

    def phase(self, t, **kw):
        """phi_echo(t) = phi_TX(t) - psi(t) + arg(Gamma) [rad]. The returned float is rounded to the spacing of
        phi_TX(t): at large |t| take the lag from `delay_phase`, not from two absolute phases (Stage 3.3 S-02)."""
        return self._transmitter.phase(t, **kw) - self.delay_phase(t, **kw) + self._spec.reflection_phase

    def _f_pair(self, t):
        sol, n, x = self._core(t)
        T = self._transmitter
        return sol, T.inst_frequency(x), T.inst_frequency(x - np.asarray(sol.delay_s))

    def inst_frequency(self, t):
        """f_echo(t) = kappa f(t_tx) [Hz]."""
        sol, _, f_tx = self._f_pair(t)
        return sol.kappa * f_tx

    def doppler_shift(self, t):
        """f_D(t) = (kappa - 1) f(t_tx) = -(d tau/dt) f(t_tx) [Hz]; negative for a receding target."""
        sol, _, f_tx = self._f_pair(t)
        return -sol.delay_rate * f_tx

    def frequency_offset(self, t):
        """f(t) - f_echo(t) = [f(t) - f(t_tx)] + (d tau/dt) f(t_tx) [Hz]; 2 pi times it is d psi / dt."""
        sol, f_now, f_then = self._f_pair(t)
        return (f_now - f_then) + sol.delay_rate * f_then

    def evaluate(self, t, **kw) -> MotionEvaluation:
        """All kinematic and waveform quantities at the reception instants t (one retarded-time solve)."""
        sol, n, x = self._core(t)
        T = self._transmitter
        tau = np.asarray(sol.delay_s)
        f_now, f_then = T.inst_frequency(x), T.inst_frequency(x - tau)
        psi = self._psi(sol.t_s, n, x, tau, **kw)
        with np.errstate(invalid="ignore"):
            echo_f = sol.kappa * f_then
            dopp = -sol.delay_rate * f_then
            off = (f_now - f_then) + sol.delay_rate * f_then
            first = -2.0 * sol.reflection_velocity_mps * f_then / self._c
        return MotionEvaluation(
            kinematics=sol, delay_model=self._model, phase_model=kw.get("model"), t_s=sol.t_s,
            tx_frequency_hz=_ro(f_now), tx_frequency_at_transmit_hz=_ro(f_then), echo_frequency_hz=_ro(echo_f),
            doppler_hz=_ro(dopp), frequency_offset_hz=_ro(off), delay_phase_rad=_ro(psi),
            relative_echo_phase_rad=_ro(self._spec.reflection_phase - psi), doppler_first_order_hz=_ro(first))

    def quasi_static_comparison(self, t, **kw) -> QuasiStaticComparison:
        """Retarded-time delay and delay phase against the quasi-static approximation (module docstring (g))."""
        sol, n, x = self._core(t)
        tr = self._spec.trajectory
        tau, tq = np.asarray(sol.delay_s), np.asarray(sol.delay_quasi_static_s)
        psi = self._psi(sol.t_s, n, x, tau, **kw)
        psiq = self._psi(sol.t_s, n, x, tq, **kw)
        d = np.asarray(sol.delay_one_way_s)
        with np.errstate(invalid="ignore"):
            first = -2.0 * np.asarray(sol.velocity_mps) * d / self._c
            b2 = tr.max_acceleration * d * d / self._c
            b1 = 2.0 * tr.max_speed * d / self._c
        return QuasiStaticComparison(
            t_s=sol.t_s, delay_s=sol.delay_s, delay_quasi_static_s=sol.delay_quasi_static_s,
            delay_difference_s=sol.delay_minus_quasi_static_s, first_order_s=_ro(first),
            second_order_bound_s=_ro(b2), difference_bound_s=_ro(b1), phase_difference_rad=_ro(psi - psiq))


# --------------------------------------------------------------------------- laboratory case (EXAMPLE values)
LAB_UNITS = {
    "range_mean_m": "m", "amplitude_m": "m", "frequency_hz": "Hz", "period_s": "s", "carrier_hz": "Hz",
    "wavelength_m": "m", "peak_velocity_mps": "m/s", "peak_acceleration_mps2": "m/s^2", "peak_doppler_hz": "Hz",
    "phase_excursion_rad": "rad", "max_slow_time_period_s": "s", "phase_rad": "rad",
}
LAB_KINDS = {
    "range_mean_m": "parameter", "amplitude_m": "parameter", "frequency_hz": "parameter", "period_s": "parameter",
    "carrier_hz": "parameter", "wavelength_m": "parameter", "peak_velocity_mps": "deterministic_value",
    "peak_acceleration_mps2": "deterministic_value", "peak_doppler_hz": "model_prediction",
    "phase_excursion_rad": "deterministic_value", "max_slow_time_period_s": "bound", "phase_rad": "parameter",
}


@dataclass(frozen=True)
class LaboratoryOscillationCase:
    """The researcher's laboratory oscillation (f_m = 0.2 Hz, period 5 s) as a `MotionTargetSpec` plus the derived
    figures. Amplitude, mean range and carrier are EXAMPLES, not measurements; phi_m is configurable.
      period_s = 1 / f_m;  peak_velocity_mps = 2 pi f_m x_r;  peak_acceleration_mps2 = (2 pi f_m)^2 x_r;
      peak_doppler_hz = 2 v_peak / lambda (first order, MODEL);  phase_excursion_rad beta = 4 pi x_r / lambda
      (peak of the echo-phase modulation -4 pi d / lambda);  max_slow_time_period_s = lambda / (4 v_peak): the sampling
      period of the slow-time phase below which the increment 4 pi v T_s / lambda stays below pi (unwrapping condition;
      a necessary condition for unwrapping, not a sufficient one in the presence of noise)."""
    spec: MotionTargetSpec
    carrier_hz: float
    c: float = C0
    units: dict = field(default_factory=lambda: dict(LAB_UNITS))
    kinds: dict = field(default_factory=lambda: dict(LAB_KINDS))
    conventions: str = CONVENTIONS
    validity_note: str = ("EXAMPLE values (mean range, amplitude, carrier); only the 0.2 Hz frequency is the "
                          "researcher's laboratory case. " + INFERENCE_CONDITIONS)
    label: str = LABEL
    scope: str = SCOPE
    role: str = ROLE

    def __post_init__(self):
        if not isinstance(self.spec, MotionTargetSpec) or not isinstance(self.spec.trajectory, SinusoidalTrajectory):
            raise MotionRefusal("spec", "must be a MotionTargetSpec with a SinusoidalTrajectory")
        object.__setattr__(self, "carrier_hz", _real(self.carrier_hz, "carrier_hz", positive=True))
        object.__setattr__(self, "c", _speed(self.c))
        self.spec.trajectory.validate(self.c)

    trajectory = property(lambda self: self.spec.trajectory)
    range_mean_m = property(lambda self: self.spec.trajectory.range_mean_m)
    amplitude_m = property(lambda self: self.spec.trajectory.amplitude_m)
    frequency_hz = property(lambda self: self.spec.trajectory.frequency_hz)
    phase_rad = property(lambda self: self.spec.trajectory.phase_rad)
    period_s = property(lambda self: self.spec.trajectory.period_s)
    wavelength_m = property(lambda self: self.c / self.carrier_hz)
    peak_velocity_mps = property(lambda self: self.spec.trajectory.max_speed)
    peak_acceleration_mps2 = property(lambda self: self.spec.trajectory.max_acceleration)
    peak_doppler_hz = property(lambda self: 2.0 * self.peak_velocity_mps / self.wavelength_m)
    phase_excursion_rad = property(lambda self: 4.0 * math.pi * self.amplitude_m / self.wavelength_m)
    max_slow_time_period_s = property(lambda self: self.wavelength_m / (4.0 * self.peak_velocity_mps))

    def frequency_resolution_hz(self, t_obs_s: float) -> float:
        """1 / T_obs [Hz] (resolution of a spectrum of the observation T_obs; zero padding does not change it)."""
        return 1.0 / _real(t_obs_s, "t_obs_s", positive=True)

    def cw_waveform(self) -> wf.CWWaveform:
        """Stage 1 CW waveform at the carrier (reuse of the generator)."""
        return wf.CWWaveform(self.carrier_hz)

    def echo(self, source=None) -> MotionEcho:
        """MotionEcho of this case; the default source is an ideal Stage 2 transmitter of the CW carrier."""
        if source is None:
            source = tx.Transmitter(self.cw_waveform())
        return MotionEcho(source, self.spec, self.c)

    def derived(self) -> dict:
        """Name -> value of the derived figures (units / kinds in `units` / `kinds`)."""
        return {k: getattr(self, k) for k in LAB_UNITS}


def laboratory_oscillation_case(range_mean_m: float = 1.5, amplitude_m: float = 3.0e-3, frequency_hz: float = 0.2,
                                carrier_hz: float = 2.4e9, phase_rad: float = 0.0, t_ref_s: float = 0.0,
                                reflection: complex = 1.0, rcs_ref_m2: float = 1.0, c: float = C0
                                ) -> LaboratoryOscillationCase:
    """Laboratory oscillation: f_m = 0.2 Hz (period 5 s, the researcher's case); x_r = 3 mm, R_mean = 1.5 m and a
    2.4 GHz-class carrier are EXAMPLE values (lambda = c / f_c = 0.1249 m); phi_m configurable. Derived (defaults):
    v_peak = 2 pi f_m x_r = 3.77 mm/s; peak Doppler 2 v_peak / lambda = 0.0604 Hz; beta = 4 pi x_r / lambda = 0.302 rad."""
    traj = SinusoidalTrajectory(range_mean_m, amplitude_m, frequency_hz, phase_rad, t_ref_s)
    return LaboratoryOscillationCase(MotionTargetSpec(traj, reflection, rcs_ref_m2), carrier_hz, c)
