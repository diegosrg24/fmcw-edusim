"""Extension E3b -- heterogeneous MOTION SCENE (static, constant-velocity and oscillating point targets) that produces a
REAL `stage3.Stage3Result`, so that the accepted Stage 4 blocks consume it unchanged. SYNTHETIC.

Scope. Several radial point targets in any number and order: `StaticTrajectory`, `ConstantVelocityTrajectory` (the
Stage 3.3 case) and `SinusoidalTrajectory` (E3a oscillation, retarded-time delay) targets, coherently superposed at the
radar's aperture plane exactly as Stage 3.5/3.6 does. The module ADDS NOTHING to the accepted modules and edits none of
them: it composes `moving_scene.MovingScene` (subclass), `moving_target.MovingEcho / MovingRadarEquation` (static and
constant velocity: the SAME objects Stage 3.6 uses, so those targets reproduce `stage3.simulate` bit for bit),
`motion_target.MotionEcho` (oscillation) and the Stage 3 result dataclass. Everything is SYNTHETIC; laboratory values are
EXAMPLES; nothing here is a hardware claim; clutter, multipath, noise, receiver, mixer-side estimators and detectors are
NOT in this module.

WHAT EACH STATEMENT IS.
  EXACT relation       the retarded-time equation c (t - t_r) = R(t_r), tau = 2 (t - t_r), t_tx = t - tau (E3a);
                       z(t) = sum_i a_i exp(-j L_i) with L_i = psi_i - arg Gamma_i, psi_i = phi_TX(t) - phi_TX(t - tau_i);
                       Q_coh = |z|^2 / 2 = Q_inc + interference (Stage 3.5, moving_scene).
  MODEL approximation  a_i = sqrt(2 Q_b,i) with Q_b,i the Stage 3.2 range equation at the RANGE OF REFLECTION
                       c tau_i / 2, ZEROTH ORDER in v/c (Stage 3.3 review S-10; far field not checkable): applied to the
                       oscillating target unchanged (the amplitude modulation 2 |v|/c of a mm-scale vibration is
                       < 1e-10 and is not modelled).
  NUMERICAL            the retarded-time solve (E3a), the repetition-local delay phase (Stage 3.3 formulation), the
  DISCRETIZATION       `uncertain` mask and the error bounds below.
  EDUCATIONAL          point targets, lossless replica, one propagation speed, monostatic, radar at rest.
  SIMPLIFICATION

SIGNED CONVENTIONS (project). R(t) is the radar-target range, v = dR/dt, v > 0 RECEDING; f_D = f_echo - f_TX = -2 v /
lambda (first order; exact (kappa - 1) f(t_tx)); echo phase -4 pi R / lambda; oscillation R(t) = R_mean + x_r sin(2 pi
f_m (t - t_ref) + phi_m). Delay-phase arithmetic is done in repetition-local time (Stage 3.3), never by subtracting two
absolute RF phases.

THE Stage3Config CONVENTION (verified against receiver.port_quantities, which loops over `len(config.targets)` rows and
broadcasts per-target error terms against them). The accepted Stage 4 reads ONE `TargetSpec` per row of the per-target
arrays. A config holding only the static / constant-velocity targets would make `port_quantities` drop the oscillating
rows from the port phasor (or broadcast against the wrong target). Therefore `Stage3Result.config.targets` has ONE
entry per scene target, in INPUT order:
  * static / constant velocity: the genuine `stage3.TargetSpec` (so `stage3.simulate(config)` reproduces the scene);
  * oscillating: an `OscillationEnvelopeSpec` (a TargetSpec subclass), whose range_m / velocity_mps are ENVELOPE
    parameters read only by the accepted downstream bound / domain indicators: range_m = 8 range_scale (so the Stage 4.1
    delay-error term 8 eps R_ref / (c - v) equals the E3a retarded-time budget 64 eps range_scale / (c - vmax)),
    velocity_mps = the peak speed 2 pi f_m x_r (so f_hi and the antenna-memory window are conservative). It is NOT a
    motion model, carries NO trajectory, and its `point_target()` is REFUSED: every accepted routine that would rebuild
    a constant-velocity echo from it (stage3.simulate, the Stage 5 mixers' per-target Doppler, mixer_delay) therefore
    REFUSES the scene (MotionSceneRefusal('trajectory')) instead of silently simulating a constant range.
The oscillating targets are outside Stage3Config.targets as MOTION MODELS and inside it only as envelopes; the scene
result records which rows they are (`oscillating_indices`).

NUMERICAL VALIDITY. `uncertain` is the Stage 3.5 mask (moving_scene.MovingScene.uncertain, instants near segment
boundaries), with the per-target delay-rounding margin dtau_i of the oscillating targets replaced by the DERIVED E3a
retarded-time budget 64 eps range_scale / (c - vmax) (tau units; E3a, tested against 60-digit roots). Masking refuses a
value, it does not repair it.
`error_bound` (|z - z_exact| [W^0.5/m]): for a scene with only static / constant-velocity targets it is the Stage 3.5 bound
(the very method, DERIVED there); for a scene with at least one oscillating target it is NaN (kind 'bound', status
NOT_EVALUATED): the Stage 3.5 amplitude and summation terms (record 4.3) were derived for constant velocity and are NOT
re-derived here; the formula is never applied to a configuration it was not derived for. In `receive` the Stage 4 bounds
available_phasor_error_bound, delivered_phasor_error_bound, output_voltage_error_bound_v and snr_rf_coherent_error_bound are
NaN there too (NaN propagation), and port.echo_frequency_error_hz is set to NaN (NOT_EVALUATED) on the oscillating rows: the
accepted Stage 4.1 bound 16 eps f_max was derived for the constant-velocity closed form and was observed to be VIOLATED by
the oscillating kappa = (1 - beta_r)/(1 + beta_r) at beta_max = 0.93 (relative error ~ 1/(1 - beta)); the rows of static /
constant-velocity targets keep it.
What IS derived for the oscillating target, per target and instant, outside the mask:
  delay_error_bound_s       |tau_computed - tau_exact| <= 64 eps range_scale / (c - vmax)   (E3a budget, DERIVED, tested);
                            static / constant velocity: the Stage 3.5 margin dtau_i = 2 dR_i / (c - |v_i|) + 4 eps tau_i;
  phase_lag_error_bound_rad |L_computed - L_exact| (L = psi - arg Gamma, rounding of the final subtraction included
                            by the caller) <= 16 eps 2 pi f_max (T_rep + tau) [P(x) - P(x - tau) arithmetic; CW 4 eps 2 pi
                            f0 tau] + 2 pi f_max dtau [propagation of the delay error: |d psi / d tau| = 2 pi f(x - tau)
                            <= 2 pi f_max] + 2 pi |f(t) - f_echo| 2 eps |t| + 2 pi |f(x) - f(x - tau)| 2 eps |t| [rounding
                            of the instant and of the local instant, not CW] + 8 eps 2 pi B |t| [SFCW 'coherent' across
                            steps only] + 4 eps (|phi0| + |phase_rad|). The arithmetic and instant terms are the Stage 3.3
                            psi budget (documented in moving_target, itself tested against exact rationals, not proved)
                            for a GIVEN tau; the trajectory enters only through dtau (composition: DERIVED here, verified
                            against a 60-digit oracle in tests/test_ext_e3b_oracles.py, an OBSERVATION not a proof).
                            Not evaluated (NaN, NOT_EVALUATED) for the triangle and the sawtooth with idle time (the
                            slope-mismatch term 3.6c is not re-derived here) and for static / constant-velocity rows.
GROUND TRUTH (`ground_truth(config, t)`: position, displacement, radial velocity, instantaneous Doppler, delay per
target) is a SEPARATE object with role "GROUND TRUTH", never produced by `simulate`, never an argument of it, and refused
by `reject_ground_truth` (to be called by estimators on their inputs). Estimators must consume digitalized signals only.

INFERENCE CONDITIONS (stated, not enforced): frequency resolution 1 / T_obs; several periods of the motion for
amplitude / frequency fits; slow-time phase increment below pi, |v|max T_s < lambda / 4, before unwrapping.

Non-finite instants give NaN; instants outside the domain of any component, targets reaching the radar, |v| >= c, a
delay model other than 'exact', unknown phase models and mixed-up objects are REFUSED with a named parameter.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field, fields, is_dataclass

import numpy as np

from . import antenna as an
from . import motion_target as mt
from . import moving_scene as ms
from . import moving_target as mv
from . import provenance as pv
from . import radar_equation as rq
from . import receiver as rx
from . import rx_chain as rc
from . import rx_noise as rn
from . import stage3 as s3
from . import target as tg
from . import transmitter as tx
from . import tx_chain as ch
from . import waveform as wf

C0 = tg.C0
EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
LABEL = "SYNTHETIC"
SIGNAL_ROLE = ("SIMULATION side (signal path, NOT digitalized): aperture-plane wave of the scene; it carries the scene "
               "definition (`config`: trajectories) and, in `stage3.config`, the target envelope parameters (range scale, peak "
               "speed), which are simulation-side truth; it is never an estimator input, and the digitalization stage must "
               "drop these references")
CONFIG_ROLE = ("SIMULATION side (scene definition = ground truth of the scene): holds the trajectories; an estimator "
               "must never receive it")
TRUTH_ROLE = ("GROUND TRUTH (evaluation only, AFTER an estimate): never an input of any estimator; keep it in a separate "
              "object from every digitalized signal")
SCOPE = ("heterogeneous radial point-target scene (static, constant velocity, oscillation) producing a Stage 3 result at "
         "the aperture plane; no receiver, noise, clutter, multipath, estimator or detector")
INFERENCE_CONDITIONS = mt.INFERENCE_CONDITIONS
CONVENTIONS = mt.CONVENTIONS
ERROR_BOUND_DERIVED = ("DERIVED: Stage 3.5 numerical bound (moving_scene.MovingScene.error_bound), the scene holds only "
                       "static / constant-velocity targets, the case it was derived for")
ERROR_BOUND_NOT_EVALUATED = ("NOT_EVALUATED: the scene contains an oscillating target; the Stage 3.5 amplitude and "
                             "summation terms were derived for constant velocity and are not re-derived here, so no "
                             "z-bound is reported (NaN). Per-target delay_error_bound_s and (CW, SFCW, plain sawtooth) "
                             "phase_lag_error_bound_rad are derived separately")

ECHO_FREQUENCY_ERROR_DERIVED = ("DERIVED (Stage 4.1): no oscillating target in the scene; port.echo_frequency_error_hz is the "
                                "accepted constant-velocity bound on every row")
ECHO_FREQUENCY_ERROR_NOT_EVALUATED = (
    "NOT_EVALUATED on the oscillating rows (NaN): the Stage 4.1 term 16 eps f_max was derived for the constant-velocity "
    "closed form f_echo = (c - v)/(c + v) f(t_tx); with an oscillation kappa = (1 - beta_r)/(1 + beta_r) uses beta_r = v(t_r)/c "
    "from sin / cos and its relative error grows like 1/(1 - beta), and the envelope range_m = 8 range_scale covers only the "
    "delay term; the field was observed to be VIOLATED at beta_max = 0.93 (tests/test_ext_e3b_stage4.py). Rows of static / "
    "constant-velocity targets keep the accepted bound")

RESULT_UNITS = dict(s3.UNITS)
RESULT_UNITS.update({
    "delay_error_bound_s": "s", "phase_lag_error_bound_rad": "rad",
})
RESULT_KINDS = {
    "t_s": "coordinate", "tx_frequency_hz": "deterministic_value", "eirp_w": "deterministic_value",
    "delays_s": "deterministic_value", "reflection_ranges_m": "deterministic_value",
    "frequency_offsets_hz": "deterministic_value", "amplitudes": "model_prediction",
    "power_densities": "model_prediction", "phase_lags_rad": "deterministic_value", "phasor": "model_prediction",
    "coherent_power_density": "model_prediction", "incoherent_power_density": "model_prediction",
    "interference_term": "model_prediction", "error_bound": "bound", "uncertain": "indicator",
    "delay_error_bound_s": "bound", "phase_lag_error_bound_rad": "bound",
}
TRUTH_UNITS = {"t_s": "s", "position_m": "m", "displacement_m": "m", "radial_velocity_mps": "m/s", "doppler_hz": "Hz",
               "delay_s": "s"}
TRUTH_KINDS = {"t_s": "coordinate", "position_m": "deterministic_value", "displacement_m": "deterministic_value",
               "radial_velocity_mps": "deterministic_value", "doppler_hz": "deterministic_value",
               "delay_s": "deterministic_value"}


class MotionSceneRefusal(mt.MotionRefusal):
    """A case this module does not support or an invalid parameter; `.parameter` names the offending parameter (same
    pattern as stage7.Stage7Refusal and motion_target.MotionRefusal, of which it is a subclass)."""


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


# --------------------------------------------------------------------------- the Stage 3 envelope entry
@dataclass(frozen=True)
class OscillationEnvelopeSpec(s3.TargetSpec):
    """Entry of `Stage3Config.targets` that stands for an OSCILLATING target (module docstring, 'THE Stage3Config
    CONVENTION'). range_m = 8 range_scale and velocity_mps = peak speed are ENVELOPE parameters for the accepted
    downstream bound / domain formulas, not a motion model and not the target's range. `scene_index`: row of the target
    in the scene. `point_target()` is REFUSED so no accepted routine can silently simulate a constant range."""
    scene_index: int = -1

    def point_target(self):
        raise MotionSceneRefusal(
            "trajectory", "this Stage 3 entry stands for an OSCILLATING target (envelope parameters only): the accepted "
                          "constant-velocity routines that rebuild an echo from Stage3Config.targets cannot represent "
                          "it and refuse it; use motion_scene.simulate for the scene")


# --------------------------------------------------------------------------- scene configuration
def _canonical_key(spec):
    """Sort key of a scene target: the Stage 3.5 key (range_ref, v, t_ref, rcs_ref, Re Gamma, Im Gamma) first, so a scene of
    static / constant-velocity targets is summed in EXACTLY the order of Stage 3.5; the oscillation parameters break ties
    afterwards (a stable sort keeps the input order of identical targets)."""
    tr, g = spec.trajectory, spec.reflection
    if isinstance(tr, mt.StaticTrajectory):
        head, tail = (tr.range_m, 0.0, tr.t_ref_s), (0, 0.0, 0.0, 0.0)
    elif isinstance(tr, mt.ConstantVelocityTrajectory):
        head, tail = (tr.range_ref_m, tr.velocity_mps, tr.t_ref_s), (0, 0.0, 0.0, 0.0)
    else:
        head, tail = (tr.range_mean_m, 0.0, tr.t_ref_s), (1, tr.amplitude_m, tr.frequency_hz, tr.phase_rad)
    return head + (spec.rcs_ref_m2, g.real, g.imag) + tail


def _is_osc(spec) -> bool:
    return isinstance(spec.trajectory, mt.SinusoidalTrajectory)


@dataclass(frozen=True)
class MotionSceneConfig:
    """Configuration of the heterogeneous scene. waveform: a Stage 1 Waveform; tx_config / antenna_config / A_in: as
    Stage 2 `TransmitChain`; targets: `motion_target.MotionTargetSpec` items (any number, any order); delay_model:
    'exact' only (named refusal otherwise); phase_model: generator `model` keyword or None (default); phi0: generator
    phase offset [rad]; c: propagation speed [m/s]. Validated at construction (|v|max < c per target, the generator keywords,
    the transmit chain). SIMULATION side: it holds the trajectories (ground truth of the scene)."""
    waveform: wf.Waveform
    tx_config: tx.TxConfig | None = None
    antenna_config: an.AntennaConfig | None = None
    A_in: float = 1.0
    targets: tuple = ()
    delay_model: str = "exact"
    phase_model: str | None = None
    phi0: float = 0.0
    c: float = C0

    role = CONFIG_ROLE

    def __post_init__(self):
        if not isinstance(self.waveform, (wf.CWWaveform, wf.SteppedFrequencyWaveform, wf.LinearFMWaveform)):
            raise MotionSceneRefusal("waveform", "must be a Stage 1 waveform (CW, sawtooth, triangle, SFCW)")
        if self.delay_model not in mt.DELAY_MODELS:
            raise MotionSceneRefusal("delay_model", f"only {mt.DELAY_MODELS} is supported (got {self.delay_model!r}); "
                                                    "the retarded-time model is exact for every |v| < c")
        try:
            c = mt._speed(self.c)
            tg_ = tuple(self.targets)
            for s in tg_:
                if not isinstance(s, mt.MotionTargetSpec):
                    raise MotionSceneRefusal("targets", "must be motion_target.MotionTargetSpec items")
                s.trajectory.validate(c)                                        # |v|max < c  ('velocity')
        except MotionSceneRefusal:
            raise
        except mt.MotionRefusal as exc:                                         # same parameter name, this module's class
            raise MotionSceneRefusal(exc.parameter, str(exc).split(": ", 1)[-1]) from exc
        object.__setattr__(self, "targets", tg_)
        object.__setattr__(self, "c", c)
        try:
            self.build_chain()
        except (TypeError, ValueError) as exc:
            raise MotionSceneRefusal("tx_chain", f"the transmit chain cannot be built: {exc}") from exc
        T = tx.Transmitter(self.waveform)
        try:
            T.phase(np.zeros(1), phi0=self.phi0)
        except (TypeError, ValueError) as exc:
            raise MotionSceneRefusal("phi0", str(exc)) from exc
        if self.phase_model is not None:
            try:
                T.phase(np.zeros(1), **self.generator_kwargs())
            except (TypeError, ValueError) as exc:
                raise MotionSceneRefusal("phase_model", str(exc)) from exc

    # ---- as Stage3Config
    def build_chain(self) -> ch.TransmitChain:
        return ch.TransmitChain(self.waveform, self.tx_config, self.antenna_config, A_in=self.A_in)

    def generator_kwargs(self) -> dict:
        kw = {"phi0": self.phi0}
        if self.phase_model is not None:
            kw["model"] = self.phase_model
        return kw

    @property
    def oscillating_indices(self) -> tuple:
        """Rows (input order) of the oscillating targets."""
        return tuple(j for j, s in enumerate(self.targets) if _is_osc(s))

    @property
    def static_or_constant_velocity_only(self) -> bool:
        return not self.oscillating_indices

    def stage3_config(self) -> s3.Stage3Config:
        """The accepted `stage3.Stage3Config` of the scene, ONE `TargetSpec` per scene target in input order (module
        docstring): genuine specs for static / constant-velocity targets, `OscillationEnvelopeSpec` for oscillating ones."""
        specs = []
        for j, s in enumerate(self.targets):
            tr = s.trajectory
            if isinstance(tr, mt.StaticTrajectory):
                specs.append(s3.TargetSpec(tr.range_m, 0.0, s.reflection, s.rcs_ref_m2, tr.t_ref_s))
            elif isinstance(tr, mt.ConstantVelocityTrajectory):
                specs.append(s3.TargetSpec(tr.range_ref_m, tr.velocity_mps, s.reflection, s.rcs_ref_m2, tr.t_ref_s))
            else:
                specs.append(OscillationEnvelopeSpec(8.0 * tr.range_scale, tr.max_speed, s.reflection, s.rcs_ref_m2,
                                                     tr.t_ref_s, scene_index=j))
        return s3.Stage3Config(self.waveform, self.tx_config, self.antenna_config, self.A_in, tuple(specs),
                               self.delay_model, self.phase_model, self.phi0, self.c)

    def _engine(self):
        """(engine, order): the scene engine over the targets in CANONICAL order and order[j] = canonical row of input j."""
        idx = sorted(range(len(self.targets)), key=lambda j: _canonical_key(self.targets[j]))
        order = np.empty(len(idx), dtype=np.int64)
        for pos, j in enumerate(idx):
            order[j] = pos
        return _SceneEngine(self.build_chain(), [self.targets[j] for j in idx], self.c), order


# --------------------------------------------------------------------------- the scene engine (a MovingScene)
class _MotionEchoAdapter(mt.MotionEcho):
    """E3a `MotionEcho` with the two members the Stage 3 radar-equation machinery reads: `target` and
    `range_at_reflection` (= c tau / 2 = R(t_r) from the retarded-time solution)."""
    target = property(lambda self: self.spec)

    def range_at_reflection(self, t):
        return self.kinematics(t).reflection_range_m


class _OscillationRadarEquation(mv.MovingRadarEquation):
    """The accepted 3.3 `MovingRadarEquation` whose echo is the retarded-time `MotionEcho`: every power / amplitude formula is
    the accepted one (Stage 3.2 range equation at the range of reflection, zeroth order in v/c); only the source of the
    range of reflection changes. The constant-velocity dummy built by the parent constructor serves only to validate
    Gamma and sigma_ref and is replaced at once."""

    def __init__(self, chain, spec, c):
        dummy = mv.MovingPointTarget(spec.trajectory.range_scale, 0.0, spec.reflection)
        super().__init__(chain, dummy, spec.rcs_ref_m2, c, "exact")
        self._echo = _MotionEchoAdapter(chain, spec, c)


class _SceneEngine(ms.MovingScene):
    """`moving_scene.MovingScene` over static / constant-velocity (3.3 objects) and oscillating (E3a) targets, in canonical
    order. phasor, coherent / incoherent power, interference term, delays, amplitudes and phase lags are the ACCEPTED
    methods; only the uncertainty-mask margin of oscillating targets and the error bound are replaced."""

    def __init__(self, chain, canonical_specs, c):
        if not isinstance(chain, ch.TransmitChain):
            raise TypeError("chain must be a TransmitChain")
        self._chain, self._c, self._model = chain, tg._speed(c), "exact"
        mres, targets, osc = [], [], []
        for i, sp in enumerate(canonical_specs):
            if _is_osc(sp):
                mres.append(_OscillationRadarEquation(chain, sp, self._c))
                targets.append((sp, sp.rcs_ref_m2))           # NOT a MovingPointTarget: parent code that would read one fails
                osc.append(i)
            else:
                p = sp.as_moving_point_target()
                mres.append(mv.MovingRadarEquation(chain, p, sp.rcs_ref_m2, self._c, "exact"))
                targets.append((p, sp.rcs_ref_m2))
        self._targets = tuple(targets)
        self._mre = tuple(mres)
        self._echo = tuple(m.echo for m in mres)
        self._live = np.array([m.rcs > 0.0 for m in mres], dtype=bool)
        self._osc = tuple(osc)

    def _dtau(self, i, t, tau_i):
        """Delay-rounding margin [s] of target i used by the uncertainty mask: Stage 3.5 for static / constant velocity;
        64 eps range_scale / (c - vmax) (E3a retarded-time budget, tau units) for oscillating targets."""
        if i in self._osc:
            tr = self._targets[i][0].trajectory
            return np.full(np.shape(t), 64.0 * EPS * tr.range_scale / (self._c - tr.max_speed))
        return super()._dtau(i, t, tau_i)

    def error_bound(self, t, **kw):
        """Stage 3.5 bound for a scene of static / constant-velocity targets only; NaN (NOT_EVALUATED) otherwise."""
        if self._osc:
            return np.full(np.shape(np.asarray(t, dtype=float)), np.nan)
        return super().error_bound(t, **kw)


# --------------------------------------------------------------------------- derived bounds of the oscillating target
def _lag_bound_status(w, spec) -> str | None:
    """None when the phase-lag bound is evaluated for this waveform / target, else the NOT_EVALUATED reason."""
    if not _is_osc(spec):
        return ("NOT_EVALUATED: static / constant-velocity target; its numerical bound is part of the scene error_bound "
                "(Stage 3.5)")
    if isinstance(w, wf.LinearFMWaveform) and (w.cfg.waveform == "triangle" or float(w.T_rep) != float(w.cfg.Tc)):
        return ("NOT_EVALUATED: triangle / sawtooth with idle time; the slope-mismatch term of Stage 3.6c is not "
                "re-derived for the oscillating target")
    return None


def _lag_bound_oscillating(engine, i, config, t, unc):
    """Derived bound [rad] on |L_computed - L_exact| of oscillating row i (module docstring); NaN where t is not finite or the
    instant is uncertain."""
    e = engine._echo[i]
    w = engine.chain.waveform
    kw = config.generator_kwargs()
    ev = e.evaluate(t, **kw)
    tau = np.asarray(ev.kinematics.delay_s, dtype=float)
    dtau = engine._dtau(i, t, tau)
    at = np.abs(t)
    f_now, f_then = ev.tx_frequency_hz, ev.tx_frequency_at_transmit_hz
    off = np.abs(ev.frequency_offset_hz)
    off0 = 4.0 * EPS * (abs(wf._phi0(config.phi0)) + abs(float(engine.chain.transmitter.cfg.phase_rad)))
    with np.errstate(invalid="ignore"):
        if isinstance(w, wf.CWWaveform):
            b = 4.0 * EPS * TWO_PI * w.f0 * tau + TWO_PI * w.f0 * dtau
        else:
            b = 16.0 * EPS * TWO_PI * w.f_max * (float(w.T_rep) + tau) + TWO_PI * w.f_max * dtau
            b = b + TWO_PI * off * 2.0 * EPS * at
            b = b + TWO_PI * np.abs(f_now - f_then) * 2.0 * EPS * at
            if isinstance(w, wf.SteppedFrequencyWaveform) and kw.get("model") == "coherent":
                b = b + np.where(f_now != f_then, 8.0 * EPS * TWO_PI * w.bandwidth * at, 0.0)
        b = b + off0
    return np.where(np.isfinite(t) & ~unc, b, np.nan)


# --------------------------------------------------------------------------- results
@dataclass(frozen=True, eq=False)
class MotionSceneResult:
    """Signal-side result of the scene at the reception instants t.
    stage3: the REAL accepted `stage3.Stage3Result` (per-target arrays (N,) + t.shape in the INPUT order of config.targets;
    phase-dependent arrays NaN at `uncertain` instants when exclude_uncertain; `stage3.config` follows the
    Stage3Config CONVENTION of the module docstring). delay_error_bound_s / phase_lag_error_bound_rad: per target (N,) +
    t.shape (NaN where not evaluated or uncertain; see `bound_status`). error_bound_status: why Stage3Result.error_bound
    is what it is. oscillating_indices: rows of the oscillating targets. There is NO ground-truth field: use
    `ground_truth(config, t)` separately."""
    config: MotionSceneConfig
    stage3: s3.Stage3Result
    delay_error_bound_s: np.ndarray
    phase_lag_error_bound_rad: np.ndarray
    oscillating_indices: tuple
    error_bound_status: str
    bound_status: tuple
    units: dict = field(default_factory=lambda: dict(RESULT_UNITS))
    kinds: dict = field(default_factory=lambda: dict(RESULT_KINDS))
    conventions: str = CONVENTIONS
    stage3_config_convention: str = ("one Stage3Config.targets entry per scene target in input order: genuine TargetSpec for "
                                     "static / constant-velocity, OscillationEnvelopeSpec (envelope parameters, "
                                     "point_target() refused) for oscillating targets")
    validity_note: str = ("exact retarded-time relations for |v|max < c and R >= 0; amplitude zeroth order in v/c (MODEL); "
                          "numerical bounds only where derived (see error_bound_status / bound_status); numerical "
                          "bounds never cover model error. " + INFERENCE_CONDITIONS)
    label: str = LABEL
    scope: str = SCOPE
    role: str = SIGNAL_ROLE


@dataclass(frozen=True, eq=False)
class GroundTruth:
    """Ground truth of the scene on the instants t (read-only arrays (N,) + t.shape, targets in INPUT order): position
    R(t) [m] (radar-target range), displacement R(t) - R_mean (oscillation) or R(t) - R_ref (static, constant velocity)
    [m], radial velocity dR/dt [m/s] (> 0 receding), instantaneous Doppler f_D = f_echo - f_TX = (kappa - 1) f(t_tx) [Hz]
    (exact; first order -2 v / lambda) and the two-way delay tau [s]. NOT masked by `uncertain`. EVALUATION ONLY."""
    config: MotionSceneConfig
    t_s: np.ndarray
    position_m: np.ndarray
    displacement_m: np.ndarray
    radial_velocity_mps: np.ndarray
    doppler_hz: np.ndarray
    delay_s: np.ndarray
    units: dict = field(default_factory=lambda: dict(TRUTH_UNITS))
    kinds: dict = field(default_factory=lambda: dict(TRUTH_KINDS))
    conventions: str = CONVENTIONS
    validity_note: str = ("exact kinematics of the simulated scene for |v|max < c; Doppler is the exact (kappa - 1) f(t_tx), "
                          "not the first-order -2 v / lambda. " + INFERENCE_CONDITIONS)
    label: str = LABEL
    scope: str = SCOPE
    role: str = TRUTH_ROLE


@dataclass(frozen=True, eq=False)
class ReceivedScene:
    """The accepted Stage 4 blocks applied to a scene result: port (4.1), chain_result (4.2), noise_result (4.3 or None)."""
    scene: MotionSceneResult
    port: rx.PortResult
    chain_result: rc.ChainResult
    noise_result: rn.NoiseResult | None
    label: str = LABEL
    scope: str = ("accepted Stage 4 composition applied to a motion scene; TX-referenced complex amplitudes; NOT an IF or "
                  "beat signal; for a scene with an oscillating target the Stage 4 numerical bounds "
                  "port.available_phasor_error_bound, port.delivered_phasor_error_bound, chain_result."
                  "output_voltage_error_bound_v and noise_result.snr_rf_coherent_error_bound are NaN, and "
                  "port.echo_frequency_error_hz is NaN on the oscillating rows (NOT_EVALUATED, see echo_frequency_error_status)")
    echo_frequency_error_status: str = ECHO_FREQUENCY_ERROR_DERIVED


# --------------------------------------------------------------------------- entry points
_REFUSAL_HINTS = (("range of reflection", "range_m"), ("target range", "t_s"), ("instant", "t_s"), ("time", "t_s"))


def _refuse_component(exc: ValueError):
    """Re-raise a ValueError of an accepted component as a refusal with a named parameter."""
    msg = str(exc)
    for key, param in _REFUSAL_HINTS:
        if key in msg:
            raise MotionSceneRefusal(param, msg) from exc
    raise MotionSceneRefusal("scene", msg) from exc


def _prepare(config, t):
    if not isinstance(config, MotionSceneConfig):
        raise TypeError("config must be a MotionSceneConfig")
    t = mt._times(t)
    for s in config.targets:
        s.trajectory.validate(config.c, t)                                      # R(t) < 0 -> MotionRefusal('t_s')
    return t


def simulate(config: MotionSceneConfig, t, *, exclude_uncertain: bool = True) -> MotionSceneResult:
    """Evaluate the scene at the reception instants t [s] (scalar or array): the Stage 3.6 assembly over the heterogeneous
    scene engine. Static / constant-velocity targets reproduce `stage3.simulate` field for field (same objects, same
    operations, same canonical summation order). Refusals: see the module docstring."""
    t = _prepare(config, t)
    engine, order = config._engine()
    kw = config.generator_kwargs()
    chain = engine.chain
    try:
        unc = engine.uncertain(t)
        tau_c = engine.delays(t)

        def per_target(a):
            return a[order] if len(order) else a

        def mask(a):
            return np.where(unc, np.nan, a) if exclude_uncertain else a

        off = engine._stack(lambda i, t_: engine.echoes[i].frequency_offset(t_), t)
        out = dict(
            t_s=t,
            tx_frequency_hz=np.asarray(chain.inst_frequency(t), dtype=float),
            delays_s=per_target(tau_c),
            reflection_ranges_m=per_target(engine._stack(lambda i, t_: engine.echoes[i].range_at_reflection(t_), t)),
            frequency_offsets_hz=mask(per_target(off)),
            amplitudes=per_target(engine.amplitudes(t)),
            power_densities=per_target(engine.power_densities(t)),
            phase_lags_rad=per_target(engine.phase_lags(t, exclude_uncertain=exclude_uncertain, **kw)),
            phasor=engine.phasor(t, exclude_uncertain=exclude_uncertain, **kw),
            coherent_power_density=engine.coherent_power_density(t, exclude_uncertain=exclude_uncertain, **kw),
            incoherent_power_density=engine.incoherent_power_density(t),
            interference_term=engine.interference_term(t, exclude_uncertain=exclude_uncertain, **kw),
            error_bound=np.asarray(engine.error_bound(t, **kw), dtype=float),
            uncertain=unc,
        )
        # ---- per-target derived bounds (input order)
        N = len(config.targets)
        dtau = np.full((N,) + t.shape, np.nan)
        lagb = np.full((N,) + t.shape, np.nan)
        status = []
        w = chain.waveform
        for j, sp in enumerate(config.targets):
            i = int(order[j])
            with np.errstate(invalid="ignore"):
                d = np.asarray(engine._dtau(i, t, tau_c[i]), dtype=float)
            dtau[j] = np.where(np.isfinite(t), d, np.nan)
            reason = _lag_bound_status(w, sp)
            if reason is None:
                lagb[j] = _lag_bound_oscillating(engine, i, config, t, unc)
                status.append("DERIVED: oscillating target, composition of the Stage 3.3 psi budget and the E3a delay budget")
            else:
                status.append(reason)
    except mt.MotionRefusal:
        raise
    except ValueError as exc:
        _refuse_component(exc)
    out = {k: _ro(v) for k, v in out.items()}
    r3 = s3.Stage3Result(config=config.stage3_config(), eirp_w=float(chain.budget().eirp),
                         exclude_uncertain=bool(exclude_uncertain), masked_outputs=s3.MASKED, provenance=pv.describe(),
                         **out)
    osc = config.oscillating_indices
    return MotionSceneResult(config=config, stage3=r3, delay_error_bound_s=_ro(dtau), phase_lag_error_bound_rad=_ro(lagb),
                             oscillating_indices=osc,
                             error_bound_status=ERROR_BOUND_NOT_EVALUATED if osc else ERROR_BOUND_DERIVED,
                             bound_status=tuple(status))


def ground_truth(config: MotionSceneConfig, t) -> GroundTruth:
    """Ground truth of the scene at the reception instants t (separate from `simulate`; evaluation only). Kinematics from the
    trajectories, delay and Doppler from the very echo objects of the scene (so they are the numbers the signal carries)."""
    t = _prepare(config, t)
    engine, order = config._engine()
    try:
        rows = {k: [] for k in ("position_m", "displacement_m", "radial_velocity_mps", "doppler_hz", "delay_s")}
        for j, sp in enumerate(config.targets):
            tr, e = sp.trajectory, engine.echoes[int(order[j])]
            rows["position_m"].append(tr.range(t))
            rows["displacement_m"].append(tr.displacement(t))
            rows["radial_velocity_mps"].append(tr.velocity(t))
            rows["doppler_hz"].append(e.doppler_shift(t))
            rows["delay_s"].append(e.delay(t))
    except mt.MotionRefusal:
        raise
    except ValueError as exc:
        _refuse_component(exc)
    N = len(config.targets)
    arr = {k: _ro(np.array(v, dtype=float).reshape((N,) + t.shape)) for k, v in rows.items()}
    return GroundTruth(config=config, t_s=_ro(t), **arr)


def receive(scene: MotionSceneResult, antenna: rx.ReceiveAntennaConfig, chain: rc.ReceiverChainConfig | None = None,
            noise: rn.NoiseConfig | None = None, *, tx_aperture_size_m=None,
            tx_aperture_size_source: str = "ASSUMED") -> ReceivedScene:
    """Apply the accepted Stage 4 blocks to a scene result: receiver.port_quantities -> rx_chain.receive_chain ->
    rx_noise.rf_snr (if a NoiseConfig is given); the very sequence of stage4.simulate, no arithmetic of its own."""
    if not isinstance(scene, MotionSceneResult):
        raise TypeError("scene must be a MotionSceneResult")
    p = rx.port_quantities(scene.stage3, antenna, tx_aperture_size_m=tx_aperture_size_m,
                           tx_aperture_size_source=tx_aperture_size_source)
    osc = scene.oscillating_indices
    status = ECHO_FREQUENCY_ERROR_DERIVED
    if osc:
        # the accepted echo-frequency error bound was derived for constant velocity: withhold it on the oscillating rows
        # (rows of the port arrays = input order of the scene targets, Stage3Config convention)
        dfe = np.array(p.echo_frequency_error_hz, dtype=float, copy=True)
        dfe[list(osc)] = np.nan
        p = dataclasses.replace(p, echo_frequency_error_hz=_ro(dfe))
        status = ECHO_FREQUENCY_ERROR_NOT_EVALUATED
    c = rc.receive_chain(p, rc.ReceiverChainConfig() if chain is None else chain)
    n = rn.rf_snr(c, noise) if noise is not None else None
    return ReceivedScene(scene=scene, port=p, chain_result=c, noise_result=n, echo_frequency_error_status=status)


def laboratory_scene_config(case: mt.LaboratoryOscillationCase | None = None, *, extra_targets=(), tx_config=None,
                            antenna_config=None, A_in: float = 1.0, phase_model: str | None = None,
                            phi0: float = 0.0) -> MotionSceneConfig:
    """Scene of the researcher's laboratory oscillation (f_m = 0.2 Hz; every other value an EXAMPLE) on its CW carrier,
    optionally with more targets (MotionTargetSpec items, placed AFTER the oscillating one in input order)."""
    case = mt.laboratory_oscillation_case() if case is None else case
    if not isinstance(case, mt.LaboratoryOscillationCase):
        raise TypeError("case must be a motion_target.LaboratoryOscillationCase")
    return MotionSceneConfig(case.cw_waveform(), tx_config, antenna_config, A_in, (case.spec,) + tuple(extra_targets),
                             "exact", phase_model, phi0, case.c)


# --------------------------------------------------------------------------- ground-truth guard for estimators
_SIMULATION_SIDE = (mt.StaticTrajectory, mt.ConstantVelocityTrajectory, mt.SinusoidalTrajectory, mt.MotionTargetSpec,
                    mt.RetardedSolution, mt.MotionEvaluation, mt.QuasiStaticComparison, mt.MotionEcho,
                    mt.LaboratoryOscillationCase, MotionSceneConfig, MotionSceneResult, GroundTruth,
                    OscillationEnvelopeSpec)


def reject_ground_truth(*objects, parameter: str = "inputs", depth: int = 3) -> None:
    """Estimator-side guard: raise MotionSceneRefusal(parameter) if any object is, or (to `depth` levels, through dataclass
    fields, dicts, lists, tuples and sets) contains, a simulation-side / ground-truth object of E3a or E3b (trajectories,
    specs, kinematics, scene configurations and results, GroundTruth). A SHALLOW guard: it is not a proof that no truth is
    reachable (arrays are not inspected); estimators must still be given digitalized signals only.
    NOT detected (by decision: the accepted Stage 3 / 4 / 6 / 7 objects are not flagged, because Stage7Result, an accepted
    estimator source, itself references the upstream results): a bare `stage3.TargetSpec` of a static / constant-velocity
    target, and `receiver.PortResult`, `rx_chain.ChainResult`, `rx_noise.NoiseResult`, whose `stage3` / `config` references
    reach the target ranges and speeds (the envelope parameters of an oscillating target) beyond `depth` levels. Those are
    analog simulation-side objects, never estimator inputs; the digitalization stage must drop such references."""
    seen = set()

    def walk(o, d):
        if id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, _SIMULATION_SIDE):
            raise MotionSceneRefusal(parameter, f"{type(o).__name__} is a simulation-side / ground-truth object and must "
                                                "never reach an estimator (digitalized signals only)")
        if d <= 0 or isinstance(o, (np.ndarray, str, bytes, int, float, complex, bool, type(None))):
            return
        if isinstance(o, dict):
            for v in o.values():
                walk(v, d - 1)
        elif isinstance(o, (list, tuple, set, frozenset)):
            for v in o:
                walk(v, d - 1)
        elif is_dataclass(o) and not isinstance(o, type):
            for f in fields(o):
                walk(getattr(o, f.name, None), d - 1)

    for o in objects:
        walk(o, int(depth))
