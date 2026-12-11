"""Extension E5 -- MIXER INTEGRATION of the E3b motion scene and the E4 seeded noise realizations. SYNTHETIC.

Record: build_ext/E5/IMPLEMENTATION_NOTES.md (reuse map, hypotheses, limits), DECISIONS_PENDING.md.

WHAT IT DOES. One entry point `simulate(config, t)` takes a heterogeneous motion scene (static, constant-velocity and
OSCILLATING point targets, `motion_scene`) through the ACCEPTED receiver blocks, the ACCEPTED Stage 5 mixers (real `mixer`,
quadrature `iq`, exact RX/LO delays `mixer_delay`, leakage / feedthrough `mixer_leakage`) and, optionally, adds the E4 seeded
noise realizations at their documented insertion point. It contains NO mixing physics of its own: no product formula, no
conversion gain, no LO law, no delay or leakage arithmetic.

  composition                                                     what runs
  motion scene --stage3.simulate--> Stage3Result                  motion_scene.simulate (E3b), reached through the SEAM
        --> stage4.simulate --> genuine Stage4Result              accepted Stage 4 (port, chain, noise budget), unchanged
        --> mixer_leakage.mix_real_leakage / mix_iq_leakage       accepted 5.1-5.4 (delays, imbalance, leakage, feedthrough)
        --> + noise: E4 NoiseRegistry realizations x LO           the accepted conversion g, rho, theta, 1 + eps of the result

WHAT EACH STATEMENT IS.
  EXACT relation       the accepted mixer relations (5.1-5.4) applied to the scene's Stage 4 phasors; the analytic-signal split
                       n = Re n_a, diff = k g Re{n_a e^{-j psi}}, sum = k rho g Re{n_a e^{j psi}} (an identity for any real
                       waveform); linearity of the mixer in the RF voltage (superposition of targets, leakage, feedthrough);
                       CW difference-envelope phase arg z = arg Gamma - 4 pi R(t_r)/lambda - Theta - theta_LO.
  MODEL approximation  inherited: Stage 3.2 range equation at the range of reflection (zeroth order in v/c, E3b), ideal
                       memoryless receive chain, constant conversion gain g, leakage / feedthrough / imbalance / offsets /
                       additive noise ASSUMED (5.2, 5.4, 5.5); E4 noise Gaussian, zero mean, stationary, flat in band,
                       matched source (5.5 / E4 hypotheses; real mixer noise is not claimed to have these properties).
  NUMERICAL            the E3b retarded-time solve and `uncertain` mask, the E4 periodic-record synthesis (pixelated PSD at
  DISCRETIZATION       df = fs/n, exact ensemble variance), the discrete analytic signal of that periodic record (exact for it),
                       the envelope rate (fs >= B_n + df; difference component only). Error bounds are the accepted ones.
  EDUCATIONAL          point targets, one propagation speed, radar at rest, single carrier LO, constant delays, I and Q
  SIMPLIFICATION       branches of one mixer cell, a noise source = one flat rectangle, a record = one seeded realization.

THE SEAM (the one non-obvious piece; DECISIONS_PENDING E5-D1). The accepted Stage 4 / Stage 5 code rebuilds every echo from
`Stage3Config.targets[i].point_target()` (a constant-velocity object), which E3b deliberately REFUSES for an oscillating
target (`OscillationEnvelopeSpec`): the accepted mixers cannot be given an oscillating scene directly. Editing the accepted
modules is forbidden. `_scene_seam()` therefore substitutes, only for the duration of one call, only for one specific
`_BridgeStage3Config` instance (it carries the scene) and only inside a re-entrant lock, TWO module attributes read by the
accepted code at call time: `stage3.simulate` by a dispatcher that returns the E3b scene result
(`motion_scene.simulate(...).stage3`, field for field the Stage 3 result the accepted blocks consume), and
`receiver.port_quantities` by a dispatcher that, for that very Stage 3 result, runs E3b's own `motion_scene.receive` port step
(accepted port_quantities + E3b's rule that the Stage 4.1 echo-frequency bound is withheld on oscillating rows, so this
module follows E3b without copying the rule); every other call is passed to the original function untouched. Both are
restored in a `finally`. Outside the seam the bridge specs REFUSE `point_target()` exactly as E3b's do (no silent
constant-range simulation). The only other accepted method that touches `point_target()` is the per-target Doppler
DESCRIPTOR of `mixer.mix_real`: inside the seam an oscillating row gets a static stand-in there, and the descriptor
`doppler_frequency_hz` of the oscillating rows is REPAIRED afterwards (`dataclasses.replace` on the accepted result objects)
with the scene echo's exact Doppler (E3a `doppler_shift` through `motion_scene.ground_truth`, the very echo objects of the
signal); the signals never depend on that descriptor (it is only copied to the output dictionary of `mix_real`).

CHANNELS. `output='difference'` (default) returns the difference-band channel: real `difference_v`, or I/Q
`complex_difference_v = (I_diff + gamma) + j (Q_diff + kappa)` (targets + leakage difference terms + configured offsets),
which is what a laboratory beat of a 0.2 Hz oscillation on a GHz carrier needs (the sum term near 2 f_TX is not resolved by
any record that is short enough to hold; the accepted guard `total_output_strict` NaNs it). `output='total'` returns the
complete UNFILTERED output (sum and RF-scale feedthrough included) and is REFUSED unless the instants resolve every sum term.
The I and Q arrays (and z = I + jQ, |z|, arg z) are taken from the computed channels, never from a model of them; the phase
is WRAPPED (np.angle), never unwrapped.

NOISE (E4 -> mixer), exact relation / model / discretization.
  EXACT relation (the accepted law applied to a waveform). With the accepted decomposition v_RF = Re{v~ e^{j phi}} ->
      v_diff = g Re{v~ e^{-j theta}},  v_sum = rho g Re{v~ e^{j (2 phi + theta)}}                          (mixer.py record 5.1)
  and the analytic RF noise n_a = v~ e^{j phi} (so n = Re n_a) the converted noise of a branch with LO phase psi(t) =
  phi_TX(t - tau_lo) + theta_branch and branch gain k is
      diff = k g Re{n_a e^{-j psi}},   sum = k rho g Re{n_a e^{+j psi}},   k = 1 (I, real), 1 + eps (Q)
  (for rho = 1 the sum diff + sum equals the product 2 g n cos(psi)). g, rho, theta_Q, eps are READ from the accepted results
  (`voltage_conversion`, `sum_to_difference_ratio`, `q_lo_phase_rad`, `gain_error`). mode 'rf': n is the E4 RF-rate
  real waveform and n_a is its discrete analytic signal (scipy.signal.hilbert, exact for the PERIODIC E4 record), sum
  AND difference components; any waveform (swept LO) PROVIDED the instants resolve them (fs > 2 f_hi, E4; the sum is
  evaluated only if the accepted sampling_guard accepts f_hi + f_max, else reported NOT evaluated). mode 'envelope': n is the
  E4 complex envelope z about f_ref (v = Re{z e^{j 2 pi f_ref t}}), CW LO only, DIFFERENCE component only:
      diff = k g Re{z e^{j (2 pi f_ref t - psi(t))}}.
  The sum component (near f_ref + f0) is NOT representable at the envelope rate: reported NOT_EVALUATED, output 'total' refused.
  Swept-LO converted noise at the envelope rate is refused (parameter 'waveform'); at the RF rate it is computed only where E4
  accepts the record (fs > 2 f_hi: a window of microseconds at GHz carriers, a scaled scene otherwise).
  Additive mixer noise (Stage 5.5: output-referred, one-sided e^2 per branch over [0, f_add], zero-lag I/Q correlation c) is
  realized with E4's `realize_rf_noise` (band [df/2, f_add]: the DC bin is empty, a deficit e^2 df/2 of the variance) from
  its own physical-source streams and added to the difference-band channel.
  NO double counting: RF noise = ONE E4 `NoiseRegistry` (rules N1-N3), the Stage 4 budget is ONE physical source, the mixer
  converts it (Stage 5.5 `converted` noise is the EXPECTED value of the same noise, used only as the model prediction);
  `stage4_includes_mixer_noise` refuses the additive source (rule of 5.5).
  MODEL assumptions inherited from E4 / 5.5: Gaussian, zero mean, stationary, flat in band, matched source, delays do not change
  CW statistics; laboratory noise values are UNKNOWN; every number is an EXAMPLE.

PB2 ADDITIONS (build_ext/PB2). (a) `ExtendedMixerResult.delay_error_bound_s` / `phase_lag_error_bound_rad` (per target, at the antenna-port
instants `rf_instant_s`) and their statuses are the E3b arrays of the scene (DERIVED where E3b derives them: oscillating rows on CW, SFCW and plain
sawtooth; NaN + NOT_EVALUATED for triangle, sawtooth with idle time and static / constant-velocity rows): nothing is derived here; they bound the
Stage 3 lag, not the mixer output (see EXPOSED_BOUNDS_NOTE). (b) `ExtendedMixerResult.trajectory()` returns the arrays I(t), Q(t), z(t), |z|, arg z
(wrapped), the real channel (= Re z, REAL_VERSUS_IQ) and the per-target rows for a notebook (arrays only). (c) No change of the mixing physics: the
complete chain is verified against an independent 60-digit oracle in tests/test_ext_b2_*.py.

WHAT IT IS NOT. No IF filter, no IF gain, no ADC, no DSP, no estimator, no detector, no clutter, no LO phase noise, no flicker
noise, no noise in the leakage / feedthrough paths (as 5.4), no RF-noise feedthrough (refused), no hardware claim. Numerical
error bounds are those of the accepted blocks (NaN where E3b withholds them: any scene with an oscillating target); no bound
is invented here. The result is SIMULATION-side: it holds the scene (ground truth); `channels()` returns the signal-only view.
"""
from __future__ import annotations

import contextlib
import dataclasses
import math
import threading
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from scipy import signal as _sig

from . import iq as iqm
from . import mixer as mx
from . import mixer_delay as md
from . import mixer_leakage as ml
from . import mixer_noise as mn
from . import motion_scene as ms
from . import motion_target as mt
from . import moving_target as mv
from . import provenance as pv
from . import receiver as rx
from . import rx_chain as rc
from . import rx_noise as rn
from . import rx_noise_time as rtn
from . import stage3 as s3
from . import stage4 as s4
from . import waveform as wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
LABEL = "SYNTHETIC"
OUTPUTS = ("difference", "total")
MODES = ("envelope", "rf")
ADDITIVE_I = "mixer_additive_i"
ADDITIVE_Q = "mixer_additive_q"
RESERVED_PHYSICAL = (ADDITIVE_I, ADDITIVE_Q)
CONFIG_ROLE = ("SIMULATION side (scene definition = ground truth of the scene): holds the trajectories; an estimator must "
               "never receive it")
RESULT_ROLE = ("SIMULATION side (analog IF channels + every intermediate); holds the scene (ground truth). Use "
               "`channels()` for the signal-only view; digitalization is a later stage")
CHANNELS_ROLE = ("SIGNAL (analog IF voltages, noise included if configured): no scene, no trajectory, no ground truth; not "
                 "digitalized (an estimator consumes digitalized signals only)")
SCOPE = ("heterogeneous motion scene -> accepted Stage 4 receiver -> accepted Stage 5 mixer (delays, I/Q imbalance, leakage, "
         "feedthrough) + E4 seeded noise realizations mixed by the accepted conversion; analog IF channels; no IF filter, "
         "no IF gain, no ADC, no DSP, no estimator, no detector, no clutter, no hardware claim")
VALIDITY_NOTE = ("masks pass through from the accepted blocks (an instant masked anywhere stays NaN); numerical bounds are the "
                 "accepted ones and are NaN for any scene with an oscillating target (E3b); the output channel is "
                 "'difference' unless 'total' is requested and resolved; noise is ONE seeded realization (Gaussian, zero mean, "
                 "stationary, flat in band: MODEL assumptions of E4, laboratory values UNKNOWN); the envelope path has no sum "
                 "component; leakage / noise coefficients are ASSUMED. " + mt.INFERENCE_CONDITIONS)
SEAM_NOTE = ("accepted Stage 4 / 5 code reached through a scoped substitution of stage3.simulate for the scene (E5-D1); "
             "descriptors doppler_frequency_hz of oscillating rows repaired from the scene echo; no accepted file edited")
CONVENTIONS = MappingProxyType({
    "composition": "stage3 (E3b scene) -> stage4.simulate -> mixer_leakage.mix_*_leakage (accepted) ; noise added at the IF",
    "signs": ("R(t) radar-target range, v = dR/dt > 0 receding; Doppler f_D = f_echo - f_TX = -2 v / lambda; the line of "
              "z = I + jQ sits at +f_b = f_echo - f_LO (echo x conj(LO)); echo phase -4 pi R / lambda"),
    "beat_phase": ("CW difference envelope z0 = g e^{-j theta_LO} v~, v~ = sum V_i e^{-j(L_i + Theta)}: arg z = arg Gamma - "
                   "4 pi R(t_r)/lambda - Theta - theta_LO + 2 pi k (retarded reflection time t_r; never unwrapped here)"),
    "channels": "difference-band channel by default; complete unfiltered output only if every sum term is resolved",
    "noise_law": ("diff = k g Re{n_a e^{-j psi}}, sum = k rho g Re{n_a e^{+j psi}}, psi = phi_TX(t - tau_lo) + theta_branch; "
                  "g, rho, theta_Q, eps from the accepted result; envelope: diff = k g Re{z e^{j(2 pi f_ref t - psi)}}"),
    "noise_planes": "RF noise is realized at the receiver-output plane (R_M) = the mixer RF input; additive noise at the IF port",
    "validity": VALIDITY_NOTE,
    "seam": SEAM_NOTE,
})


class ExtMixerRefusal(ValueError):
    """A combination this module does not support or an invalid parameter; `.parameter` names the offending parameter (same
    pattern as stage7.Stage7Refusal / motion_scene.MotionSceneRefusal)."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


# ======================================================================================================== the seam
@dataclass(frozen=True)
class _BridgeStage3Config(s3.Stage3Config):
    """Stage3Config of a motion scene for the accepted Stage 4 / 5 code; `scene` is the E3b MotionSceneConfig. Outside the
    seam `stage3.simulate` treats it as a plain Stage3Config (oscillating rows then refuse, see _BridgeSpec)."""
    scene: object = None


class _BridgeSpec(ms.OscillationEnvelopeSpec):
    """OscillationEnvelopeSpec whose `point_target()` returns a STATIC stand-in only inside the seam, on the thread that
    holds it, and only to satisfy the Doppler DESCRIPTOR loop of mixer.mix_real (repaired afterwards). Anywhere else it
    refuses exactly like the parent (MotionSceneRefusal('trajectory'))."""

    def point_target(self):
        if _STATE["depth"] > 0 and _STATE["owner"] == threading.get_ident():
            return mv.MovingPointTarget(self.range_m / 8.0, 0.0, self.reflection, self.t_ref_s)
        return super().point_target()


_LOCK = threading.RLock()
_STATE = {"depth": 0, "owner": None, "orig": None, "orig_port": None, "calls": 0, "scenes": {}}


def _dispatch(config, t, *, exclude_uncertain=True):
    """Substitute of stage3.simulate while the seam is open: the bridge config -> the E3b scene result with the bridge as
    config (remembered, so that the port step can reuse E3b's own `receive`); any other config -> the original function."""
    if isinstance(config, _BridgeStage3Config) and config.scene is not None:
        _STATE["calls"] += 1
        sr = ms.simulate(config.scene, t, exclude_uncertain=exclude_uncertain)
        r3 = dataclasses.replace(sr.stage3, config=config)
        _STATE["scenes"][id(r3)] = (r3, sr)
        return r3
    return _STATE["orig"](config, t, exclude_uncertain=exclude_uncertain)


def _port_dispatch(stage3_result, antenna, *, tx_aperture_size_m=None, tx_aperture_size_source: str = "ASSUMED"):
    """Substitute of receiver.port_quantities while the seam is open: for a Stage 3 result produced by `_dispatch` the port
    step is E3b's own `motion_scene.receive` (accepted port_quantities + the E3b rule that the Stage 4.1 echo-frequency
    bound is withheld on oscillating rows); everything else is the original function. receiver.port_quantities is read by
    the accepted code as a module attribute, so no accepted file is touched."""
    ent = _STATE["scenes"].get(id(stage3_result))
    if ent is not None and ent[0] is stage3_result:
        return ms.receive(ent[1], antenna, tx_aperture_size_m=tx_aperture_size_m,
                          tx_aperture_size_source=tx_aperture_size_source).port
    return _STATE["orig_port"](stage3_result, antenna, tx_aperture_size_m=tx_aperture_size_m,
                               tx_aperture_size_source=tx_aperture_size_source)


@contextlib.contextmanager
def _scene_seam():
    with _LOCK:
        if _STATE["depth"] == 0:
            _STATE["orig"], _STATE["orig_port"] = s3.simulate, rx.port_quantities
            _STATE["owner"], _STATE["calls"] = threading.get_ident(), 0
            s3.simulate, rx.port_quantities = _dispatch, _port_dispatch
        _STATE["depth"] += 1
        try:
            yield _STATE
        finally:
            _STATE["depth"] -= 1
            if _STATE["depth"] == 0:
                s3.simulate, rx.port_quantities = _STATE["orig"], _STATE["orig_port"]
                _STATE["orig"], _STATE["orig_port"], _STATE["owner"] = None, None, None
                _STATE["scenes"].clear()


def _bridge_stage3(scene: ms.MotionSceneConfig) -> _BridgeStage3Config:
    c3 = scene.stage3_config()
    specs = tuple(_BridgeSpec(s.range_m, s.velocity_mps, s.reflection, s.rcs_ref_m2, s.t_ref_s, scene_index=s.scene_index)
                  if isinstance(s, ms.OscillationEnvelopeSpec) else s for s in c3.targets)
    return _BridgeStage3Config(c3.waveform, c3.tx_config, c3.antenna_config, c3.A_in, specs, c3.delay_model,
                               c3.phase_model, c3.phi0, c3.c, scene=scene)


def build_stage4(scene: ms.MotionSceneConfig, t, antenna: rx.ReceiveAntennaConfig, chain: rc.ReceiverChainConfig | None = None,
                 noise: rn.NoiseConfig | None = None, *, tx_aperture_size_m=None, tx_aperture_size_source: str = "ASSUMED",
                 exclude_uncertain: bool = True) -> s4.Stage4Result:
    """A genuine `stage4.Stage4Result` of the motion scene at the reception instants t: the accepted `stage4.simulate`
    (port 4.1 -> chain 4.2 -> noise budget 4.3, no arithmetic of its own) fed with the E3b Stage 3 result through the seam.
    Its `config.stage3` is the bridge config: use `mix_stage4` (not the bare mixers) to mix it afterwards."""
    _need(scene, ms.MotionSceneConfig, "scene")
    kw = {} if chain is None else {"chain": chain}
    s4c = s4.Stage4Config(stage3=_bridge_stage3(scene), antenna=antenna, noise=noise, tx_aperture_size_m=tx_aperture_size_m,
                          tx_aperture_size_source=tx_aperture_size_source, **kw)
    with _scene_seam():
        return _named(s4.simulate, s4c, t, exclude_uncertain=exclude_uncertain)


def _need(obj, cls, name):
    if not isinstance(obj, cls):
        raise TypeError(f"{name} must be a {cls.__module__.rsplit('.', 1)[-1]}.{cls.__name__}")


def _named(fn, *a, **k):
    """Call an accepted function; a bare ValueError (no `.parameter`) becomes ExtMixerRefusal('mixing')."""
    try:
        return fn(*a, **k)
    except ValueError as exc:
        if hasattr(exc, "parameter"):
            raise
        raise ExtMixerRefusal("mixing", str(exc)) from exc


# ---- Doppler descriptor repair (accepted result objects are rebuilt with dataclasses.replace)
def _repair_mixer(m, scene):
    u = np.asarray(m.t_s, dtype=float)
    osc = scene.oscillating_indices
    if not osc:
        return m
    fD = np.array(m.doppler_frequency_hz, dtype=float, copy=True)
    truth = ms.ground_truth(scene, u).doppler_hz                       # the scene's own echo objects (same numbers the signal carries)
    for j in osc:
        fD[j] = np.where(np.isnan(fD[j]), np.nan, truth[j])
    return dataclasses.replace(m, doppler_frequency_hz=_ro(fD))


def _repair(obj, scene):
    if isinstance(obj, mx.MixerResult):
        return _repair_mixer(obj, scene)
    if isinstance(obj, md.DelayedMixerResult):
        ref = _repair_mixer(obj.zero_delay_reference, scene)
        if not scene.oscillating_indices:
            return obj
        return dataclasses.replace(obj, zero_delay_reference=ref, doppler_frequency_hz=ref.doppler_frequency_hz)
    if isinstance(obj, (iqm.IQResult, md.DelayedIQResult)):
        return dataclasses.replace(obj, i_branch=_repair(obj.i_branch, scene),
                                   q_branch_reference=_repair(obj.q_branch_reference, scene))
    if isinstance(obj, (ml.LeakageMixerResult, ml.LeakageIQResult)):
        return dataclasses.replace(obj, targets=_repair(obj.targets, scene))
    return obj


def mix_stage4(stage4_result: s4.Stage4Result, mixer: mx.MixerConfig, iq: iqm.IQConfig | None = None, *,
               total_output_strict: bool = True):
    """The accepted `mixer.mix_real` (iq None) or `iq.mix_iq` applied to a Stage 4 result built by `build_stage4` (or to
    any Stage 4 result): conversion gain, LO phase, sum and difference components, I/Q imbalance and offsets are the
    accepted ones; only the Doppler descriptor of oscillating rows is repaired (module docstring)."""
    _need(stage4_result, s4.Stage4Result, "stage4_result")
    _need(mixer, mx.MixerConfig, "mixer")
    cfg3 = stage4_result.config.stage3
    with _scene_seam():
        if iq is None:
            res = _named(mx.mix_real, stage4_result, mixer, total_output_strict=total_output_strict)
        else:
            _need(iq, iqm.IQConfig, "iq")
            res = _named(iqm.mix_iq, stage4_result, mixer, iq, total_output_strict=total_output_strict)
    if isinstance(cfg3, _BridgeStage3Config):
        res = _repair(res, cfg3.scene)
    return res


# ======================================================================================================== noise config
@dataclass(frozen=True)
class DeclaredRFNoise:
    """A DECLARED RF noise source (mixer_noise.RFNoiseSpectrum) with its physical-source id (rule N1) and insertion point."""
    source_id: str
    physical_source: str
    spectrum: mn.RFNoiseSpectrum
    insertion_point: str = "receiver_output"

    def __post_init__(self):
        if not isinstance(self.spectrum, mn.RFNoiseSpectrum):
            raise ExtMixerRefusal("spectrum", "must be a mixer_noise.RFNoiseSpectrum")
        if self.physical_source in RESERVED_PHYSICAL:
            raise ExtMixerRefusal("physical_source", f"{self.physical_source!r} is reserved for the additive mixer noise")


@dataclass(frozen=True)
class NoiseInsertion:
    """Noise added to the mixer channels (E4 realizations x accepted conversion). mode 'rf' (RF-rate realization, sum AND
    difference components, any waveform if the record is feasible) or 'envelope' (CW LO, difference component, reference
    carrier f_ref_hz, default the CW carrier). seed: integer in [0, 2**128). stage4_budget: realize the Stage 4 budget as
    ONE source (needs ExtendedMixerConfig.stage4_noise; stage4_passband_center_hz as Stage5Config.noise_passband_center_hz).
    declared: DeclaredRFNoise items. additive_*: Stage 5.5 additive mixer noise (output-referred one-sided V^2/Hz per branch
    over [0, additive_band_hz], zero-lag I/Q correlation). stage4_includes_mixer_noise: the Stage 4 chain already represents the
    mixer: additive noise AND the bridged Stage 4 budget are refused (5.5 rule, double counting).
    allow_unrealized_stage4_noise: rule N3 / C8 (Stage 4 has a noise budget that no source realizes: set it aside on purpose)."""
    mode: str
    seed: int
    stage4_budget: bool = False
    stage4_passband_center_hz: float | None = None
    declared: tuple = ()
    f_ref_hz: float | None = None
    additive_density_v2_hz: float = 0.0
    additive_density_q_v2_hz: float | None = None
    additive_band_hz: float | None = None
    additive_iq_correlation: float = 0.0
    stage4_includes_mixer_noise: bool = False
    allow_unrealized_stage4_noise: bool = False

    def __post_init__(self):
        if self.mode not in MODES:
            raise ExtMixerRefusal("mode", f"must be one of {MODES}, got {self.mode!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)) or not 0 <= int(self.seed) < 2 ** 128:
            raise ExtMixerRefusal("seed", f"must be an integer in [0, 2**128), got {self.seed!r}")
        for k in ("stage4_budget", "stage4_includes_mixer_noise", "allow_unrealized_stage4_noise"):
            if not isinstance(getattr(self, k), bool):
                raise TypeError(f"{k} must be a bool")
        dec = tuple(self.declared)
        if not all(isinstance(d, DeclaredRFNoise) for d in dec):
            raise ExtMixerRefusal("declared", "must contain DeclaredRFNoise items")
        object.__setattr__(self, "declared", dec)
        object.__setattr__(self, "seed", int(self.seed))
        if self.stage4_passband_center_hz is not None and not self.stage4_budget:
            raise ExtMixerRefusal("stage4_passband_center_hz", "used only by the Stage 4 budget source (stage4_budget=True); "
                                                              "it would be ignored (rule C6)")
        if self.f_ref_hz is not None:
            if self.mode != "envelope":
                raise ExtMixerRefusal("f_ref_hz", "is the reference carrier of the ENVELOPE mode; it would be ignored")
            if isinstance(self.f_ref_hz, bool) or not isinstance(self.f_ref_hz, (int, float, np.integer, np.floating)) \
                    or not math.isfinite(float(self.f_ref_hz)) or not float(self.f_ref_hz) > 0.0:
                raise ExtMixerRefusal("f_ref_hz", f"must be a finite positive number, got {self.f_ref_hz!r}")
        # additive part: 5.5 validation and double-counting rule (one place of truth)
        try:
            mn.MixerNoiseConfig(additive_density_v2_hz=self.additive_density_v2_hz,
                                additive_density_q_v2_hz=self.additive_density_q_v2_hz, additive_band_hz=self.additive_band_hz,
                                additive_iq_correlation=self.additive_iq_correlation,
                                stage4_includes_mixer_noise=self.stage4_includes_mixer_noise)
        except ValueError as exc:
            raise ExtMixerRefusal("additive", str(exc)) from exc
        if self.stage4_includes_mixer_noise and self.stage4_budget:
            raise ExtMixerRefusal("stage4_includes_mixer_noise", "double counting: the Stage 4 chain already represents the "
                                  "mixer and the bridged budget would be folded twice (5.5 rule, record 10.5)")
        if not (self.stage4_budget or self.declared or self.has_additive):
            raise ExtMixerRefusal("noise", "no noise source: set stage4_budget, declared sources or an additive density")

    @property
    def has_additive(self) -> bool:
        return self.additive_density_v2_hz > 0.0 or (self.additive_density_q_v2_hz or 0.0) > 0.0

    @property
    def has_rf(self) -> bool:
        return self.stage4_budget or bool(self.declared)


@dataclass(frozen=True)
class ExtendedMixerConfig:
    """scene: motion_scene.MotionSceneConfig; antenna: receiver.ReceiveAntennaConfig; mixer: mixer.MixerConfig; chain:
    rx_chain.ReceiverChainConfig or None (default 50 ohm, no stage); stage4_noise: rx_noise.NoiseConfig or None (Stage 4 noise
    budget); iq: iq.IQConfig or None (real channel); delays: mixer_delay.DelayConfig or None; leakage:
    mixer_leakage.LeakageConfig or None; noise: NoiseInsertion or None; output: 'difference' | 'total'.
    Refusals (ExtMixerRefusal, .parameter): see `_validate`."""
    scene: ms.MotionSceneConfig
    antenna: rx.ReceiveAntennaConfig
    mixer: mx.MixerConfig
    chain: rc.ReceiverChainConfig | None = None
    stage4_noise: rn.NoiseConfig | None = None
    iq: iqm.IQConfig | None = None
    delays: md.DelayConfig | None = None
    leakage: ml.LeakageConfig | None = None
    noise: NoiseInsertion | None = None
    output: str = "difference"
    tx_aperture_size_m: float | None = None
    tx_aperture_size_source: str = "ASSUMED"

    role = CONFIG_ROLE

    def __post_init__(self):
        _need(self.scene, ms.MotionSceneConfig, "scene")
        _need(self.antenna, rx.ReceiveAntennaConfig, "antenna")
        _need(self.mixer, mx.MixerConfig, "mixer")
        if self.chain is not None:
            _need(self.chain, rc.ReceiverChainConfig, "chain")
        if self.stage4_noise is not None:
            _need(self.stage4_noise, rn.NoiseConfig, "stage4_noise")
        if self.iq is not None:
            _need(self.iq, iqm.IQConfig, "iq")
        if self.noise is not None:
            _need(self.noise, NoiseInsertion, "noise")
        for k, cls, dflt in (("delays", md.DelayConfig, md.DelayConfig), ("leakage", ml.LeakageConfig, ml.LeakageConfig)):
            v = getattr(self, k)
            if v is None:
                object.__setattr__(self, k, dflt())
            else:
                _need(v, cls, k)
        self._validate()

    @property
    def architecture(self) -> str:
        return "real" if self.iq is None else "iq"

    def _validate(self):
        if self.output not in OUTPUTS:
            raise ExtMixerRefusal("output", f"must be one of {OUTPUTS}, got {self.output!r}")
        L = self.leakage
        if any(f.source == "lo" for f in L.feedthrough) and self.mixer.model != "multiplier":
            raise ExtMixerRefusal("leakage", "LO feedthrough needs the LO amplitude A_LO: multiplier model only")
        if self.iq is None and any(p.lo_port == "q" for p in L.paths):
            raise ExtMixerRefusal("leakage", "lo_port='q' needs the quadrature mixer (iq)")
        nz = self.noise
        if nz is None:
            return
        w = self.scene.waveform
        if nz.mode == "envelope" and not isinstance(w, wf.CWWaveform):
            raise ExtMixerRefusal("waveform", "envelope-rate noise is defined for a CW LO only; swept-LO converted noise needs "
                                              "RF-rate sampling (mode='rf', a feasible record) and is otherwise NOT_EVALUATED "
                                              "(Stage 5.5, record 6)")
        if nz.mode == "envelope" and self.output == "total":
            raise ExtMixerRefusal("output", "the envelope path has no sum component; the complete output needs mode='rf'")
        if nz.has_rf and any(f.source == "rf" for f in L.feedthrough):
            raise ExtMixerRefusal("leakage", "an RF->IF feedthrough path would feed the RF noise through as well, which is not "
                                             "modelled (5.5 rule C2): remove the path or the RF noise")
        if nz.stage4_budget and self.stage4_noise is None:
            raise ExtMixerRefusal("stage4_noise", "stage4_budget=True needs a Stage 4 noise block (stage4_noise)")
        if self.stage4_noise is not None and not nz.stage4_budget and not nz.allow_unrealized_stage4_noise:
            raise ExtMixerRefusal("allow_unrealized_stage4_noise", "rule N3 / C8: Stage 4 has a noise budget that no source "
                                  "realizes; it would be dropped silently. Set stage4_budget=True or declare it set aside")
        if nz.allow_unrealized_stage4_noise and not (self.stage4_noise is not None and not nz.stage4_budget):
            raise ExtMixerRefusal("allow_unrealized_stage4_noise", "has no effect in this configuration (rule C6)")
        if self.iq is None and nz.has_additive:
            if nz.additive_density_q_v2_hz is not None:
                raise ExtMixerRefusal("additive_density_q_v2_hz", "the real mixer has one branch; the Q density would be ignored")
            if nz.additive_iq_correlation != 0.0:
                raise ExtMixerRefusal("additive_iq_correlation", "the real mixer has one branch; it would be ignored")


# ======================================================================================================== result objects
UNITS = {
    "t_s": "s (mixer instants, TX-referenced time axis)", "rf_instant_s": "s (antenna-port instants u = fl(t - tau_rx))",
    "if_signal_v": "V (real channel, noise-free, across R_IF)", "i_signal_v": "V (I channel, noise-free)",
    "q_signal_v": "V (Q channel, noise-free)", "z_signal_v": "V (complex representation I + jQ, noise-free)",
    "if_noise_v": "V (real-channel noise realization)", "i_noise_v": "V (I-channel noise realization)",
    "q_noise_v": "V (Q-channel noise realization)", "z_noise_v": "V (complex representation, noise)",
    "if_v": "V (real channel, signal + noise)", "i_v": "V (I channel, signal + noise)", "q_v": "V (Q channel, signal + noise)",
    "z_v": "V (complex representation z = I + jQ)", "magnitude_v": "V (|z|)", "phase_rad": "rad (arg z, WRAPPED to (-pi, pi])",
    "target_difference_v": "V (real, per target, across R_IF)", "target_i_difference_v": "V (I part of the per-target z)",
    "target_q_difference_v": "V (Q part of the per-target z)",
    "target_complex_difference_v": "V (complex representation per target: a z0_i + b conj(z0_i))",
    "target_rf_phasor_v": "V (complex peak, per target, mixer RF input, relative to phi_TX)",
    "coherent_rf_phasor_v": "V (complex peak, coherent sum, relative to phi_TX)",
    "echo_frequency_hz": "Hz (per target, at the antenna-port instants)", "beat_frequency_hz": "Hz (signed f_b, per target)",
    "doppler_frequency_hz": "Hz (per target, f_echo - f_TX; oscillating rows repaired from the scene echo)",
    "hardware_phase_rad": "rad (Delta = psi_rx - psi_lo)", "differential_delay_s": "s (D_i, per target)",
    "rx_delay_s": "s", "lo_delay_s": "s", "voltage_conversion": "1 (g, accepted)", "sum_to_difference_ratio": "1 (rho)",
    "q_lo_phase_rad": "rad (theta_Q, accepted)", "gain_error": "1 (eps)",
    "leakage_difference_v": "V (per path, I branch / real)", "leakage_complex_difference_v": "V (per path, I + jQ)",
    "feedthrough_v": "V (per path, real) or None", "targets_difference_v": ("V (real mixer: real, targets only, delays applied; I/Q: COMPLEX, targets + the configured DC "
                                                                  "offsets gamma + j kappa, EXCLUDES leakage; = accepted iq complex_difference_v)"),
    "noise_expected_difference_variance_v2": "V^2 (per branch; Stage 5.5 expected value + additive; NaN = NOT_EVALUATED)",
    "noise_expected_sum_variance_v2": "V^2 (per branch; Stage 5.5 expected value of the sum region; NaN = NOT_EVALUATED)",
    "noise_expected_iq_covariance_v2": "V^2 (zero-lag I/Q covariance, difference region; Stage 5.5 + additive)",
    "noise_sample_variance_v2": "V^2 (per branch; mean square of the realized channel noise, kind estimate)",
    "uncertain": "bool", "domain_defined_all": "bool", "out_of_domain_any": "bool", "total_output_evaluated": "bool",
    "noise_sum_evaluated": "bool", "noise_converted_evaluated": "bool",
    "delay_error_bound_s": ("s (per target (N,) + shape(t), at the antenna-port instants rf_instant_s: E3b bound on |tau_computed - "
                            "tau_exact|; NaN at non-finite instants)"),
    "phase_lag_error_bound_rad": ("rad (per target (N,) + shape(t), at rf_instant_s: E3b bound on |L_computed - L_exact| of the "
                                  "Stage 3 phase lag ONLY, not a bound of the mixer-row phase (see exposed_bounds_note); NaN where NOT_EVALUATED and at "
                                  "uncertain instants; see phase_lag_error_bound_status)"),
}
KINDS = {
    "t_s": "coordinate", "rf_instant_s": "coordinate",
    "if_signal_v": "deterministic_value", "i_signal_v": "deterministic_value", "q_signal_v": "deterministic_value",
    "z_signal_v": "representation", "if_noise_v": "realization", "i_noise_v": "realization", "q_noise_v": "realization",
    "z_noise_v": "representation", "if_v": "realization", "i_v": "realization", "q_v": "realization",
    "z_v": "representation", "magnitude_v": "representation", "phase_rad": "representation",
    "target_difference_v": "deterministic_value", "target_i_difference_v": "deterministic_value",
    "target_q_difference_v": "deterministic_value", "target_complex_difference_v": "representation",
    "target_rf_phasor_v": "representation", "coherent_rf_phasor_v": "representation",
    "echo_frequency_hz": "deterministic_value", "beat_frequency_hz": "deterministic_value",
    "doppler_frequency_hz": "deterministic_value", "hardware_phase_rad": "deterministic_value",
    "differential_delay_s": "deterministic_value", "rx_delay_s": "parameter", "lo_delay_s": "parameter",
    "voltage_conversion": "parameter", "sum_to_difference_ratio": "parameter", "q_lo_phase_rad": "parameter",
    "gain_error": "parameter", "leakage_difference_v": "deterministic_value",
    "leakage_complex_difference_v": "representation", "feedthrough_v": "deterministic_value",
    "targets_difference_v": "deterministic_value",
    "noise_expected_difference_variance_v2": "model_prediction", "noise_expected_sum_variance_v2": "model_prediction",
    "noise_expected_iq_covariance_v2": "model_prediction", "noise_sample_variance_v2": "estimate",
    "uncertain": "indicator", "domain_defined_all": "indicator", "out_of_domain_any": "indicator",
    "total_output_evaluated": "indicator", "noise_sum_evaluated": "indicator", "noise_converted_evaluated": "indicator",
    "delay_error_bound_s": "bound", "phase_lag_error_bound_rad": "bound",
}

# Status texts of the exposed E3b bounds (PB2). They RESTATE what E3b derived; nothing is derived here.
DELAY_BOUND_OSCILLATION = ("DERIVED (E3a delay budget 64 eps range_scale / (c - vmax) of the oscillating row; verified against a "
                           "60-digit retarded-time oracle by E3a and E3b)")
DELAY_BOUND_STANDARD = ("DERIVED (accepted Stage 3.5 per-target margin dtau_i of the static / constant-velocity row, as used by "
                        "motion_scene)")
EXPOSED_BOUNDS_NOTE = ("per-target delay_error_bound_s / phase_lag_error_bound_rad are the E3b arrays of the scene evaluated at the "
                       "antenna-port instants rf_instant_s (the instants of the Stage 3 / 4 blocks; the mixer instant t is "
                       "rf_instant_s + rx_delay_s). They bound the Stage 3 delay / phase lag only, NOT the mixer output: the "
                       "accepted 5.3 hardware-phase bound (targets.hardware_phase_error_bound_rad) and the formation rounding add to it, "
                       "and so does the rounding r of the antenna-port instant u_hat = fl(t - rx_delay_s) (accepted field "
                       "targets.rf_instant_rounding_s), which to first order shifts a row phase by |dL/du| |r|, dL/du = 2 pi (f_TX - "
                       "f_echo): negligible for |t| < 1e4 s; for the CW 2.4 GHz example with a 2 ns receiver delay the mixer-row phase error "
                       "first EXCEEDS the exposed lag bound at |t| ~ 1e5 s (2x) and is ~40x it at 1e7 s (independent 60-digit oracle; so the exposed "
                       "field is a bound of the Stage 3 lag ONLY, never a bound of the mixer-row phase; r is NOT exposed as a bound); "
                       "NaN = NOT_EVALUATED (triangle, sawtooth with idle time: slope-mismatch term of Stage 3.6c not re-derived; "
                       "static / constant-velocity rows: their bound is the Stage 3.5 scene bound, withheld by E3b for any scene "
                       "with an oscillating target). No bound is invented here.")


@dataclass(frozen=True, eq=False)
class NoiseContribution:
    """One physical noise source mixed to the IF. kind 'rf_converted' (E4 realization of an RF source x conversion) or
    'additive_if' (Stage 5.5 additive mixer noise). Arrays are read-only (shape of t); None where the component is not
    evaluated (reason in `status`). `realization` is the E4 object (its `plane` for an additive source labels only the
    E4 reference plane, the physical plane is `if_plane`)."""
    source_id: str
    physical_source: str
    kind: str
    realization: object
    difference_i_v: np.ndarray
    difference_q_v: np.ndarray | None
    sum_i_v: np.ndarray | None
    sum_q_v: np.ndarray | None
    status: str
    if_plane: str = "mixer IF output across R_IF (per branch)"
    extra_realizations: tuple = ()
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class IFChannels:
    """Signal-only analog IF channels (no scene, no trajectory, no ground truth). Real architecture: `if_v`; I/Q: `i_v`, `q_v`,
    `z_v = i_v + j q_v`, `magnitude_v`, `phase_rad` (wrapped). Not digitalized. SYNTHETIC."""
    t_s: np.ndarray
    architecture: str
    output: str
    noise_included: bool
    if_v: np.ndarray | None
    i_v: np.ndarray | None
    q_v: np.ndarray | None
    z_v: np.ndarray | None
    magnitude_v: np.ndarray | None
    phase_rad: np.ndarray | None
    units: MappingProxyType = field(default_factory=lambda: MappingProxyType({k: UNITS[k] for k in (
        "t_s", "if_v", "i_v", "q_v", "z_v", "magnitude_v", "phase_rad")}))
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE
    role: str = CHANNELS_ROLE


REAL_VERSUS_IQ = ("real channel = Re z. The real mixer is the I branch of the quadrature mixer (same MixerConfig, same scene, delays, "
                  "leakage of the I port): Re z = I + gamma, where gamma = dc_offset_i_v is the configured I offset the real mixer does "
                  "not have. With gamma = 0 and no Q-port leakage the real-architecture channel of the SAME configuration equals Re z "
                  "bit for bit when the scene is the only term, and within one summation rounding when leakage paths are added (tested). "
                  "Im z = Q has no real counterpart: the sign of the beat (which side of 0 Hz the line sits) is observable only with "
                  "I/Q; the real channel shows |f_b| (cos b = cos(-b)).")


@dataclass(frozen=True, eq=False)
class MixerTrajectory:
    """The time records a notebook plots (ARRAYS ONLY; this module draws nothing): I(t), Q(t), z(t) = I + jQ, |z|, arg z (WRAPPED to
    (-pi, pi]: NEVER unwrapped here; unwrapping is an explicit estimator step with its own condition |v|max T_s < lambda/4), the real
    channel and the per-target complex rows. `real_equivalent_v` is Re z for the I/Q architecture and the real channel for the
    real one (`REAL_VERSUS_IQ`). `*_signal_v` are noise-free. Arrays are read-only; i / q / z / magnitude / phase are None for the real
    architecture. These are ANALOG channels (before any ADC), simulation-side: the instants `t_s` are the mixer instants and
    `rf_instant_s` the antenna-port instants. Holds no scene object, but it DOES carry simulation-side per-target ground-truth
    kinematics: `beat_frequency_hz`, `doppler_frequency_hz` (hence v(t) of each target) and the per-target complex rows
    `target_complex_difference_v` / `target_difference_v`. It is therefore a PLOTTING / EVALUATION object, never an estimator or ADC
    input (`motion_scene.reject_ground_truth` is shallow and does NOT catch these arrays); feed estimators with `channels()` or the
    digitalized record. SYNTHETIC."""
    t_s: np.ndarray
    rf_instant_s: np.ndarray
    architecture: str
    output: str
    noise_included: bool
    real_equivalent_v: np.ndarray
    real_equivalent_signal_v: np.ndarray
    i_v: np.ndarray | None
    q_v: np.ndarray | None
    z_v: np.ndarray | None
    magnitude_v: np.ndarray | None
    phase_rad: np.ndarray | None
    i_signal_v: np.ndarray | None
    q_signal_v: np.ndarray | None
    z_signal_v: np.ndarray | None
    target_complex_difference_v: np.ndarray | None
    target_difference_v: np.ndarray | None
    beat_frequency_hz: np.ndarray
    doppler_frequency_hz: np.ndarray
    dc_offset_i_v: float
    dc_offset_q_v: float
    uncertain: np.ndarray
    real_versus_iq: str = REAL_VERSUS_IQ
    units: MappingProxyType = field(default_factory=lambda: MappingProxyType({
        **{k: UNITS[k] for k in ("t_s", "rf_instant_s", "i_v", "q_v", "z_v", "magnitude_v", "phase_rad", "i_signal_v", "q_signal_v",
                                "z_signal_v", "target_complex_difference_v", "target_difference_v", "beat_frequency_hz",
                                "doppler_frequency_hz", "uncertain")},
        "real_equivalent_v": "V (real channel; = Re z for I/Q)", "real_equivalent_signal_v": "V (noise-free)",
        "dc_offset_i_v": "V (gamma)", "dc_offset_q_v": "V (kappa)"}))
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE
    role: str = ("SIMULATION side, ANALOG channels before any ADC (arrays for plotting); contains per-target ground-truth beat / Doppler "
                 "frequencies and per-target rows: NOT an estimator or ADC input (an estimator consumes digitalized signals)")


@dataclass(frozen=True, eq=False)
class ExtendedMixerResult:
    """Everything the extended mixer computed, kept separable (module docstring). Scene arrays shape(t); per-target arrays
    (N,) + shape(t) in the INPUT order of the scene; leakage arrays (J, ...) / feedthrough (F, ...). Real-architecture fields
    are None for I/Q and vice versa; noise fields are None without a noise block. The accepted objects are kept unchanged
    (`signal`, `targets`, `stage4`) except for the repaired Doppler descriptor. SYNTHETIC."""
    config: ExtendedMixerConfig
    architecture: str
    signal: object
    targets: object
    stage4: s4.Stage4Result
    t_s: np.ndarray
    rf_instant_s: np.ndarray
    output: str
    channel_note: str
    if_signal_v: np.ndarray | None
    i_signal_v: np.ndarray | None
    q_signal_v: np.ndarray | None
    z_signal_v: np.ndarray | None
    if_noise_v: np.ndarray | None
    i_noise_v: np.ndarray | None
    q_noise_v: np.ndarray | None
    z_noise_v: np.ndarray | None
    if_v: np.ndarray | None
    i_v: np.ndarray | None
    q_v: np.ndarray | None
    z_v: np.ndarray | None
    magnitude_v: np.ndarray | None
    phase_rad: np.ndarray | None
    target_difference_v: np.ndarray | None
    target_i_difference_v: np.ndarray | None
    target_q_difference_v: np.ndarray | None
    target_complex_difference_v: np.ndarray | None
    target_rf_phasor_v: np.ndarray
    coherent_rf_phasor_v: np.ndarray
    echo_frequency_hz: np.ndarray
    beat_frequency_hz: np.ndarray
    doppler_frequency_hz: np.ndarray
    hardware_phase_rad: np.ndarray
    differential_delay_s: np.ndarray
    rx_delay_s: float
    lo_delay_s: float
    voltage_conversion: float
    sum_to_difference_ratio: float
    q_lo_phase_rad: float | None
    gain_error: float | None
    leakage_names: tuple
    feedthrough_names: tuple
    leakage_difference_v: np.ndarray | None
    leakage_complex_difference_v: np.ndarray | None
    feedthrough_v: np.ndarray | None
    targets_difference_v: np.ndarray | None
    noise_mode: str | None
    noise_seed: int | None
    noise_contributions: tuple
    noise_status: str
    noise_converted_evaluated: bool | None
    noise_sum_evaluated: bool | None
    noise_expected_status: str
    noise_expected_difference_variance_v2: np.ndarray | None
    noise_expected_sum_variance_v2: np.ndarray | None
    noise_expected_iq_covariance_v2: float | None
    noise_sample_variance_v2: np.ndarray | None
    total_output_evaluated: bool
    total_output_note: str
    uncertain: np.ndarray
    domain_defined_all: np.ndarray
    out_of_domain_any: np.ndarray
    oscillating_indices: tuple
    bound_status: str
    echo_frequency_error_status: str
    seam_calls: int
    units: MappingProxyType = field(default_factory=lambda: MappingProxyType(dict(UNITS)))
    kinds: MappingProxyType = field(default_factory=lambda: MappingProxyType(dict(KINDS)))
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    provenance: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))
    label: str = LABEL
    scope: str = SCOPE
    role: str = RESULT_ROLE
    # ---- PB2: the E3b per-target bounds of the scene at rf_instant_s (appended with defaults: signatures stay compatible)
    delay_error_bound_s: np.ndarray | None = None
    phase_lag_error_bound_rad: np.ndarray | None = None
    delay_error_bound_status: tuple = ()
    phase_lag_error_bound_status: tuple = ()
    scene_error_bound_status: str = ""
    exposed_bounds_note: str = EXPOSED_BOUNDS_NOTE

    def channels(self) -> IFChannels:
        """The signal-only view (no scene, no ground truth) of the selected channels (noise included if configured)."""
        return IFChannels(t_s=self.t_s, architecture=self.architecture, output=self.output,
                          noise_included=bool(self.noise_contributions), if_v=self.if_v, i_v=self.i_v, q_v=self.q_v,
                          z_v=self.z_v, magnitude_v=self.magnitude_v, phase_rad=self.phase_rad)

    def trajectory(self) -> "MixerTrajectory":
        """Arrays a notebook needs to draw I(t), Q(t), z(t) and the real channel (arrays only, no plotting code); see MixerTrajectory."""
        iq = self.architecture == "iq"
        gamma = self.config.iq.dc_offset_i_v if iq else 0.0
        kappa = self.config.iq.dc_offset_q_v if iq else 0.0
        real_eq = np.array(self.z_v.real, copy=True) if iq else self.if_v
        real_sig = (np.array(self.z_signal_v.real, copy=True) if iq else self.if_signal_v)
        return MixerTrajectory(
            t_s=self.t_s, rf_instant_s=self.rf_instant_s, architecture=self.architecture, output=self.output,
            noise_included=bool(self.noise_contributions),
            real_equivalent_v=_ro(real_eq), real_equivalent_signal_v=_ro(real_sig),
            i_v=self.i_v, q_v=self.q_v, z_v=self.z_v, magnitude_v=self.magnitude_v, phase_rad=self.phase_rad,
            i_signal_v=self.i_signal_v, q_signal_v=self.q_signal_v, z_signal_v=self.z_signal_v,
            target_complex_difference_v=self.target_complex_difference_v, target_difference_v=self.target_difference_v,
            beat_frequency_hz=self.beat_frequency_hz, doppler_frequency_hz=self.doppler_frequency_hz,
            dc_offset_i_v=float(gamma), dc_offset_q_v=float(kappa), uncertain=self.uncertain)


# ======================================================================================================== noise engine
def _uniform_grid(t):
    """(t0, dt, n) of a uniform grid, or ExtMixerRefusal('t_s'). Tolerance 8 eps (|t0| + n dt): the rounding of an arange /
    linspace grid (<= 2 roundings of magnitude eps |t_k| per instant) plus the rounding of dt (relative eps over n steps)."""
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < rtn.MIN_SAMPLES or t.size % 2 or not np.all(np.isfinite(t)):
        raise ExtMixerRefusal("t_s", "noise realizations need a 1-D finite uniform grid of an even number (>= 16) of instants "
                                     f"(got shape {t.shape})")
    n = t.size
    dt = (t[-1] - t[0]) / (n - 1)
    tol = 8.0 * EPS * (abs(t[0]) + n * abs(dt))
    if not dt > 0.0 or np.max(np.abs(t - (t[0] + np.arange(n) * dt))) > tol:
        raise ExtMixerRefusal("t_s", "the instants are not a uniform increasing grid (E4 realizations are defined on one)")
    return float(t[0]), float(dt), n


def _lo_phase(scene, t, lo_delay, theta):
    """psi(t) = phi_TX(t - tau_lo) + theta [rad]: the accepted Stage 2 generator phase of the scene's transmit chain."""
    T = scene.build_chain().transmitter
    return np.asarray(T.phase(np.asarray(t, dtype=float) - lo_delay, **scene.generator_kwargs()), dtype=float) + theta


def _mix_analytic(n_a, psi, g, rho, gain):
    """(difference, sum) of the analytic RF noise through a branch of LO phase psi (module docstring, EXACT relation)."""
    return gain * g * np.real(n_a * np.exp(-1j * psi)), gain * rho * g * np.real(n_a * np.exp(1j * psi))


def _envelope_args(scene, t, f_ref, lo_delay, theta_i, theta_q):
    """Phase arg(t) = 2 pi f_ref t - psi(t) of the envelope difference component, psi = phi_TX(t - tau_lo) + theta, for a CW
    carrier, WITHOUT subtracting two absolute RF phases (project rule): with phi_TX(t) = 2 pi f0 t + phi_c (the definition
    of the accepted CW generator, CHECKED here on the grid) and the accepted fixed-delay phase psi_D = phi(t) - phi(t - D)
    (mixer_delay.fixed_delay_phase, repetition-local),
        arg = 2 pi (f_ref - f0) t - phi_c + psi_{tau_lo}(t) - theta.
    Returns (arg_I, arg_Q or None)."""
    w = scene.waveform
    t = np.asarray(t, dtype=float)
    T = scene.build_chain().transmitter
    kw = scene.generator_kwargs()
    phi_c = float(np.asarray(T.phase(np.zeros(1), **kw))[0])
    ph = np.asarray(T.phase(t, **kw), dtype=float)
    lin = TWO_PI * float(w.f0) * t + phi_c
    if not np.all(np.abs(ph - lin) <= 16.0 * EPS * (np.abs(lin) + abs(phi_c) + 1.0)):
        raise ExtMixerRefusal("waveform", "the CW generator phase is not 2 pi f0 t + const on this grid: the envelope path "
                                          "relies on it")
    psi_lo = np.asarray(md.fixed_delay_phase(scene.stage3_config(), lo_delay, t).psi_rad, dtype=float)
    base = TWO_PI * (f_ref - float(w.f0)) * t - phi_c + psi_lo
    return base - theta_i, (None if theta_q is None else base - theta_q)


def _mix_envelope(z, arg, g, gain):
    """Difference component k g Re{z e^{j arg}} of the envelope noise z (module docstring)."""
    return gain * g * np.real(z * np.exp(1j * arg))


def _sources(cfg: ExtendedMixerConfig, r4: s4.Stage4Result):
    nz = cfg.noise
    out = []
    if nz.stage4_budget:
        out.append(rtn.source_from_stage4(r4, "receiver_output", passband_center_hz=nz.stage4_passband_center_hz))
    chain = cfg.chain if cfg.chain is not None else rc.ReceiverChainConfig()
    for d in nz.declared:
        out.append(rtn.source_from_rf_spectrum(d.spectrum, source_id=d.source_id, physical_source=d.physical_source,
                                               insertion_point=d.insertion_point, chain=chain))
    return out


def _spec_from_psd(psd) -> mn.RFNoiseSpectrum:
    return mn.RFNoiseSpectrum(density_w_hz=psd.density_v2_hz / psd.impedance_ohm, f_low_hz=psd.f_low_hz,
                              f_high_hz=psd.f_high_hz, impedance_ohm=psd.impedance_ohm)


def _expected(cfg, R_RF, reals, f0):
    """Stage 5.5 EXPECTED variances (model_prediction) of the noise channels in the difference region [0, f0] and the sum
    region [f0, f0 + f_high], summed over the independent sources, plus the additive part. NaN = NOT_EVALUATED (swept LO,
    Stage 5.5 record 6; the reason is returned). Returns (difference variances, sum variances, I/Q covariance or None,
    reason)."""
    nz = cfg.noise
    w = cfg.scene.waveform
    iq = cfg.iq
    nb = 1 if iq is None else 2
    diff, summ, cov = np.zeros(nb), np.zeros(nb), 0.0
    status = []
    f0b = f0 if isinstance(w, wf.CWWaveform) else 1.0                  # bands of a swept LO are never evaluated by 5.5
    for r in reals:
        spec = _spec_from_psd(r.psd)
        ncfg = mn.MixerNoiseConfig(rf_noise=spec)
        bands_d, bands_s = ((0.0, f0b),), ((f0b, f0b + spec.f_high_hz),)
        if iq is None:
            rd = mn.mixer_noise_real(cfg.mixer, w, R_RF, ncfg, (), bands_d)
            rs = mn.mixer_noise_real(cfg.mixer, w, R_RF, ncfg, (), bands_s)
            vd, vs = np.array([rd.band_variance_v2[0]]), np.array([rs.band_variance_v2[0]])
            cv = 0.0
        else:
            rd = mn.mixer_noise_iq(cfg.mixer, iq, w, R_RF, ncfg, (), bands_d)
            rs = mn.mixer_noise_iq(cfg.mixer, iq, w, R_RF, ncfg, (), bands_s)
            vd = np.array([rd.band_variance_i_v2[0], rd.band_variance_q_v2[0]])
            vs = np.array([rs.band_variance_i_v2[0], rs.band_variance_q_v2[0]])
            cv = float(rd.band_covariance_iq_v2[0])
        if not rd.converted_evaluated:
            status.append(rd.converted_reason)
        diff, summ, cov = diff + vd, summ + vs, cov + cv
    if nz.has_additive:
        eI, eQ = nz.additive_density_v2_hz, nz.additive_density_q_v2_hz
        ncfg = mn.MixerNoiseConfig(additive_density_v2_hz=eI, additive_density_q_v2_hz=eQ, additive_band_hz=nz.additive_band_hz,
                                   additive_iq_correlation=nz.additive_iq_correlation)
        band = ((0.0, nz.additive_band_hz),)
        if iq is None:
            ra = mn.mixer_noise_real(cfg.mixer, w, R_RF, ncfg, (), band)
            diff = diff + np.array([ra.band_variance_v2[0]])
        else:
            ra = mn.mixer_noise_iq(cfg.mixer, iq, w, R_RF, ncfg, (), band)
            diff = diff + np.array([ra.band_variance_i_v2[0], ra.band_variance_q_v2[0]])
            cov += float(ra.band_covariance_iq_v2[0])
    return diff, summ, (cov if iq is not None else None), "; ".join(sorted(set(status)))


def _additive(cfg, fs, n, t0, seed, R_IF):
    """Additive mixer noise (5.5): E4 band-limited real draws from their own physical-source streams; Q correlated with I by
    Q = c sqrt(eQ2/eI2) X_I + sqrt(1 - c^2) X_Q' (zero-lag correlation c, PSDs eI2 and eQ2 exactly)."""
    nz = cfg.noise
    eI2 = nz.additive_density_v2_hz
    eQ2 = eI2 if nz.additive_density_q_v2_hz is None else nz.additive_density_q_v2_hz
    df = fs / n
    fadd = nz.additive_band_hz

    def draw(e2, phys):
        return rtn.realize_rf_noise(rtn.FlatBandNoisePSD(e2, 0.5 * df, fadd, R_IF), fs, n, seed, t0_s=t0, stream=rtn.stream_key(phys))

    ri = draw(eI2, ADDITIVE_I) if eI2 > 0.0 else None
    xi = np.zeros(n) if ri is None else ri.samples_v
    if cfg.iq is None:
        return [NoiseContribution(ADDITIVE_I, ADDITIVE_I, "additive_if", ri, _ro(xi), None, None, None,
                                  "additive mixer noise realized (E4 real band [df/2, f_add]; DC bin empty)")]
    rq = draw(eQ2, ADDITIVE_Q) if eQ2 > 0.0 else None
    c = nz.additive_iq_correlation
    xq = np.zeros(n)
    if rq is not None:
        xq = rq.samples_v
        if c != 0.0 and eI2 > 0.0:
            xq = c * math.sqrt(eQ2 / eI2) * xi + math.sqrt(1.0 - c * c) * xq
    return [NoiseContribution(ADDITIVE_I, ADDITIVE_I, "additive_if", ri, _ro(xi), _ro(xq), None, None,
                              "additive mixer noise realized (I from stream mixer_additive_i, Q correlated by c)",
                              extra_realizations=(rq,))]


def _noise_block(cfg: ExtendedMixerConfig, T, r4, t):
    """Realize and mix the noise. Returns (contributions, status, sum_evaluated, converted_evaluated, expected tuple)."""
    nz = cfg.noise
    scene = cfg.scene
    w = scene.waveform
    t0, dt, n = _uniform_grid(t)
    fs = 1.0 / dt
    iq = cfg.iq is not None
    if iq:
        g, rho = T.i_branch.voltage_conversion, T.i_branch.sum_to_difference_ratio
        th_i, th_q, k = cfg.mixer.lo_phase_rad, T.q_lo_phase_rad, 1.0 + T.gain_error
        R_IF, R_RF = T.i_branch.if_impedance_ohm, T.i_branch.rf_impedance_ohm
    else:
        g, rho = T.voltage_conversion, T.sum_to_difference_ratio
        th_i, th_q, k = cfg.mixer.lo_phase_rad, None, 1.0
        R_IF, R_RF = T.if_impedance_ohm, T.rf_impedance_ohm
    lo = cfg.delays.lo_delay_s
    contribs, reals = [], ()
    sum_ok = None
    f0 = float(w.f0) if isinstance(w, wf.CWWaveform) else float("nan")
    if nz.has_rf:
        reg = rtn.NoiseRegistry(stage4=r4, allow_unrealized_stage4_noise=nz.allow_unrealized_stage4_noise)
        for s in _sources(cfg, r4):
            reg.add(s)
        for s in reg.sources:                                   # one source of truth for the RF impedance (5.5 record 10.4)
            p, _, _ = s.propagation("receiver_output")
            if p.impedance_ohm != R_RF:
                raise ExtMixerRefusal("spectrum", f"source {s.source_id!r} has impedance {p.impedance_ohm} ohm at the receiver "
                                                  f"output but the mixer RF port is R_M = {R_RF} ohm")
        if nz.mode == "rf":
            psi_i = _lo_phase(scene, t, lo, th_i)
            psi_q = _lo_phase(scene, t, lo, th_q) if iq else None
            reals = reg.realize_rf(fs, n, nz.seed, plane="receiver_output", t0_s=t0)
            f_hi = max(r.psd.f_high_hz for r in reals)
            try:
                wf.sampling_guard(t, None, f_hi + float(w.f_max), True)
                sum_ok = True
            except ValueError:
                sum_ok = False
            for r in reals:
                na = _sig.hilbert(r.samples_v)
                di, si = _mix_analytic(na, psi_i, g, rho, 1.0)
                dq = sq = None
                if iq:
                    dq, sq = _mix_analytic(na, psi_q, g, rho, k)
                st = "RF-rate realization mixed: difference and sum components" if sum_ok else (
                    "RF-rate realization mixed: difference component; the instants do not resolve the sum region "
                    "(accepted sampling_guard): sum NOT evaluated")
                contribs.append(NoiseContribution(r.source_ids[0], r.physical_sources[0], "rf_converted", r, _ro(di),
                                                  None if dq is None else _ro(dq), _ro(si) if sum_ok else None,
                                                  _ro(sq) if (sum_ok and sq is not None) else None, st))
        else:
            f_ref = f0 if nz.f_ref_hz is None else float(nz.f_ref_hz)
            arg_i, arg_q = _envelope_args(scene, t, f_ref, lo, th_i, th_q if iq else None)
            reals = reg.realize_envelope(fs, n, nz.seed, f_ref_hz=f_ref, plane="receiver_output", t0_s=t0)
            for r in reals:
                lo_f, hi_f = r.psd.f_low_hz - f0, r.psd.f_high_hz - f0
                if max(abs(lo_f), abs(hi_f)) >= fs / 2.0 - r.df_hz / 2.0:
                    raise ExtMixerRefusal("fs_hz", f"the difference band [{lo_f:g}, {hi_f:g}] Hz about the CW LO does not fit "
                                                   f"in +-fs/2 = {fs / 2:g} Hz: the IF noise would alias")
                di = _mix_envelope(r.samples_envelope_v, arg_i, g, 1.0)
                dq = _mix_envelope(r.samples_envelope_v, arg_q, g, k) if iq else None
                contribs.append(NoiseContribution(
                    r.source_ids[0], r.physical_sources[0], "rf_converted", r, _ro(di), None if dq is None else _ro(dq), None, None,
                    "envelope realization mixed: difference component only; the sum component is NOT_EVALUATED at the "
                    "envelope rate"))
            sum_ok = False
    if nz.has_additive:
        contribs.extend(_additive(cfg, fs, n, t0, nz.seed, R_IF))
    expected = _expected(cfg, R_RF, reals, f0)
    conv_eval = bool(not expected[3]) if nz.has_rf else None
    return contribs, sum_ok, conv_eval, expected


# ======================================================================================================== simulation
def _channel_arrays(sig, arch, output):
    """Noise-free selected channels from the accepted result: (if, i, q)."""
    if arch == "real":
        return np.asarray(sig.difference_v if output == "difference" else sig.total_v), None, None
    if output == "difference":
        z = np.asarray(sig.complex_difference_v)
        return None, np.array(z.real), np.array(z.imag)
    return None, np.asarray(sig.i_total_v), np.asarray(sig.q_total_v)


def simulate(config: ExtendedMixerConfig, t, *, exclude_uncertain: bool = True, total_output_strict: bool = True
             ) -> ExtendedMixerResult:
    """Evaluate the extended mixer at the mixer instants t [s] (module docstring). Signal: the accepted
    mixer_leakage.mix_real_leakage / mix_iq_leakage on the E3b scene. Noise: E4 realizations (uniform t grid required).
    Refusals: ExtMixerRefusal with `.parameter` (E4 / E3b refusals propagate with their own `.parameter`)."""
    _need(config, ExtendedMixerConfig, "config")
    c = config
    arch = c.architecture
    t = np.asarray(t, dtype=float)
    bridge = _bridge_stage3(c.scene)
    s4c = s4.Stage4Config(stage3=bridge, antenna=c.antenna, noise=c.stage4_noise, tx_aperture_size_m=c.tx_aperture_size_m,
                          tx_aperture_size_source=c.tx_aperture_size_source,
                          **({} if c.chain is None else {"chain": c.chain}))
    kw = dict(exclude_uncertain=exclude_uncertain, total_output_strict=total_output_strict)
    with _scene_seam() as st:
        if arch == "real":
            sig = _named(ml.mix_real_leakage, s4c, t, c.mixer, c.delays, c.leakage, **kw)
        else:
            sig = _named(ml.mix_iq_leakage, s4c, t, c.mixer, c.iq, c.delays, c.leakage, **kw)
        calls = int(st["calls"])
        s3_used = sig.targets.stage4.stage3
        ent = st["scenes"].get(id(s3_used))
        scene_result = ent[1] if (ent is not None and ent[0] is s3_used) else None
    if scene_result is None:                                # internal consistency: the Stage 3 result of the mixed Stage 4 comes from the seam
        raise ExtMixerRefusal("mixing", "internal: the Stage 3 result of the mixed Stage 4 was not produced by the scene seam")
    sig = _repair(sig, c.scene)
    T = sig.targets
    r4 = T.stage4
    ev = bool(sig.total_output_evaluated)
    if c.output == "total" and not ev:
        raise ExtMixerRefusal("output", "the complete unfiltered output is not evaluated: the instants do not resolve the sum "
                                        f"term ({sig.total_output_note}); use output='difference' or a denser grid")
    f_sig, i_sig, q_sig = _channel_arrays(sig, arch, c.output)

    contribs, sum_ok, conv_eval, expected = (), None, None, (None, None, None, "")
    if c.noise is not None:
        contribs, sum_ok, conv_eval, expected = _noise_block(c, T, r4, t)
        if c.output == "total" and any(x.kind == "rf_converted" for x in contribs) and not sum_ok:
            raise ExtMixerRefusal("output", "the noise sum component is not evaluated (envelope rate, or the instants do not "
                                            "resolve the sum region): the complete output with noise needs mode='rf' on a "
                                            "dense grid")
    # ---- add the noise to the selected channel
    def total_noise(branch):
        parts = []
        for x in contribs:
            d = x.difference_i_v if branch == "i" else x.difference_q_v
            if d is not None:
                parts.append(d)
            if c.output == "total":
                s = x.sum_i_v if branch == "i" else x.sum_q_v
                if s is not None:
                    parts.append(s)
        if not parts:
            return None
        out = np.zeros(t.shape)
        for p in parts:
            out = out + p
        return out

    if_noise = i_noise = q_noise = z_noise = None
    if contribs:
        if arch == "real":
            if_noise = total_noise("i")
        else:
            i_noise, q_noise = total_noise("i"), total_noise("q")
            if q_noise is None:
                q_noise = np.zeros(t.shape)
            if i_noise is None:
                i_noise = np.zeros(t.shape)
            z_noise = i_noise + 1j * q_noise
    if arch == "real":
        if_tot = f_sig if if_noise is None else f_sig + if_noise
        i_tot = q_tot = z_tot = mag = ph = None
        z_sig = None
    else:
        i_tot = i_sig if i_noise is None else i_sig + i_noise
        q_tot = q_sig if q_noise is None else q_sig + q_noise
        z_tot = np.empty(i_tot.shape, dtype=complex)
        z_tot.real, z_tot.imag = i_tot, q_tot
        z_sig = np.empty(i_sig.shape, dtype=complex)
        z_sig.real, z_sig.imag = i_sig, q_sig
        mag, ph = np.abs(z_tot), np.angle(z_tot)
        if_tot = None
    # ---- intermediates from the accepted objects
    if arch == "real":
        tdv = np.asarray(T.target_difference_v)
        ti = tq = tz = None
        ref = T.zero_delay_reference
        hw, dd, dop, beat = T.hardware_phase_rad, T.differential_delay_s, T.doppler_frequency_hz, T.beat_frequency_hz
        g, rho, thq, eps = T.voltage_conversion, T.sum_to_difference_ratio, None, None
        leak_d, leak_z, feed = sig.leakage_difference_v, None, sig.feedthrough_v
        tgt_diff = np.asarray(T.difference_v)
    else:
        tdv = None
        tz = np.asarray(T.target_desired_component_v) + np.asarray(T.target_image_component_v)
        ti, tq = np.array(tz.real), np.array(tz.imag)
        ref = T.i_branch.zero_delay_reference
        hw, dd, dop, beat = (T.i_branch.hardware_phase_rad, T.i_branch.differential_delay_s,
                             T.i_branch.doppler_frequency_hz, T.target_desired_frequency_hz)
        g, rho, thq, eps = T.voltage_conversion, T.i_branch.sum_to_difference_ratio, T.q_lo_phase_rad, T.gain_error
        leak_d, leak_z, feed = None, sig.leakage_complex_difference_v, sig.feedthrough_i_v
        tgt_diff = np.asarray(T.complex_difference_v)
    if contribs:
        sv = []
        for arr in ((if_noise,) if arch == "real" else (i_noise, q_noise)):
            sv.append(float(np.mean(arr * arr)))
        samp = _ro(np.array(sv))
    else:
        samp = None
    scene_unc = np.asarray(sig.uncertain)
    osc = c.scene.oscillating_indices
    bstat = ("numerical bounds NaN: the scene has an oscillating target (E3b, NOT_EVALUATED)" if osc else
             "numerical bounds are the accepted Stage 3.5 / 4 / 5 ones (static / constant-velocity scene)")
    noise_status = "no noise block" if c.noise is None else "; ".join(sorted({x.status for x in contribs}))
    exp_d = None if c.noise is None else _ro(expected[0])
    exp_s = None
    if c.noise is not None and c.noise.has_rf:
        exp_s = _ro(expected[1] if sum_ok else np.full_like(expected[1], np.nan))
    # ---- PB2: the E3b bounds of the scene (same arrays the Stage 3 / 4 blocks were fed with), statuses restated, nothing derived here
    dstat = tuple(DELAY_BOUND_OSCILLATION if j in osc else DELAY_BOUND_STANDARD for j in range(len(c.scene.targets)))
    return ExtendedMixerResult(
        config=c, architecture=arch, signal=sig, targets=T, stage4=r4, t_s=_ro(t), rf_instant_s=_ro(
            T.rf_instant_s if arch == "real" else T.i_branch.rf_instant_s), output=c.output,
        channel_note=("difference-band channel: targets + leakage difference terms" + (" + configured I/Q offsets" if arch == "iq" else "")
                      + "; sum terms and RF-scale feedthrough excluded") if c.output == "difference" else (
            "complete unfiltered output: difference + sum + feedthrough" + ("" if total_output_strict else " (UNGUARDED)")),
        if_signal_v=None if f_sig is None else _ro(f_sig), i_signal_v=None if i_sig is None else _ro(i_sig),
        q_signal_v=None if q_sig is None else _ro(q_sig), z_signal_v=None if z_sig is None else _ro(z_sig),
        if_noise_v=None if if_noise is None else _ro(if_noise), i_noise_v=None if i_noise is None else _ro(i_noise),
        q_noise_v=None if q_noise is None else _ro(q_noise), z_noise_v=None if z_noise is None else _ro(z_noise),
        if_v=None if if_tot is None else _ro(if_tot), i_v=None if i_tot is None else _ro(i_tot),
        q_v=None if q_tot is None else _ro(q_tot), z_v=None if z_tot is None else _ro(z_tot),
        magnitude_v=None if mag is None else _ro(mag), phase_rad=None if ph is None else _ro(ph),
        target_difference_v=None if tdv is None else _ro(tdv), target_i_difference_v=None if ti is None else _ro(ti),
        target_q_difference_v=None if tq is None else _ro(tq), target_complex_difference_v=None if tz is None else _ro(tz),
        target_rf_phasor_v=_ro(ref.target_rf_phasor_v), coherent_rf_phasor_v=_ro(r4.output_voltage_phasor_v),
        echo_frequency_hz=_ro(r4.echo_frequency_hz), beat_frequency_hz=_ro(beat), doppler_frequency_hz=_ro(dop),
        hardware_phase_rad=_ro(hw), differential_delay_s=_ro(dd), rx_delay_s=c.delays.rx_delay_s,
        lo_delay_s=c.delays.lo_delay_s, voltage_conversion=g, sum_to_difference_ratio=rho, q_lo_phase_rad=thq, gain_error=eps,
        leakage_names=tuple(sig.leakage_names), feedthrough_names=tuple(sig.feedthrough_names),
        leakage_difference_v=None if leak_d is None else _ro(leak_d),
        leakage_complex_difference_v=None if leak_z is None else _ro(leak_z), feedthrough_v=None if feed is None else _ro(feed),
        targets_difference_v=_ro(tgt_diff), noise_mode=None if c.noise is None else c.noise.mode,
        noise_seed=None if c.noise is None else c.noise.seed, noise_contributions=tuple(contribs), noise_status=noise_status,
        noise_converted_evaluated=conv_eval, noise_sum_evaluated=sum_ok,
        noise_expected_status=(("Stage 5.5 expected values" if not expected[3] else "NOT_EVALUATED by Stage 5.5: " + expected[3])
                               if c.noise is not None else "no noise block"),
        noise_expected_difference_variance_v2=exp_d,
        noise_expected_sum_variance_v2=exp_s, noise_expected_iq_covariance_v2=expected[2], noise_sample_variance_v2=samp,
        total_output_evaluated=ev, total_output_note=sig.total_output_note, uncertain=_ro(scene_unc),
        domain_defined_all=_ro(sig.domain_defined_all), out_of_domain_any=_ro(sig.out_of_domain_any),
        oscillating_indices=osc, bound_status=bstat,
        echo_frequency_error_status=(getattr(ms, "ECHO_FREQUENCY_ERROR_NOT_EVALUATED", "NOT_EVALUATED on the oscillating rows")
                                     if osc else getattr(ms, "ECHO_FREQUENCY_ERROR_DERIVED", "DERIVED (Stage 4.1)")),
        seam_calls=calls, provenance=MappingProxyType(dict(pv.describe())),
        delay_error_bound_s=_ro(scene_result.delay_error_bound_s),
        phase_lag_error_bound_rad=_ro(scene_result.phase_lag_error_bound_rad),
        delay_error_bound_status=dstat, phase_lag_error_bound_status=tuple(scene_result.bound_status),
        scene_error_bound_status=str(scene_result.error_bound_status))


# ======================================================================================================== lab helper
def laboratory_extended_config(case: mt.LaboratoryOscillationCase | None = None, *, antenna: rx.ReceiveAntennaConfig | None = None,
                               mixer: mx.MixerConfig | None = None, extra_targets=(), tx_config=None, antenna_config=None,
                               A_in: float = 1.0, phase_model=None, phi0: float = 0.0, **kw) -> ExtendedMixerConfig:
    """Extended mixer of the researcher's laboratory oscillation (f_m = 0.2 Hz, period 5 s; every other value an EXAMPLE) on its
    CW carrier. Defaults (EXAMPLES, ASSUMED): receive antenna 10x gain at the carrier, example -6 dB conversion-gain mixer.
    Other keywords go to ExtendedMixerConfig (iq, delays, leakage, noise, stage4_noise, chain, output, ...)."""
    scene = ms.laboratory_scene_config(case, extra_targets=extra_targets, tx_config=tx_config, antenna_config=antenna_config,
                                       A_in=A_in, phase_model=phase_model, phi0=phi0)
    f0 = float(scene.waveform.f0)
    ant = rx.ReceiveAntennaConfig(gain=10.0, f_ref_hz=f0) if antenna is None else antenna
    mix = mx.example_conversion_gain_mixer() if mixer is None else mixer
    return ExtendedMixerConfig(scene=scene, antenna=ant, mixer=mix, **kw)
