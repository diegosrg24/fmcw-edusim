"""Extension E6 -- IF CHAIN EXTENSIONS: impulse responses, propagation of the E5 outputs (moving and oscillating targets, real and
I/Q branches, CW / sawtooth / triangle / SFCW), the analog anti-alias analysis of those scenes, signals and spectra before / after
the chain, theoretical vs signal-estimated beats and the data of time-frequency representations. SYNTHETIC.

Record: build_ext/E6/IMPLEMENTATION_NOTES.md (reuse map, hypotheses, limits), DECISIONS_PENDING.md.

REUSE (no second physics): the filters and the chain are the accepted 6.1 designs (`if_filter`) and `if_cascade.IFChain`; the
realization is `if_cascade.combined_state_space`; every propagated output is the accepted `if_iq.propagate_chain` (exact
first-order-hold maps, certified per-section norms); the declared input bounds of constant-velocity scenes are the accepted 6.2a
catalogue (`if_chain.constituents` / `transition_set`) read through the accepted 6.2b / 6.3 cell helpers; the alias analysis uses the
accepted `if_aaf` constructors; spectra, tone fits and windows are the accepted Stage 8 `dsp_spectrum`, `dsp_tone`, `dsp_record`,
`dsp_window`; the Jacobi-Anger prediction is the accepted `if_motion.cw_harmonic_prediction`. This module adds: the impulse response
object (with the Dirac term of a high-pass kept explicit), the DERIVED input bounds of an OSCILLATING CW echo, the composition of the
E5 result with the generic propagator, the SFCW dwell records of a multi-section chain, the SCENE components of the alias analysis
for moving / oscillating / SFCW scenes, and the signal-only views.

WHAT EACH STATEMENT IS.
  EXACT relation       h(t) = D delta(t) + h_sp(t) 1(t), h_sp = sum_k r_k e^{p_k t} = C e^{A t} B (6.1 / 6.2a representation);
                       H(0) = D + int h_sp; the group delay of a low-pass at 0 is the centroid int t h / int h; the filtered output
                       of the linear chain is the sum of the filtered signal and the filtered noise (linearity).
  MODEL approximation  the oscillating echo amplitude a(t) = a_ref (R_ref / R(t_r))^2 (E3b: Stage 3.2 range equation at the range
                       of reflection, zeroth order in v / c; VERIFIED on the record before it is used, never assumed silently).
  NUMERICAL            exact FOH discretization of propagate_chain (the filtered output is the response to the piecewise-linear
  DISCRETIZATION       interpolant of the input samples; the interpolation error is bounded only where the declared curvature is
                       DERIVED), matrix exponentials, the Stage 8 FFT / tone fit.
  EDUCATIONAL          ideal cascade without loading (PROJECT ASSUMPTION D-3), point targets, one carrier, radar at rest; every
  SIMPLIFICATION       chain, gain, offset and noise value is an EXAMPLE; laboratory values are UNKNOWN.

BOUND BASIS (stated in every propagated result, never extended silently):
  DERIVED              static / constant-velocity scenes whose input-sample error bound is finite: the declared input bounds are the
                       6.2a configuration closed forms (the same derivation as the accepted 6.2b / 6.3 routes); the output bound is
                       that of propagate_chain (certified per-section enclosures + proven chain inequalities; floating-point
                       evaluation not enclosed).
  DERIVED_CONDITIONAL  a scene with an OSCILLATING target (CW): the sup / Lipschitz / curvature of that echo are DERIVED here (closed
                       forms of the retarded-time model, section 2.3 of the notes) and the other terms as above, BUT the numerical
                       error of the input samples is NOT_EVALUATED by E3b (NaN): the output bound EXCLUDES that term (input_error_bound_v
                       is the caller's value, default 0) and holds only under the E3b amplitude model.
  NOT_CERTIFIED        the filtered noise realization: no closed-form input bound exists; the record is filtered through the same chain
                       with ESTIMATED declared inputs (taken from the samples themselves) and NO error bound is reported (NaN).
  NOT_EVALUATED        anything else.
  (PB1) an oscillating target on a sawtooth / triangle / SFCW waveform is propagated only with the explicit opt-in
                       `oscillating_swept='derived'`: DERIVED_CONDITIONAL as for CW (derived rows in `ext_if_swept`); default: REFUSED.

INFERENCE CONDITIONS (stated, not enforced): frequency resolution 1 / T_obs; several periods of the motion for amplitude / frequency
fits; slow-time phase increment below pi, |v|max T_s < lambda / 4, before any unwrapping.

ESTIMATOR RULE. The estimators of this module (`estimate_beat`, `signal_spectra`, `tf_data`'s signal part) consume ONLY the
signal-only `FilteredChannels` view (analog samples after the chain: no scene, no trajectory, no ground truth). Theoretical values
(`theoretical_beats`, `oscillation_lines`) are separate objects used only for comparison, AFTER the estimate.
NOISE IN THE VIEW: `ExtendedIFResult.channels()` is the noise-free SIGNAL; `channels(noise=True)` is signal + the filtered E5 noise realization
(refused, never replaced, when none exists). The view, and every spectrum / estimate / time-frequency object made from it, carries `noise_included`
and `noise_omitted` (True: a carried realization is left out, the estimate is OPTIMISTIC) and a `noise_note`.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from types import MappingProxyType, SimpleNamespace

import numpy as np
from scipy.linalg import expm as _expm

from . import dsp_record as _rec
from . import dsp_spectrum as _spec
from . import dsp_tone as _tone
from . import dsp_window as _win
from . import ext_mixer as _em
from . import if_aaf as _aaf
from . import if_cascade as _cas
from . import if_chain as _ic
from . import if_filter as _f
from . import if_iq as _iq
from . import if_motion as _mo
from . import motion_scene as _ms
from . import motion_target as _mt
from . import provenance as _pv
from . import stage4 as _s4
from . import stage5 as _s5
from . import stage6 as _st6
from . import waveform as _wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
LABEL = "SYNTHETIC"
METHODS = ("auto", "residue", "state_space")
BOUND_STATUSES = ("DERIVED", "DERIVED_CONDITIONAL", "NOT_CERTIFIED", "NOT_EVALUATED")
NOISE_POLICIES = ("filter", "exclude")
TRANSITION_POLICIES = ("gap", "filter")
SETTLING_POLICIES = ("refuse", "flag")
INITIAL_STATES = ("rest", "periodic")
OSC_SWEPT_MODES = ("refuse", "derived")
SETTLING_NOTE_CONSTANT = ("DERIVED for an input equal to a constant level after window_start: |y - H(0) b| <= (|b| + U) int_tau^inf |h_sp| "
                          "(2 U tail(level_instant - window_start))")
SETTLING_NOTE_OSCILLATING = ("NOT_EVALUATED (NaN): the in-dwell level of an oscillating row is a Doppler-modulated phasor, not a constant; the "
                             "constant-level settling bound was not derived for a drifting input (the chain lag group delay x level' is not "
                             "a settling transient) and no drift-aware bound is derived here (PB1-D8)")
AMPLITUDE_MODEL_TOL = 1.0e-9       # POLICY: relative spread of a(t) R(t_r)^2 over the record above which the oscillating-row
#                                    derivation (a ~ R^-2) is REFUSED; the model value is exact to a few eps (E3b), 1e-9 is generous
SCOPE = ("IF chain extensions of the E5 outputs: impulse responses, propagation (moving / oscillating targets, real and I/Q, CW / "
         "sawtooth / triangle / SFCW) with stated bound basis, analog anti-alias analysis of those scenes, spectra before / after the "
         "chain, theoretical vs signal-estimated beats, time-frequency data; no ADC, no STFT (E8a), no detection, no clutter, no "
         "hardware claim")
VALIDITY_NOTE = ("SYNTHETIC composition of accepted blocks; every output keeps the kind, bound basis and masks of the block that "
                 "produced it (see bound_status / bound_terms); a theoretical value is NOT a measurement and an estimate is NOT a "
                 "bound; laboratory values UNKNOWN. " + _mt.INFERENCE_CONDITIONS)
SIGNAL_ROLE = ("SIGNAL (analog IF samples after the chain, not digitalized): no scene, no trajectory, no ground truth; estimators "
               "may consume it")
THEORY_ROLE = ("THEORY / SIMULATION side (derived from the scene configuration or the E5 per-target arrays): never an input of an "
               "estimator; use it for comparison AFTER the estimate")
NOISE_NOTE_SIGNAL_ONLY = ("noise-free SIGNAL ONLY (no noise realization in this view): an estimate made on it describes the signal alone "
                          "and is OPTIMISTIC for a noisy scene")
NOISE_NOTE_AVAILABLE = ("noise-free SIGNAL ONLY: the E5 result carried a noise realization, filtered by propagate(noise='filter'), that is "
                        "NOT in this view (request channels(noise=True)); an estimate made on it is OPTIMISTIC (noise-free)")
NOISE_NOTE_EXCLUDED = ("noise-free SIGNAL ONLY: the E5 result carried a noise realization that propagate(noise='exclude') did NOT filter; "
                       "an estimate made on it is OPTIMISTIC (noise-free)")
NOISE_NOTE_INCLUDED = ("signal + E5 noise realization (input = E5 if_v; output = signal output + filtered noise by linearity, "
                       "NOT_CERTIFIED: no bound); an estimate made on it includes the noise of this ONE realization")
CONVENTIONS = MappingProxyType({
    "signs": ("R(t) radar-target range, v = dR/dt > 0 receding; f_D = f_echo - f_TX = -2 v / lambda; the line of z = I + jQ sits at "
              "+f_b = f_echo - f_LO; a REAL channel shows |f_b| (sign not observable)"),
    "impulse": "h(t) = D delta(t) + h_sp(t) 1(t); h_sp (1/s) is the right limit at t = 0; D is returned explicitly, never folded into h_sp",
    "transfer": "H(j 2 pi f) = D + int_0^inf h_sp e^{-j 2 pi f t} dt; H(-f) = conj H(f) (real chain)",
    "time_axis": "the chain adds no shift to the time axis; its delay appears in the waveform (if_iq convention)",
    "dwell": "SFCW dwell window = LO dwell span [b + tau_lo, b' + tau_lo) minus the merged transition intervals, longest piece",
    "estimators": "signal-only inputs; theory separate (module docstring)",
})

UNITS = MappingProxyType({
    "t_s": "s", "h_sp_per_s": "1/s", "dirac_weight": "1", "dc_gain": "1", "integral_h_sp": "1", "first_moment_s": "s",
    "centroid_s": "s", "input_v": "V", "output_v": "V", "noise_output_v": "V", "total_output_v": "V",
    "output_error_bound_v": "V", "input_sup_v": "V", "input_lipschitz_v_per_s": "V/s", "curvature_v_per_s2": "V/s^2",
    "input_error_bound_v": "V", "freq_hz": "Hz", "amplitude": "V (peak)", "psd": "V^2/Hz", "beat_frequency_hz": "Hz",
    "fb_max_hz": "Hz", "f_hz": "Hz", "resolution_hz": "Hz (1 / T_obs)",
})
KINDS = MappingProxyType({
    "t_s": "coordinate", "h_sp_per_s": "deterministic_value", "dirac_weight": "parameter", "dc_gain": "deterministic_transfer",
    "output_v": "deterministic_value", "noise_output_v": "realization", "total_output_v": "realization",
    "output_error_bound_v": "bound (see bound_status)", "input_sup_v": "bound", "input_lipschitz_v_per_s": "bound",
    "curvature_v_per_s2": "bound", "input_error_bound_v": "bound", "beat_frequency_hz": "deterministic_value (THEORY)",
    "fb_max_hz": "bound", "f_hz": "estimate", "resolution_hz": "parameter",
})


class ExtIFRefusal(ValueError):
    """A combination this module does not support or an invalid parameter; `.parameter` names the offending parameter (same
    pattern as stage7.Stage7Refusal / ext_mixer.ExtMixerRefusal). Refusals of the accepted blocks propagate unchanged."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


# ------------------------------------------------------------------------------------------------------------ helpers
def _ro(a, dtype=None):
    a = np.array(a, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _real(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not math.isfinite(float(x)):
        raise ExtIFRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if positive and not v > 0.0:
        raise ExtIFRefusal(name, f"must be > 0, got {v!r}")
    if nonneg and v < 0.0:
        raise ExtIFRefusal(name, f"must be >= 0, got {v!r}")
    return v


def _times(t_s, name="t_s"):
    try:
        if np.iscomplexobj(np.asarray(t_s)):
            raise TypeError
        t = np.array(t_s, dtype=np.float64, copy=True)
    except (TypeError, ValueError):
        raise ExtIFRefusal(name, "must be a one-dimensional array of real instants") from None
    if t.ndim != 1 or t.shape[0] == 0 or not bool(np.all(np.isfinite(t))):
        raise ExtIFRefusal(name, "must be a non-empty, finite, one-dimensional real array")
    return t


def _as_chain(x, name):
    if isinstance(x, _cas.IFChain):
        return x
    if isinstance(x, _f.AnalogFilter):
        return _cas.IFChain(hpf=x) if x.kind == "highpass" else _cas.IFChain(lpf=x)
    raise ExtIFRefusal(name, "must be an if_cascade.IFChain or an if_filter.AnalogFilter")


def _need_result(result, name="result"):
    if not isinstance(result, _em.ExtendedMixerResult):
        raise ExtIFRefusal(name, "must be an ext_mixer.ExtendedMixerResult (the E5 output)")
    if result.output != "difference":
        raise ExtIFRefusal("output", "only the difference-band channel is filtered: the complete (sum + feedthrough) output of E5 "
                                     "has no declared input bounds here (its sum / RF-scale regions are not derived in E6)")
    return result


def _wkind(w):
    if isinstance(w, _wf.CWWaveform):
        return "cw"
    if isinstance(w, _wf.LinearFMWaveform):
        return str(w.cfg.waveform)
    if isinstance(w, _wf.SteppedFrequencyWaveform):
        return "sfcw"
    raise ExtIFRefusal("waveform", "outside CW, sawtooth, triangle and SFCW")


def _merge(intervals):
    out = []
    for a, z in sorted(intervals):
        if out and a <= out[-1][1]:
            if z > out[-1][1]:
                out[-1][1] = z
        else:
            out.append([a, z])
    return [(float(a), float(z)) for a, z in out]


def _named_aaf(fn, *args, **kwargs):
    """Call an accepted 6.5 (if_aaf) function; a ValueError WITHOUT a `.parameter` is re-raised as ExtIFRefusal('aaf', ...) (named
    parameter, original message kept, cause chained); anything that already names its parameter, and every other exception, propagates."""
    try:
        return fn(*args, **kwargs)
    except ExtIFRefusal:
        raise
    except ValueError as e:
        if getattr(e, "parameter", None) is not None:
            raise
        raise ExtIFRefusal("aaf", f"{getattr(fn, '__name__', 'if_aaf')}: {e}") from e


def _provenance():
    return MappingProxyType(dict(_pv.describe()))


# ====================================================================================================== (1) impulse response
@dataclass(frozen=True, eq=False)
class ImpulseResponse:
    """Impulse response h(t) = D delta(t) + h_sp(t) 1(t) of a 6.1 filter or an IFChain (mixer plane). SYNTHETIC.

    t_s: the requested instants (any order, any sign); h_sp_per_s (1/s): the STRICTLY PROPER part at t_s (0 for t < 0, the right
    limit at t = 0); dirac_weight: D, the weight of the delta at t = 0 (0 for a low-pass; H_LP(0) for a high-pass; G_v prod D_k for a
    chain), carried EXPLICITLY and never folded into h_sp. integral_h_sp = int_0^inf h_sp dt = H(0) - D and dc_gain = H(0) = D +
    integral_h_sp, first_moment_s = int_0^inf t h_sp dt: CLOSED FORMS of the representation (residues: -sum r/p and sum r/p^2; state
    space: -C A^-1 B and C A^-2 B). centroid_s = first_moment_s / dc_gain, the centre of gravity of the impulse response, equals the
    group delay at DC of a low-pass (EXACT: H'(0) = -j int t h dt); NaN when H(0) = 0 (AC-coupled chains: not defined).
    method: 'residue' (one filter: the 6.2a modal data H_sp(s) = sum r_k / (s - p_k)) or 'state_space' (C e^{At} B of the accepted
    realization, one matrix exponential per instant). EXACT relations evaluated in floating point; no bound is claimed."""
    t_s: np.ndarray
    h_sp_per_s: np.ndarray
    dirac_weight: float
    dc_gain: float
    integral_h_sp: float
    first_moment_s: float
    centroid_s: float
    method: str
    subject: str
    description: str
    normalization: str = ""
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = ("EXACT closed forms of the accepted representation; the Dirac term D is part of the impulse response and "
                          "must be used in every convolution (y = D u + h_sp * u); floating-point only, no certified bound")
    label: str = LABEL
    scope: str = SCOPE


def _state_space_of(subject):
    if isinstance(subject, _f.AnalogFilter):
        ss = _f.state_space(subject)
        return (np.asarray(ss.A, float), np.asarray(ss.B, float).reshape(-1), np.asarray(ss.C, float).reshape(-1), float(ss.D))
    ss = _cas.combined_state_space(subject, "mixer")
    return np.asarray(ss.A, float), np.asarray(ss.B, float).reshape(-1), np.asarray(ss.C, float).reshape(-1), float(ss.D)


def impulse_response(subject, t_s, *, method: str = "auto") -> ImpulseResponse:
    """Impulse response of a 6.1 AnalogFilter or an IFChain at the instants t_s (s). method 'auto' (a filter: 'residue', a chain:
    'state_space'), 'residue' (one filter only: the analytic residue sum Re sum r_k e^{p_k t} of if_chain.modes) or 'state_space'.
    The Dirac weight D is returned explicitly (high-pass, chain with an HPF). SYNTHETIC. Refusals (ExtIFRefusal): 'subject',
    'method', 't_s'."""
    t = _times(t_s)
    if isinstance(subject, _f.AnalogFilter):
        kind = "filter"
    elif isinstance(subject, _cas.IFChain):
        kind = "chain"
    else:
        raise ExtIFRefusal("subject", "must be an if_filter.AnalogFilter or an if_cascade.IFChain")
    if method not in METHODS:
        raise ExtIFRefusal("method", f"must be one of {METHODS}, got {method!r}")
    if method == "auto":
        method = "residue" if kind == "filter" else "state_space"
    if method == "residue" and kind != "filter":
        raise ExtIFRefusal("method", "the residue form is defined for ONE 6.1 filter; a chain (repeated poles across sections are "
                                     "possible) uses the state-space form")
    pos = t >= 0.0
    if method == "residue":
        m = _ic.modes(subject)
        r = np.asarray(m.residues, dtype=complex)
        p = np.asarray(m.poles, dtype=complex)
        D = float(m.D)
        tt = np.where(pos, t, 0.0)[:, None]
        with np.errstate(over="ignore", under="ignore"):
            h = np.real(np.sum(r[None, :] * np.exp(p[None, :] * tt), axis=1))
        integral = float(-np.real(np.sum(r / p)))
        moment = float(np.real(np.sum(r / p ** 2)))
        desc = (f"{subject.family} {subject.kind} order {subject.order} f_c {subject.fc_hz!r} Hz: residues / poles of "
                "if_chain.modes (6.2a)")
    else:
        A, B, C, D = _state_space_of(subject)
        n = A.shape[0]
        h = np.zeros(t.shape)
        for k in np.flatnonzero(pos):
            h[k] = float(C @ (_expm(A * float(t[k])) @ B)) if n else 0.0
        if n:
            Ainv_B = np.linalg.solve(A, B)
            integral = float(-(C @ Ainv_B))
            moment = float(C @ np.linalg.solve(A, Ainv_B))
        else:
            integral = moment = 0.0
        desc = ("combined_state_space of the IFChain (mixer plane): C e^{At} B" if kind == "chain" else
                f"{subject.family} {subject.kind} order {subject.order}: if_filter.state_space C e^{{At}} B")
    h = np.where(pos, h, 0.0)
    dc = D + integral
    centroid = moment / dc if abs(dc) > 0.0 and abs(dc) > 1e-12 * (abs(D) + abs(integral) + 1e-300) else math.nan
    norm = _f.CONVENTIONS["fc"] + " ; H(0) = " + repr(float(dc)) + " (stated, never assumed 1: even-order Chebyshev I has H(0) < 1)"
    if kind == "chain":
        norm = ("chain = ideal cascade (no loading, D-3): G_v times the 6.1 sections; per section: " + _f.CONVENTIONS["fc"]
                + " ; H(0) = " + repr(float(dc)))
    return ImpulseResponse(t_s=_ro(t), h_sp_per_s=_ro(h), dirac_weight=float(D), dc_gain=float(dc), integral_h_sp=integral,
                           first_moment_s=moment, centroid_s=float(centroid), method=method, subject=kind, description=desc,
                           normalization=norm)


# ====================================================================================================== (2) declared inputs
@dataclass(frozen=True, eq=False)
class DeclaredInput:
    """The DECLARED input of one branch of the E5 channel for `if_iq.propagate_chain`, with the basis of every term. SYNTHETIC.

    branch 'real' | 'I' | 'Q'; t_s; u_v: the noise-free branch voltage with NaN at undefined / uncertain samples; uncertain: bool
    array (E5 / E3b mask, bridged by the propagator); input_sup_v (V), input_lipschitz_v_per_s (per cell, N - 1), curvature_v_per_s2
    (per cell), input_error_bound_v (V), boundaries, gaps (zero-filled transition intervals under the 'gap' policy), rows (the
    names of the constituents: 6.2a catalogue rows and E6 oscillating rows), offset_v (I/Q DC offset, part of the sup), `terms`
    {term: status}, `status` ('DERIVED' | 'DERIVED_CONDITIONAL') and `derivation` (text). All numbers are closed forms of the
    configuration (never a sampled extremum) except `oscillating_amplitude` rows, whose amplitude is read from the record through the
    verified model a ~ R^-2 (see the module notes)."""
    branch: str
    t_s: np.ndarray
    u_v: np.ndarray
    uncertain: np.ndarray
    input_sup_v: float
    input_lipschitz_v_per_s: np.ndarray
    curvature_v_per_s2: np.ndarray
    input_error_bound_v: float
    boundaries: tuple
    gaps: tuple
    rows: tuple
    offset_v: float
    terms: MappingProxyType
    status: str
    derivation: str
    transition_policy: str
    oscillating_rows: tuple = ()
    label: str = LABEL


def _view(res):
    """A Stage 5-shaped read-only view of the E5 result with the OSCILLATING targets removed, for the accepted 6.2a catalogue
    (`if_chain.constituents` reads configuration, the instants and `signal.targets` / `signal.leakage` only)."""
    cfg = res.config
    sc = cfg.scene
    keep = tuple(s for s in sc.targets if not isinstance(s.trajectory, _mt.SinusoidalTrajectory))
    sc2 = dataclasses.replace(sc, targets=keep)
    kw = {} if cfg.chain is None else {"chain": cfg.chain}
    s4c = _s4.Stage4Config(stage3=sc2.stage3_config(), antenna=cfg.antenna, noise=cfg.stage4_noise,
                           tx_aperture_size_m=cfg.tx_aperture_size_m, tx_aperture_size_source=cfg.tx_aperture_size_source, **kw)
    c5 = _s5.Stage5Config(s4c, cfg.mixer, cfg.iq, cfg.delays, cfg.leakage)
    return SimpleNamespace(config=c5, signal=res.signal, t_s=np.asarray(res.t_s, dtype=np.float64))


def _oscillating_rows_cw(res, branches):
    """DERIVED rows of the OSCILLATING CW echoes (module notes section 2.3), one dict per oscillating target:
    echo u_i = k g a_i(t) cos(theta_i(t)), theta_i' = -2 pi f0 tau', tau' = d tau / dt = 2 beta_r / (1 + beta_r), beta_r = v(t_r) / c.
      omega   = |theta'|max      = 2 pi f0 * 2 beta_m / (1 - beta_m)
      Omega   = |theta''|max     = 2 pi f0 * 2 a_m / (c (1 - beta_m)^3)           (tau'' = 2 beta' / (1 + beta)^2, beta' = a_r / (c (1 + beta)))
      r       = |a'/a|max        = 2 v_m / ((1 - beta_m) R_lo)                     (a ~ R(t_r)^-2, a'/a = -2 q, q = v_r / ((1 + beta_r) R_r))
      r2      = |a''/a|max       = r^2 + 2 q'max,  q'max = (a_m R_hi + v_m^2 (1 + beta_m)) / ((1 - beta_m)^3 R_lo^2)
      A_hat   = g max_k(|V_k| R_k^2) / R_lo^2   (exact value of a at the closest range; the product |V| R^2 is checked constant)
    with v_m = 2 pi f_m x_r, a_m = (2 pi f_m)^2 x_r, beta_m = v_m / c, R_lo = R_mean - x_r, R_hi = R_mean + x_r. Refusals: 'amplitude_model'
    (the record contradicts a ~ R^-2), 'range_mean_m' (R_lo <= 0)."""
    sc = res.config.scene
    c = float(sc.c)
    f0 = float(sc.waveform.f0)
    g = float(res.voltage_conversion)
    rows = []
    r3 = res.stage4.stage3
    for j in sc.oscillating_indices:
        tr = sc.targets[j].trajectory
        vm, am = tr.max_speed, tr.max_acceleration
        bm = vm / c
        R_lo, R_hi = tr.range_mean_m - tr.amplitude_m, tr.range_mean_m + tr.amplitude_m
        if not R_lo > 0.0:
            raise ExtIFRefusal("range_mean_m", f"oscillating target {j}: R_mean - x_r = {R_lo!r} m must be > 0")
        env = np.abs(np.asarray(res.target_rf_phasor_v[j]))
        Rk = np.asarray(r3.reflection_ranges_m[j], dtype=float)
        ok = np.isfinite(env) & np.isfinite(Rk) & ~np.asarray(res.uncertain)
        if not np.any(ok):
            raise ExtIFRefusal("t_s", f"oscillating target {j}: no finite, certain sample to read the amplitude from")
        prod = env[ok] * Rk[ok] ** 2
        spread = float((np.max(prod) - np.min(prod)) / np.max(prod)) if np.max(prod) > 0.0 else 0.0
        if spread > AMPLITUDE_MODEL_TOL:
            raise ExtIFRefusal("amplitude_model", f"oscillating target {j}: |V| R(t_r)^2 varies by {spread:.3e} > {AMPLITUDE_MODEL_TOL:g} over "
                                                  "the record; the zeroth-order range-equation model a ~ R^-2 the derivation rests on does not hold")
        A_hat = g * float(np.max(prod)) / R_lo ** 2
        omega = TWO_PI * f0 * 2.0 * bm / (1.0 - bm)
        Omega = TWO_PI * f0 * 2.0 * am / (c * (1.0 - bm) ** 3)
        rr = 2.0 * vm / ((1.0 - bm) * R_lo)
        qd = (am * R_hi + vm * vm * (1.0 + bm)) / ((1.0 - bm) ** 3 * R_lo ** 2)
        r2 = rr * rr + 2.0 * qd
        rows.append({"name": f"d:osc{j}", "index": j, "A_hat": A_hat, "omega": omega, "omega_dot": Omega, "r": rr, "r2": r2,
                     "amplitude_spread": spread})
    return rows


def _classify(res, u):
    dda = np.asarray(res.domain_defined_all, dtype=bool)
    ood = np.asarray(res.out_of_domain_any, dtype=bool)
    s5unc = np.asarray(res.uncertain, dtype=bool)
    und = ood | (~s5unc & (~dda | ~np.isfinite(u)))
    unc = s5unc & ~ood
    return und, unc


def declared_inputs(result, *, transition_policy=None, input_error_bound_v=None, oscillating_swept="refuse") -> MappingProxyType:
    """The declared inputs {branch: DeclaredInput} of the noise-free difference channel of an E5 result. SYNTHETIC.

    Static / constant-velocity rows, leakage rows and the I/Q branch factors come from the ACCEPTED 6.2a catalogue (`constituents`,
    `transition_set`) with the accepted per-cell helpers (`if_iq._cell_bounds`; triangle: the 6.2b rule `if_motion._curvature_cells`
    with the outside ceiling everywhere, DERIVED there). Oscillating CW rows: `_oscillating_rows_cw` (DERIVED here). An oscillating
    target with a swept or stepped waveform is REFUSED ('waveform') unless the explicit opt-in oscillating_swept='derived' (PB1) routes it
    to the rows of `ext_if_swept`. transition_policy None -> 'filter' (the transition intervals are part of the filtered input: the declared per-cell
    bounds use the inside ceilings there, as the accepted 6.3 route); 'gap' declares the merged transition intervals as gaps (zero-filled
    by the propagator, interior samples gap-masked). DIFFERENCE FROM 6.2b: propagate_chain does not memory-mask the samples after a gap,
    so its bound there stays ~ U x tail(t - g2) and is usually REFUSED by the output tolerance; 'gap' is offered for completeness.
    input_error_bound_v: the error of the input samples. None -> the accepted Stage 5 bound (max difference_error_bound_v + 2 eps U,
    DERIVED) when the scene has no oscillating target; with an oscillating target E3b withholds the bound (NaN): None -> 0.0 and the
    term is reported NOT_EVALUATED (the output bound is then DERIVED_CONDITIONAL); a number is the caller's ASSUMED value.
    oscillating_swept (PB1): 'refuse' (default, the E6 behaviour) | 'derived': an oscillating target on a sawtooth / triangle / SFCW waveform
    is accepted and its rows (sup, per-cell Lipschitz / curvature, transition intervals, boundaries) are the DERIVED closed forms of
    `ext_if_swept` (DERIVED_CONDITIONAL, never certified; the input-sample error stays NOT_EVALUATED, as for CW)."""
    res = _need_result(result)
    if transition_policy is not None and transition_policy not in TRANSITION_POLICIES:
        raise ExtIFRefusal("transition_policy", f"must be None or one of {TRANSITION_POLICIES}")
    if oscillating_swept not in OSC_SWEPT_MODES:
        raise ExtIFRefusal("oscillating_swept", f"must be one of {OSC_SWEPT_MODES}, got {oscillating_swept!r}")
    e_user = None if input_error_bound_v is None else _real(input_error_bound_v, "input_error_bound_v", nonneg=True)
    cfg = res.config
    sc = cfg.scene
    w = sc.waveform
    wk = _wkind(w)
    osc = bool(sc.oscillating_indices)
    if osc and wk != "cw" and oscillating_swept != "derived":
        raise ExtIFRefusal("waveform", "an oscillating target with a swept or stepped waveform is not supported by default: the segment-boundary "
                                       "and transition sets of an oscillating echo are derived in ext_if_swept (PB1) and enabled by the explicit "
                                       "opt-in oscillating_swept='derived' (E6 default kept, DECISIONS_PENDING E6-D3 / PB1-D1)")
    if cfg.antenna.memory_s is not None and float(cfg.antenna.memory_s) > 0.0 and bool(res.signal.targets.domain_evaluated["antenna_memory"]):
        raise ExtIFRefusal("antenna_memory", "antenna memory (memory_s > 0) is outside the declared-input derivation (as 6.2b)")
    pol = transition_policy if transition_policy is not None else "filter"
    t = np.asarray(res.t_s, dtype=np.float64)
    N = int(t.shape[0])
    if N < 2:
        raise ExtIFRefusal("t_s", "fewer than two instants")
    if not bool(np.all(t[1:] > t[:-1])):
        raise ExtIFRefusal("t_s", "instants must be strictly increasing")
    view = _view(res)
    cons = _ic.constituents(view)
    if res.architecture == "real":
        specs = (("real", np.asarray(res.if_signal_v, dtype=float), np.asarray(res.signal.difference_error_bound_v, dtype=float), 0.0, 1.0),)
    else:
        sig = res.signal
        cdc = complex(sig.dc_component_v)
        specs = (("I", np.asarray(res.i_signal_v, dtype=float), np.asarray(sig.i_difference_error_bound_v, dtype=float), cdc.real, 1.0),
                 ("Q", np.asarray(res.q_signal_v, dtype=float), np.asarray(sig.q_difference_error_bound_v, dtype=float), cdc.imag,
                  1.0 + float(res.gain_error)))
    if osc and wk != "cw":
        from . import ext_if_swept as _ifs                      # lazy: ext_if_swept imports this module (ExtIFRefusal)
        osc_rows = _ifs.oscillating_swept_rows(res, view)
    else:
        osc_rows = _oscillating_rows_cw(res, [s[0] for s in specs]) if osc else []
    osc_trans = tuple(iv for o in osc_rows for iv in o.get("transitions", ()))
    out = {}
    for bk, arr, ebarr, off, kfac in specs:
        rows = [c for c in cons if c.region == "d" and c.branch == bk]
        trans = [_ic.transition_set(view, c) for c in rows]
        U_d = math.fsum(abs(c.k) * c.A_hat for c in rows)
        if wk == "triangle":
            Kc = _mo._curvature_cells(t, rows, trans, True)
            Lc = np.full(N - 1, math.fsum(abs(c.k) * c.A_hat * (c.omega_ceiling_out + c.r) for c in rows))
        else:
            Lc, Kc = _iq._cell_bounds(t, rows, trans)
        Lc, Kc = np.array(Lc, dtype=float), np.array(Kc, dtype=float)
        U_o = math.fsum(abs(kfac) * o["A_hat"] for o in osc_rows)
        if osc_rows and wk != "cw":
            u0_ = np.array(arr, dtype=float)
            und0, unc0 = _classify(res, u0_)
            dL, dK = _ifs.cell_bounds(t, osc_rows, kfac, masked=und0 | unc0 | ~np.isfinite(u0_))   # PB1: per-cell in / out ceilings (swept rows)
            Lc = Lc + dL
            Kc = Kc + dK
        else:
            for o in osc_rows:
                Lc = Lc + abs(kfac) * o["A_hat"] * (o["omega"] + o["r"])
                Kc = Kc + abs(kfac) * o["A_hat"] * (o["omega"] ** 2 + o["omega_dot"] + 2.0 * o["r"] * o["omega"] + o["r2"])
        U = U_d + U_o + abs(off)
        all_iv = [iv for ivs in trans for iv in ivs] + list(osc_trans)
        bset = tuple(sorted({float(x) for iv in all_iv for x in iv}))
        gaps = ()
        if pol == "gap":
            gaps = tuple((max(a, float(t[0])), min(z, float(t[-1]))) for a, z in _merge(all_iv)
                         if min(z, float(t[-1])) > max(a, float(t[0])))
        u = np.array(arr, dtype=float)
        und, unc = _classify(res, u)
        u = np.where(und | unc, np.nan, u)
        fin = np.isfinite(u)
        swept_osc = bool(osc and wk != "cw")
        terms = {"input_sup_v": "DERIVED (6.2a catalogue closed forms" + (
                     ("; oscillating rows: PB1 closed forms (ext_if_swept), amplitude from the record through a ~ f^-p R^-2" if swept_osc else
                      "; oscillating rows: E6 closed forms, amplitude from the record through a ~ R^-2") if osc else "") + ")",
                 "input_lipschitz_v_per_s": "DERIVED (same rows)", "curvature_v_per_s2": "DERIVED (same rows)",
                 "boundaries": "DERIVED (ends of the 6.2a transition sets" + ("; oscillating rows: ends of the forward retarded-time "
                                                                             "transition intervals, ext_if_swept" if swept_osc else "") + ")"}
        if osc:
            e_in = 0.0 if e_user is None else e_user
            terms["input_error_bound_v"] = ("NOT_EVALUATED by E3b (numerical bound NaN on a scene with an oscillating target): "
                                            + ("0.0 used, the output bound EXCLUDES the input-sample error" if e_user is None else
                                               f"caller's ASSUMED value {e_user!r} V"))
            status = "DERIVED_CONDITIONAL"
        else:
            fb = ebarr[fin]
            fb = fb[np.isfinite(fb)]
            if e_user is not None:
                e_in = e_user
                terms["input_error_bound_v"] = f"caller's ASSUMED value {e_user!r} V"
                status = "DERIVED_CONDITIONAL"
            elif fb.size:
                e_in = float(np.max(fb)) + 2.0 * EPS * U
                terms["input_error_bound_v"] = ("DERIVED: max Stage 5 difference_error_bound_v over the valid samples + 2 eps U "
                                                "(rounding of the sum, as 6.3)")
                status = "DERIVED"
            else:
                raise ExtIFRefusal("t_s", "no finite input error bound on the record")
        names = tuple(c.name for c in rows) + tuple(o["name"] for o in osc_rows)
        deriv = ("6.2a catalogue (constituents / transition_set) + 6.3 per-cell helper" + (" + 6.2b triangle rule" if wk == "triangle" else "")
                 + (("; oscillating swept / stepped rows (PB1, ext_if_swept)" if swept_osc else "; oscillating CW rows (module notes 2.3)")
                    if osc else "") + f"; policy {pol!r}")
        out[bk] = DeclaredInput(branch=bk, t_s=_ro(t), u_v=_ro(u), uncertain=_ro(unc), input_sup_v=float(U),
                                input_lipschitz_v_per_s=_ro(Lc), curvature_v_per_s2=_ro(Kc), input_error_bound_v=float(e_in),
                                boundaries=bset, gaps=gaps, rows=names, offset_v=float(off), terms=MappingProxyType(terms),
                                status=status, derivation=deriv, transition_policy=pol,
                                oscillating_rows=tuple(MappingProxyType(dict(o)) for o in osc_rows))
    return MappingProxyType(out)


# ------------------------------------------------------------------------------------------------------------ propagation
@dataclass(frozen=True, eq=False)
class FilteredChannels:
    """SIGNAL-ONLY view of a propagated result: analog samples after the chain on the common time axis; no scene, no trajectory, no
    ground truth. Real: input_v, output_v; I/Q: input_i_v, input_q_v, output_i_v, output_q_v, output_z_v = I' + jQ' (representation).
    masked (NaN output), warm_up (indicator, masks nothing). Not digitalized. SYNTHETIC.

    NOISE FLAGS (always stated, never implicit): noise_included True = input / output are signal + the E5 noise realization (view
    `ExtendedIFResult.channels(noise=True)`: input = E5 if_v, output = signal output + filtered noise by linearity); False = the
    noise-free SIGNAL ONLY (default view). noise_omitted True = the E5 result carried a noise realization that THIS view leaves out
    (filtered and requestable with channels(noise=True), or excluded by propagate(noise='exclude')): every estimate made on it is
    OPTIMISTIC (noise-free) and says so (`noise_included` and `noise_omitted` are copied into BeatEstimate / IFSpectra /
    TimeFrequencyData). A hand-built view defaults to signal-only, nothing omitted. `noise_note` is the text of the statement."""
    t_s: np.ndarray
    architecture: str
    input_v: object
    output_v: object
    input_i_v: object
    input_q_v: object
    output_i_v: object
    output_q_v: object
    output_z_v: object
    masked: np.ndarray
    warm_up: np.ndarray
    memory_horizon_s: float
    chain_description: tuple
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE
    role: str = SIGNAL_ROLE
    noise_included: bool = False
    noise_omitted: bool = False
    noise_note: str = NOISE_NOTE_SIGNAL_ONLY


@dataclass(frozen=True, eq=False)
class DwellRecord:
    """One SFCW dwell through a multi-section chain (field level). window [window_start_s, window_end_s) = LO dwell minus the merged
    transition intervals (longest piece, clipped to the record); settled_from_s = window_start + settling_time_s; level_v: the declared
    input at level_instant_s (the last valid unmasked sample at or after settled_from_s); transfer_dc = H_chain(0); predicted_output_v =
    H_chain(0) level_v where dc_level (every filtered row has a zero outside beat: constant level per dwell), else NaN (a Doppler tone);
    output_v / output_error_bound_v: propagate_chain at that instant; settling_bound_v = 2 U tail(level_instant - window_start) (DERIVED:
    |y - H(0) b| <= (|b| + U) int_tau^inf |h_sp| for an input equal to the constant b after window_start and bounded by U before it;
    `tail` is the proven chain tail bound of if_iq.ChainNorms). SYNTHETIC.

    OSCILLATING ROW (PB1 fix pass, finding PB1-R1): the settling_bound_v derivation presumes an input equal to a CONSTANT level after
    window_start. The in-dwell level of an oscillating row is a Doppler-modulated phasor (not constant): the chain lag on the drifting
    level (group delay x level') is NOT a settling transient and is not covered, so for such a record settling_bound_v is NaN
    (NOT_EVALUATED; reason in `settling_bound_note`; no drift-aware bound is derived here) and
    |output_v - H(0) level_true| is NOT bounded by output_error_bound_v + settling_bound_v. `settled` then only states that a valid
    unmasked sample exists at or after window_start + settling_time_s (the constant-level criterion); it does not certify convergence
    to a level. predicted_output_v is NaN as well. `settling_bound_note` states which case applies."""
    dwell_index: int
    step: int
    step_frequency_hz: float
    window_start_s: float
    window_end_s: float
    settled_from_s: float
    settled: bool
    level_instant_s: float
    level_v: float
    transfer_dc: float
    predicted_output_v: float
    output_v: float
    output_error_bound_v: float
    settling_bound_v: float
    dc_level: bool
    branch: str
    label: str = LABEL
    settling_bound_note: str = SETTLING_NOTE_CONSTANT


@dataclass(frozen=True, eq=False)
class ExtendedIFResult:
    """The E5 channel(s) through an IF chain. SYNTHETIC; SIMULATION side (keeps the derivation records, no scene).

    outputs {branch: if_iq.ChainOutput} (the accepted propagator results: bounds, masks, warm_up, memory_horizon_s, norms), declared
    {branch: DeclaredInput}, chains {branch: IFChain}. Signal channels: input_*/output_* of `channels()`. noise: the filtered noise
    realization (separate, linear superposition): noise_output {branch: array or None}, status NOT_CERTIFIED, NO bound; total_output =
    signal output + noise output (NaN where either is masked). bound_status: 'DERIVED' | 'DERIVED_CONDITIONAL' (module docstring) for the
    SIGNAL part; bound_terms {term: status}. dwells {branch: tuple of DwellRecord} for SFCW. use `channels()` for the signal-only view."""
    architecture: str
    t_s: np.ndarray
    outputs: MappingProxyType
    declared: MappingProxyType
    chains: MappingProxyType
    noise_policy: str
    noise_output: MappingProxyType
    noise_status: str
    total_output: MappingProxyType
    bound_status: str
    bound_terms: MappingProxyType
    waveform_kind: str
    transition_policy: str
    dwells: MappingProxyType
    settling_time_s: float
    settling_short: object
    validity_note: str = VALIDITY_NOTE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    provenance: MappingProxyType = field(default_factory=_provenance)
    label: str = LABEL
    scope: str = SCOPE
    role: str = ("SIMULATION side (analog chain output + derivation records); no scene is held; `channels()` is the signal-only view")
    noise_input: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))   # {branch: noise samples at the chain input, NaN where masked}
    e5_noise_present: bool = False                                                         # the E5 result carried a noise realization
    periodic_start: object = None                                                          # PB6b: ext_if_swept.PeriodicStart verdict (oscillating swept / stepped scene with initial_state='periodic'), else None

    @property
    def masked(self):
        m = np.zeros(self.t_s.shape, dtype=bool)
        for o in self.outputs.values():
            m = m | np.asarray(o.masked)
        return m

    @property
    def warm_up(self):
        m = np.zeros(self.t_s.shape, dtype=bool)
        for o in self.outputs.values():
            m = m | np.asarray(o.warm_up)
        return m

    @property
    def output_error_bound_v(self):
        """{branch: bound array} (kind bound; basis = bound_status)."""
        return MappingProxyType({k: o.output_error_bound_v for k, o in self.outputs.items()})

    @property
    def noise_available(self) -> bool:
        """True if a filtered noise realization is carried (every branch) and `channels(noise=True)` is therefore possible."""
        return all(self.noise_output.get(b) is not None for b in self.outputs) and bool(self.noise_input)

    def channels(self, noise: bool = False) -> FilteredChannels:
        """The signal-only view for the estimators. noise=False (default): the noise-free SIGNAL channels, flagged `noise_included=False`
        and, when a filtered noise realization is carried but left out, `noise_available=True` (the estimate is then OPTIMISTIC: stated in
        the view and in every estimate made on it). noise=True: signal + the E5 noise realization (input = signal input + noise input = the E5
        `if_v` / `z_v`; output = `total_output`, the signal output plus the filtered noise by linearity; NOT_CERTIFIED, no bound), flagged
        `noise_included=True`; masked is widened to every NaN of the total. noise=True with no filtered realization (E5 without noise, or
        propagate(noise='exclude')) is REFUSED ('noise'), never silently replaced by the noise-free view."""
        if not isinstance(noise, (bool, np.bool_)):
            raise ExtIFRefusal("noise", f"must be a bool, got {noise!r}")
        avail = self.noise_available
        if noise and not avail:
            raise ExtIFRefusal("noise", "no filtered noise realization is carried (the E5 result has no noise, or propagate(noise='exclude')): "
                                        "the noisy view does not exist and is not replaced by the noise-free one")
        omitted = bool(self.e5_noise_present) and not noise
        flags = dict(noise_included=bool(noise), noise_omitted=omitted,
                     noise_note=NOISE_NOTE_INCLUDED if noise else (NOISE_NOTE_AVAILABLE if avail else
                                                                   NOISE_NOTE_EXCLUDED if omitted else NOISE_NOTE_SIGNAL_ONLY))

        def _tot_in(bk):
            return np.asarray(self.outputs[bk].input_v, dtype=float) + np.asarray(self.noise_input[bk], dtype=float)

        def _out(bk):
            return np.asarray(self.total_output[bk], dtype=float) if noise else np.asarray(self.outputs[bk].output_v)

        def _in(bk):
            return _tot_in(bk) if noise else np.asarray(self.outputs[bk].input_v)

        masked = self.masked
        if noise:
            for bk in self.outputs:
                masked = masked | ~np.isfinite(_out(bk))
        if self.architecture == "real":
            o = self.outputs["real"]
            return FilteredChannels(t_s=self.t_s, architecture="real", input_v=_ro(_in("real")), output_v=_ro(_out("real")), input_i_v=None,
                                    input_q_v=None, output_i_v=None, output_q_v=None, output_z_v=None, masked=_ro(masked),
                                    warm_up=_ro(self.warm_up), memory_horizon_s=float(o.memory_horizon_s),
                                    chain_description=_describe_chain(self.chains["real"]), **flags)
        oi, oq = self.outputs["I"], self.outputs["Q"]
        yi, yq = _out("I"), _out("Q")
        z = np.where(np.asarray(oi.masked) | np.asarray(oq.masked) | ~np.isfinite(yi) | ~np.isfinite(yq), np.nan + 0j, yi + 1j * yq)
        return FilteredChannels(t_s=self.t_s, architecture="iq", input_v=None, output_v=None, input_i_v=_ro(_in("I")),
                                input_q_v=_ro(_in("Q")), output_i_v=_ro(yi), output_q_v=_ro(yq), output_z_v=_ro(z),
                                masked=_ro(masked), warm_up=_ro(self.warm_up),
                                memory_horizon_s=float(max(oi.memory_horizon_s, oq.memory_horizon_s)),
                                chain_description=_describe_chain(self.chains["I"]) + _describe_chain(self.chains["Q"]), **flags)


def _describe_chain(chain):
    return tuple((name, f.family, f.kind, int(f.order), float(f.fc_hz)) for name, f in _cas.sections(chain, "mixer")) + (
        ("gain", "ideal", "gain", 0, float(chain.gain_v)),)


def _noise_input(res, bk):
    if res.architecture == "real":
        return res.if_noise_v
    return res.i_noise_v if bk == "I" else res.q_noise_v


def _sfcw_merged(res):
    """Merged transition intervals of the rows of the catalogue view (SFCW dwell structure)."""
    view = _view(res)
    cons = _ic.constituents(view)
    bk = "real" if res.architecture == "real" else "I"
    rows = [c for c in cons if c.region == "d" and c.branch == bk]
    return _merge([iv for c in rows for iv in _ic.transition_set(view, c)]), rows


def _dwell_records(res, branch, out, dec, rows, merged, tol_v, osc=False):
    w = res.config.scene.waveform
    tau_lo = float(res.lo_delay_s)
    t = np.asarray(res.t_s)
    t0, t1 = float(t[0]), float(t[-1])
    T = float(w.T_step)
    freqs = np.asarray(w.step_frequencies(), dtype=float)
    chain = out.chain
    H0 = float(_cas.chain_response(chain, [0.0]).h[0].real)
    U = dec.input_sup_v
    norms = out.norms
    t_set = _iq.memory_horizon(norms, 2.0 * U, tol_v) if U > 0.0 else 0.0
    dc_level = all(c.omega_ceiling_out == 0.0 for c in rows) and not osc     # an oscillating row has a Doppler-modulated level: no DC prediction
    usable = ~np.asarray(out.masked)
    x = np.asarray(dec.u_v)
    y = np.asarray(out.output_v)
    ob = np.asarray(out.output_error_bound_v)
    recs = []
    for j in range(int(math.floor((t0 - tau_lo) / T)) - 1, int(math.floor((t1 - tau_lo) / T)) + 2):
        s0, s1 = j * T + tau_lo, (j + 1) * T + tau_lo
        pieces = [[s0, s1]]
        for a, z in merged:
            nxt = []
            for p0, p1 in pieces:
                if z <= p0 or a >= p1:
                    nxt.append([p0, p1])
                    continue
                if a > p0:
                    nxt.append([p0, a])
                if z < p1:
                    nxt.append([z, p1])
            pieces = nxt
        pieces = [[max(p0, t0), min(p1, t1)] for p0, p1 in pieces]
        pieces = [p for p in pieces if p[1] > p[0]]
        if not pieces:
            continue
        ws, we = max(pieces, key=lambda p: p[1] - p[0])
        sf = ws + t_set
        ks = np.flatnonzero(usable & (t >= ws) & (t < we) & (t >= sf))
        if ks.size:
            k = int(ks[-1])
            lt, lv, ov, obv = float(t[k]), float(x[k]), float(y[k]), float(ob[k])
            sb = math.nan if osc else 2.0 * U * float(norms.tail(lt - ws))     # PB1-R1: the constant-level derivation does not apply to an oscillating row
            pv_ =H0 * lv if dc_level else math.nan
        else:
            lt = lv = ov = obv = sb = pv_ = math.nan
        recs.append(DwellRecord(dwell_index=int(j), step=int(j % w.N), step_frequency_hz=float(freqs[j % w.N]), window_start_s=float(ws),
                                window_end_s=float(we), settled_from_s=float(sf), settled=bool(ks.size), level_instant_s=lt,
                                level_v=lv, transfer_dc=H0, predicted_output_v=pv_, output_v=ov, output_error_bound_v=obv,
                                settling_bound_v=sb, dc_level=bool(dc_level), branch=branch,
                                settling_bound_note=SETTLING_NOTE_OSCILLATING if osc else SETTLING_NOTE_CONSTANT))
    return tuple(recs)


def propagate(result, chain, *, chain_q=None, output_tolerance_v, initial_state="rest", period_s=None, transition_policy=None,
              input_error_bound_v=None, noise="filter", warm_up_epsilon_v=None, settling_ratio=0.1,
              settling_policy="refuse", oscillating_swept="refuse") -> ExtendedIFResult:
    """Filter the E5 difference channel(s) through `chain` (an IFChain or a 6.1 filter; I/Q: `chain_q` for the Q branch, default the
    same chain) with the accepted `if_iq.propagate_chain` and the declared inputs of `declared_inputs`. SYNTHETIC.

    The noise-free signal channel is filtered with the declared (DERIVED / DERIVED_CONDITIONAL) bounds. If the E5 result carries a noise
    realization and noise == 'filter', that realization is filtered through the same chain by linearity (y = H[s] + H[n]) with ESTIMATED
    declared inputs (taken from its own samples) and NO bound (NaN, NOT_CERTIFIED); noise == 'exclude' drops it (reported). initial_state
    'rest' (default; warm_up indicator) or 'periodic' (period_s: the record must contain an instant t_0 + period_s; valid only for a record
    of a periodic input, the caller's statement). SFCW: the dwell records and the settling check (memory horizon of the chain for 2 U at
    output_tolerance_v against settling_ratio x T_step; settling_policy 'refuse' | 'flag'). Refusals: ExtIFRefusal (.parameter) for this
    module; every refusal of propagate_chain ('output_tolerance_exceeded', 'declaration_contradicted', ...) propagates unchanged
    (ValueError with .details). oscillating_swept 'derived' (PB1, explicit opt-in; default 'refuse' = the E6 refusal, parameter 'waveform'):
    an oscillating target on a sawtooth / triangle / SFCW waveform is propagated with the DERIVED_CONDITIONAL declared inputs of
    `ext_if_swept` (the input-sample error is NOT_EVALUATED and excluded; never certified); SFCW dwell records of such a scene carry no
    DC prediction (the in-dwell level is a Doppler-modulated phasor), their settling_bound_v is NaN (NOT_EVALUATED: the constant-level
    derivation does not cover a drifting level; `settling_bound_note`) and their window excludes the oscillating transition intervals.
    initial_state='periodic' with such a scene (oscillating swept / stepped row) is VERIFIED only for a commensurate scene (PB6b,
    `ext_if_swept.periodic_start`: T_p = period_s = N T_rep, f_m T_p = M for every oscillating target, every other target at rest, SFCW 'coherent':
    df T_p an integer; the verdict is returned in `ExtendedIFResult.periodic_start`) and REFUSED otherwise, parameter 'initial_state' (PB1-D7;
    `.condition` names the failed condition); an oscillating CW row keeps the verified E6 periodic start (the caller's statement)."""
    res = _need_result(result)
    tol = _real(output_tolerance_v, "output_tolerance_v", positive=True)
    if noise not in NOISE_POLICIES:
        raise ExtIFRefusal("noise", f"must be one of {NOISE_POLICIES}")
    if initial_state not in INITIAL_STATES:
        raise ExtIFRefusal("initial_state", f"must be one of {INITIAL_STATES}")
    if settling_policy not in SETTLING_POLICIES:
        raise ExtIFRefusal("settling_policy", f"must be one of {SETTLING_POLICIES}")
    ratio = _real(settling_ratio, "settling_ratio", positive=True)
    wu = tol if warm_up_epsilon_v is None else _real(warm_up_epsilon_v, "warm_up_epsilon_v", positive=True)
    ch = _as_chain(chain, "chain")
    if res.architecture == "real":
        if chain_q is not None:
            raise ExtIFRefusal("chain_q", "the real channel has one branch; chain_q would be ignored")
        chains = {"real": ch}
    else:
        chains = {"I": ch, "Q": ch if chain_q is None else _as_chain(chain_q, "chain_q")}
    decl = declared_inputs(res, transition_policy=transition_policy, input_error_bound_v=input_error_bound_v,
                           oscillating_swept=oscillating_swept)
    wk = _wkind(res.config.scene.waveform)
    pstart = None
    if initial_state == "periodic" and wk != "cw" and any(d.oscillating_rows for d in decl.values()):
        # PB1-R2 / PB1-D7 -> PB6b: the periodic start presumes a T_p-periodic input. For an oscillating swept / stepped scene that is TRUE only for the
        # commensurate scenes derived in ext_if_swept (conditions C1-C4: T_p = N T_rep, f_m T_p = M, no moving row, SFCW 'coherent': df T_p integer), verified
        # there against an independent oracle; every other scene is REFUSED there (parameter 'initial_state', `.condition`).
        from . import ext_if_swept as _ifs                      # lazy: ext_if_swept imports this module (ExtIFRefusal)
        pstart = _ifs.periodic_start(res, period_s, decl)
    t = np.asarray(res.t_s, dtype=np.float64)
    outputs, noise_out, total, noise_in = {}, {}, {}, {}
    # ---- SFCW settling check (DERIVED: memory horizon of the chain for the swing 2 U)
    t_set, short = math.nan, None
    if wk == "sfcw":
        t_set = max(_iq.memory_horizon(_iq.chain_norms(c), 2.0 * decl[b].input_sup_v, tol) for b, c in chains.items())
        short = bool(t_set <= ratio * float(res.config.scene.waveform.T_step))
        if not short and settling_policy == "refuse":
            raise ExtIFRefusal("settling", f"SFCW: the chain settling time {t_set!r} s (2 U tail <= {tol!r} V) is not <= {ratio!r} x "
                                           f"T_step = {float(res.config.scene.waveform.T_step)!r} s; use a faster chain, a longer dwell or "
                                           "settling_policy='flag'")
    for bk, c in chains.items():
        d = decl[bk]
        outputs[bk] = _iq.propagate_chain(c, t, np.array(d.u_v), initial_state=initial_state, period_s=period_s,
                                          boundaries=d.boundaries, gaps=d.gaps, uncertain=np.array(d.uncertain),
                                          input_sup_v=d.input_sup_v, input_lipschitz_v_per_s=np.array(d.input_lipschitz_v_per_s),
                                          curvature_v_per_s2=np.array(d.curvature_v_per_s2), input_error_bound_v=d.input_error_bound_v,
                                          output_tolerance_v=tol, warm_up_epsilon_v=wu)
    has_noise = (res.if_noise_v is not None) if res.architecture == "real" else (res.i_noise_v is not None)
    nstat = "no noise realization in the E5 result"
    if has_noise and noise == "exclude":
        nstat = "EXCLUDED by the caller (noise='exclude'): the E5 realization is NOT filtered"
    if has_noise and noise == "filter":
        nstat = ("NOT_CERTIFIED: the realization is filtered through the same chain with ESTIMATED declared inputs (sup, per-cell "
                 "Lipschitz and curvature taken from its own samples; not bounds); the FOH response to the piecewise-linear interpolant "
                 "of the samples; NO output bound is reported (NaN)")
        if pstart is not None:
            nstat += ("; initial_state='periodic' (PB6b): the noise realization is NOT periodic, it is filtered from the periodic steady state of ITS OWN "
                      "first period (a convention of this NOT_CERTIFIED part; the signal part starts from the verified periodic steady state)")
        for bk, c in chains.items():
            un = np.array(_noise_input(res, bk), dtype=float)
            d = decl[bk]
            m = np.asarray(outputs[bk].masked) | ~np.isfinite(un) | np.asarray(d.uncertain)
            un = np.where(m, np.nan, un)
            fin = np.isfinite(un)
            U = float(np.max(np.abs(un[fin]))) if np.any(fin) else 0.0
            h = np.diff(t)
            du = np.diff(un)
            Lest = np.nan_to_num(np.abs(du) / h, nan=0.0) * (1.0 + 1e-9)
            dd2 = 2.0 * (du[1:] / h[1:] - du[:-1] / h[:-1]) / (h[1:] + h[:-1]) if t.shape[0] > 2 else np.zeros(0)
            Kest = float(np.max(np.nan_to_num(np.abs(dd2), nan=0.0))) * (1.0 + 1e-9) if dd2.size else 0.0
            o = _iq.propagate_chain(c, t, un, initial_state=initial_state, period_s=period_s, boundaries=d.boundaries, gaps=d.gaps,
                                    uncertain=np.array(d.uncertain), input_sup_v=U, input_lipschitz_v_per_s=np.array(Lest),
                                    curvature_v_per_s2=Kest, input_error_bound_v=0.0, output_tolerance_v=np.finfo(float).max,
                                    warm_up_epsilon_v=wu, check_declarations=False)
            noise_out[bk] = _ro(o.output_v)
            noise_in[bk] = _ro(un)
            total[bk] = _ro(np.where(np.asarray(outputs[bk].masked) | ~np.isfinite(o.output_v), np.nan,
                                     np.asarray(outputs[bk].output_v) + np.asarray(o.output_v)))
    else:
        for bk in chains:
            noise_out[bk] = None
            total[bk] = None
    status = "DERIVED" if all(d.status == "DERIVED" for d in decl.values()) else "DERIVED_CONDITIONAL"
    terms = {}
    for bk, d in decl.items():
        for k, v in d.terms.items():
            terms[f"{bk}.{k}" if len(decl) > 1 else k] = v
    terms["output_error_bound_v"] = ("propagate_chain: certified per-section norms + proven chain inequalities of the declared terms; "
                                     "floating-point evaluation not enclosed" + ("" if status == "DERIVED" else
                                                                                  "; EXCLUDES the input-sample error (NOT_EVALUATED)"))
    dwells = {}
    if wk == "sfcw":
        merged, rows = _sfcw_merged(res)
        for bk in chains:
            osc_iv = [iv for o in decl[bk].oscillating_rows for iv in o.get("transitions", ())]
            dwells[bk] = _dwell_records(res, bk, outputs[bk], decl[bk], [c for c in rows],
                                        _merge(list(merged) + osc_iv) if osc_iv else merged, tol,
                                        osc=bool(decl[bk].oscillating_rows))
    return ExtendedIFResult(architecture=res.architecture, t_s=_ro(t), outputs=MappingProxyType(outputs), declared=decl,
                            chains=MappingProxyType(chains), noise_policy=noise, noise_output=MappingProxyType(noise_out), noise_status=nstat,
                            total_output=MappingProxyType(total), bound_status=status, bound_terms=MappingProxyType(terms),
                            waveform_kind=wk, transition_policy=next(iter(decl.values())).transition_policy,
                            dwells=MappingProxyType(dwells), settling_time_s=float(t_set), settling_short=short,
                            noise_input=MappingProxyType(noise_in), e5_noise_present=bool(has_noise), periodic_start=pstart)


# ====================================================================================================== oscillation lines
@dataclass(frozen=True, eq=False)
class OscillationLines:
    """Jacobi-Anger line spectrum of the OSCILLATING CW echo through a chain: the accepted `if_motion.cw_harmonic_prediction` of the
    equivalent IF-node input u = A cos(phi0 + beta sin(w t)), beta = 4 pi x_r / lambda (first order in v / c: the retarded-time shift
    changes beta by a relative 1e-11 for mm motion), evaluated on the scene's A, lambda, x_r, f_m. THEORY side. harmonic n = 0..N at n f_m:
    bessel_j J_n(beta), envelope_line_v A |J_n| (the complex-envelope z0 = A e^{j(phi0 + beta sin)} has lines A J_n e^{j phi0} at n f_m, any
    phi0), transfer_h H(j 2 pi n f_m), amplitude_factor |H|, phase_shift_rad arg H, group_delay_s, output_line_v A |J_n| |H|. `prediction`:
    the CWHarmonicPrediction (its `evaluate(t)` is the steady-state real-channel output for phase0 = 0 and a mechanical phase zero at
    t = 0; shift the argument by the mechanical phase / (2 pi f_m) otherwise). Equivalent-input model: NOT an end-to-end simulation."""
    harmonic_index: np.ndarray
    frequencies_hz: np.ndarray
    bessel_j: np.ndarray
    envelope_line_v: np.ndarray
    transfer_h: np.ndarray
    amplitude_factor: np.ndarray
    phase_shift_rad: np.ndarray
    group_delay_s: np.ndarray
    output_line_v: np.ndarray
    beta_rad: float
    amplitude_v: float
    wavelength_m: float
    displacement_m: float
    rate_hz: float
    prediction: object
    role: str = THEORY_ROLE
    label: str = LABEL
    validity_note: str = ("equivalent IF-node input of an oscillating CW echo (accepted 6.2b model); steady state only; the scene must "
                          "hold ONE oscillating target for the amplitude A to be unambiguous")


def oscillation_lines(result, chain, *, target=None, n_max=None) -> OscillationLines:
    """Jacobi-Anger lines of the oscillating CW target `target` (index in the scene; None = the only oscillating one) through `chain`
    (REUSES if_motion.respiration_if_input and cw_harmonic_prediction; SYNTHETIC; THEORY side). Refusals ('target', 'waveform')."""
    res = _need_result(result)
    sc = res.config.scene
    if _wkind(sc.waveform) != "cw":
        raise ExtIFRefusal("waveform", "the Jacobi-Anger line response is defined for a CW carrier")
    idx = sc.oscillating_indices
    if target is None:
        if len(idx) != 1:
            raise ExtIFRefusal("target", f"the scene has {len(idx)} oscillating targets; name one")
        target = idx[0]
    if target not in idx:
        raise ExtIFRefusal("target", f"target {target!r} is not an oscillating target (oscillating: {idx})")
    tr = sc.targets[target].trajectory
    lam = float(sc.c) / float(sc.waveform.f0)
    env = np.abs(np.asarray(res.target_rf_phasor_v[target])) * float(res.voltage_conversion)
    A = float(np.nanmax(env))
    inp = _mo.respiration_if_input(np.asarray(res.t_s, dtype=float), amplitude_v=A, wavelength_m=lam, displacement_m=tr.amplitude_m,
                                   rate_hz=tr.frequency_hz, phase0_rad=0.0)
    pred = _mo.cw_harmonic_prediction(_as_chain(chain, "chain"), inp, n_max)
    J = np.asarray(pred.bessel_j)
    return OscillationLines(harmonic_index=_ro(pred.harmonic_index), frequencies_hz=_ro(pred.harmonic_frequencies_hz), bessel_j=_ro(J),
                            envelope_line_v=_ro(A * np.abs(J)), transfer_h=_ro(pred.transfer_h), amplitude_factor=_ro(pred.amplitude_factor),
                            phase_shift_rad=_ro(pred.phase_shift_rad), group_delay_s=_ro(pred.group_delay_s),
                            output_line_v=_ro(A * np.abs(J) * np.asarray(pred.amplitude_factor)), beta_rad=float(inp.beta_rad),
                            amplitude_v=A, wavelength_m=lam, displacement_m=float(tr.amplitude_m), rate_hz=float(tr.frequency_hz),
                            prediction=pred)


# ====================================================================================================== (3) analog anti-alias
@dataclass(frozen=True, eq=False)
class AAFScene:
    """Alias analysis of an E5 scene (moving / oscillating / SFCW included) for a declared f_s. SYNTHETIC; prediction only.

    components: if_aaf.OutOfBandComponent rows built by the accepted 6.5 constructors; fb_max: if_aaf.BeatBudget with the Doppler term
    (|S| |D|max + |f_D|max + guard, DERIVED); doppler_max_hz per target; alias_table: if_aaf.alias_table; fold: if_aaf.NoiseFold (white
    input, a chain property); not_covered: what the accepted alias analysis (and this extension) does NOT cover."""
    components: tuple
    fb_max: object
    doppler_max_hz: MappingProxyType
    alias_table: object
    fold: object
    tau_range_s: MappingProxyType
    not_covered: tuple
    sfcw_transition_band_hz: object
    label: str = LABEL
    scope: str = ("analog alias analysis for a parametric f_s of an E5 scene; predictions for an ideal sampler; no ADC; laboratory ADC "
                  "UNKNOWN")
    validity_note: str = ("composition of the accepted 6.5 constructors on the scene configuration and the E5 amplitudes; the beat of a "
                          "moving target is a BAND (not a tone) over the record; steady-state alias amplitudes hold only where the table "
                          "says steady_state_applicable")


NOT_COVERED = (
    "the alias table is a steady-state / quasi-static PREDICTION for an ideal instantaneous sampler (no ADC, quantization, jitter, aperture)",
    "swept regions u (feedthrough) and s (sum): the chirp-reset transient (6.2a bound) is omitted in the table rows",
    "the beat of a MOVING target is represented by the band [min, max] of |f_b| over the record, not by its time function; the instantaneous "
    "aliasing of a frequency-modulated beat (oscillating target at the sampling instants) is not evaluated",
    "the SFCW step transition is a burst of duration |D| at the dwell boundary, represented by the band of the step differences; the "
    "within-dwell Doppler tone of a moving target is in band by f_b,max",
    "the Doppler offset of feedthrough / sum rows is neglected against f0 (as 6.5); leakage rows use the accepted Stage 5 leakage beat",
    "the noise fold fraction is that of a one-sided WHITE input at the mixer plane (a chain property), not of the scene's own noise",
)


def _tau_range(sc, t0, t1):
    """(tau_min, tau_max, v_max) per target over the record [t0, t1] (exact retarded-time delays, DERIVED):
    static / constant velocity tau = 2 R / (c + v) (R linear in t: extremes at the ends); oscillating tau in [2 R_lo / c, 2 R_hi / c]
    (EXACT: c (t - t_r) = R(t_r) and tau = t - t_r + R(t_r) / c give tau = 2 R(t_r) / c; both ends are attained over a period)."""
    c = float(sc.c)
    out = []
    for s in sc.targets:
        tr = s.trajectory
        if isinstance(tr, _mt.SinusoidalTrajectory):
            vm = tr.max_speed
            out.append((2.0 * (tr.range_mean_m - tr.amplitude_m) / c, 2.0 * (tr.range_mean_m + tr.amplitude_m) / c, vm))
        elif isinstance(tr, _mt.ConstantVelocityTrajectory):
            v = tr.velocity_mps
            R0 = tr.range_ref_m + v * (t0 - tr.t_ref_s)
            R1 = tr.range_ref_m + v * (t1 - tr.t_ref_s)
            ta, tb = 2.0 * R0 / (c + v), 2.0 * R1 / (c + v)
            out.append((min(ta, tb), max(ta, tb), abs(v)))
        else:
            tau = 2.0 * tr.range_m / c
            out.append((tau, tau, 0.0))
    return out


def aaf_scene_components(result, aaf):
    """The 6.5 components of an E5 scene (static, constant-velocity, OSCILLATING, any waveform incl. SFCW; real or I/Q) for the declared
    `stage6.AAFSpec` (fs_hz, band_of_interest_hz, range_of_interest_m, include_transition, include_sum, guard_hz, extra_components),
    each built by the ACCEPTED if_aaf constructor on configuration values and E5 amplitudes. Returns (components, fb_max BeatBudget,
    dopplers {target: |f_D|max}, tau ranges, sfcw band or None). SYNTHETIC.
      * beyond-range echo (tau_i > tau_max of the range of interest): a tone |f_b| = |-S D + f_D| (constant velocity: f_D the mean Doppler
        over the record); for an oscillating or fast target a BAND [|f_c| - |f_D|max, |f_c| + |f_D|max] about the range beat |f_c| (the
        accepted OutOfBandComponent with f_lo < f_hi);
      * transition beat (sawtooth / triangle): the accepted `transition_beat` at the smallest and largest |D| of the record, merged into one band;
      * SFCW step transition (DERIVED here): at a dwell boundary the LO has stepped to f_{s+1} while the echo (delay |D| < T_step) is still at
        f_s, so for |D| the beat is f_s - f_{s+1}: a burst of duration |D|, repetition T_step, band [min, max] of |f_{s+1} - f_s| over the
        repetition (the wrap step f_{N-1} -> f_0 included), amplitude the largest target amplitude;
      * leakage, feedthrough and sum rows as the accepted stage6.aaf_scene_components (same Stage 5 fields);
      * fb_max: if_aaf.fb_max with f_doppler_max_hz = max_i if_aaf.doppler_max_hz(v_max,i, f_rf,max) ('exact' model, the larger sign).
    Real-channel results only (I/Q: REFUSED 'architecture', as the accepted Stage 6). Refusals: ExtIFRefusal 'result', 'architecture', 'aaf'; a ValueError of an
    accepted 6.5 constructor that carries no `.parameter` (e.g. if_aaf.transition_beat: sawtooth with 0 < T_idle < |D|, transition beat not
    derived) is re-raised as ExtIFRefusal('aaf', ...) with the original message and cause; an accepted refusal that already names a
    parameter propagates unchanged."""
    res = _need_result(result)
    if res.architecture != "real":
        raise ExtIFRefusal("architecture", "the alias analysis of an I/Q scene is not wired (the accepted Stage 6 refuses it as well: the I/Q "
                                           "result objects carry other leakage / sum fields); analyse the real-channel version of the scene")
    if not isinstance(aaf, _st6.AAFSpec):
        raise ExtIFRefusal("aaf", "must be a stage6.AAFSpec")
    cfg = res.config
    sc = cfg.scene
    w = sc.waveform
    wk = _wkind(w)
    c = float(sc.c)
    sig = res.signal
    tg = sig.targets
    tau_rx, tau_lo = float(res.rx_delay_s), float(res.lo_delay_s)
    t = np.asarray(res.t_s, dtype=float)
    ranges = _tau_range(sc, float(t[0]), float(t[-1]))
    if wk == "cw":
        f0, B, Tc, Ti, S = float(w.f_max), 0.0, None, 0.0, 0.0
        f_rf_max = f0
    elif wk == "sfcw":
        f0, B, Tc, Ti, S = float(w.f_min), float(w.f_max - w.f_min), None, 0.0, 0.0
        f_rf_max = float(w.f_max)
    else:
        f0, B, Tc, Ti = float(w.cfg.f0), float(w.cfg.B), float(w.cfg.Tc), float(w.cfg.T_idle)
        S = B / Tc
        f_rf_max = float(w.cfg.f_max)
    dopp = {}
    for i, (tmin, tmax, vm) in enumerate(ranges):
        # the accepted doppler_max_hz hard-codes the speed of light; 2 v f / (c - v) with the scene's c equals it for v' = v C0 / c (exact)
        dopp[f"target{i}"] = _named_aaf(_aaf.doppler_max_hz, vm * _aaf.C0 / c, f_rf_max, "exact") if vm > 0.0 else 0.0
    fdmax = max(dopp.values()) if dopp else 0.0
    env = np.atleast_2d(np.abs(np.asarray(res.target_rf_phasor_v))) * float(res.voltage_conversion)
    tau_roi = None
    if aaf.range_of_interest_m is not None:
        tau_roi = 2.0 * _real(aaf.range_of_interest_m, "range_of_interest_m", positive=True) / c
    trans_ok = wk in ("sawtooth", "triangle")
    inc_tr = (trans_ok or wk == "sfcw") if aaf.include_transition is None else bool(aaf.include_transition)
    if aaf.include_transition is True and wk == "cw":
        raise ExtIFRefusal("aaf", "include_transition=True: a CW scene has no transition (rule C6: no silently ignored parameter)")
    comps = []
    t_idle = Ti if wk == "sawtooth" else 0.0
    sfcw_band = None
    for i, (tmin, tmax, vm) in enumerate(ranges):
        amp = float(np.nanmax(env[i])) if np.any(np.isfinite(env[i])) else 0.0
        fD = float(np.nanmean(np.asarray(res.doppler_frequency_hz)[i])) if wk != "cw" or vm > 0.0 else 0.0
        if tau_roi is not None and tmin > tau_roi:
            # tone(s) of the accepted constructor at both ends of the record's delay range and for every segment slope (the triangle has
            # +S and -S), merged into ONE band widened by the Doppler allowance |f_D|max (the accepted constructor takes one tone)
            slopes = (S, -S) if wk == "triangle" else (S,)
            tones = [_named_aaf(_aaf.beyond_range_echo, f"target{i} beyond range", sl, tt, amp, tau_max_s=tau_roi, tau_rx_s=tau_rx, tau_lo_s=tau_lo,
                                            f_doppler_hz=fD) for sl in slopes for tt in (tmin, tmax)]
            fc = tones[0]
            f_lo = max(0.0, min(x.f_lo_hz for x in tones) - dopp[f"target{i}"])
            f_hi = max(x.f_hi_hz for x in tones) + dopp[f"target{i}"]
            fc = dataclasses.replace(fc, f_lo_hz=f_lo, f_hi_hz=f_hi,
                                     derivation=fc.derivation + f"; band over the record: tau in [{tmin!r}, {tmax!r}] s, slopes {slopes!r} Hz/s and "
                                                                f"|f_D| <= {dopp[f'target{i}']!r} Hz")
            comps.append(fc)
        if inc_tr and trans_ok:
            ca = _named_aaf(_aaf.transition_beat, f"target{i} transition", B, Tc, tmin, amp, tau_rx_s=tau_rx, tau_lo_s=tau_lo, waveform=wk,
                                      t_idle_s=t_idle)
            cb = _named_aaf(_aaf.transition_beat, f"target{i} transition", B, Tc, tmax, amp, tau_rx_s=tau_rx, tau_lo_s=tau_lo, waveform=wk,
                                      t_idle_s=t_idle)
            fdi = dopp[f"target{i}"]
            if ca.f_lo_hz != cb.f_lo_hz or ca.f_hi_hz != cb.f_hi_hz or fdi > 0.0:
                # band over the record (|D| varies with the motion) widened by the Doppler offset of the echo frequency |f_echo - f(t_tx)| <= |f_D|max
                ca = dataclasses.replace(ca, f_lo_hz=max(0.0, min(ca.f_lo_hz, cb.f_lo_hz) - fdi), f_hi_hz=max(ca.f_hi_hz, cb.f_hi_hz) + fdi,
                                         duration_s=max(ca.duration_s, cb.duration_s),
                                         derivation=ca.derivation + f"; band over the record (|D| varies with the motion), widened by "
                                                                    f"|f_D|max = {fdi!r} Hz")
            comps.append(ca)
    if inc_tr and wk == "sfcw":
        fr = np.asarray(w.step_frequencies(), dtype=float)
        steps = np.abs(np.diff(np.concatenate([fr, fr[:1]])))
        sfcw_band = (float(np.min(steps)), float(np.max(steps)))
        for i, (tmin, tmax, vm) in enumerate(ranges):
            amp = float(np.nanmax(env[i])) if np.any(np.isfinite(env[i])) else 0.0
            dabs = max(abs(tmin + tau_rx - tau_lo), abs(tmax + tau_rx - tau_lo))
            if not dabs < float(w.T_step):
                raise ExtIFRefusal("aaf", f"SFCW target {i}: |D| = {dabs!r} s is not < T_step = {float(w.T_step)!r} s (the step-transition "
                                          "burst is not derived beyond one dwell)")
            fdi = dopp[f"target{i}"]
            comps.append(_named_aaf(
                _aaf.OutOfBandComponent, f"target{i} step transition", "transition_beat", max(0.0, sfcw_band[0] - fdi), sfcw_band[1] + fdi, amp,
                "SFCW dwell boundary: LO already at f_{s+1}, echo (delay |D|) still at f_s: beat |f_{s+1} - f_s| for |D| per dwell "
                f"(band over the repetition, wrap step included, widened by |f_D|max = {fdi!r} Hz), |D| = {dabs!r} s", duration_s=dabs,
                repetition_s=float(w.T_step)))
    nleak = len(cfg.leakage.paths)
    if nleak:
        fb = np.atleast_2d(np.asarray(sig.leakage_beat_frequency_hz, dtype=float))
        intr = np.atleast_2d(np.asarray(sig.leakage_in_transition, dtype=bool))
        lenv = np.atleast_2d(np.asarray(sig.leakage_difference_envelope_v))
        dl = np.atleast_1d(np.asarray(sig.leakage_differential_delay_s, dtype=float))
        for j in range(nleak):
            f = np.abs(fb[j][~intr[j] & np.isfinite(fb[j])])
            if f.size == 0:
                raise ExtIFRefusal("aaf", f"leakage path {j} has no beat sample outside its transitions; declare its component in extra_components")
            fm = float(np.max(f))
            tol_f = 1e-9 * max(1.0, fm)
            if not bool(np.all((np.abs(f - fm) <= tol_f) | (f <= tol_f))):
                raise ExtIFRefusal("aaf", f"the beat of leakage path {j} takes more than one non-zero value outside its transitions; "
                                          "declare its component in extra_components")
            amp = _st6._peak(lenv[j])
            comps.append(_named_aaf(_aaf.tone_component, f"leak{j} beat", fm, amp, source="leakage_tone",
                                             derivation="Stage 5 leakage_beat_frequency_hz: the one non-zero value outside the leakage "
                                                        "transitions; amplitude max |leakage difference envelope|"))
            if inc_tr and trans_ok:
                dj = float(np.max(np.abs(dl[j]))) if dl.ndim == 1 else _st6._peak(dl[j])
                comps.append(_named_aaf(_aaf.transition_beat, f"leak{j} transition", B, Tc, dj, amp, waveform=wk, t_idle_s=t_idle))
    for k in range(len(cfg.leakage.feedthrough)):
        famp = np.atleast_2d(np.asarray(sig.feedthrough_amplitude_v))
        comps.append(_named_aaf(_aaf.feedthrough_component, f"feed{k}", f0, B, _st6._peak(famp[k])))
    if aaf.include_sum is None or aaf.include_sum:
        amp_s = _st6._peak(tg.sum_amplitude_v)
        if nleak:
            ls = np.atleast_2d(np.asarray(sig.leakage_sum_amplitude_v))
            amp_s += math.fsum(_st6._peak(ls[j]) for j in range(nleak))
        comps.append(_named_aaf(_aaf.sum_component, "sum region", f0, B, amp_s, f_doppler_max_hz=fdmax))
    tau_max = tau_roi if tau_roi is not None else max(r[1] for r in ranges)
    tau_min = 0.0 if tau_roi is not None else min(r[0] for r in ranges)
    fbm = _named_aaf(_aaf.fb_max, S, tau_max, tau_min_s=tau_min, tau_rx_s=tau_rx, tau_lo_s=tau_lo, f_doppler_max_hz=fdmax, guard_hz=aaf.guard_hz)
    return tuple(comps), fbm, MappingProxyType(dopp), MappingProxyType({f"target{i}": (r[0], r[1]) for i, r in enumerate(ranges)}), sfcw_band


def aaf_analysis(result, chain, aaf) -> AAFScene:
    """Alias table, white-noise fold fraction and f_b,max (with the Doppler term) of an E5 scene for `chain` and the declared
    `stage6.AAFSpec` (REUSES if_aaf.alias_table / noise_fold_fraction / fb_max). `aaf.extra_components` are appended. Refusals: ExtIFRefusal
    'aaf' for an empty component list; a nameless ValueError of the accepted 6.5 functions becomes ExtIFRefusal('aaf', ...) (as
    `aaf_scene_components`), a refusal that names its parameter propagates unchanged."""
    comps, fbm, dopp, taus, sband = aaf_scene_components(result, aaf)
    comps = tuple(comps) + tuple(aaf.extra_components)
    if not comps:
        raise ExtIFRefusal("aaf", "no component to analyse")
    ch = _as_chain(chain, "chain")
    tab = _named_aaf(_aaf.alias_table, ch, aaf.fs_hz, comps, aaf.band_of_interest_hz)
    fold = _named_aaf(_aaf.noise_fold_fraction, ch, aaf.fs_hz)
    return AAFScene(components=comps, fb_max=fbm, doppler_max_hz=dopp, alias_table=tab, fold=fold, tau_range_s=taus, not_covered=NOT_COVERED,
                    sfcw_transition_band_hz=sband)


# ====================================================================================================== (4) signals and spectra
@dataclass(frozen=True, eq=False)
class IFSpectra:
    """Signals and spectra before / after the chain on a COMMON time axis (signal-only). SYNTHETIC.

    t_s, input, output (the analog samples; masked output NaN); selection (start, stop): the contiguous run used for the spectra
    (the longest run of unmasked samples, excluding warm-up samples unless exclude_warm_up=False; see signal_spectra), n_excluded (never filled, never interpolated); spectrum_in
    / spectrum_out: dsp_spectrum.Spectrum (kind 'amplitude' or 'psd', window, n_fft, one-sided real / two-sided I/Q); normalization: the
    stated scaling (amplitude: |X_w| / sum w, a bin-centred tone of peak A reads A; psd: |X_w|^2 / (f_s sum w^2) V^2/Hz); transfer_h:
    the chain's analytic response H(f) on the spectrum frequency axis (signed for I/Q; H(-f) = conj H(f)), ratio_out_over_in
    |Y| / |X| for comparison. resolution_hz = f_s / N = 1/T_obs (zero padding does not improve it)."""
    t_s: np.ndarray
    architecture: str
    input_signal: object
    output_signal: object
    selection: tuple
    n_excluded: int
    spectrum_in: object
    spectrum_out: object
    normalization: str
    window_name: str
    transfer_h: np.ndarray
    transfer_mag_db: np.ndarray
    resolution_hz: float
    fs_hz: float
    notes: tuple
    label: str = LABEL
    scope: str = SCOPE
    role: str = SIGNAL_ROLE
    noise_included: bool = False
    noise_omitted: bool = False
    noise_note: str = NOISE_NOTE_SIGNAL_ONLY


def _uniform(t):
    if t.shape[0] < 2:
        raise ExtIFRefusal("t_s", "fewer than two instants")
    dt = np.diff(t)
    if not bool(np.all(dt > 0.0)):
        raise ExtIFRefusal("t_s", "instants must be strictly increasing")
    m = float(np.mean(dt))
    if not bool(np.all(np.abs(dt - m) <= 8.0 * EPS * float(np.max(np.abs(t))) + 1e-12 * m)):
        raise ExtIFRefusal("t_s", "the spectra need a uniform grid (the Stage 8 spectra assume t_k = t_0 + k / f_s)")
    return 1.0 / m


def _longest_run(ok):
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return None
    br = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[br + 1]])
    ends = np.concatenate([idx[br], [idx[-1]]])
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k]) + 1


def signal_spectra(sig: FilteredChannels, *, window=None, n_fft=None, normalization="amplitude", exclude_warm_up=True) -> IFSpectra:
    """Spectra of the input and the output of the chain (REUSES dsp_spectrum.amplitude_spectrum / periodogram, dsp_window.make_window)
    over the longest contiguous run of samples that are unmasked (and, with exclude_warm_up, not warm-up), reported and never filled.
    window: None (rectangular), a name of dsp_window.make_window or an ndarray. Needs a uniform grid. Consumes the SIGNAL-ONLY view; the
    chain response H(f) is the accepted if_cascade.chain_response; no theory object is an argument. Refusals ('sig', 'normalization',
    'window', 't_s', 'record')."""
    if not isinstance(sig, FilteredChannels):
        raise ExtIFRefusal("sig", "must be a FilteredChannels (ExtendedIFResult.channels()): signal-only input")
    _ms.reject_ground_truth(sig, parameter="sig")
    if normalization not in ("amplitude", "psd"):
        raise ExtIFRefusal("normalization", "must be 'amplitude' or 'psd'")
    t = np.asarray(sig.t_s)
    fs = _uniform(t)
    iq = sig.architecture == "iq"
    xin = (np.asarray(sig.input_i_v) + 1j * np.asarray(sig.input_q_v)) if iq else np.asarray(sig.input_v)
    xout = np.asarray(sig.output_z_v) if iq else np.asarray(sig.output_v)
    ok = ~np.asarray(sig.masked) & np.isfinite(xin) & np.isfinite(xout)
    if exclude_warm_up:
        ok &= ~np.asarray(sig.warm_up)
    run = _longest_run(ok)
    if run is None or run[1] - run[0] < 8:
        raise ExtIFRefusal("record", "fewer than 8 contiguous unmasked samples (masked samples are never interpolated)")
    a, b = run
    n = b - a
    if isinstance(window, str):
        wv = _win.make_window(window, n)
        wname = window
    elif window is None:
        wv, wname = None, "rectangular"
    else:
        wv = np.asarray(window, dtype=float)
        if wv.shape != (n,):
            raise ExtIFRefusal("window", f"an array window must have the selected length {n}")
        wname = "custom"
    fn = _spec.amplitude_spectrum if normalization == "amplitude" else _spec.periodogram
    kw = dict(n_fft=n_fft, onesided=None if not iq else False)
    s_in = fn(xin[a:b], fs, wv, **kw)
    s_out = fn(xout[a:b], fs, wv, **kw)
    f = np.asarray(s_in.freq_hz)
    notes = []
    h = np.full(f.shape, np.nan + 0j)
    mag = np.full(f.shape, np.nan)
    notes.append("ratio |Y|/|X| equals |H| only for stationary lines far from the record ends (windowed finite record: leakage and "
                 "transients); H is the steady-state response")
    notes.append(f"resolution cell f_s/N = {fs / n:.6g} Hz; zero padding never improves it")
    return IFSpectra(t_s=_ro(t[a:b]), architecture=sig.architecture, input_signal=_ro(xin[a:b]), output_signal=_ro(xout[a:b]), selection=(a, b),
                     n_excluded=int(t.shape[0] - n), spectrum_in=s_in, spectrum_out=s_out, normalization=normalization, window_name=wname,
                     transfer_h=_ro(h), transfer_mag_db=_ro(mag), resolution_hz=fs / n, fs_hz=fs, notes=tuple(notes),
                     noise_included=bool(sig.noise_included), noise_omitted=bool(sig.noise_omitted), noise_note=str(sig.noise_note))


def chain_transfer_on(chain, freq_hz):
    """Analytic H(f) of `chain` (IFChain or filter, mixer plane) at signed frequencies (H(-f) = conj H(f)); the accepted
    if_cascade.chain_response. Returns (h complex, mag_db, phase_rad, group_delay_s). SYNTHETIC."""
    ch = _as_chain(chain, "chain")
    f = np.asarray(freq_hz, dtype=float)
    r = _cas.chain_response(ch, np.abs(f))
    h = np.where(f >= 0.0, r.h, np.conj(r.h))
    ph = np.where(f >= 0.0, r.phase_rad, -r.phase_rad)
    return h, np.asarray(r.mag_db), ph, np.asarray(r.group_delay_s)


def spectra_with_response(sig, chains, **kw) -> IFSpectra:
    """signal_spectra plus the analytic response of `chains` on the spectrum axis: `chains` is the chain (real) or (chain_i, chain_q)
    (I/Q: the response of the I branch is reported; mismatched branches are compared line by line with if_iq.iq_line_response)."""
    sp = signal_spectra(sig, **kw)
    chain = chains[0] if isinstance(chains, (tuple, list)) else chains
    h, mag, _ph, _gd = chain_transfer_on(chain, np.asarray(sp.spectrum_in.freq_hz))
    return dataclasses.replace(sp, transfer_h=_ro(h), transfer_mag_db=_ro(mag))


# ====================================================================================================== (5) beats
@dataclass(frozen=True, eq=False)
class TheoreticalBeats:
    """Theoretical per-target beat frequencies (THEORY side; NEVER an estimator input). beat_hz (N_t, N): the accepted Stage 5 per-target
    beat f_b = f_echo - f_LO (signed, project convention; oscillating rows: the E3a exact Doppler through E5); doppler_hz (N_t, N): f_D;
    t_s; names. uncertain: the mask. SYNTHETIC."""
    t_s: np.ndarray
    beat_hz: np.ndarray
    doppler_hz: np.ndarray
    names: tuple
    uncertain: np.ndarray
    role: str = THEORY_ROLE
    label: str = LABEL

    def window_mean(self, t_lo, t_hi):
        """Mean over the finite, certain samples in [t_lo, t_hi] per target (NaN if none)."""
        m = (self.t_s >= t_lo) & (self.t_s <= t_hi) & ~self.uncertain
        out = []
        for row in self.beat_hz:
            v = row[m & np.isfinite(row)]
            out.append(float(np.mean(v)) if v.size else math.nan)
        return np.array(out)


def theoretical_beats(result) -> TheoreticalBeats:
    """Theoretical beat frequencies of every target of an E5 result: the accepted Stage 5 `beat_frequency_hz` / `doppler_frequency_hz`
    arrays (no formula of its own). SYNTHETIC; THEORY side."""
    res = _need_result(result)
    return TheoreticalBeats(t_s=_ro(res.t_s), beat_hz=_ro(np.atleast_2d(res.beat_frequency_hz)),
                            doppler_hz=_ro(np.atleast_2d(res.doppler_frequency_hz)),
                            names=tuple(f"target{i}" for i in range(np.atleast_2d(res.beat_frequency_hz).shape[0])),
                            uncertain=_ro(np.asarray(res.uncertain, dtype=bool)))


@dataclass(frozen=True, eq=False)
class BeatEstimate:
    """A signal-estimated beat: the Stage 8 `dsp_tone.fit_tone` on the filtered samples of a window. f_hz (real channel: in [0, f_s/2],
    the sign is not observable; I/Q: signed); tone: the ToneEstimate; window_s, n, fs_hz, resolution_hz (1 / T_obs); selection. Consumes
    only a FilteredChannels. noise_included / noise_omitted / noise_note are copied from that view (an estimate on a noise-free view of a scene
    that carries noise says so: noise_omitted True, OPTIMISTIC). SYNTHETIC; estimate (no bound)."""
    f_hz: float
    signed: bool
    tone: object
    window_s: tuple
    n: int
    fs_hz: float
    resolution_hz: float
    branch: str
    conditions: str
    label: str = LABEL
    role: str = SIGNAL_ROLE
    noise_included: bool = False
    noise_omitted: bool = False
    noise_note: str = NOISE_NOTE_SIGNAL_ONLY


def estimate_beat(sig: FilteredChannels, *, window_s=None, f_bracket_hz=None, source="output", exclude_warm_up=True) -> BeatEstimate:
    """Single-tone beat estimate of the chain output (source 'output') or input (source 'input') over the unmasked samples of `window_s`
    (t_lo, t_hi; None = the longest valid run), by the accepted dsp_tone.fit_tone on a dsp_record.from_arrays record (an ideally sampled
    analog record: NOT a Stage 7 ADC record, input_certified False). The estimator takes NO theory object. Refusals ('sig', 'source',
    'record')."""
    if not isinstance(sig, FilteredChannels):
        raise ExtIFRefusal("sig", "must be a FilteredChannels (signal-only)")
    _ms.reject_ground_truth(sig, parameter="sig")
    if source not in ("output", "input"):
        raise ExtIFRefusal("source", "must be 'output' or 'input'")
    t = np.asarray(sig.t_s)
    fs = _uniform(t)
    iq = sig.architecture == "iq"
    if source == "output":
        x = np.asarray(sig.output_z_v) if iq else np.asarray(sig.output_v)
    else:
        x = (np.asarray(sig.input_i_v) + 1j * np.asarray(sig.input_q_v)) if iq else np.asarray(sig.input_v)
    ok = np.isfinite(x) & ~np.asarray(sig.masked)
    if exclude_warm_up and source == "output":
        ok &= ~np.asarray(sig.warm_up)
    if window_s is not None:
        ok &= (t >= float(window_s[0])) & (t <= float(window_s[1]))
    run = _longest_run(ok)
    if run is None or run[1] - run[0] < 8:
        raise ExtIFRefusal("record", "fewer than 8 contiguous valid samples in the window (masked samples are never interpolated)")
    a, b = run
    rec = _rec.from_arrays(x[a:b], fs, float(t[a]), t_s=t[a:b])
    est = _tone.fit_tone(rec, f_bracket_hz=f_bracket_hz)
    cond = (f"resolution 1/T_obs = {rec.bin_spacing!r} Hz; single-tone hypothesis over the window (a moving target's beat varies inside it: the "
            "estimate is a window-averaged frequency); " + ("real channel: |f_b| only" if not iq else "I/Q: line at +f_b"))
    return BeatEstimate(f_hz=float(est.f_hz), signed=iq, tone=est, window_s=(float(t[a]), float(t[b - 1])), n=int(b - a), fs_hz=fs,
                        resolution_hz=float(rec.bin_spacing), branch="iq" if iq else "real", conditions=cond,
                        noise_included=bool(sig.noise_included),
                        noise_omitted=bool(sig.noise_omitted), noise_note=str(sig.noise_note))


@dataclass(frozen=True, eq=False)
class BeatCheck:
    """Comparison of a signal-estimated beat with the theoretical beats of the window (AFTER the estimate). theory_hz per target (window
    mean), compared (|theory| for a real channel), difference_hz, difference_bins = difference x T_obs, nearest target, within_one_bin.
    SYNTHETIC; indicator, no bound."""
    estimate_hz: float
    theory_hz: np.ndarray
    compared_hz: np.ndarray
    difference_hz: np.ndarray
    difference_bins: np.ndarray
    nearest_target: int
    within_one_bin: np.ndarray
    resolution_hz: float
    note: str
    label: str = LABEL


def compare_beat(estimate: BeatEstimate, theory: TheoreticalBeats) -> BeatCheck:
    """Compare `estimate` with `theory` over the estimate's window (theory is a separate argument used only here)."""
    if not isinstance(estimate, BeatEstimate) or not isinstance(theory, TheoreticalBeats):
        raise ExtIFRefusal("estimate", "needs a BeatEstimate and a TheoreticalBeats")
    th = theory.window_mean(*estimate.window_s)
    cmp_ = th if estimate.signed else np.abs(th)
    d = estimate.f_hz - cmp_
    bins = d / estimate.resolution_hz
    near = int(np.nanargmin(np.abs(d))) if np.any(np.isfinite(d)) else -1
    note = ("real channel: the sign of f_b is not observable, compared with |theory|" if not estimate.signed else
            "I/Q: signed comparison (line at +f_b)")
    return BeatCheck(estimate_hz=estimate.f_hz, theory_hz=_ro(th), compared_hz=_ro(cmp_), difference_hz=_ro(d), difference_bins=_ro(bins),
                     nearest_target=near, within_one_bin=_ro(np.abs(bins) <= 1.0), resolution_hz=estimate.resolution_hz, note=note)


# ====================================================================================================== (6) time-frequency data
@dataclass(frozen=True, eq=False)
class TimeFrequencyData:
    """DATA for time-frequency representations (the STFT itself is E8a): the time axis, the signal-only samples before / after the chain
    with their masks, and (THEORY side, a separate field) the instantaneous theoretical beat frequency of every target. The filter's
    description (family, kind, order, f_c per section) and the memory horizon are kept so that warm-up and mask are never lost. SYNTHETIC."""
    t_s: np.ndarray
    architecture: str
    input_signal: object
    output_signal: object
    masked: np.ndarray
    warm_up: np.ndarray
    chain_description: tuple
    memory_horizon_s: float
    fs_hz: float
    instantaneous_frequency_hz: object
    theory_names: tuple
    theory_role: str
    label: str = LABEL
    noise_included: bool = False
    noise_omitted: bool = False
    noise_note: str = NOISE_NOTE_SIGNAL_ONLY
    note: str = ("signal arrays are signal-only; instantaneous_frequency_hz is THEORY (never an estimator input); an STFT of this data is "
                 "E8a")


def tf_data(sig: FilteredChannels, theory: TheoreticalBeats | None = None) -> TimeFrequencyData:
    """Pack the signal-only channels and (optionally) the theoretical instantaneous frequency for a time-frequency representation."""
    if not isinstance(sig, FilteredChannels):
        raise ExtIFRefusal("sig", "must be a FilteredChannels (signal-only)")
    _ms.reject_ground_truth(sig, parameter="sig")
    t = np.asarray(sig.t_s)
    iq = sig.architecture == "iq"
    xin = (np.asarray(sig.input_i_v) + 1j * np.asarray(sig.input_q_v)) if iq else np.asarray(sig.input_v)
    xout = np.asarray(sig.output_z_v) if iq else np.asarray(sig.output_v)
    inst, names = None, ()
    if theory is not None:
        if not isinstance(theory, TheoreticalBeats):
            raise ExtIFRefusal("theory", "must be a TheoreticalBeats")
        if theory.t_s.shape != t.shape or not np.array_equal(theory.t_s, t):
            raise ExtIFRefusal("theory", "the theory time axis must be the signal time axis")
        inst, names = _ro(theory.beat_hz), theory.names
    return TimeFrequencyData(t_s=_ro(t), architecture=sig.architecture, input_signal=_ro(xin), output_signal=_ro(xout), masked=_ro(sig.masked),
                             warm_up=_ro(sig.warm_up), chain_description=sig.chain_description, memory_horizon_s=float(sig.memory_horizon_s),
                             fs_hz=_uniform(t), instantaneous_frequency_hz=inst, theory_names=names, theory_role=THEORY_ROLE,
                             noise_included=bool(sig.noise_included), noise_omitted=bool(sig.noise_omitted), noise_note=str(sig.noise_note))





