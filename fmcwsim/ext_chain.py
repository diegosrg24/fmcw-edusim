"""E9 - Final scientific integration of the extension campaign: Generation -> TX -> propagation -> targets -> RX -> mixer -> IF -> ADC -> DSP
(fmcwsim/ext_chain.py). SYNTHETIC.

Notes: build_ext/E9/IMPLEMENTATION_NOTES.md. This module only COMPOSES blocks that already exist and adds no physics, no estimator and no formula of
its own:

    generator + TX     wave_spectrum.signal_spectrum / line_spectrum (E1) and tx_chain.TransmitChain (Stage 2: signal, envelope, EIRP)
    antenna factors    antenna_pattern.effective_target_reflection (E2): the pattern / polarization factors enter the scene as the accepted
                       Gamma_eff = Gamma sqrt(f_t f_r PLF) of a MotionTargetSpec (no pattern phase)
    echoes + truth     motion_scene.simulate (E3b: per-target echoes and their coherent sum, a REAL stage3.Stage3Result) and, SEPARATELY,
                       motion_scene.ground_truth (GroundTruth, EVALUATION ONLY)
    mixer + noise      ext_mixer.simulate (E5: accepted Stage 4 / 5 blocks through the seam, E4 seeded noise at the IF)
    IF chain           ext_if.propagate (E6: accepted if_iq.propagate_chain with the declared input bounds)
    ADC                adc_nonideal.convert / convert_iq (E7; with every impairment off = adc.quantize bit for bit)
    DSP                dsp_record.from_adc_output + dsp_motion / dsp_tf / dsp_sfcw / dsp_iqcorr (E8) and stage8.process, on the DIGITALIZED record only

ONE entry point, `run(scenario)`. It returns an `ExtendedRun` that holds every accessible intermediate and an explicit SUPPORT MATRIX of the run:
which stage was evaluated, which was not requested, and which was NOT_EVALUATED with the reason. The module-level `SUPPORT_MATRIX` lists which
COMBINATIONS are SUPPORTED, REFUSED (named parameter) or NOT_EVALUATED, each with its evidence (a test of tests/test_ext_e9_*.py that triggers it).
Unsupported combinations are REFUSED with `ExtChainRefusal(.parameter)`; the refusals of the accepted blocks (E3b `MotionRefusal`, E4
`NoiseTimeRefusal`, E5 `ExtMixerRefusal`, E6 `ExtIFRefusal` / propagate_chain `ValueError.details`, E7 `ADCNonidealRefusal`, E8 refusals) propagate
UNCHANGED with their own `.parameter`.

CRITICAL ESTIMATOR RULE. The DSP steps receive ONLY the `dsp_record.SampledRecord` that `from_adc_output` builds from the ADC codes / levels
(`apply_dsp(source, step)` refuses anything else, ground-truth and scene objects by name, parameter 'source'). The ground truth lives in
`ExtendedRun.truth` (a separate object, `None` with `run(..., with_truth=False)`), is computed AFTER the digital record exists, and is used only by
`evaluate(run)`, which compares the finished estimates with it. Tests show the estimates are bit-identical with the truth altered or absent.

NOTHING HERE IS CERTIFIED. `ExtendedRun.certified` is always False and `certification_reasons` lists why (the oscillating-row analog bound is
DERIVED_CONDITIONAL, the filtered noise has NO bound, the record is built from ADC output without the Stage 7 Nyquist / bound flags, ...).
`Scenario.require_certified_bounds=True` REFUSES (parameter 'require_certified_bounds') every configuration in which a derived bound would be
carried into an uncertified one (oscillating row, noise, jitter / aperture / dither, ...). Statistical values (CRB-type) of the E8 estimators are
labelled MODEL there and are never turned into bounds here. `evaluate` reports recovered-versus-truth errors NEXT TO the derived estimator
uncertainty and never states an accuracy tighter than it.

PHASE B ROUTING (PB4; no physics added). (1) An oscillating target on a sawtooth / triangle / SFCW waveform THROUGH an IF chain is routed through the PB1 derived declared inputs only with the
explicit opt-in `OscSweptIFSpec` (ext_if.propagate(..., oscillating_swept='derived')); a plain `IFSpec` keeps the E6 refusal (parameter 'waveform'; tests of E6 / PB3 / E9 pin the default).
The output bound is DERIVED_CONDITIONAL (never certified); the 'periodic' start is VERIFIED only for the commensurate scenes of PB6b (S-OSC-SWEPT-IF-PERIODIC; `propose_period(scenario)`
gives the smallest period) and REFUSED otherwise (R-OSC-SWEPT-IF-PERIODIC, parameter if_spec.initial_state, `.condition`); the refusals of the accepted propagator that name an IFSpec
choice are re-raised as ExtChainRefusal with the parameter (output tolerance, input-sample error); a bound not smaller than the peak output is stated in a warning. Support matrix entries:
S-OSC-SWEPT-IF, R-OSC-SWEPT-IF (default), S-OSC-SWEPT-IF-PERIODIC, R-OSC-SWEPT-IF-PERIODIC, R-IF-BOUND-TOLERANCE, R-OSC-SFCW-COHERENT-INPUT-ERROR; N-OSC-BOUND stays NOT_EVALUATED /
DERIVED_CONDITIONAL. (2) DSP route `sfcw_displacement` (PB3 displacement_from_sfcw + analyze_sfcw_oscillation; the PLAIN route REFUSES a real record, parameter 'record'; PB6g: with the
opt-in `range_band_m` (a DECLARED positive range band) it runs the PB6c real-record route displacement_from_sfcw_real, S-SFCW-DISPLACEMENT-REAL-BAND, whose premises are
R-SFCW-REAL-BAND / N-SFCW-REAL-PREMISE); `taper_correction` of displacement_from_fmcw is accepted by the fmcw route; any step may
analyse an explicit sub-record `record_window_s` (the chain start-up transient left out, never interpolated). (3) evaluate() compares the SFCW displacement and, behind a chain, the FMCW
displacement with the truth AFTER the estimates, NEXT TO the derived uncertainty: the chain group delay at the beat (first-order delayed truth and the first-order SCALE term -x_r S tau_g / f_eff of
the declared window-centre carrier, DERIVED in-project) are reported beside the raw error, never merged and never tighter than the resolution. Named reference scenarios: fmcwsim/ext_reference.py.

AC COUPLING. A chain whose DC gain is zero (a high-pass section, H(0) = 0) removes the static line a J0(beta) of a CW I/Q record: arg(z) is then NOT
the motion phase, so `cw_displacement` with dc='none' (HYPOTHESIS: no static component) behind such a chain is REFUSED (parameter 'dc'); the DC-immune
`cw_sidebands` route is the supported recovery (its amplitude carries the chain's line-ratio distortion |H(2 f_m)| / |H(f_m)|, reported by `evaluate`).
dc='fit' behind an AC-coupled chain is NOT validated (the circle is not preserved by the HPF / LPF response at the line frequencies: measured amplitude
errors of 6 % to 36 % for a 0.05 Hz HPF + 1 Hz LPF at beta = 0.3 ... 3.0): it is allowed, with a warning, never refused silently as wrong. `evaluate`'s small-signal "through the chain" reference is normalised by H(0)
(a scalar DC gain does not change arg z) and is NOT_EVALUATED when H(0) = 0. `IFSpec(noise='exclude')` leaves the E4 realization out of the record: the
'noise' stage is NOT_EVALUATED and the record is noise-free (OPTIMISTIC), stated in a warning.

BACKWARD COMPATIBILITY (scope of the claim). The extended path reproduces the accepted chain BITWISE for Stage 5 (the E5 seam runs the accepted mixers), for
the Stage 6 route 6.3 (real multi-section chain) with stationary targets, and for stationary targets in general (Stage 7 codes, Stage 8 maps). For a real
sawtooth with CONSTANT-VELOCITY targets through a single low-pass the extended E6 path and the accepted Stage 6.2b route DIFFER (measured: peak 0.457 V on a
33 V signal; the Stage 6 deviation bound of about 21 V makes a "sum of declared bounds" criterion vacuous there): the extended output is the one that agrees
with an independent exact response (scipy.signal.lsim, 2.3e-7 V), so it is compared with that response, never with the 6.2b bound. The accepted Stage 6 also
REFUSES several moving-target combinations that the extended path runs (support-matrix entry R-LEGACY-IQ-MOVING and the multi-section moving real case).

CLASSIFICATION. exact relation: the composition order, the analog grid / nominal grid relation; model approximation: every inherited block's model;
numerical discretization: the spline evaluation of the dense analog record at jittered instants (ESTIMATE of its error is reported, not a bound);
educational simplification: scaled (c = 1000 m/s, kHz carrier) scenes where RF-rate sampling is needed. Laboratory values are EXAMPLES or UNKNOWN; only
the 0.2 Hz oscillation frequency is the researcher's case. No hardware claim. Clutter modelling is DEFERRED and NOT authorized (REFUSED, 'clutter').
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import scipy.interpolate as _spi

from . import adc as _adc
from . import adc_nonideal as _an
from . import antenna_pattern as _ap
from . import dsp_iqcorr as _iqc
from . import dsp_motion as _mo
from . import dsp_record as _rec
from . import dsp_sfcw as _sf
from . import dsp_sfcw_motion as _sm
from . import dsp_tf as _tf
from . import ext_if as _ei
from . import ext_if_swept as _ifs
from . import ext_mixer as _em
from . import motion_scene as _ms
from . import motion_target as _mt
from . import provenance as _pv
from . import stage4 as _s4
from . import stage5 as _s5
from . import stage6 as _s6
from . import stage8 as _s8
from . import wave_spectrum as _ws

LABEL = "SYNTHETIC"
ROUTES = ("cw_displacement", "cw_sidebands", "fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "sfcw_profile",
          "iq_identifiability", "sfcw_displacement")
OSC_SWEPT_MODES = _ei.OSC_SWEPT_MODES          # ('refuse', 'derived'): the PB1 opt-in of ext_if.propagate (PB4: IFSpec subclass `OscSweptIFSpec`)
STAGE_STATUSES = ("EVALUATED", "NOT_REQUESTED", "NOT_EVALUATED", "REFUSED")
MATRIX_STATUSES = ("SUPPORTED", "REFUSED", "NOT_EVALUATED")
MAX_DENSE = 1 << 21          # modelling / memory bound on the dense analog record (not a hardware statement)
SPLINE_ORDER_NOTE = ("cubic spline of the dense analog record (numerical discretization): the interpolation error scales as h^4; the reported "
                     "estimate is the coarse-spline error at the omitted nodes divided by 16, an ESTIMATE under smoothness, NOT a bound")

SCOPE = ("final scientific integration: Generation -> TX -> propagation -> targets -> RX -> mixer -> IF -> ADC -> DSP by composition of the "
         "accepted blocks and the extensions E1-E8 only (no new physics); ground truth kept in a separate object and used after the estimates; "
         "support matrix with SUPPORTED / REFUSED (named parameter) / NOT_EVALUATED (reason); nothing is certified; clutter DEFERRED (refused)")
VALIDITY_NOTE = ("SYNTHETIC. Every number is an EXAMPLE (laboratory values UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case). "
                 "Recovered-versus-truth errors depend on the observation time (periods, 1 / T_obs), the sampling rate (phase step < pi), the SNR "
                 "(MODEL CRB) and the quantization (Delta); they are NEVER certified bounds and never tighter than the derived estimator uncertainty. "
                 "No hardware claim; not a measurement")
CONVENTIONS = MappingProxyType({
    "composition": "scene -> E3b echoes -> E5 mixer (+E4 noise) -> [E6 IF chain] -> [E7 ADC] -> [E8 DSP]; the analog stages run on the DENSE grid, "
                   "the ADC samples the NOMINAL grid t_k = t0 + k / f_s (every `oversample`-th dense instant)",
    "grid": "dense instants t0 + j / (oversample f_s), j = -m ... n oversample + m - 1 (m = guard samples for jitter / aperture, else 0); nominal "
            "instants t0 + k / f_s, k = 0 ... n - 1 (the expression of dsp_record.uniform_grid)",
    "signs": "R(t) radar-target range, v = dR/dt > 0 receding; f_D = -2 v / lambda; z = I + jQ, line at +f_b; echo phase -4 pi R / lambda",
    "truth": "GroundTruth is computed after the digital record exists, stored in run.truth, and enters only evaluate(run)",
    "estimator_input": "the dsp_record.SampledRecord from the ADC levels (and nothing else)",
    "masked": "a masked (non-finite) analog sample is REFUSED (parameter 'masked_policy') unless masked_policy='placeholder_zero': the placeholder 0 V is "
              "then explicit (indices in run.masked_indices), is never an interpolation, and the kept DSP window must not contain it",
    "certified": "never: see certification_reasons",
})
UNITS = MappingProxyType({
    "t_s": "s (nominal ADC instants)", "t_dense_s": "s (analog grid)", "fs_hz": "Hz", "n": "1 (samples)", "oversample": "1",
    "eirp_w": "W", "tx_frequency_hz": "Hz", "echo_amplitude": "V (peak, at the antenna port: stage3 amplitudes)",
    "analog_v": "V (IF channel after the chain, noise included unless excluded)", "codes": "1 (integer ADC code)", "level_v": "V",
    "interp_error_estimate_v": "V (ESTIMATE, not a bound)", "truth_displacement_m": "m (GROUND TRUTH, evaluation only)",
})
KINDS = MappingProxyType({
    "scenario": "parameter", "generator": "deterministic_value / model_prediction (E1)", "tx": "deterministic_value",
    "antenna": "model_prediction (E2 effective reflection)", "echoes": "deterministic_value (E3b)", "truth": "ground truth (evaluation only)",
    "mixer": "realization / deterministic_value (E5)", "noise": "realization (E4, seeded)", "if_": "deterministic_value + bound (E6)",
    "adc": "deterministic_value / realization (E7)", "record": "deterministic_value (digitalized)", "dsp": "estimate (E8)",
    "support": "indicator", "certified": "indicator",
})

SIGNAL_SIDE = "SIMULATION side: holds the scene (ground truth of the scene) and every intermediate; estimators receive `record` only"
TRUTH_ROLE = "GROUND TRUTH (evaluation only, AFTER the estimates): never an input of any estimator"


class ExtChainRefusal(ValueError):
    """A combination or parameter the integrated chain does not support. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


_EPS = float(np.finfo(float).eps)


def _real(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ExtChainRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ExtChainRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise ExtChainRefusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise ExtChainRefusal(name, f"must be >= 0, got {x!r}")
    return v


def _int(x, name, lo):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < lo:
        raise ExtChainRefusal(name, f"must be an integer >= {lo}, got {x!r}")
    return int(x)


_DC_REL_TOL = 1.0e-9           # |H(0)| <= this x max |H| over 1e-3 ... 1e3 Hz is a numerical zero (a high-pass section gives EXACTLY 0: s = 0 in the numerator)
_DC_SCAN_HZ = np.logspace(-3.0, 3.0, 13)


def _chain_dc(chain):
    """(H(0), blocked) of an IF chain: the analytic DC gain (ext_if.chain_transfer_on = the accepted if_cascade.chain_response) and whether it is a numerical
    zero against the passband gain scanned over 1e-3 ... 1e3 Hz (an AC-coupled chain, a high-pass section). Exact relation (the transfer function)."""
    h = _ei.chain_transfer_on(chain, np.concatenate(([0.0], _DC_SCAN_HZ)))[0]
    h0 = complex(h[0])
    scale = float(np.max(np.abs(h)))
    return h0, bool(abs(h0) <= _DC_REL_TOL * scale)


def _branch_chains(if_spec):
    """The IF chain(s) of an IFSpec as a tuple (chain, chain_q when given)."""
    if if_spec is None:
        return ()
    return tuple(c for c in (if_spec.chain, if_spec.chain_q) if c is not None)


# ====================================================================================================== support matrix
@dataclass(frozen=True)
class SupportEntry:
    """One combination of the support matrix. status SUPPORTED / REFUSED / NOT_EVALUATED; `parameter` is the `.parameter` of the refusal (None
    for SUPPORTED / NOT_EVALUATED); `evidence` names the test that triggers the entry (tests/test_ext_e9_support.py checks that every entry has one
    and that the behaviour is the one stated)."""
    id: str
    combination: str
    status: str
    parameter: object
    reason: str
    owner: str


SUPPORT_MATRIX = (
    SupportEntry("S-CW-OSC-IQ-IF-ADC-DSP", "CW + oscillating target, I/Q mixer, IF chain, E7 ADC with impairments, E8c recovery: DC-coupled chain -> "
                 "cw_displacement (dc='none') or cw_sidebands; AC-coupled chain (HPF, H(0) = 0) -> cw_sidebands only (see R-AC-DISPLACEMENT)",
                 "SUPPORTED", None, "the researcher's laboratory class (0.2 Hz, 2.4 GHz-class carrier, I/Q baseband)", "E3b E5 E6 E7 E8c"),
    SupportEntry("R-AC-DISPLACEMENT", "cw_displacement with dc='none' behind an AC-coupled IF chain (H(0) = 0, a high-pass section)", "REFUSED", "dc",
                 "the chain removes the static line, so arg(z) is not the motion phase and the HYPOTHESIS 'no static component' is contradicted by the chain "
                 "itself (measured: amplitude 6.6 x the true one); use cw_sidebands (DC-immune; dc='fit' behind the chain is NOT validated: 6 % to 36 % amplitude error)",
                 "E9 E8c"),
    SupportEntry("S-CV-IF", "static / constant-velocity targets (CW, sawtooth, triangle, SFCW), real or I/Q, IF chain (E6)", "SUPPORTED", None,
                 "accepted 6.2a / 6.3 rows through ext_if.propagate. CONDITIONAL ON IFSpec.output_tolerance_v (PB5-03): on a SCALED scene the DERIVED bound is usable; on a "
                 "lab-class sawtooth / triangle (2 kHz grid, 505 MHz sweep) the DERIVED bound of the static / constant-velocity rows is 1e3 to 2e5 V (review measurement: sawtooth "
                 "static / constant-velocity 2.3e5 V, heterogeneous 5.8e4 V; triangle 1.4e3 V and 3.6e2 V) so the reference tolerance (0.5 V) REFUSES it (R-IF-BOUND-TOLERANCE); a "
                 "caller who raises the tolerance gets the chain output with that vacuous bound, reported in run.warnings ('NOT smaller than the peak output'), never a certified "
                 "number. The verification oracle (scipy.signal.lsim of the chain) is the chain response to the first-order hold of the E5 NODES, not the physical analog filter "
                 "output of the underlying beat (see S-OSC-SWEPT-IF, ORACLE SCOPE)", "E5 E6"),
    SupportEntry("S-OSC-SWEPT-NOIF", "oscillating target on a swept / stepped waveform, NO IF chain (E5 -> ADC -> DSP)", "SUPPORTED", None,
                 "E5 supports every E3b scene; the digital record carries the E5 channels directly", "E3b E5 E7 E8"),
    SupportEntry("R-OSC-SWEPT-IF", "oscillating target on a swept / stepped waveform THROUGH an IF chain WITHOUT the explicit opt-in (a plain IFSpec, or "
                 "oscillating_swept='refuse'): the DEFAULT", "REFUSED", "waveform",
                 "the E6 default is kept (the PB1 derivation is an explicit opt-in: tests of E6 / PB3 / E9 pin the default refusal); the message of ext_if names the "
                 "opt-in; use OscSweptIFSpec (entry S-OSC-SWEPT-IF)", "E6 PB1 PB4"),
    SupportEntry("S-OSC-SWEPT-IF", "oscillating target on a sawtooth (with / without idle) / triangle / SFCW (continuous, coherent, reset) THROUGH an IF chain "
                 "(real or I/Q, one or several oscillating targets, static / constant-velocity rows in the same scene) with the explicit opt-in OscSweptIFSpec "
                 "(ext_if.propagate(..., oscillating_swept='derived'))", "SUPPORTED", None,
                 "PB1 verified against an independent exact LTI oracle; CONDITIONS: difference channel only (R-IF-TOTAL), initial_state 'rest' or, since PB6b / PB6g, the VERIFIED "
                 "commensurate 'periodic' start (S-OSC-SWEPT-IF-PERIODIC; every other period is R-OSC-SWEPT-IF-PERIODIC), "
                 "|v|max < c, the E5 record fine enough for the accepted FOH bound (the bound scales with the sample spacing; the accepted propagator refuses by name "
                 "when it exceeds the tolerance), an SFCW 'coherent' record at a GHz carrier sampled SEVERAL times per dwell needs an ASSUMED input_error_bound_v (else the accepted "
                 "propagator refuses: declaration_contradicted; MEASURED in the PB1 scene (PB6c, observed over eight dwells at the 0.2 ms dwell): ALL windows refused at 10 and 20 samples per dwell (8 per dwell: refused in the matrix probe "
                 "scene, one window, not measured over eight dwells), 3 .. 6 per dwell depend on the "
                 "window; not triggered at one sample per dwell, see R-OSC-SFCW-COHERENT-INPUT-ERROR), the SFCW dwell settling guard "
                 "(relative to the declared output_tolerance_v); the output bound is DERIVED_CONDITIONAL (input-sample error NOT_EVALUATED, excluded), "
                 "never certified (N-OSC-BOUND). ORACLE SCOPE (PB5-01): 'verified against an independent exact LTI oracle' means scipy.signal.lsim of the chain on the piecewise-linear "
                 "interpolant (first-order hold, FOH) of the E5 NODE sequence (agreement <= 2.4e-10 V in the review matrix): it validates the propagator on the SAMPLED sequence. The "
                 "physical analog-filter output of the underlying beat differs in complex gain by about sinc^2(f_b / f_grid), f_grid = oversample x f_s, because the FOH kernel is "
                 "triangular (DERIVED first order; the exact node-sampled complex gain of a line is sum_k H(f_b + k f_grid) sinc^2(f_b / f_grid + k), verified to 1e-7 (relative) against the code at "
                 "oversample 1 and 4 in tests/test_ext_b5_fix_matrix.py; review measurement of the code's gain against a 16x finer lsim: 0.944 lab sawtooth with f_b 252 Hz at 2 kHz, 0.932 lab triangle, 0.971 "
                 "scaled sawtooth 720 Hz at 8 kHz; SFCW dwell values 1.0000). The phase and the recovered displacement are not affected to first order. For amplitude work "
                 "use ADCSpec.oversample >= 4 (sinc^2 error 1 - sinc^2(f_b / (4 f_s)) = 0.33 % at the lab sawtooth f_b = 252 Hz, f_s = 2 kHz; it grows as (pi f_b / f_grid)^2 / 3). run.warnings carries the predicted node gain when it deviates by more than 1e-3",
                 "PB1 PB4"),
    SupportEntry("S-OSC-SWEPT-IF-PERIODIC", "OscSweptIFSpec of an oscillating swept / stepped scene (sawtooth with / without idle, 'vco' | 'reset'; triangle; SFCW continuous | coherent | "
                 "reset; real or I/Q; several oscillating targets plus static / v = 0 rows) with initial_state='periodic' and a COMMENSURATE period_s (ext_chain.propose_period gives the smallest)",
                 "SUPPORTED", None,
                 "PB6b VERIFIED against an independent oracle (exact input + exact LTI response started from the periodic steady state x_0 = (I - expm(A T_p))^-1 x_rest(T_p), scipy.linalg.expm "
                 "of the whole period) and PB6g routed here. CONDITIONS C1-C4 (ext_if_swept.PERIODIC_CONDITIONS, DERIVED in-project, checked on the exact input to 3e-13 of the peak): "
                 "T_p = period_s = N T_rep (N integer >= 1); f_m T_p = M integer for EVERY oscillating target; every other target static or v = 0; SFCW 'coherent': df T_p an integer. Then the "
                 "exact input repeats with T_p (boundaries and transition intervals included), the periodic extension IS the true past and the chain starts in its steady state (no warm-up). "
                 "The record must contain t_0 + T_p (the researcher's 0.2 Hz: T_p = 5 s = 250 repetitions of the lab-class 20 ms sweep (f_m T_rep = 1 / 250), i.e. ONE oscillation; verified at 13 kHz, 65001 samples), "
                 "a mask-free first period (a grid on the Stage 1 boundaries is refused by the accepted propagator, 'unsupported_initial_state'), and passes an EMPIRICAL gross-violation guard "
                 "(|u(t + T_p) - u(t)| <= 2 e_in + 1e-3 U on the record). The output bound is the accepted periodic-start bound with the declared inputs of the row: DERIVED_CONDITIONAL, "
                 "input-sample error NOT_EVALUATED and excluded, never certified (N-OSC-BOUND); the E4 noise realization is NOT periodic (filtered from the periodic steady state of its own first "
                 "period, NOT_CERTIFIED). The verdict (`run.if_.periodic_start`, PeriodicStart) is simulation-side configuration, never an estimator input", "PB6b PB6g"),
    SupportEntry("R-OSC-SWEPT-IF-PERIODIC", "OscSweptIFSpec of an oscillating swept / stepped scene with initial_state='periodic' and a period_s that is NOT one of the verified "
                 "commensurate periods (any of C1-C4 of S-OSC-SWEPT-IF-PERIODIC fails, a constant-velocity row with v != 0 is in the scene, a phase model without a derived periodicity, or "
                 "period_s is missing / invalid)", "REFUSED", "if_spec.initial_state",
                 "the input is periodic only if the repetition period and EVERY oscillation period divide T_p (and, for SFCW 'coherent', df T_p is an integer): otherwise the accepted "
                 "periodic start is NOT the true past and its bound is not valid (PB6b counter-example: f_m T_rep = 1.3, x_r = 0.2 m, 1 section LP4: 6.43 V deviation against a 5.61 V bound at "
                 "118 samples, while the seam value the engine checks is 10x smaller; near-commensurate 1.001 already differs by 3.8 % of the peak at the input). Refused at Scenario "
                 "construction with the failed condition in `.condition` (repetition_commensurate | oscillation_commensurate | no_moving_row | sfcw_coherent_phase | phase_model; "
                 "parameter 'if_spec.period_s' when the period is missing) and again at run for the record conditions (grid, mask, guard); use `ext_chain.propose_period` for the "
                 "smallest verified period or initial_state='rest' (warm-up indicator). The only derivable relation for a non-periodic input is |y_periodic - y_true| <= B_periodic + 2 U "
                 "tail(t - t_0), no better than the rest start: an explicit opt-in mode is a RESEARCHER decision (PB6b-D4), not offered", "PB1 PB4 PB6b PB6g"),
    SupportEntry("R-IF-BOUND-TOLERANCE", "IF chain whose DERIVED output bound exceeds IFSpec.output_tolerance_v: e.g. a lab-class sawtooth / triangle (2 kHz grid, 505 MHz sweep) "
                 "with static / constant-velocity rows next to the oscillating one, or an SFCW staircase sampled too coarsely", "REFUSED", "if_spec.output_tolerance_v",
                 "the accepted 6.2a cell rule (kept for the static / constant-velocity rows, PB1-D3) holds the 'in' ceiling 2 pi f_max on the cells that meet a transition: the "
                 "hold deviation is thousands of volts for a lab-class sawtooth (measured 5.7e4 V against a 0.5 V tolerance), and the FOH curvature term of a high beat sampled at "
                 "2 kHz is hundreds of volts for the triangle (3.6e2 V); the accepted propagator refuses by name and ext_chain re-raises it with the parameter; raising the tolerance "
                 "to accept a vacuous bound is the caller's decision, never a default", "if_iq PB1 PB4"),
    SupportEntry("R-OSC-SFCW-COHERENT-INPUT-ERROR", "oscillating SFCW 'coherent' record at a GHz carrier through an IF chain WITHOUT an assumed IFSpec.input_error_bound_v, "
                 "sampled SEVERAL times per dwell (the PB1 scene: 40 kHz on a 0.2 ms dwell); NOT refused at one sample per dwell (see the reason)", "REFUSED",
                 "if_spec.input_error_bound_v",
                 "the E5 samples carry the rounding of the Stage 1 phase eps |phi| (order 1e-8 rad; measured rms 7e-9 of the 0.1 V peak, i.e. sigma ~ 7e-10 V, in the PB1 scene), which contradicts the "
                 "derived curvature when the samples are close together: the accepted propagator refuses (declaration_contradicted) until the caller ASSUMES an input-sample error (stated in "
                 "the bound terms, never certified). The refusal DEPENDS ON THE SAMPLING DENSITY. MECHANISM, MEASURED (PB6c, E5 samples of the PB1 scene on windows inside a settled dwell, "
                 "grid steps h = 1 ns .. 10 us): the second divided difference of the rounding scales as 1 / h^2 (log-log exponent -2.0 with a local range of about -1.9 .. -2.1; pooled -1.998, "
                 "OLS SE 0.016 = statistical only, dwell-bootstrap sd 0.029); 'exactly -2' needs white, h-independent rounding, so it is a consistency check of that hypothesis, and the window "
                 "1 ns .. 10 us is EXTRAPOLATED to dwell-scale spacings. The smallest assumed input_error_bound_v that silences the refusal is the rounding of the samples and is h-independent "
                 "(6e-11 .. 8e-10 V, equal to an independent numpy re-derivation of the two accepted checks, Lipschitz and curvature, to 1e-4); the refusal occurs iff 4 e / h^2 > K (K = 0.093 "
                 "V/s^2 here). OBSERVED PATTERNS over eight dwells at the 0.2 ms dwell: records with >= 10 samples per dwell (h <= 2e-5 s; measured at 10 and 20 per dwell, eight dwells) are ALWAYS refused; "
                 "8 samples per dwell (h = 2.5e-5 s) was NOT measured over eight dwells (the matrix probe, one window at 40 kHz, is refused); 3 .. 6 samples per dwell "
                 "(3e-5 .. 7e-5 s) are window dependent; a record of ONE sample per dwell (the lab reference SFCW at a 2 kHz grid: no regular cell pair inside a dwell) is NOT refused and runs "
                 "with a DERIVED_CONDITIONAL bound, which can be non-informative (reported as such); the dwell settling guard compares the chain memory horizon with the declared "
                 "output_tolerance_v, so it flags nothing under a vacuous tolerance", "PB1 PB4 PB6c PB6g"),
    SupportEntry("S-SFCW-DISPLACEMENT", "SFCW signed displacement of an I/Q record (route 'sfcw_displacement': dsp_sfcw_motion.displacement_from_sfcw + "
                 "analyze_sfcw_oscillation), static / oscillating targets, with or without an IF chain", "SUPPORTED", None,
                 "PB3: per-sweep dsp_sfcw profile -> one range bin -> slow-time phase -> explicit unwrap -> lambda_eff = c / (f0 + k_g df); conditions in the result "
                 "(periods, |v|max T_sweep < lambda_eff / 4, settled dwells, one bin, dc='none' HYPOTHESIS for the small arc)", "PB3 PB4"),
    SupportEntry("R-SFCW-DISPLACEMENT-REAL", "route 'sfcw_displacement' on a REAL record WITHOUT a declared range band (the PLAIN route; with `range_band_m` see S-SFCW-DISPLACEMENT-REAL-BAND)",
                 "REFUSED", "record",
                 "the PLAIN route is NOT IMPLEMENTED / NOT VERIFIED for a real record (a conservative refusal, not a proof that the sign is lost): the accepted per-sweep profile estimator refuses a "
                 "real record (its unsigned profile is conjugate-symmetric, the mirror image sits at the complement of the unambiguous range). A signed displacement IS recoverable once a "
                 "POSITIVE RANGE BAND is DECLARED: that route exists since PB6c and is exposed since PB6g as `range_band_m` of the route 'sfcw_displacement' (entry "
                 "S-SFCW-DISPLACEMENT-REAL-BAND, its premises R-SFCW-REAL-BAND and N-SFCW-REAL-PREMISE). The default real SFCW reference scenarios stay RUN-ONLY (the record is produced, no "
                 "recovery step is planned; `ext_reference.reference_scenario(..., sfcw_real_route=True)` adds the verified step where the premises hold)", "PB3 PB4 PB6c PB6g"),
    SupportEntry("S-SFCW-DISPLACEMENT-REAL-BAND", "route 'sfcw_displacement' on a REAL (one-channel) SFCW record WITH a declared positive range band: `range_band_m` = (R_lo, R_hi) "
                 "(dsp_sfcw_motion.displacement_from_sfcw_real), plan.max_range_m < c / (4 df), every target in the lower half of the unambiguous range", "SUPPORTED", None,
                 "PB6c VERIFIED against independent oracles (exact retarded-time record, E5 scene with a 12-bit ADC, first-order mirror prediction with scipy.special Bessel functions, scipy "
                 "Hann kernel): the real record Re z_k = (z_k + z_k*) / 2 gives the I/Q bin plus its conjugate image at TWICE the Doppler, bounded by DERIVED relations: bin-phase error "
                 "<= arcsin(rho), peak-to-peak displacement error <= 2 (lambda_eff / 4 pi) arcsin(rho), relative amplitude error <= 2 rho (rho = worst mirror / direct ratio within half a "
                 "cell of the bin, REFUSED above 1 %, POLICY); lab example (2.1475 GHz, 5.05 MHz steps, N = 100, band (1.2, 1.8) m): real - I/Q <= 8.5e-7 m, fitted f = 0.2000001 Hz, "
                 "A = 2.9955e-3 m for 3 mm (the -1.3e-3 taper scale is common to both routes). THE SIGN IS A DECLARATION: a receding target at c / (2 df) - R and an approaching one at R give "
                 "the same real record up to a constant phase, so a wrong band flips the sign and cannot be detected; the amplitude taper cannot be measured from a real record "
                 "(centroid 'weights' leaves the first-order scale error df sigma_g^2 s / f_w, -1.3e-3 for a -19 % taper; centroid='declared_taper' + step_amplitudes removes it); static "
                 "complex components are the caller's dc hypothesis (dc='none'; dc='fit' is refused for the small arc). The estimate reads samples, instants and flags only (bit-identical "
                 "with x_ref_v altered / removed; an I/Q record, a ground-truth object or a scene is refused by name). Results are the same SfcwDisplacementResult family "
                 "(+ mirror_* bounds, reported by evaluate()); error statements stay DERIVED_CONDITIONAL, never certified; the I/Q route is unchanged bit for bit", "PB6c PB6g"),
    SupportEntry("R-SFCW-REAL-BAND", "real-record SFCW route (`range_band_m`) whose declaration or premises fail: plan.max_range_m >= c / (4 df) (parameter 'plan'), a band not inside "
                 "0 < R_lo < R_hi <= plan.max_range_m, R + R_bin within a main-lobe edge of 0 or c / (2 df), a worst-case mirror ratio above max_mirror_ratio, or the dominant line of "
                 "the selected bin more than half a cell outside the band (parameter 'range_band_m'); centroid='measured_taper' or an I/Q record (parameter 'centroid' / 'record')",
                 "REFUSED", "range_band_m",
                 "PB6c: the mirror (conjugate) component of the bin is bounded only for a target inside the declared band, away from 0 and from c / (2 df) / 2, with a mirror ratio below the "
                 "policy limit; with the mirror in the main lobe (R + R_bin ~ 0 or ~ c / (2 df)) the slope of the bin phase vanishes (exactly at R = c / (4 df)) and takes the mirror's sign "
                 "beyond it, so the route REFUSES; a band whose dominant line is located outside it (the line is located from the digitalized reference sweep only) is refused with the "
                 "located range and the distance in cells in the message. A plan with max_range_m >= c / (4 df) is refused by name 'plan' (the declared lower-half premise)", "PB6c PB6g"),
    SupportEntry("N-SFCW-REAL-PREMISE", "real-record SFCW route: the targets OTHER than the declared one (their images and their lower-half position)", "NOT_EVALUATED", None,
                 "a premise violation by another target cannot be detected from ONE real channel and is SILENT: in the PB6c scaled heterogeneous scene (static line at 0.675 m > c / (4 df) = "
                 "0.5 m, plan declaring the premise) the recovered amplitude was -1.5 % against the I/Q route (bound 2 rho = 1.1 %). The plan declaration max_range_m < c / (4 df) is the "
                 "caller's HYPOTHESIS and is NOT checked against the scene; the scaled heterogeneous real SFCW references therefore stay RUN-ONLY", "PB6c PB6g"),
    SupportEntry("R-IF-TOTAL", "IF chain on the complete (unfiltered) mixer output", "REFUSED", "output",
                 "ext_if filters the difference channel only (the sum region is not in it)", "E6"),
    SupportEntry("R-NOISE-ENV-SWEPT", "envelope-rate seeded noise with a swept / stepped LO", "REFUSED", "waveform",
                 "swept-LO converted noise needs RF-rate sampling (Stage 5.5, record 6)", "E5"),
    SupportEntry("R-NOISE-RF-GHZ", "RF-rate noise realization at a GHz carrier on the IF-rate grid", "REFUSED", "fs_hz",
                 "E4 needs fs > 2 f_hi: microsecond windows at GHz carriers, not a 0.2 Hz record", "E4 E5"),
    SupportEntry("R-REAL-SIGNED", "signed displacement from a REAL CW channel (route 'cw_displacement')", "REFUSED", "record",
                 "CW only (PB5-04): cos(b) = cos(-b): sign and waveform are lost; |.|-quantities only (sideband amplitude). It is NOT a property of FMCW: a REAL sawtooth / triangle "
                 "record with a DECLARED beat_sign (route 'fmcw_displacement') recovers the signed displacement (SUPPORTED in ext_reference; the review measured a correlation of "
                 "0.9999 or better and an amplitude error <= 4e-3 on 20 real cells), and a wrong beat_sign is refused by name (parameter 'beat_sign'); the real SFCW case is "
                 "R-SFCW-DISPLACEMENT-REAL", "E8c"),
    SupportEntry("N-ADC-ALIAS", "swept (sawtooth / triangle) beat above the ADC Nyquist frequency: nominal f_b,max = S tau_max + max |f_D| > f_s / 2", "NOT_EVALUATED", None,
                 "PB5-02: not refused, WARNED by run() (E5 grid f_grid = oversample x f_s; oversample = 1 without an ADC). With oversample = 1 the E5 samples are already at f_s: the 'IF / AAF' chain acts AFTER the "
                 "sampling, cannot anti-alias, and a beat above f_s / 2 folds to |f_b - round(f_b / f_s) f_s| (its sign flipped between f_s / 2 and f_s) with no other flag; with oversample > 1 "
                 "the chain acts on the dense grid and is effective only when its attenuation at f_b,max is sufficient: that attenuation is NOT_EVALUATED here; a beat above f_grid / 2 "
                 "aliases in the E5 samples themselves and no chain can undo it. The nominal slope B / Tc is used (the VCO nonlinearity of a 'vco' sweep is not included); the retrace "
                 "of a sawtooth is not a ramp beat and is not counted. SFCW (dwell values) and CW (Doppler only) are not covered by this indicator", "PB5"),
    SupportEntry("R-CLUTTER", "clutter request", "REFUSED", "clutter", "no validated clutter model (DEFERRED, NOT authorized)", "Stage 8"),
    SupportEntry("R-IQ-CORRECTION-RD", "I/Q imbalance correction inside the range-Doppler step", "REFUSED", "iq_imbalance_correction",
                 "not done by Stage 8; E8b dsp_iqcorr is a separate estimator with identifiability limits", "Stage 8"),
    SupportEntry("R-GROUND-TRUTH-ESTIMATOR", "an estimator fed a ground-truth / scene object", "REFUSED", "source",
                 "estimators consume the digitalized record only", "E3b E9"),
    SupportEntry("R-DSP-NO-ADC", "DSP steps without an ADC (analog arrays are not digitalized signals)", "REFUSED", "adc",
                 "the estimator rule: SampledRecord from the ADC output only", "E9"),
    SupportEntry("R-JITTER-ARRAY", "jitter / aperture without a dense analog record (oversample < 4)", "REFUSED", "adc.oversample",
                 "an array of samples cannot be re-sampled at other instants; no silent interpolation", "E7 E9"),
    SupportEntry("R-CERTIFIED-INTO-UNCERTIFIED", "require_certified_bounds with an oscillating row, noise or random impairments", "REFUSED",
                 "require_certified_bounds", "the derived bound would be carried into a configuration it does not cover", "E9"),
    SupportEntry("R-LEGACY-IQ-MOVING", "Stage 6 legacy route for I/Q + moving targets (the accepted Stage 6 refuses it)", "REFUSED", "stage6",
                 "accepted Stage 6 route table; the extended path (E5 + E6) supports constant-velocity I/Q and is validated against Stage 5", "Stage 6"),
    SupportEntry("R-LEGACY-OSC", "legacy Stage 5 / 6 / 7 / 8 configuration of a scene with an oscillating target", "REFUSED", "targets",
                 "the accepted Stage 3 has no oscillating target; no legacy reference exists", "E9"),
    SupportEntry("R-SFCW-SETTLING", "SFCW IF chain whose settling time exceeds the dwell fraction", "REFUSED", "settling",
                 "the dwell value would not have settled (settling_policy='flag' reports it)", "E6"),
    SupportEntry("R-SFCW-REAL", "SFCW range profile from a real record", "REFUSED", "record", "conjugate-symmetric profile (mirror target); iq_policy='real_mirror' is an explicit option",
                 "E8b"),
    SupportEntry("N-OSC-BOUND", "analog output error bound of an oscillating row", "NOT_EVALUATED", None,
                 "DERIVED_CONDITIONAL (CW row of E6 and, with the opt-in, the swept / stepped rows of PB1): the input-sample error is NOT_EVALUATED by E3b and "
                 "excluded from the bound; never certified", "E3b E6 PB1"),
    SupportEntry("N-NOISE-BOUND", "output bound of the filtered noise", "NOT_EVALUATED", None, "NOT_CERTIFIED: no bound exists for a realization", "E6"),
    SupportEntry("N-RECORD-CERTIFIED", "Stage 7 Nyquist / bound flags of an E9 record", "NOT_EVALUATED", None,
                 "the record is built from ADC output: input_certified is False, never promoted", "E8"),
    SupportEntry("N-CHAIN-REFERENCE", "evaluate(): small-signal 'through the chain' reference of a CW displacement behind a chain with H(0) = 0", "NOT_EVALUATED", None,
                 "the reference d_eff = |H(f_m)/H(0)| d(t + arg(H(f_m)/H(0)) / w) needs H(0) != 0 (the DC line must pass); reported as NOT_EVALUATED with the reason", "E9"),
    SupportEntry("N-NOISE-EXCLUDED", "stage 'noise' of a run with IFSpec(noise='exclude') and an E4 realization in the scene", "NOT_EVALUATED", None,
                 "the realization is NOT in the record (noise-free, OPTIMISTIC); the stage reports NOT_EVALUATED, with the E6 note in the warnings", "E6 E9"),
)


def support_matrix() -> tuple:
    """The module-level support matrix (immutable)."""
    return SUPPORT_MATRIX


# ====================================================================================================== configuration types
@dataclass(frozen=True)
class GeneratorSpec:
    """A short RF-rate (or envelope-rate) window of the generator / TX signal (E1 + Stage 2): fs_hz, n_samples or n_reps, representation
    'rf' | 'envelope' | 'baseband', optional window and f_c_hz. Independent of the IF-rate analog grid (an RF record at a GHz carrier cannot be the
    0.2 Hz record). The TX amplitude A_out and the amplifier insertion phase come from the scene's transmit chain."""
    fs_hz: float
    representation: str = "envelope"
    n_samples: object = None
    n_reps: object = None
    t0_s: float = 0.0
    window: object = None
    f_c_hz: object = None
    strict: bool = True

    def __post_init__(self):
        _real(self.fs_hz, "generator.fs_hz", positive=True)
        if self.representation not in ("rf", "envelope", "baseband"):
            raise ExtChainRefusal("generator.representation", "must be 'rf', 'envelope' or 'baseband'")
        if (self.n_samples is None) == (self.n_reps is None):
            raise ExtChainRefusal("generator.n_samples", "give exactly one of n_samples and n_reps")
        if self.representation == "envelope" and self.f_c_hz is None:
            raise ExtChainRefusal("generator.f_c_hz", "the 'envelope' representation needs a user-chosen reference carrier f_c [Hz] (E1)")


@dataclass(frozen=True)
class IFSpec:
    """The IF chain (E6): chain (IFChain or 6.1 filter), chain_q (Q branch), output_tolerance_v (refusal threshold of the declared bound),
    initial_state 'rest' | 'periodic' (period_s), transition_policy, input_error_bound_v (ASSUMED, reported), noise 'filter' | 'exclude',
    settling_ratio / settling_policy (SFCW)."""
    chain: object
    chain_q: object = None
    output_tolerance_v: float = 1.0
    initial_state: str = "rest"
    period_s: object = None
    transition_policy: object = None
    input_error_bound_v: object = None
    noise: str = "filter"
    warm_up_epsilon_v: object = None
    settling_ratio: float = 0.1
    settling_policy: str = "refuse"

    def __post_init__(self):
        _real(self.output_tolerance_v, "if_spec.output_tolerance_v", positive=True)


@dataclass(frozen=True)
class OscSweptIFSpec(IFSpec):
    """`IFSpec` with the EXPLICIT opt-in of PB1: an oscillating target on a sawtooth / triangle / SFCW waveform is propagated through the chain with the
    DERIVED_CONDITIONAL declared inputs of `ext_if_swept` (`ext_if.propagate(..., oscillating_swept='derived')`). `oscillating_swept` 'derived' (default of this
    class) | 'refuse' (= a plain IFSpec: the E6 refusal, parameter 'waveform'). A subclass, not a new field of IFSpec, so that the pinned field list of IFSpec and the
    default refusal tested by E6 / PB3 / E9 are unchanged. The input-sample error of the E5 record is NOT_EVALUATED (E3b) and excluded from the bound; with
    initial_state='periodic' and an oscillating swept scene the periodic start is VERIFIED only for a commensurate period_s (PB6b; `propose_period`) and the Scenario is
    REFUSED otherwise (parameter 'if_spec.initial_state', `.condition`)."""
    oscillating_swept: str = "derived"

    def __post_init__(self):
        IFSpec.__post_init__(self)
        if self.oscillating_swept not in OSC_SWEPT_MODES:
            raise ExtChainRefusal("if_spec.oscillating_swept", f"must be one of {OSC_SWEPT_MODES}, got {self.oscillating_swept!r}")


def _osc_swept_mode(if_spec) -> str:
    return "refuse" if if_spec is None else getattr(if_spec, "oscillating_swept", "refuse")


@dataclass(frozen=True)
class ADCSpec:
    """The ADC (E7): config (adc.ADCConfig), config_q (I/Q; default the same), impairments_i / impairments_q (adc_nonideal.Impairments; real:
    impairments_i), clock 'common' | 'independent', oversample (dense analog grid factor; jitter / aperture need >= 4), analog_noise_sigma_v (the
    DECLARED rms of the analog noise at the quantizer input, enables the Stage 7.3 validity status of the record)."""
    config: _adc.ADCConfig
    config_q: object = None
    impairments_i: object = None
    impairments_q: object = None
    clock: str = "common"
    oversample: int = 1
    analog_noise_sigma_v: object = None

    def __post_init__(self):
        if not isinstance(self.config, _adc.ADCConfig):
            raise ExtChainRefusal("adc.config", "must be an adc.ADCConfig")
        if self.config_q is not None and not isinstance(self.config_q, _adc.ADCConfig):
            raise ExtChainRefusal("adc.config_q", "must be an adc.ADCConfig or None")
        for nm in ("impairments_i", "impairments_q"):
            v = getattr(self, nm)
            if v is not None and not isinstance(v, _an.Impairments):
                raise ExtChainRefusal(f"adc.{nm}", "must be an adc_nonideal.Impairments or None")
        _int(self.oversample, "adc.oversample", 1)


@dataclass(frozen=True)
class DSPStep:
    """One DSP step on the digitalized record: `route` in ROUTES and its keyword parameters (see `ROUTE_PARAMETERS`); `name` keys the result."""
    name: str
    route: str
    params: object = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ExtChainRefusal("dsp.name", "must be a non-empty string")
        if self.route not in ROUTES:
            raise ExtChainRefusal("dsp.route", f"must be one of {ROUTES}, got {self.route!r}")
        p = dict(self.params)
        bad = sorted(set(p) - ROUTE_PARAMETERS[self.route] - {"record_window_s"})
        if bad:
            raise ExtChainRefusal(f"dsp.{self.name}.params", f"unknown parameter(s) {bad} for route {self.route!r}; allowed: {sorted(ROUTE_PARAMETERS[self.route])}")
        object.__setattr__(self, "params", MappingProxyType(p))


_CW_DISP = {"wavelength_m", "dc", "dc_method", "min_arc_rad", "min_radius_over_noise", "strict_dc", "on_ambiguous", "min_margin_fraction",
            "declared_max_speed_mps", "noise_variance_v2"}
_FMCW_DISP = {"t_rep_s", "t_keep_start_s", "t_keep_stop_s", "slope_hz_per_s", "wavelength_m", "carrier_hz_at_window_centre", "ramp", "bin_index",
              "range_m", "beat_sign", "window", "n_fft", "t_anchor_s", "tau_max_s", "exclude_warm_up", "c_mps", "time_correction", "dc", "dc_method",
              "min_arc_rad", "min_radius_over_noise", "strict_dc", "on_ambiguous", "min_margin_fraction", "declared_max_speed_mps", "noise_variance_v2",
              "taper_correction"}                                   # PB3: the opt-in correction of the amplitude-taper defect (I/Q only)
_SFCW_DISP = {"plan", "window", "n_fft", "bin_index", "range_m", "search_range_m", "idle_s", "centroid", "time_correction", "dc", "dc_method", "min_arc_rad",
              "min_radius_over_noise", "strict_dc", "on_ambiguous", "min_margin_fraction", "declared_max_speed_mps", "noise_variance_v2",
              "range_band_m", "max_mirror_ratio", "step_amplitudes"}      # PB6g: the three last select / tune the REAL-record route of PB6c (range_band_m declares the positive range)
ROUTE_PARAMETERS = MappingProxyType({
    "cw_displacement": frozenset(_CW_DISP | {"fit_bracket_hz", "fit_n_params", "t_ref_s", "fit_noise_std_m", "spectrum", "spectrum_window", "spectrum_n_fft"}),
    "cw_sidebands": frozenset({"wavelength_m", "f_bracket_hz", "max_order", "noise_variance_v2", "use_carrier", "t_ref_s"}),
    "fmcw_displacement": frozenset(_FMCW_DISP | {"ramp_start_hz", "ramp_start_time_s", "fit_bracket_hz", "fit_n_params", "t_ref_s", "fit_noise_std_m",
                                                 "spectrum", "spectrum_window", "spectrum_n_fft"}),
    "range_time": frozenset({"t_rep_s", "t_keep_start_s", "t_keep_stop_s", "slope_hz_per_s", "window", "n_fft", "t_anchor_s", "tau_max_s",
                             "exclude_warm_up", "c_mps", "track_method", "r_band_m"}),
    "range_doppler": frozenset({"slope_hz_per_s", "wavelength_m", "t_rep_s", "t_keep_start_s", "t_keep_stop_s", "t_anchor_s", "exclude_warm_up",
                                "window_range", "window_doppler", "n_fft_range", "n_fft_doppler", "beat_sign", "c_mps", "v_declared_max_mps",
                                "quantization_step_v", "n_peaks", "detect", "clutter", "iq_imbalance_correction"}),
    "stft_ridge": frozenset({"segment_length", "hop", "window", "n_fft", "method", "band_hz", "dc_guard", "chirp_rate_hz_per_s", "max_quasi_stationarity"}),
    "sfcw_profile": frozenset({"plan", "window", "n_fft", "combine", "sweep_index", "assume_stationary", "allow_gapped", "iq_policy", "threshold_db",
                               "max_peaks", "refine"}),
    "iq_identifiability": frozenset({"max_phase_error_rad", "window", "min_phase_arc_rad"}),
    "sfcw_displacement": frozenset(_SFCW_DISP | {"f_bracket_hz", "fit_n_params", "t_ref_s", "fit_noise_std_m", "spectrum_window", "spectrum_n_fft"}),
})


@dataclass(frozen=True)
class Scenario:
    """A complete integrated scenario. mixer: ext_mixer.ExtendedMixerConfig (holds the scene, receive antenna, mixer, receiver chain, Stage 4 noise,
    I/Q, delays, leakage, E4 noise); fs_hz, n_samples, t0_s: the NOMINAL (ADC) grid t_k = t0 + k / f_s; generator: optional GeneratorSpec; if_spec:
    optional IFSpec; adc: optional ADCSpec; dsp: tuple of DSPStep (need the ADC); antenna_factors: the E2 EffectiveReflection objects the scene
    was built with (documented in the run, tuple); masked_policy 'refuse' | 'placeholder_zero'; require_certified_bounds (see the module
    docstring); name. SIMULATION side: it holds the scene (ground truth of the scene)."""
    mixer: object
    fs_hz: float
    n_samples: int
    t0_s: float = 0.0
    name: str = "scenario"
    generator: object = None
    if_spec: object = None
    adc: object = None
    dsp: tuple = ()
    antenna_factors: tuple = ()
    masked_policy: str = "refuse"
    require_certified_bounds: bool = False

    role = SIGNAL_SIDE

    def __post_init__(self):
        if not isinstance(self.mixer, _em.ExtendedMixerConfig):
            raise ExtChainRefusal("mixer", "must be an ext_mixer.ExtendedMixerConfig")
        _real(self.fs_hz, "fs_hz", positive=True)
        _real(self.t0_s, "t0_s")
        n = _int(self.n_samples, "n_samples", 16)
        if n > MAX_DENSE:
            raise ExtChainRefusal("n_samples", f"at most {MAX_DENSE} (memory bound)")
        for nm, cls in (("generator", GeneratorSpec), ("if_spec", IFSpec), ("adc", ADCSpec)):
            v = getattr(self, nm)
            if v is not None and not isinstance(v, cls):
                raise ExtChainRefusal(nm, f"must be a {cls.__name__} or None")
        dsp = tuple(self.dsp)
        if not all(isinstance(s, DSPStep) for s in dsp):
            raise ExtChainRefusal("dsp", "must contain DSPStep items")
        if len({s.name for s in dsp}) != len(dsp):
            raise ExtChainRefusal("dsp", "step names must be unique")
        object.__setattr__(self, "dsp", dsp)
        object.__setattr__(self, "antenna_factors", tuple(self.antenna_factors))
        if not all(isinstance(a, _ap.EffectiveReflection) for a in self.antenna_factors):
            raise ExtChainRefusal("antenna_factors", "must contain antenna_pattern.EffectiveReflection items")
        if self.masked_policy not in ("refuse", "placeholder_zero"):
            raise ExtChainRefusal("masked_policy", "must be 'refuse' or 'placeholder_zero'")
        if not isinstance(self.require_certified_bounds, bool):
            raise ExtChainRefusal("require_certified_bounds", "must be a bool")
        self._validate()

    @property
    def architecture(self) -> str:
        return self.mixer.architecture

    def _validate(self):
        a = self.adc
        if self.dsp and a is None:
            raise ExtChainRefusal("adc", "DSP steps consume the DIGITALIZED record: give an ADCSpec (analog arrays are not estimator inputs)")
        if a is not None:
            iq = self.architecture == "iq"
            if not iq and (a.config_q is not None or a.impairments_q is not None):
                raise ExtChainRefusal("adc.config_q", "the real architecture has one channel: config_q / impairments_q would be ignored")
            imp = [x for x in (a.impairments_i, a.impairments_q) if x is not None]
            sampling = any(i.jitter.active or i.aperture.active for i in imp)
            if sampling and a.oversample < 4:
                raise ExtChainRefusal("adc.oversample", "jitter / aperture evaluate the analog signal at other instants than the nominal ones: give a "
                                                        "dense analog record (oversample >= 4); an array of samples is never silently interpolated")
        if self.if_spec is not None and self.if_spec.chain_q is not None and self.architecture != "iq":
            raise ExtChainRefusal("if_spec.chain_q", "the real channel has one branch; chain_q would be ignored")
        self._check_antenna_factors()
        self._check_ac_displacement()
        self._check_osc_swept_periodic()
        if self.require_certified_bounds:
            why = self.uncertified_reasons()
            if why:
                raise ExtChainRefusal("require_certified_bounds", "a derived bound would be carried into an uncertified configuration: " + "; ".join(why))

    def _check_antenna_factors(self):
        """Every declared E2 EffectiveReflection must BE the reflection of a distinct scene target (to rounding): `antenna_factors` is a declaration, and an
        unchecked one would report the 'antenna' stage EVALUATED for a scene that carries the bare Gamma."""
        free = [complex(t.reflection) for t in self.mixer.scene.targets]
        for k, e in enumerate(self.antenna_factors):
            g = complex(e.gamma_eff)
            hit = next((i for i, r in enumerate(free) if abs(r - g) <= 16.0 * _EPS * max(abs(r), abs(g))), None)
            if hit is None:
                raise ExtChainRefusal("antenna_factors", f"declared effective reflection #{k} (gamma_eff = {g!r}) is not the reflection of any scene target "
                                                         f"(targets: {[complex(t.reflection) for t in self.mixer.scene.targets]!r}): build the scene targets with "
                                                         "patterned_targets so that the E2 factors are in the scene")
            free.pop(hit)

    def _check_ac_displacement(self):
        """cw_displacement with dc='none' behind a chain whose DC gain is zero (AC coupling): REFUSED, parameter 'dc' (R-AC-DISPLACEMENT)."""
        steps = [s for s in self.dsp if s.route == "cw_displacement" and s.params.get("dc", "fit") == "none"]
        if not steps or self.if_spec is None:
            return
        for c in _branch_chains(self.if_spec):
            h0, blocked = _chain_dc(c)
            if blocked:
                raise ExtChainRefusal("dc", f"step {steps[0].name!r}: cw_displacement with dc='none' (HYPOTHESIS: no static component) follows an AC-coupled IF chain "
                                            f"(|H(0)| = {abs(h0):.3g}, the chain removes the static line a J0(beta)), so arg(z) is not the motion phase "
                                            "(measured: 6.6 x the true amplitude); use cw_sidebands (DC-immune); dc='fit' behind the chain is NOT validated either")

    def osc_swept_if(self) -> bool:
        """True when the scene holds an oscillating target on a swept / stepped waveform, an IF chain is requested and the PB1 opt-in is on."""
        s = self.if_spec
        scene = self.mixer.scene
        return bool(s is not None and _osc_swept_mode(s) == "derived" and scene.oscillating_indices and _ei._wkind(scene.waveform) != "cw")

    def _check_osc_swept_periodic(self):
        """OscSweptIFSpec + oscillating swept / stepped scene + initial_state='periodic' (PB6b -> PB6g). VERIFIED (S-OSC-SWEPT-IF-PERIODIC) only for the commensurate scenes of
        `ext_if_swept.periodic_start` (T_p = period_s = N T_rep, f_m T_p = M for every oscillating target, every other target at rest, SFCW 'coherent': df T_p an integer);
        REFUSED at construction otherwise, parameter 'if_spec.initial_state' ('if_spec.period_s' when the period is missing / invalid), with the failed condition in `.condition`
        (R-OSC-SWEPT-IF-PERIODIC). The verdict is the CONFIGURATION part of `periodic_start` evaluated on a short E5 result of the scene's own first instants (the verdict reads the
        scene configuration only; nothing is re-derived here); the RECORD part (grid contains t_0 + T_p, the record guard, the accepted propagator's mask / grid checks) is decided
        in `run`, which re-raises it with the same parameter. If the short E5 result cannot be built (an E5 / E6 refusal that `run` raises anyway) the screen is skipped and `run`
        decides."""
        if not (self.osc_swept_if() and self.if_spec.initial_state == "periodic"):
            return
        res = self._config_result()
        if res is None:
            return
        try:
            _ifs.periodic_start(res, self.if_spec.period_s)
        except _ifs.ExtIFPeriodicRefusal as exc:
            _raise_periodic(exc)

    def _config_result(self, n: int = 16):
        """A short E5 result (n instants from t0 at the dense step, E4 noise left out) of this scenario's scene: carries the scene CONFIGURATION for the verdict functions of
        `ext_if_swept` (`periodic_start`, `common_period`). None when the E5 simulation refuses (the same refusal is raised by `run`). Simulation side; never an estimator input."""
        m = self.adc.oversample if self.adc is not None else 1
        t = self.t0_s + np.arange(int(n), dtype=float) / (m * self.fs_hz)
        try:
            return _em.simulate(dataclasses.replace(self.mixer, noise=None), t)
        except ValueError:
            return None

    def uncertified_reasons(self) -> tuple:
        """Why this configuration cannot carry a certified analog bound (empty tuple = the analog bound is the accepted DERIVED one)."""
        why = []
        m = self.mixer
        if m.scene.oscillating_indices:
            why.append("an oscillating row: the input-sample error is NOT_EVALUATED, the bound is DERIVED_CONDITIONAL")
        if m.noise is not None:
            why.append("a seeded noise realization has no bound (NOT_CERTIFIED)")
        if self.if_spec is None:
            why.append("no IF chain: no analog bound is produced")
        a = self.adc
        if a is not None:
            imp = [x for x in (a.impairments_i, a.impairments_q) if x is not None]
            if any(i.active for i in imp):
                why.append("ADC impairments are active (" + ", ".join(sorted({n for i in imp for n in i.active})) + "): not the ideal quantizer of Stage 7")
            if a.oversample > 1:
                why.append("a dense analog record with spline evaluation (numerical discretization, ESTIMATE only)")
        return tuple(why)


# ====================================================================================================== results
@dataclass(frozen=True)
class StageStatus:
    """The status of one stage of a run. status in STAGE_STATUSES; detail names the reason or the evidence."""
    stage: str
    status: str
    detail: str


@dataclass(frozen=True, eq=False)
class GeneratorStage:
    """E1 spectrum + Stage 2 TX signal over a short window: `spectrum` (wave_spectrum.SignalSpectrum), `line_spectrum` (LineSpectrum or None with
    the reason), `t_s`, `tx_signal_v` (real RF voltage, representation 'rf') or `tx_envelope_v` (complex envelope about f_c), `generator_signal_v`
    (unit-amplitude generator output, 'rf' only), `a_out_v`, `theta_rad` (amplifier insertion phase), `eirp_w`, `budget` (PowerBudget)."""
    spectrum: object
    line_spectrum: object
    line_status: str
    t_s: np.ndarray
    tx_signal_v: object
    tx_envelope_v: object
    generator_signal_v: object
    a_out_v: float
    theta_rad: float
    eirp_w: float
    budget: object
    f_c_hz: object
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class RunTruth:
    """GROUND TRUTH of the run (evaluation only, AFTER the estimates): the scene's GroundTruth on the dense and on the nominal grids."""
    dense: object
    nominal: object
    role: str = TRUTH_ROLE
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class DSPOutput:
    """The result of one DSP step: `results` {name: result object of the E8 / Stage 8 function(s)}; input_certified False when the record is not
    certified (always, here); warnings carried."""
    name: str
    route: str
    results: MappingProxyType
    input_certified: bool
    warnings: tuple
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class ExtendedRun:
    """Every accessible intermediate of the integrated chain plus the support matrix of the run. SIMULATION side (holds the scene); `record` is
    the only estimator input. See the module docstring for the field-by-field provenance. t_s: nominal ADC instants; t_dense_s: analog grid;
    oversample, guard: dense-grid factor and guard samples. generator / tx_*: E1 + Stage 2. echoes: MotionSceneResult (E3b; its `.stage3` is the
    real Stage3Result: per-target amplitudes, phasors, coherent sum) at the dense instants. truth: RunTruth or None. mixer: ExtendedMixerResult.
    noise: the E4 contributions that ENTERED the record (per physical source; () when IFSpec(noise='exclude') left them out: they stay in `mixer`). if_: ExtendedIFResult or None. analog: {branch: dense analog array that
    went to the ADC (V)}; interp_error_estimate_v: ESTIMATE (jitter / aperture path) or None. adc: NonidealADCOutput / NonidealIQOutput or None.
    record: dsp_record.SampledRecord or None. dsp: {name: DSPOutput}. stages: tuple of StageStatus (the support matrix OF THIS RUN). warnings.
    certified is always False (certification_reasons)."""
    scenario: Scenario
    t_s: np.ndarray
    t_dense_s: np.ndarray
    oversample: int
    guard: int
    generator: object
    eirp_w: float
    tx_frequency_hz: np.ndarray
    antenna_factors: tuple
    echoes: object
    truth: object
    mixer: object
    noise: tuple
    if_: object
    analog: MappingProxyType
    interp_error_estimate_v: object
    masked_indices: np.ndarray
    adc: object
    record: object
    dsp: MappingProxyType
    stages: tuple
    warnings: tuple
    certification_reasons: tuple
    provenance: MappingProxyType
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE
    role: str = SIGNAL_SIDE

    @property
    def certified(self) -> bool:
        return False

    @property
    def nominal_slice(self):
        """Index array of the nominal instants inside the dense grid."""
        return self.guard + self.oversample * np.arange(self.t_s.size)

    def status(self, stage: str) -> StageStatus:
        for s in self.stages:
            if s.stage == stage:
                return s
        raise KeyError(f"no stage {stage!r}; stages: {[s.stage for s in self.stages]}")

    def report(self) -> str:
        sc = self.scenario
        out = [f"Extended run {sc.name!r} [{self.label}] architecture={sc.architecture}",
               f"nominal grid: f_s = {sc.fs_hz:.9g} Hz, n = {sc.n_samples}, t0 = {sc.t0_s:.9g} s, T_obs = {sc.n_samples / sc.fs_hz:.9g} s; "
               f"dense analog grid: oversample {self.oversample}, guard {self.guard}",
               "support matrix of this run:"]
        out.extend(f"  - {s.stage}: {s.status} ({s.detail})" for s in self.stages)
        out.append("certified: False. Reasons:")
        out.extend("  - " + r for r in self.certification_reasons)
        out.extend("WARNING: " + w for w in self.warnings)
        out.append(self.validity_note)
        return "\n".join(out)


# ====================================================================================================== stages
def _tx_phase_kwargs(scene):
    kw = {"phi0": scene.phi0}
    if scene.phase_model is not None:
        kw["model"] = scene.phase_model
    return kw


def _generator_stage(scene, g: GeneratorSpec) -> GeneratorStage:
    chain = scene.build_chain()
    bud = chain.budget()
    theta = float(chain.transmitter.cfg.phase_rad)
    w = scene.waveform
    kw = {}
    if scene.phase_model is not None:
        kw["model"] = scene.phase_model
    spec = _ws.signal_spectrum(w, g.fs_hz, representation=g.representation, n_samples=g.n_samples, n_reps=g.n_reps, t0_s=g.t0_s,
                               amplitude_v=bud.A_out, phi0_rad=scene.phi0 + theta, f_c_hz=g.f_c_hz, window=g.window, strict=g.strict, **kw)
    n = int(spec.n_samples)
    t = g.t0_s + np.arange(n, dtype=float) / g.fs_hz
    sig = env = gen = None
    f_c = spec.f_c_hz
    if g.representation == "rf":
        sig = _ro(chain.signal(t, fs=g.fs_hz, strict=g.strict, **_tx_phase_kwargs(scene)))
        gen = _ro(w.signal(t, 1.0, fs=g.fs_hz, strict=g.strict, phi0=scene.phi0, **kw))
    else:
        env = _ro(chain.complex_envelope(t, f_c, fs=g.fs_hz, strict=g.strict, **_tx_phase_kwargs(scene)))
    try:
        ls = _ws.line_spectrum(w, g.fs_hz, representation=g.representation, f_c_hz=g.f_c_hz, amplitude_v=bud.A_out, phi0_rad=scene.phi0 + theta,
                               strict=g.strict, **kw)
        lstat = "EVALUATED"
    except _ws.WaveSpectrumRefusal as exc:          # a refusal of E1 is REPORTED, never hidden
        ls, lstat = None, f"NOT_EVALUATED: {exc}"
    return GeneratorStage(spec, ls, lstat, _ro(t), sig, env, gen, float(bud.A_out), theta, float(bud.eirp), bud, f_c)


class _DenseAnalog:
    """A dense analog record as a callable t -> x(t): cubic spline through the nodes (NUMERICAL discretization). Instants outside the record are
    REFUSED (never extrapolated). `pointwise` True: the aperture convergence check of E7 evaluates it twice."""
    pointwise = True

    def __init__(self, t, y, name):
        self.name = name
        self.t0, self.t1 = float(t[0]), float(t[-1])
        self.bound_max_v = math.nan
        self._spl = _spi.CubicSpline(t, y)
        self.estimate = math.nan
        if t.size >= 8:
            coarse = _spi.CubicSpline(t[::2], y[::2])
            odd = np.arange(1, t.size - 1, 2)
            self.estimate = float(np.max(np.abs(coarse(t[odd]) - y[odd]))) / 16.0

    def __call__(self, tq):
        tq = np.asarray(tq, dtype=float)
        if tq.size and (float(np.min(tq)) < self.t0 or float(np.max(tq)) > self.t1):
            raise ExtChainRefusal("adc.jitter", f"channel {self.name!r}: an instant ({float(np.min(tq)):.9g} ... {float(np.max(tq)):.9g} s) lies outside "
                                  f"the dense analog record [{self.t0:.9g}, {self.t1:.9g}] s (increase the guard: it is sized from the declared "
                                  "jitter / aperture); never extrapolated")
        return np.asarray(self._spl(tq), dtype=float)


def _guard_samples(adc: ADCSpec, dt_dense: float) -> int:
    ext = 0.0
    for i in (adc.impairments_i, adc.impairments_q):
        if i is None:
            continue
        if i.jitter.active:
            j = i.jitter
            ext = max(ext, 8.0 * float(j.sigma_s) if j.kind == "gaussian" else float(np.max(np.abs(np.asarray(j.delta_s)))))
        if i.aperture.active:
            ext = max(ext, float(i.aperture.t_a_s))
    return 0 if ext == 0.0 else int(math.ceil(ext / dt_dense)) + 2


def _analog_branches(r5, p):
    """{branch: dense analog array} that goes to the ADC: the E6 chain output (signal + filtered noise; the SIGNAL only when IFSpec(noise='exclude'), where
    `total_output` is None) or the E5 channels (signal + noise)."""
    if p is not None:
        out = {}
        for bk, o in p.outputs.items():
            tot = p.total_output.get(bk)
            out[bk] = np.asarray(tot if tot is not None else o.output_v, dtype=float)
        return out
    if r5.architecture == "real":
        return {"real": np.asarray(r5.if_v, dtype=float)}
    return {"I": np.asarray(r5.i_v, dtype=float), "Q": np.asarray(r5.q_v, dtype=float)}


def _adc_stage(sc: Scenario, branches, t_dense, guard, t_nom):
    a = sc.adc
    M = a.oversample
    n = t_nom.size
    imp_i, imp_q = a.impairments_i, a.impairments_q
    sampling = any(i is not None and (i.jitter.active or i.aperture.active) for i in (imp_i, imp_q))
    est = None
    if sampling:
        calls, ests = {}, []
        for bk, y in branches.items():
            d = _DenseAnalog(t_dense, y, bk)
            calls[bk] = d
            ests.append(d.estimate)
        est = float(np.nanmax(ests)) if ests else math.nan
        sources = calls
    else:
        idx = guard + M * np.arange(n)
        sources = {bk: np.asarray(y[idx], dtype=float) for bk, y in branches.items()}
    if sc.architecture == "real":
        out = _an.convert(sources["real"], t_nom, a.config, imp_i)
        return out, est
    out = _an.convert_iq(sources["I"], sources["Q"], t_nom, a.config, a.config_q, imp_i, imp_q, clock=a.clock)
    return out, est


def _nominal_ramp_beat(sc: Scenario, echoes, r5):
    """NOMINAL ramp beat bound of a sawtooth / triangle scene, f_b,max = S tau_max + max |f_D| [Hz] (S = B / Tc of the declared chirp, tau_max the largest echo delay of the scene, f_D the
    largest Doppler magnitude), or None for CW / SFCW / no finite delay. Exact relation for a linear ramp (f_b = -S tau + f_D, project convention); a MODEL value for a 'vco' sweep
    (nonlinearity not included) and NOT the retrace of a sawtooth (the retrace is not a ramp beat). Simulation-side diagnostic only: it never feeds an estimator."""
    w = sc.mixer.scene.waveform
    if _ei._wkind(w) not in ("sawtooth", "triangle"):
        return None
    tau = np.asarray(echoes.stage3.delays_s, dtype=float)
    tau = tau[np.isfinite(tau)]
    if tau.size == 0:
        return None
    fd = np.asarray(r5.doppler_frequency_hz, dtype=float)
    fd = fd[np.isfinite(fd)]
    fdm = float(np.max(np.abs(fd))) if fd.size else 0.0
    s = abs(float(w.cfg.slope))
    return s * float(np.max(tau)) + fdm


def _alias_warning(sc: Scenario, f_b: float):
    """The PB5-02 warning (or None): a swept beat above the ADC Nyquist frequency. See the support entry N-ADC-ALIAS."""
    fs = float(sc.fs_hz)
    m = int(sc.adc.oversample) if sc.adc is not None else 1
    f_grid = m * fs
    if not f_b > 0.5 * fs:
        return None
    fold = abs(f_b - round(f_b / fs) * fs)
    base = f"nominal swept beat f_b,max = S tau_max + max|f_D| = {f_b:.6g} Hz > f_s / 2 = {0.5 * fs:.6g} Hz"
    if f_b > 0.5 * f_grid:
        where = ("the E5 samples are on the grid f_grid = oversample x f_s = " + f"{f_grid:.6g} Hz" +
                 (" (oversample = 1: an IF chain, if any, acts AFTER the sampling and cannot anti-alias)" if m == 1 else "") +
                 ": the beat is aliased in the samples themselves and no chain can undo it")
    elif sc.if_spec is not None:
        where = (f"the IF chain acts on the dense grid (oversample {m}); the record is free of the alias only if the chain attenuates f_b,max enough before the decimation "
                 "(that attenuation is NOT_EVALUATED here)")
    else:
        where = "there is no IF chain: the decimation to the nominal instants folds the beat"
    return (f"ALIASING (N-ADC-ALIAS, NOT_EVALUATED indicator): {base}; {where}; an unfiltered line folds to |f| = {fold:.6g} Hz "
            f"({'with its sign flipped, ' if f_b < fs else ''}wrong range, no other flag in the record)")


def _foh_gain_note(sc: Scenario, f_b: float):
    """PB5-01: the predicted amplitude of the FOH node sequence, sinc^2(f_b / f_grid) (DERIVED first order), when it deviates by more than 1e-3 (else None)."""
    f_grid = int(sc.adc.oversample if sc.adc is not None else 1) * float(sc.fs_hz)
    g = float(np.sinc(f_b / f_grid) ** 2)
    if 1.0 - g <= 1.0e-3:
        return None
    return (f"the IF output is the chain response to the first-order hold (piecewise-linear interpolant) of the E5 nodes, not the physical analog-filter output of the beat: "
            f"the gain of the sampled output relative to the physical output H(f_b) x line is about sinc^2(f_b / f_grid) = {g:.4f} at f_b,max = {f_b:.6g} Hz (f_grid = {f_grid:.6g} Hz; "
            "DERIVED first order; exact node-sampled gain = sum_k H(f_b + k f_grid) sinc^2(f_b / f_grid + k): the image terms k != 0 add a further correction, of the order of 1 % "
            "at oversample = 1, negligible at oversample >= 4; phase unchanged to first order); ADCSpec.oversample >= 4 reduces the deviation")


def _record_of(sc: Scenario, out, t_nom):
    a = sc.adc
    sigma = a.analog_noise_sigma_v
    if sc.architecture == "real":
        return _rec.from_adc_output(out.adc_output, sc.fs_hz, sc.t0_s, analog_noise_sigma_v=sigma, t_s=t_nom)
    return _rec.from_adc_output(out.adc_pair, sc.fs_hz, sc.t0_s, analog_noise_sigma_v=sigma, t_s=t_nom)


# ====================================================================================================== DSP steps
def _dsp_cw_displacement(rec, p):
    p = dict(p)
    fit_br = p.pop("fit_bracket_hz", None)
    n_par = p.pop("fit_n_params", 4)
    t_ref = p.pop("t_ref_s", None)
    nstd = p.pop("fit_noise_std_m", None)
    want_spec = p.pop("spectrum", True)
    sw = p.pop("spectrum_window", "hann")
    snf = p.pop("spectrum_n_fft", None)
    lam = p.pop("wavelength_m", None)
    if lam is None:
        raise ExtChainRefusal("wavelength_m", "required by route 'cw_displacement'")
    res = {"displacement": _mo.displacement_from_cw_iq(rec, wavelength_m=lam, **p)}
    return _fit_and_spectrum(res, fit_br, n_par, t_ref, nstd, want_spec, sw, snf)


def _fit_and_spectrum(res, fit_br, n_par, t_ref, nstd, want_spec, sw, snf):
    disp = res["displacement"]
    spec = None
    if want_spec:
        spec = _mo.motion_spectrum(disp, window=sw, n_fft=snf)
        res["spectrum"] = spec
    if fit_br is not None:
        fit = _mo.fit_oscillation(disp, n_params=n_par, f_bracket_hz=fit_br, t_ref_s=t_ref, noise_std_m=nstd)
        res["fit"] = fit
        res["uncertainty"] = _mo.motion_uncertainty(fit, spec)
        res["conditions"] = fit.conditions
    return res


def _dsp_cw_sidebands(rec, p):
    p = dict(p)
    lam = p.pop("wavelength_m", None)
    br = p.pop("f_bracket_hz", None)
    if lam is None or br is None:
        raise ExtChainRefusal("wavelength_m" if lam is None else "f_bracket_hz", "required by route 'cw_sidebands'")
    return {"sidebands": _mo.sideband_fit(rec, wavelength_m=lam, f_bracket_hz=br, **p)}


def _dsp_fmcw_displacement(rec, p):
    p = dict(p)
    fit_br = p.pop("fit_bracket_hz", None)
    n_par = p.pop("fit_n_params", 4)
    t_ref = p.pop("t_ref_s", None)
    nstd = p.pop("fit_noise_std_m", None)
    want_spec = p.pop("spectrum", True)
    sw = p.pop("spectrum_window", "hann")
    snf = p.pop("spectrum_n_fft", None)
    r_hz = p.pop("ramp_start_hz", None)          # carrier [Hz] at the chirp time ramp_start_time_s (relative to the chirp start), so f(t_rel) = r_hz + S (t_rel - r_t)
    r_t = p.pop("ramp_start_time_s", 0.0)
    for k in ("t_rep_s", "t_keep_start_s", "t_keep_stop_s", "slope_hz_per_s"):
        if k not in p:
            raise ExtChainRefusal(k, "required by route 'fmcw_displacement'")
    if r_hz is not None:
        if "carrier_hz_at_window_centre" in p:
            raise ExtChainRefusal("carrier_hz_at_window_centre", "give either ramp_start_hz or carrier_hz_at_window_centre")
        rt = _tf.range_time_map(rec, t_rep_s=p["t_rep_s"], t_keep_start_s=p["t_keep_start_s"], t_keep_stop_s=p["t_keep_stop_s"],
                                slope_hz_per_s=p["slope_hz_per_s"], window=p.get("window", "hann"), n_fft=p.get("n_fft"),
                                t_anchor_s=p.get("t_anchor_s", 0.0), tau_max_s=p.get("tau_max_s"), exclude_warm_up=p.get("exclude_warm_up", True),
                                c_mps=p.get("c_mps", _mo._dr.C0))
        xc = float(rt.time_s[0] - rt.chirp_start_s[0])
        p["carrier_hz_at_window_centre"] = float(r_hz) + float(p["slope_hz_per_s"]) * (xc - float(r_t))
    res = {"displacement": _mo.displacement_from_fmcw(rec, **p)}
    return _fit_and_spectrum(res, fit_br, n_par, t_ref, nstd, want_spec, sw, snf)


def _dsp_range_time(rec, p):
    p = dict(p)
    meth = p.pop("track_method", "dtft_root")
    band = p.pop("r_band_m", None)
    rt = _tf.range_time_map(rec, **p)
    return {"range_time_map": rt, "range_peak_track": _tf.range_peak_track(rt, method=meth, r_band_m=band)}


def _dsp_range_doppler(rec, p):
    p = dict(p)
    if p.get("clutter") is not None:
        raise ExtChainRefusal("clutter", "clutter modelling is DEFERRED and NOT authorized (no validated clutter model)")
    return {"stage8": _s8.process(rec, **p)}


def _dsp_stft_ridge(rec, p):
    p = dict(p)
    for k in ("segment_length", "hop"):
        if k not in p:
            raise ExtChainRefusal(k, "required by route 'stft_ridge'")
    return {"ridge": _tf.track_ridge(rec, **p)}


def _dsp_sfcw_profile(rec, p):
    p = dict(p)
    plan = p.pop("plan", None)
    if not isinstance(plan, _sf.SfcwPlan):
        raise ExtChainRefusal("plan", "required by route 'sfcw_profile': a dsp_sfcw.SfcwPlan")
    thr = p.pop("threshold_db", -20.0)
    mp_ = p.pop("max_peaks", 8)
    ref = p.pop("refine", True)
    prof = _sf.range_profile(rec, plan, **p)
    return {"profile": prof, "peaks": _sf.profile_peaks(prof, threshold_db=thr, max_peaks=mp_, refine=ref)}


def _dsp_iq_identifiability(rec, p):
    return {"identifiability": _iqc.assess_identifiability(rec, **dict(p))}


def _dsp_sfcw_displacement(rec, p):
    """PB3 route: dsp_sfcw_motion.displacement_from_sfcw (+ analyze_sfcw_oscillation when `f_bracket_hz` is given). A real record is REFUSED by the estimator
    (parameter 'record') unless a positive range band is DECLARED (`range_band_m`, PB6g opt-in): then the PB6c real-record route displacement_from_sfcw_real runs (an I/Q record with
    a band is REFUSED, parameter 'range_band_m'). The SfcwPlan and the band are the caller's DECLARATIONS (never read from the scene)."""
    p = dict(p)
    plan = p.pop("plan", None)
    if not isinstance(plan, _sf.SfcwPlan):
        raise ExtChainRefusal("plan", "required by route 'sfcw_displacement': a dsp_sfcw.SfcwPlan")
    fit_br = p.pop("f_bracket_hz", None)
    n_par = p.pop("fit_n_params", 4)
    t_ref = p.pop("t_ref_s", None)
    nstd = p.pop("fit_noise_std_m", None)
    sw = p.pop("spectrum_window", "hann")
    snf = p.pop("spectrum_n_fft", None)
    band = p.pop("range_band_m", None)
    if band is None:
        for k in ("max_mirror_ratio", "step_amplitudes"):
            if k in p:
                raise ExtChainRefusal(k, f"{k!r} belongs to the REAL-record route (PB6c) selected by a declared range_band_m; the I/Q route has no such parameter")
        res = {"sfcw_displacement": _sm.displacement_from_sfcw(rec, plan, **p)}
    else:
        # PB6g (PB6c verified): a DECLARED positive range band selects dsp_sfcw_motion.displacement_from_sfcw_real (S-SFCW-DISPLACEMENT-REAL-BAND). The sign of the displacement is a
        # DECLARATION of that band (a wrong declaration flips it and cannot be detected); every premise of the route is checked by the estimator (plan, band, mirror ratio, dominant line)
        # and refused by name; the plain route without a band keeps refusing a real record (R-SFCW-DISPLACEMENT-REAL).
        if rec.is_iq:
            raise ExtChainRefusal("range_band_m", "a declared range band selects the REAL-record route; an I/Q record uses the plain route (no range_band_m)")
        if "search_range_m" in p:
            raise ExtChainRefusal("search_range_m", "the real-record route takes its bin from the DECLARED band (range_band_m, bin_index, range_m), not from a search interval")
        res = {"sfcw_displacement": _sm.displacement_from_sfcw_real(rec, plan, range_band_m=band, **p)}
    if fit_br is not None:
        res["oscillation"] = _sm.analyze_sfcw_oscillation(res["sfcw_displacement"], f_bracket_hz=fit_br, n_params=n_par, noise_std_m=nstd, window=sw, n_fft=snf,
                                                          t_ref_s=t_ref)
    return res


_ROUTE_FUNCTIONS = {"cw_displacement": _dsp_cw_displacement, "cw_sidebands": _dsp_cw_sidebands, "fmcw_displacement": _dsp_fmcw_displacement,
                    "range_time": _dsp_range_time, "range_doppler": _dsp_range_doppler, "stft_ridge": _dsp_stft_ridge,
                    "sfcw_profile": _dsp_sfcw_profile, "iq_identifiability": _dsp_iq_identifiability, "sfcw_displacement": _dsp_sfcw_displacement}


RECORD_WINDOW_MIN = 16


def _window_record(rec, win):
    """The explicit sub-record of `rec` with instants in [t_lo, t_hi) (PB4, parameter `record_window_s` of any DSP step): used to leave the START-UP TRANSIENT of an IF
    chain started from rest (E6 `warm_up`) outside the estimator. Never interpolates; the sub-record is built by the PB3 slicer (samples / instants / validity /
    codes / saturation cut, `x_ref_v` NOT carried, warm-up count re-based, no Stage 7 flag promoted). At least RECORD_WINDOW_MIN samples remain or it is REFUSED."""
    try:
        lo, hi = float(win[0]), float(win[1])
    except (TypeError, ValueError, IndexError):
        raise ExtChainRefusal("record_window_s", "must be (t_lo_s, t_hi_s) of finite numbers") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ExtChainRefusal("record_window_s", f"must be finite with t_lo < t_hi, got ({win[0]!r}, {win[1]!r})")
    t = np.asarray(rec.t_s, dtype=float)
    tol = 1.0e-9 / float(rec.fs)
    i0 = int(np.searchsorted(t, lo - tol, side="left"))
    i1 = int(np.searchsorted(t, hi - tol, side="left"))
    if i1 - i0 < RECORD_WINDOW_MIN:
        raise ExtChainRefusal("record_window_s", f"the window [{lo:.9g}, {hi:.9g}) s keeps {i1 - i0} of {t.size} samples (< {RECORD_WINDOW_MIN})")
    if i0 == 0 and i1 == t.size:
        return rec
    return _sm._slice_record(rec, i0, i1)


def apply_dsp(source, step: DSPStep) -> DSPOutput:
    """Apply one DSP step to a DIGITALIZED record (`dsp_record.SampledRecord`) and nothing else. A ground-truth / scene / simulation-side object
    (or a bare array) is REFUSED with parameter 'source'. Refusals of the E8 / Stage 8 functions propagate unchanged (their `.parameter`). The optional step
    parameter `record_window_s` = (t_lo, t_hi) analyses the explicit sub-record of those instants (the IF chain start-up transient left out: never an interpolation)."""
    if not isinstance(step, DSPStep):
        raise ExtChainRefusal("step", "must be a DSPStep")
    try:
        _ms.reject_ground_truth(source, dict(step.params), parameter="source")
    except _ms.MotionSceneRefusal as exc:
        raise ExtChainRefusal("source", f"an estimator receives the digitalized record only: {exc}") from exc
    if not isinstance(source, _rec.SampledRecord):
        raise ExtChainRefusal("source", f"must be a dsp_record.SampledRecord (the digitalized record), got {type(source).__name__}")
    if step.route == "range_doppler" and step.params.get("clutter") is not None:
        raise ExtChainRefusal("clutter", "clutter modelling is DEFERRED and NOT authorized (no validated clutter model)")
    params = dict(step.params)
    win = params.pop("record_window_s", None)
    note = None
    if win is not None:
        n_all = int(source.N)
        source = _window_record(source, win)
        note = f"record_window_s: the estimator received {source.N} of {n_all} samples (instants [{float(source.t_s[0]):.9g}, {float(source.t_s[-1]):.9g}] s); explicit, no interpolation"
    res = _ROUTE_FUNCTIONS[step.route](source, params)
    warns = [note] if note else []
    for v in res.values():
        warns.extend(getattr(v, "warnings", ()) or ())
    return DSPOutput(step.name, step.route, MappingProxyType(dict(res)), bool(source.input_certified), tuple(dict.fromkeys(str(w) for w in warns)))


# ====================================================================================================== run
def _grid(sc: Scenario, guard: int):
    M = sc.adc.oversample if sc.adc is not None else 1
    n = sc.n_samples
    j = np.arange(-guard, n * M + guard, dtype=float)
    t_dense = sc.t0_s + j / (M * sc.fs_hz)
    t_nom = sc.t0_s + np.arange(n, dtype=float) / sc.fs_hz
    return M, t_dense, t_nom


def _noise_excluded(sc, p, r5) -> bool:
    """True when an E4 realization exists in the E5 result but IFSpec(noise='exclude') left it out of the record (E6 NOISE_NOTE_EXCLUDED)."""
    return bool(p is not None and sc.if_spec is not None and sc.if_spec.noise == "exclude" and p.e5_noise_present and tuple(r5.noise_contributions))


def _stages(sc, gen, r5, p, adc_out, rec, dsp_out, masked, noise, excluded=False):
    if excluded:
        noise_stage = StageStatus("noise", "NOT_EVALUATED", "E4 realization EXCLUDED from the record by IFSpec(noise='exclude'): the analog record, the "
                                                            "digital record and every estimate are noise-free (OPTIMISTIC); the realization is still in run.mixer")
    elif noise:
        noise_stage = StageStatus("noise", "EVALUATED", f"E4 seeded realization(s): {len(noise)} physical source(s)")
    else:
        noise_stage = StageStatus("noise", "NOT_REQUESTED", "no noise block")
    st = [StageStatus("generator", "EVALUATED" if gen is not None else "NOT_REQUESTED",
                      "E1 spectrum + Stage 2 TX signal window" if gen is not None else "no GeneratorSpec"),
          StageStatus("tx", "EVALUATED", "EIRP and the TX frequency on the analog grid (Stage 2 budget, E3b stage3)"),
          StageStatus("antenna", "EVALUATED" if sc.antenna_factors else "NOT_REQUESTED",
                      "E2 effective reflections declared AND found as the reflections of scene targets (checked at construction)" if sc.antenna_factors
                      else "no E2 pattern factors declared (scalar gains of the accepted blocks)"),
          StageStatus("echoes", "EVALUATED", "E3b per-target echoes and coherent sum (stage3 result); ground truth kept apart"),
          noise_stage,
          StageStatus("mixer", "EVALUATED", f"E5 {sc.architecture} mixer; bound_status {r5.bound_status}"),
          StageStatus("if", "EVALUATED" if p is not None else "NOT_REQUESTED",
                      (f"E6 propagate; bound basis {p.bound_status}; filtered noise NOT_CERTIFIED" + (
                          "; OSCILLATING SWEPT / STEPPED row through the PB1 derived declared inputs (DERIVED_CONDITIONAL: the input-sample error is NOT_EVALUATED and excluded)"
                          if sc.osc_swept_if() else "") + (
                          f"; PERIODIC START VERIFIED (PB6b, S-OSC-SWEPT-IF-PERIODIC): T_p = {p.periodic_start.period_s:.9g} s = {p.periodic_start.n_repetitions} repetition(s), "
                          f"f_m T_p = {', '.join(str(o['cycles']) for o in p.periodic_start.oscillation)} cycle(s)"
                          if (p is not None and p.periodic_start is not None) else "") if p is not None else "no IFSpec: the mixer channels go to the ADC")),
          StageStatus("adc", "EVALUATED" if adc_out is not None else "NOT_REQUESTED",
                      "E7 convert (impairments: " + (", ".join(getattr(adc_out, 'active', ()) or ()) or "none") + ")" if adc_out is not None else "no ADCSpec: no digitalized record"),
          StageStatus("record", "EVALUATED" if rec is not None else "NOT_REQUESTED",
                      "dsp_record.from_adc_output; input_certified False (no Stage 7 Nyquist / bound flags)" if rec is not None else "no ADC")]
    for name, d in dsp_out.items():
        st.append(StageStatus(f"dsp:{name}", "EVALUATED", f"route {d.route}"))
    for s in sc.dsp:
        if s.name not in dsp_out:
            st.append(StageStatus(f"dsp:{s.name}", "NOT_EVALUATED", "not run"))
    if masked.size:
        st.append(StageStatus("masked", "NOT_EVALUATED", f"{masked.size} masked analog sample(s) given the explicit placeholder 0 V (indices in run.masked_indices)"))
    return tuple(st)


_PROPAGATE_REFUSAL_PARAMETERS = MappingProxyType({
    "output_tolerance_exceeded": "if_spec.output_tolerance_v",
    "declaration_contradicted": "if_spec.input_error_bound_v",
    "unsupported_initial_state": "if_spec.initial_state",
    "period_grid_mismatch": "if_spec.initial_state",
})


def _raise_periodic(exc):
    """PB6g: a refusal of `ext_if_swept.periodic_start` (ExtIFPeriodicRefusal: parameter 'initial_state' | 'period_s', `.condition`, `.details`) re-raised as
    ExtChainRefusal with the IFSpec parameter ('if_spec.initial_state' | 'if_spec.period_s'); the original message, `.condition` and `.details` are kept, `__cause__` = the original."""
    par = "if_spec.period_s" if exc.parameter == "period_s" else "if_spec.initial_state"
    text = str(exc)
    prefix = f"{exc.parameter}: "
    new = ExtChainRefusal(par, text[len(prefix):] if text.startswith(prefix) else text)
    new.condition = exc.condition
    new.details = exc.details
    raise new from exc


def _reraise_with_parameter(exc):
    """The accepted propagator's refusals carry `.details` but no `.parameter`. The ones that name a configuration choice of the IFSpec are re-raised as
    ExtChainRefusal with that parameter (the original message and details kept, `__cause__` = the original): output_tolerance_exceeded (the DERIVED bound of the accepted cell
    rule exceeds `if_spec.output_tolerance_v`: e.g. the accepted 6.2a rows of static / constant-velocity targets of a lab-class sweep), declaration_contradicted (the
    E5 samples contradict the declared curvature / Lipschitz: the unevaluated input-sample error: assume `if_spec.input_error_bound_v`), unsupported / mismatched initial
    state. Any other refusal propagates unchanged. PB6g: an `ext_if_swept.ExtIFPeriodicRefusal` (the periodic start of an oscillating swept / stepped scene that is not
    verified) is re-raised by `_raise_periodic` with the IFSpec parameter and its `.condition`."""
    if isinstance(exc, _ifs.ExtIFPeriodicRefusal):
        _raise_periodic(exc)
    det = getattr(exc, "details", None)
    if det is None or getattr(exc, "parameter", None) is not None:
        return
    par = _PROPAGATE_REFUSAL_PARAMETERS.get(det.get("reason"))
    if par is None:
        return
    new = ExtChainRefusal(par, f"{exc} [accepted propagator refusal: {dict(det)}]")
    new.details = det
    raise new from exc


def run(scenario: Scenario, *, with_truth: bool = True, exclude_uncertain: bool = True) -> ExtendedRun:
    """Run the integrated chain of `scenario`. Order: grid -> generator / TX window -> E3b echoes -> E5 mixer + noise -> [E6 IF chain] -> [E7 ADC]
    -> record -> [E8 / Stage 8 DSP on the record] -> GroundTruth (only if with_truth, AFTER the DSP). Refusals: ExtChainRefusal for this module,
    every refusal of the accepted blocks and extensions unchanged. SYNTHETIC. The estimates do not depend on `with_truth` (bit-identical)."""
    if not isinstance(scenario, Scenario):
        raise ExtChainRefusal("scenario", "must be a Scenario")
    sc = scenario
    scene = sc.mixer.scene
    dt_dense = 1.0 / ((sc.adc.oversample if sc.adc is not None else 1) * sc.fs_hz)
    guard = _guard_samples(sc.adc, dt_dense) if sc.adc is not None else 0
    M, t_dense, t_nom = _grid(sc, guard)
    if t_dense.size > MAX_DENSE:
        raise ExtChainRefusal("adc.oversample", f"the dense analog record would hold {t_dense.size} > {MAX_DENSE} samples")
    if guard and float(t_dense[0]) < 0.0:
        raise ExtChainRefusal("t0_s", f"jitter / aperture need {guard} guard samples before t0: t0_s must be >= {guard * dt_dense:.9g} s "
                                      "(the generator and the scene are defined for t >= 0)")
    warnings = []
    gen = _generator_stage(scene, sc.generator) if sc.generator is not None else None
    echoes = _ms.simulate(scene, t_dense, exclude_uncertain=exclude_uncertain)
    r5 = _em.simulate(sc.mixer, t_dense, exclude_uncertain=exclude_uncertain)
    p = None
    if sc.if_spec is not None:
        s = sc.if_spec
        try:
            p = _ei.propagate(r5, s.chain, chain_q=s.chain_q, output_tolerance_v=s.output_tolerance_v, initial_state=s.initial_state, period_s=s.period_s,
                              transition_policy=s.transition_policy, input_error_bound_v=s.input_error_bound_v, noise=s.noise,
                              warm_up_epsilon_v=s.warm_up_epsilon_v, settling_ratio=s.settling_ratio, settling_policy=s.settling_policy,
                              oscillating_swept=_osc_swept_mode(s))
        except ValueError as exc:
            _reraise_with_parameter(exc)
            raise
    branches = _analog_branches(r5, p)
    # explicit masked policy (never an interpolation)
    masked = np.zeros(t_dense.shape, dtype=bool)
    for y in branches.values():
        masked |= ~np.isfinite(y)
    masked_idx = np.flatnonzero(masked)
    if masked_idx.size:
        if sc.masked_policy == "refuse":
            raise ExtChainRefusal("masked_policy", f"{masked_idx.size} of {masked.size} analog samples are masked (non-finite: uncertain / out of domain / "
                                                   "chain mask); shift t0 off the segment boundaries or use masked_policy='placeholder_zero' (explicit 0 V "
                                                   "placeholder, never an interpolation)")
        branches = {k: np.where(masked, 0.0, v) for k, v in branches.items()}
        warnings.append(f"{masked_idx.size} masked analog sample(s) replaced by the EXPLICIT placeholder 0 V (indices in run.masked_indices); the kept DSP "
                        "window must not contain them")
    adc_out = rec = None
    est = None
    dsp_out = {}
    if sc.adc is not None:
        adc_out, est = _adc_stage(sc, branches, t_dense, guard, t_nom)
        rec = _record_of(sc, adc_out, t_nom)
        for s in sc.dsp:
            dsp_out[s.name] = apply_dsp(rec, s)
        outs = (adc_out,) if sc.architecture == "real" else (adc_out.i, adc_out.q)
        for o in outs:
            warnings.extend(o.warnings)
        if est is not None:
            warnings.append(SPLINE_ORDER_NOTE)
    truth = None
    if with_truth:                                      # AFTER the digital record and every estimate exist
        gd = _ms.ground_truth(scene, t_dense)
        gn = _ms.ground_truth(scene, t_nom)
        truth = RunTruth(gd, gn)
    nb = _nominal_ramp_beat(sc, echoes, r5)              # PB5-02 / PB5-01: nominal swept beat indicators (simulation side; never an estimator input)
    if nb is not None:
        aw = _alias_warning(sc, nb)
        if aw is not None:
            warnings.append(aw)
        fw = _foh_gain_note(sc, nb) if p is not None else None
        if fw is not None:
            warnings.append(fw)
    if p is not None:                                    # PB5-03: an honest indicator on EVERY chain path (static / constant-velocity rows included): the accepted bound can exceed the signal
        for bk, o in p.outputs.items():
            if getattr(o, "output_error_bound_v", None) is None or getattr(o, "masked", None) is None:
                continue
            ok = ~np.asarray(o.masked)
            b = float(np.nanmax(np.asarray(o.output_error_bound_v)[ok])) if np.any(ok) else math.nan
            y = float(np.nanmax(np.abs(np.asarray(o.output_v)[ok]))) if np.any(ok) else math.nan
            if math.isfinite(b) and math.isfinite(y) and b >= y:
                warnings.append(f"branch {bk!r}: the {p.bound_status} output bound (max {b:.4g} V) is NOT smaller than the peak output ({y:.4g} V): it is not "
                                "informative at this sampling (it scales with the sample spacing; refine the grid for a usable bound)")
    if sc.osc_swept_if():
        warnings.append("the oscillating swept / stepped row went through the IF chain with the PB1 DERIVED_CONDITIONAL declared inputs (opt-in OscSweptIFSpec): the "
                        "numerical error of the input samples is NOT_EVALUATED (E3b) and excluded from the output bound, which is never certified; the output is the "
                        "accepted first-order-hold propagation of the E5 samples: the node sequence of a beat sampled at the record rate is attenuated by about "
                        "sinc^2(f_b / f_s) and its group delay moves by the aliased image terms (a property of the accepted propagator, reported by the bound, not corrected; "
                        "the phase of a recovered displacement is not changed to first order)")
    if p is not None and p.periodic_start is not None:
        ps = p.periodic_start
        warnings.append(f"initial_state='periodic' of an oscillating swept / stepped scene (PB6b, S-OSC-SWEPT-IF-PERIODIC): VERIFIED for this commensurate scene only (T_p = {ps.period_s:.9g} s = "
                        f"{ps.n_repetitions} T_rep; f_m T_p = {[o['cycles'] for o in ps.oscillation]}; record guard max |u(t + T_p) - u(t)| = "
                        f"{ {k: float(v) for k, v in ps.record_defect_v.items()} } V): the exact input repeats with T_p, so the chain starts in its periodic steady state (no warm-up); "
                        "the output bound stays DERIVED_CONDITIONAL (input-sample error NOT_EVALUATED, excluded) and is never certified; the noise realization is NOT periodic (NOT_CERTIFIED)")
    excluded = _noise_excluded(sc, p, r5)
    noise = () if excluded else tuple(r5.noise_contributions)       # the contributions that ENTERED the record (excluded ones stay in run.mixer)
    if excluded:
        warnings.append(_ei.NOISE_NOTE_EXCLUDED)
    if sc.if_spec is not None and any(_chain_dc(c)[1] for c in _branch_chains(sc.if_spec)):
        for s in sc.dsp:
            if s.route in ("cw_displacement", "cw_sidebands"):
                warnings.append(f"step {s.name!r} ({s.route}) runs behind an AC-coupled chain (H(0) = 0): the static line is removed and the line amplitudes / phases "
                                "carry the chain response (|H(f_m)|, arg H(f_m), the line ratio |H(2 f_m)| / |H(f_m)|, reported by evaluate()); cw_sidebands is "
                                "the DC-immune route; a displacement behind the chain (dc='fit') is NOT validated (the HPF / LPF response distorts the circle: measured "
                                "6 % to 36 % amplitude error)")
    why = list(sc.uncertified_reasons())
    why.append("the E8 record is built from ADC output: no Stage 7 Nyquist / bound / warm-up flags (input_certified False)")
    why.append("every numerical bound of an accepted block covers its own discretization only, never the model error")
    warnings.extend(w for w in (getattr(p, "noise_status", None),) if p is not None and w and w.startswith("NOT_CERTIFIED"))
    prov = dict(_pv.describe())
    prov.update({"stage": "E9 integration", "values": "EXAMPLES; laboratory values UNKNOWN; no hardware claim"})
    return ExtendedRun(scenario=sc, t_s=_ro(t_nom), t_dense_s=_ro(t_dense), oversample=M, guard=guard, generator=gen,
                       eirp_w=float(echoes.stage3.eirp_w), tx_frequency_hz=_ro(echoes.stage3.tx_frequency_hz), antenna_factors=sc.antenna_factors,
                       echoes=echoes, truth=truth, mixer=r5, noise=noise, if_=p,
                       analog=MappingProxyType({k: _ro(v) for k, v in branches.items()}), interp_error_estimate_v=est,
                       masked_indices=_ro(masked_idx), adc=adc_out, record=rec, dsp=MappingProxyType(dsp_out),
                       stages=_stages(sc, gen, r5, p, adc_out, rec, dsp_out, masked_idx, noise, excluded), warnings=tuple(dict.fromkeys(warnings)),
                       certification_reasons=tuple(why), provenance=MappingProxyType(prov))


# ====================================================================================================== antenna helper (E2)
def patterned_targets(items, tx_pattern, rx_pattern, pol_factor=1.0):
    """Build `motion_target.MotionTargetSpec` items whose reflection is the E2 effective reflection Gamma sqrt(f_t f_r PLF). items: tuples
    (trajectory, gamma, rcs_ref_m2, direction_radar_unit). Returns (specs, effective_reflections) to pass as the scene targets and as
    Scenario.antenna_factors. The pattern PHASE is not modelled (E2); the direction is the unit vector of each target in the radar frame."""
    specs, effs = [], []
    for it in items:
        try:
            traj, gamma, rcs, u = it
        except (TypeError, ValueError):
            raise ExtChainRefusal("items", "each item is (trajectory, gamma, rcs_ref_m2, direction_radar_unit)") from None
        e = _ap.effective_target_reflection(gamma, tx_pattern, rx_pattern, u, pol_factor)
        specs.append(_mt.MotionTargetSpec(traj, e.gamma_eff, rcs))
        effs.append(e)
    return tuple(specs), tuple(effs)


# ====================================================================================================== legacy references (backward compatibility)
def legacy_stage5_config(mixer: _em.ExtendedMixerConfig) -> _s5.Stage5Config:
    """The accepted Stage 5 configuration with the SAME inputs as an extended mixer configuration (static / constant-velocity scenes only). An
    oscillating target has no Stage 3 counterpart (REFUSED, parameter 'targets'); the E4 noise block has none either (REFUSED, parameter 'noise')."""
    if not isinstance(mixer, _em.ExtendedMixerConfig):
        raise ExtChainRefusal("mixer", "must be an ext_mixer.ExtendedMixerConfig")
    if mixer.scene.oscillating_indices:
        raise ExtChainRefusal("targets", "a scene with an oscillating target has no accepted Stage 3 / 5 counterpart (no legacy reference)")
    if mixer.noise is not None:
        raise ExtChainRefusal("noise", "the E4 seeded noise block has no Stage 5 counterpart; compare the noise-free path")
    if mixer.output != "difference":
        raise ExtChainRefusal("output", "legacy comparison implemented for output='difference'")
    s4c = _s4.Stage4Config(stage3=mixer.scene.stage3_config(), antenna=mixer.antenna, chain=mixer.chain, noise=mixer.stage4_noise)
    return _s5.Stage5Config(s4c, mixer.mixer, mixer.iq, mixer.delays, mixer.leakage)


def legacy_stage6_config(scenario: Scenario) -> _s6.Stage6Config:
    """The accepted Stage 6 configuration with the SAME inputs (Stage 5 scene + the IF chain of the scenario). The accepted route table may REFUSE
    it (I/Q + moving targets, multi-section chain with moving targets, ...): the refusal is raised as ExtChainRefusal('stage6') with the accepted
    message."""
    if scenario.if_spec is None:
        raise ExtChainRefusal("if_spec", "the scenario has no IF chain")
    s = scenario.if_spec
    c5 = legacy_stage5_config(scenario.mixer)
    try:
        return _s6.Stage6Config(chain=s.chain, stage5=c5, chain_q=s.chain_q, output_tolerance_v=s.output_tolerance_v,
                                warm_up_epsilon_v=s.warm_up_epsilon_v)
    except _s6.Stage6Refusal as exc:
        raise ExtChainRefusal("stage6", str(exc)) from exc


# ====================================================================================================== periodic start (PB6b verified, exposed here)
def propose_period(scenario: Scenario, *, max_repetitions: int = 100000):
    """The smallest period T_p = N T_rep (N <= max_repetitions) for which the periodic start `IFSpec(initial_state='periodic', period_s=T_p)` is VERIFIED for the oscillating
    swept / stepped scene of `scenario` (`ext_if_swept.common_period`; conditions C1-C4 of `ext_if_swept.PERIODIC_CONDITIONS`), as an `ext_if_swept.CommonPeriod`
    (period_s, n_repetitions, oscillation_cycles, sfcw_step_cycles), or None when no such period exists (a moving target, an unknown phase model, a CW waveform or no common
    period up to the limit; or the scene's short E5 result cannot be built). The record must still contain t_0 + T_p (the oscillation period of the researcher's 0.2 Hz case is
    5 s): that is decided by `run`. Reads the scene CONFIGURATION (simulation side); not an estimator. SYNTHETIC; never certifies anything."""
    if not isinstance(scenario, Scenario):
        raise ExtChainRefusal("scenario", "must be a Scenario")
    res = scenario._config_result()
    return None if res is None else _ifs.common_period(res, max_repetitions=max_repetitions)


# ====================================================================================================== laboratory helper
def laboratory_scenario(case=None, *, n_periods: float = 5.0, fs_hz: float = 40.0, iq=None, if_spec=None, adc=None, dsp=(), noise=None,
                        stage4_noise=None, name: str = "laboratory", **mixer_kw) -> Scenario:
    """The researcher's laboratory oscillation (f_m = 0.2 Hz; every other value an EXAMPLE) as a Scenario: n_periods of the oscillation at fs_hz
    (n = round(n_periods f_s / f_m), even). Other keywords go to ext_mixer.laboratory_extended_config."""
    cfg = _em.laboratory_extended_config(case, iq=iq, noise=noise, stage4_noise=stage4_noise, **mixer_kw)
    f_m = float(cfg.scene.targets[0].trajectory.frequency_hz)
    n = int(round(float(n_periods) * float(fs_hz) / f_m))
    n += n % 2
    return Scenario(cfg, fs_hz, n, 0.0, name, None, if_spec, adc, tuple(dsp))


# ====================================================================================================== evaluation (AFTER the estimates)
@dataclass(frozen=True, eq=False)
class StepEvaluation:
    """Recovered-versus-truth comparison of one DSP step, AFTER the estimate. `errors` {name: value}, `uncertainty` {name: value} (the derived
    estimator uncertainty: resolution, CRB-type MODEL values, step limits), `conditions` {name: value} (what the errors depend on: T_obs, periods,
    f_s, SNR if declared, Delta), `statement` text. EVALUATION ONLY."""
    name: str
    route: str
    errors: MappingProxyType
    uncertainty: MappingProxyType
    conditions: MappingProxyType
    statement: str
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class RunEvaluation:
    steps: MappingProxyType
    role: str = TRUTH_ROLE
    label: str = LABEL


def _chain_of(run_: ExtendedRun):
    """The IF chain of the run when both I / Q branches use the SAME chain (else None: the small-signal reference needs one transfer function)."""
    if run_.if_ is None:
        return None
    ch = list(run_.if_.chains.values())
    return ch[0] if all(c == ch[0] for c in ch) else None


def _truth_displacement(run_: ExtendedRun, t, target: int, shift_s=0.0):
    gt = _ms.ground_truth(run_.scenario.mixer.scene, np.asarray(t, dtype=float) - shift_s)
    return np.asarray(gt.displacement_m)[target]


def _fit_block(f, u, tr, err, unc, cond):
    """Frequency / amplitude errors of an oscillation fit against the trajectory parameters (EVALUATION ONLY) next to the derived resolution and the CRB-type MODEL values."""
    a_true = float(getattr(tr, "amplitude_m", math.nan))
    f_true = float(getattr(tr, "frequency_hz", math.nan))
    err.update(frequency_hz=f.f_hz - f_true, amplitude_m=f.amplitude_m - a_true,
               amplitude_rel=(f.amplitude_m - a_true) / a_true if a_true else math.nan)
    if u is not None:
        unc.update(resolution_hz=u.frequency_resolution_hz, grid_hz=u.grid_spacing_hz, crb_status=u.estimator_status,
                   crb_std_f_hz_model=u.crb_std_f_hz, crb_std_amplitude_m_model=u.crb_std_amplitude_m,
                   crb_std_phase_rad_model=u.crb_std_phase_rad)
    cond.update(periods=f.periods, periods_status=f.conditions.periods_status, fit_status=f.status)


def _group_delay_s(chain, f_hz: float, rel: float = 1.0e-3) -> float:
    """Group delay -d arg H / d omega of the chain at f_hz by the central difference of the ANALYTIC response (ext_if.chain_transfer_on, the accepted
    if_cascade.chain_response) with the relative step `rel` (numerical differentiation: error O(rel^2) of the smooth response). A known property of the chain."""
    f1, f2 = f_hz * (1.0 - rel), f_hz * (1.0 + rel)
    h = _ei.chain_transfer_on(chain, np.array([f1, f2]))[0]
    return float(-np.angle(complex(h[1]) / complex(h[0])) / (2.0 * math.pi * (f2 - f1)))


def _fmcw_chain_terms(run_, disp, tr, unc, err, cond, scene, target, at_reflection) -> str:
    """FMCW displacement behind an IF chain (both I / Q branches the same chain): the chain acts on the beat at f_b (an estimate: the selected bin frequency of the
    DISPLACEMENT result, not the truth). To first order a slowly modulated phase is delayed by the group delay tau_g(f_b), so the recovered displacement is
    d(t - tau_g) (and the chain gain is a scalar for arg z): the reference 'truth delayed by tau_g' and the first-order size 2 pi f_m x_r tau_g are REPORTED next to the
    raw error (the raw error contains the delay, unhidden). First-order MODEL (narrow-band phase modulation through a smooth response); NOT a bound."""
    ch = _chain_of(run_)
    f_b = abs(float(disp.indicators.bin_freq_hz))
    if not (math.isfinite(f_b) and f_b > 0.0):
        cond["through_chain_reference"] = "NOT_EVALUATED: the selected bin frequency is not positive"
        return ""
    h = _ei.chain_transfer_on(ch, np.array([f_b]))[0][0]
    tau_g = _group_delay_s(ch, f_b)
    unc["chain_gain_at_f_b"] = abs(complex(h))
    unc["chain_group_delay_s_at_f_b"] = tau_g
    cond["chain_coupling"] = "DC-COUPLED" if not _chain_dc(ch)[1] else "AC-COUPLED (H(0) = 0)"
    shift = 0.0
    if at_reflection:
        shift = float(np.asarray(_ms.ground_truth(scene, disp.t_s).delay_s)[target]) / 2.0
    truth = _truth_displacement(run_, disp.t_s, target, shift + tau_g)
    err["displacement_max_abs_m_vs_truth_delayed_by_chain_group_delay"] = _mo.compare_displacement(disp, truth).max_abs_m
    if isinstance(tr, _mt.SinusoidalTrajectory):
        unc["chain_delay_error_m_first_order"] = 2.0 * math.pi * float(tr.frequency_hz) * float(tr.amplitude_m) * abs(tau_g)
        # SCALE term (DERIVED in-project, the same first-order argument as the PB3 amplitude-taper shift): the beat read at the window centre was generated tau_g earlier,
        # when the transmit carrier was lower by S tau_g, so lambda_eff = c / (f_c - S tau) of a DECLARED carrier_hz_at_window_centre is too small by S tau_g / f_eff in
        # relative terms: the recovered amplitude is x_r (1 - S tau_g / f_eff). Declaring the carrier f_TX(t_c) - S tau_g (the chain group delay is instrument knowledge)
        # removes it. Reported when the step declared its slope; a MODEL value, not a bound.
        step = next((s for s in run_.scenario.dsp if s.route == "fmcw_displacement" and s.name in run_.dsp and run_.dsp[s.name].results.get("displacement") is disp), None)
        if step is not None and "slope_hz_per_s" in step.params:
            s_hz = float(step.params["slope_hz_per_s"])
            f_eff = float(step.params.get("c_mps", _mo._dr.C0)) / float(disp.wavelength_m)
            unc["chain_scale_error_m_first_order"] = -float(tr.amplitude_m) * s_hz * tau_g / f_eff
    return ("; behind the IF chain the displacement is the motion delayed by the chain group delay at the beat (first order), and the effective carrier of the "
            "declared window-centre carrier is shifted by S tau_g (scale term, see uncertainty['chain_scale_error_m_first_order']): the raw error contains both, the "
            "delayed-truth error is reported beside it")


def evaluate(run_: ExtendedRun, *, target: int = 0, at_reflection: bool = False) -> RunEvaluation:
    """Compare the finished estimates of `run_` with the ground truth of the scene (computed here, on the estimates' own time axes). CW routes behind an IF
    chain also report the chain's response at f_m (|H|, arg H, DC gain, the line ratio |H(2 f_m)| / |H(f_m)|); the "through the chain" small-signal reference
    of a CW displacement is relative to H(0) and NOT_EVALUATED (conditions['through_chain_reference']) for an AC-coupled chain. `target`:
    the scene target the motion belongs to; at_reflection: compare an FMCW displacement with the motion at the REFLECTION instants t - tau / 2 (the
    estimator error without the quasi-static delay). Never modifies the run. The statements never claim an accuracy tighter than the reported
    uncertainty."""
    if not isinstance(run_, ExtendedRun):
        raise ExtChainRefusal("run", "must be an ExtendedRun")
    scene = run_.scenario.mixer.scene
    out = {}
    for name, d in run_.dsp.items():
        err, unc, cond, stmt = {}, {}, {}, ""
        r = d.results
        if "displacement" in r:
            disp = r["displacement"]
            shift = 0.0
            if at_reflection:
                gt = _ms.ground_truth(scene, disp.t_s)
                shift = np.asarray(gt.delay_s)[target] / 2.0
            truth = _truth_displacement(run_, disp.t_s, target, shift)
            cmp_ = _mo.compare_displacement(disp, truth)
            err.update(displacement_max_abs_m=cmp_.max_abs_m, displacement_rms_m=cmp_.rms_m)
            unc.update(wrap_ambiguity_m=disp.absolute_ambiguity_m, step_limit_m=disp.step_limit_displacement_m,
                       displacement_noise_std_m_model=disp.displacement_noise_std_m)
            cond.update(t_obs_s=disp.t_obs_s, fs_hz=disp.fs_hz, speed_ratio=disp.speed_ratio, noise_status=disp.noise_status)
            tr = scene.targets[target].trajectory
            ch = _chain_of(run_)
            if ch is not None and isinstance(tr, _mt.SinusoidalTrajectory) and disp.route.startswith("CW"):
                # the instrument's own analytic response (a known property of the chain, not the truth) applied to the TRUE sinusoid. arg(z) is invariant under a
                # scalar gain, so the small-signal reference uses the response RELATIVE to the DC gain, h1 = H(f_m) / H(0):
                # d_eff(t) = |h1| d(t + arg h1 / omega); the remainder is the O(beta^2) nonlinearity of arg(z) and the quantization. It needs H(0) != 0 (the static
                # line must pass); an AC-coupled chain (H(0) = 0) has no such reference: NOT_EVALUATED
                f_m = float(tr.frequency_hz)
                h0, blocked = _chain_dc(ch)
                h = complex(_ei.chain_transfer_on(ch, np.array([f_m]))[0][0])
                unc["chain_gain_at_f_m"] = abs(h)
                unc["chain_dc_gain"] = abs(h0)
                cond["chain_coupling"] = "AC-COUPLED (H(0) = 0)" if blocked else "DC-COUPLED"
                if blocked:
                    unc["chain_phase_at_f_m_rad"] = math.atan2(h.imag, h.real)
                    cond["through_chain_reference"] = ("NOT_EVALUATED: the chain DC gain is zero (AC coupling), so the static line a J0(beta) does not reach the "
                                                       "estimator and arg(z) is not the motion phase; the HPF distortion |H(f_m)|, arg H(f_m) is reported only")
                elif at_reflection:
                    cond["through_chain_reference"] = "NOT_EVALUATED: at_reflection compares the motion at the reflection instants, not through the chain"
                else:
                    h1 = h / h0
                    w_m = 2.0 * math.pi * f_m
                    t_eff = np.asarray(disp.t_s, dtype=float) + math.atan2(h1.imag, h1.real) / w_m
                    d_eff = abs(h1) * np.asarray(_ms.ground_truth(scene, t_eff).displacement_m)[target]
                    err["displacement_max_abs_m_vs_truth_through_chain_at_f_m"] = _mo.compare_displacement(disp, d_eff).max_abs_m
                    unc["chain_relative_gain_at_f_m"] = abs(h1)
                    unc["chain_phase_at_f_m_rad"] = math.atan2(h1.imag, h1.real)
            if "fit" in r:
                _fit_block(r["fit"], r.get("uncertainty"), tr, err, unc, cond)
            stmt = ("recovered displacement vs the scene's true displacement, both mean-removed; errors depend on T_obs, f_s, the unwrap margin and the "
                    "noise (MODEL CRB); the true quasi-static delay R / c is part of the error unless at_reflection")
            if ch is not None and disp.route.startswith("FMCW"):
                stmt += _fmcw_chain_terms(run_, disp, tr, unc, err, cond, scene, target, at_reflection)
        elif "sfcw_displacement" in r:
            sd = r["sfcw_displacement"]
            disp = sd.displacement
            shift = 0.0
            if at_reflection:
                gt = _ms.ground_truth(scene, disp.t_s)
                shift = np.asarray(gt.delay_s)[target] / 2.0
            truth = _truth_displacement(run_, disp.t_s, target, shift)
            cmp_ = _mo.compare_displacement(disp, truth)
            err.update(displacement_max_abs_m=cmp_.max_abs_m, displacement_rms_m=cmp_.rms_m)
            unc.update(wrap_ambiguity_m=disp.absolute_ambiguity_m, step_limit_m=disp.step_limit_displacement_m,
                       displacement_noise_std_m_model=disp.displacement_noise_std_m, taper_scale_error_rel_reported=sd.taper_scale_error_rel,
                       time_correction_s_applied=sd.time_correction_s if sd.time_correction_applied else 0.0, cell_m=sd.resolution_cell_m)
            if isinstance(sd, _sm.SfcwRealDisplacementResult):
                # PB6g: the REAL-record route (PB6c). The mirror (conjugate image) bounds are DERIVED (module docstring R2 of dsp_sfcw_motion) and reported NEXT TO the raw error; the sign
                # is the DECLARATION of the band (a wrong declaration flips it and cannot be detected); the other targets' images are NOT checked (N-SFCW-REAL-PREMISE).
                # PB6g-R1: the key bounds ONLY the real-minus-I/Q mirror term; the error versus truth also contains the I/Q route's own terms (taper scale error explains the lab figure; the scaled-scene shortfall has an UNIDENTIFIED cause), NOT bounded here.
                unc.update(mirror_real_minus_iq_displacement_bound_m_peak_to_peak=sd.mirror_displacement_bound_m, mirror_ratio_band_max=sd.mirror_ratio_band_max,
                           mirror_amplitude_bias_bound_rel=sd.mirror_amplitude_bias_bound_rel, mirror_phase_bound_rad=sd.mirror_phase_bound_rad)
                cond.update(real_route="PB6c: declared range band " + repr(tuple(sd.band_m)) + " fixes the SIGN; premise: every target in the lower half of the unambiguous range "
                                       "(plan.max_range_m < c / (4 df)); the premise is DECLARED and not checkable from a real record (N-SFCW-REAL-PREMISE)",
                            dominant_line_range_m_estimate=sd.dominant_line_range_m, dominant_line_band_margin_m_estimate=sd.dominant_line_band_margin_m)
            cond.update(t_obs_s=sd.t_obs_s, sweep_interval_s=sd.sweep_interval_s, n_sweeps_used=sd.n_sweeps_used, n_sweeps_dropped_leading=sd.n_sweeps_dropped_leading,
                        n_sweeps_dropped_trailing=sd.n_sweeps_dropped_trailing, unwrap_margin_rad=sd.unwrap_margin_rad, unwrap_corrections=sd.unwrap_n_corrections,
                        intra_sweep_status=sd.intra_sweep_status, straddle_status=sd.straddle_status, migration_status=sd.migration_status,
                        noise_status=disp.noise_status, wavelength_eff_m=sd.wavelength_m, bin_range_m=sd.bin_range_m)
            tr = scene.targets[target].trajectory
            if "oscillation" in r:
                o = r["oscillation"]
                _fit_block(o.fit, o.uncertainty, tr, err, unc, cond)
                cond["observation_statement"] = o.conditions.statement
            stmt = ("recovered SFCW displacement (one range bin of the per-sweep profile, explicit unwrap, lambda_eff = c / (f0 + k_g df)) vs the scene's true displacement at the "
                    "sweep reference instants, both mean-removed; the error is reported NEXT TO the derived uncertainty and is never certified: it depends on T_obs, the "
                    "sweep rate (unwrap), the quantizer, the second lines (leakage) and the declared-bin hypotheses; the quasi-static delay R / c (6e-9 rad at 1.5 m) is part of "
                    "it unless at_reflection")
            if isinstance(sd, _sm.SfcwRealDisplacementResult):
                stmt += ("; REAL-record route: the sign is the DECLARATION of the range band, the mirror image adds the DERIVED bounds of uncertainty['mirror_*'] "
                         "(first order; an amplitude bias of up to 2 rho); these bounds cover the real-minus-I/Q mirror contribution ONLY: the error versus truth also contains the "
                         "I/Q route's own terms, not bounded here, and the raw error exceeds the mirror bound in the scaled scenes and in the lab single scene (PB6g-R1). Of those terms, the 'weights' centroid taper scale "
                         "error (first-order df sigma_g^2 s / f_w, reported by the estimator; it cannot be measured from a real record) explains the lab amplitude shortfall; in the scaled scenes the measured "
                         "-2.5e-3 amplitude shortfall of the I/Q twin is NOT explained by the reported taper (-1.6e-5) nor by the delay (6e-9 rad): its cause is NOT identified. "
                         "A premise violation by ANOTHER target is silent")
        elif "sidebands" in r:
            sb = r["sidebands"]
            tr = scene.targets[target].trajectory
            err.update(frequency_hz=sb.f_hz - float(tr.frequency_hz), x_r_m=sb.x_r_m - float(tr.amplitude_m),
                       x_r_rel=(sb.x_r_m - float(tr.amplitude_m)) / float(tr.amplitude_m))
            unc.update(resolution_hz=1.0 / sb.t_obs_s, sigma_line_v_model=sb.sigma_line_v)
            cond.update(t_obs_s=sb.t_obs_s, n=sb.n, significant_orders=sb.significant_orders, status=sb.status)
            stmt = "Jacobi-Anger sideband recovery; no unwrap, DC-immune; x_r is |.|-based, the sign is not identifiable"
            ch = _chain_of(run_)
            if ch is not None and isinstance(tr, _mt.SinusoidalTrajectory):
                # the chain distorts the lines: z_out = a sum_n (-1)^n J_n(beta) H(n f_m) e^{j n (w t + phi)}. The estimator reads beta from the line ratio
                # |L2| / |L1| = |J2 / J1| |H(2 f_m)| / |H(f_m)|, and J2 / J1 = beta / 4 to first order in beta, so beta_hat / beta ~ |H(2 f_m)| / |H(f_m)| (first
                # order in beta; the Bessel nonlinearity adds O(beta^2) x (ratio - 1)); an AC-coupled chain is not excluded (the DC line is not used)
                f_m = float(tr.frequency_hz)
                h0, blocked = _chain_dc(ch)
                h = _ei.chain_transfer_on(ch, np.array([f_m, 2.0 * f_m]))[0]
                unc.update(chain_gain_at_f_m=abs(complex(h[0])), chain_phase_at_f_m_rad=math.atan2(complex(h[0]).imag, complex(h[0]).real),
                           chain_dc_gain=abs(h0), chain_line_ratio_2_to_1=abs(complex(h[1])) / abs(complex(h[0])))
                cond["chain_coupling"] = "AC-COUPLED (H(0) = 0)" if blocked else "DC-COUPLED"
                stmt += ("; the chain distorts the recovered x_r by about chain_line_ratio_2_to_1 - 1 (first order in beta): stated, not corrected"
                         + ("; AC-coupled chain: the DC line is removed (not used by the sidebands)" if blocked else ""))
        else:
            stmt = f"route {d.route}: no truth comparison implemented in evaluate (inspect the results)"
        out[name] = StepEvaluation(name, d.route, MappingProxyType(err), MappingProxyType(unc), MappingProxyType(cond), stmt)
    return RunEvaluation(MappingProxyType(out))


__all__ = ["ExtChainRefusal", "Scenario", "GeneratorSpec", "IFSpec", "OscSweptIFSpec", "OSC_SWEPT_MODES", "ADCSpec", "DSPStep", "ExtendedRun", "RunTruth", "DSPOutput", "StageStatus",
           "SupportEntry", "SUPPORT_MATRIX", "support_matrix", "run", "apply_dsp", "evaluate", "RunEvaluation", "StepEvaluation", "patterned_targets",
           "legacy_stage5_config", "legacy_stage6_config", "laboratory_scenario", "propose_period", "ROUTES", "ROUTE_PARAMETERS", "UNITS", "KINDS", "CONVENTIONS",
           "SCOPE", "VALIDITY_NOTE"]


