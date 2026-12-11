"""FMCW EduSim application adapter (Stage 6 workstream nb_sim, waves 1 and 2). SYNTHETIC.

PURPOSE. One UI-agnostic layer between the accepted fmcwsim engine and the user interfaces: the interactive notebook
notebooks/NB-SIM_fmcw_edusim.ipynb (generator notebooks/build/build_nb_sim.py) and, later, a Windows desktop GUI
(tkinter + matplotlib). Every function returns plain dataclasses holding read-only NumPy arrays with axis labels,
units, reference planes, kinds, an evidence status and the label SYNTHETIC, plus the text of the Stage 6
visualization contract (plan docs/reviews/6.0_stage6_plan.md section 12). Neither ipywidgets nor matplotlib is
imported at module import time; `plot` imports matplotlib lazily and accepts a caller-supplied Figure (GUI).

NO NEW PHYSICS. The adapter only COMPOSES engine calls and READS engine fields; it contains no filter, mixer,
waveform or propagation equation of its own:
  * Stage 1 waveform: waveform.SawtoothFMCW / CWWaveform, inst_frequency, control_voltage, cfg properties;
  * Stages 2-5: transmitter.TxConfig, antenna.AntennaConfig, receiver.ReceiveAntennaConfig, rx_chain, stage3,
    stage4, mixer, mixer_delay, mixer_leakage, stage5.simulate (the Stage 5 real channel at the mixer instants);
  * 6.1 if_filter: design, response (through if_cascade), noise_bandwidth, step_response, settling;
  * Stage 6 contract if_cascade: IFChain, sections, chain_response;
  * 6.2a if_chain: propagate (ONE 6.1 filter, stationary sawtooth or CW scenes, real channel).
The only arithmetic of its own is bookkeeping: reading per-target Stage 5 descriptors into lines (grouping equal
frequencies), multiplying a line amplitude by |H_chain(f)| (the LTI steady state of a sinusoid; DC: H(0) times the
DC value), forming the interval output +- bound for display, the triangle-inequality peak sum_i |H(f_i)| A_i, and
a DISPLAY-ONLY DFT (labelled DISPLAY_FFT_LABEL; never an estimator). Equations and their status:
build_stage6/nb_sim/IMPLEMENTATION_NOTES.md.

EVIDENCE STATUS (field `status` of every Series and `value_status` of every value):
  DETERMINISTIC  a deterministic model value or transfer (no guarantee needed beyond the model);
  CERTIFIED      a bound field of if_chain whose `enclosure_basis` is if_chain.ENCLOSURE_BASIS_CERTIFIED
                 (section 5.1 certified enclosures; floating-point evaluation of the bound formulas is NOT
                 enclosed, as if_chain.validity_note states);
  NOT_CERTIFIED  an if_chain / if_motion bound field with any other basis, or a conditional 6.2b bound;
  ESTIMATED     an if_chain estimate field (roundoff_estimate_v, output_error_estimate_v): no guarantee;
  INDICATOR      a mask or flag (masked, warm_up, reset_memory, record window);
  PARAMETER      a declared parameter (cutoff, tolerance, EXAMPLE scene values);
  DISPLAY_ONLY   the display DFT (resolution 1/T_obs; zero padding adds no resolution; not an estimator);
  BOUND          (wave 2) an exact-arithmetic bound under DERIVED (or ASSUMED) input declarations that its engine
                 does NOT label certified (6.3 cascade / I/Q bounds, bound-derived instants such as a settling
                 time built on the DERIVED Theta_bar tails); NOT CERTIFIED;
  REALIZATION    (wave 2) one seeded pseudo-random realization (6.4b): one draw, not an expected value (seed shown);
  NOT_EVALUATED  (wave 2) a quantity the engine deliberately does not evaluate, with the reason (for example a
                 swept-LO SNR, OQ-5.5-1).

KINDS use the Stage 6 vocabulary (build_stage6/CONTRACTS.md section 3): deterministic_value,
deterministic_transfer, bound, estimate, indicator, parameter, coordinate, representation.

CONVENTIONS. Time s, frequency Hz, voltages V (instantaneous or peak, as stated), phase rad (continuous branch of
6.1), group delay s. Planes: "mixer IF port" = Stage 5 node (voltage across R_IF); "filter output" = open-circuit
output of the ideal 6.1 filter / IF chain (ideal active cascade, no loading, D-3). Noise bandwidth: B_n one-sided
(integral over [0, inf) normalised by max|H|^2), beta_n = 2 B_n two-sided (D-6, R6.0-10). A single real channel
observes |Delta f| only (Stage 5 observed_frequency_hz).

SCOPE OF WAVE 1. Stationary targets, sawtooth FMCW or CW, real channel, no leakage or feedthrough paths, no noise.
Time-domain propagation uses ONE 6.1 filter with unit gain (if_chain.propagate); a multi-section IF chain or a gain
G_v != 1 is shown in the frequency domain only (chain_response) until the 6.3 cascade propagation is integrated.
HISTORICAL (wave 1 only; superseded by WAVE 2 below): hooks for I/Q, noise PSD, SNR meter, anti-alias table, cascade
propagation and moving targets raised NotIntegratedError ("available after integration (wave 2)"); WAVE2_HOOKS listed
the engine calls each one needed. Today WAVE2_HOOKS is empty and every former hook is an instrument.
Every scene value is an EXAMPLE; laboratory radar, filter, amplifier and ADC values are UNKNOWN.

WAVE 2. Step 1 replaced those hooks by engine calls (6.2b-6.5 instruments, ExtendedScene, wave-2 presets). Step 2
wires the full Stage 6 chain: stage6_config(preset) builds a stage6.Stage6Config from a wave-2 preset by engine
constructors only, stage6_simulate(config, t) calls stage6.simulate unchanged and shows the route used for every
output next to stage6_route_table(), every output with its stage6 kind, and the refusals of stage6 (Stage6Refusal,
a ValueError) as refusals. No hook is left (WAVE2_HOOKS and HOOK_FUNCTIONS are empty; NotIntegratedError is kept
for API compatibility). Records: build_stage6/nb_sim/IMPLEMENTATION_NOTES.md.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import antenna as _an
from . import if_cascade as _ca
from . import if_chain as _ic
from . import if_aaf as _aa
from . import if_filter as _f
from . import if_iq as _iqf
from . import if_motion as _mo
from . import if_noise as _nz
from . import if_noise_paths as _nzp
from . import iq as _iqm
from . import mixer as _mx
from . import mixer_delay as _md
from . import mixer_leakage as _ml
from . import mixer_noise as _mn
from . import receiver as _rx
from . import rx_chain as _rc
from . import stage3 as _s3
from . import stage4 as _s4
from . import stage5 as _s5
from . import stage6 as _s6
from . import target as _tg
from . import transmitter as _tx
from . import waveform as _wf

# --------------------------------------------------------------------------------------------------------- constants
LABEL = "SYNTHETIC"
COPYRIGHT_NOTICE = ("\N{COPYRIGHT SIGN} 2026 Diego Sebastian Rojas Godoy.\n"
                    "For inquiries, please contact me at: [diego.rojasg@pucp.edu.pe](mailto:diego.rojasg@pucp.edu.pe)")
WAVE2_NOTE = "available after integration (wave 2)"
DISPLAY_FFT_LABEL = ("display only, resolution 1/T_obs, zero padding adds no resolution, not an estimator "
                     "(Stage 8)")

STATUS_DETERMINISTIC = "DETERMINISTIC"
STATUS_CERTIFIED = "CERTIFIED"
STATUS_NOT_CERTIFIED = "NOT_CERTIFIED"
STATUS_ESTIMATED = "ESTIMATED"
STATUS_INDICATOR = "INDICATOR"
STATUS_PARAMETER = "PARAMETER"
STATUS_DISPLAY_ONLY = "DISPLAY_ONLY"
STATUS_BOUND = "BOUND"                      # wave 2: an engine bound in exact arithmetic under DERIVED (or ASSUMED)
                                            # declarations that its engine does NOT label certified (6.3 section 5)
STATUS_REALIZATION = "REALIZATION"          # wave 2: one seeded sample path (kind realization, seed reported)
STATUS_NOT_EVALUATED = "NOT_EVALUATED"      # wave 2: an engine result whose status is NOT EVALUATED (reason given)
STATUSES = (STATUS_DETERMINISTIC, STATUS_CERTIFIED, STATUS_NOT_CERTIFIED, STATUS_ESTIMATED, STATUS_INDICATOR,
            STATUS_PARAMETER, STATUS_DISPLAY_ONLY, STATUS_BOUND, STATUS_REALIZATION, STATUS_NOT_EVALUATED)

WAVEFORMS = ("sawtooth", "cw")
ANTENNA_LAWS = ("constant_aperture", "constant_gain")
FIELDS = ("auto", "total", "difference")
MAX_TARGETS = 4
MIN_SAMPLES, MAX_SAMPLES = 16, 60001        # memory guard of the adapter (one Stage 5 record ~ 1.6 kB per instant)
MAX_LINES_PER_TARGET = 8                    # more distinct beat values: the beat is not piecewise constant
LINE_REL_TOL = 1.0e-12                      # grouping tolerance of equal frequencies, relative to the waveform f_max
VALUE_REL_TOL = 1.0e-9                      # grouping tolerance of equal DC values, relative to max |value|
PLANE_MIXER = "mixer IF port (Stage 5 node, voltage across R_IF, mixer instants t_s)"
PLANE_FILTER_OUT = "filter output (ideal 6.1 filter / IF chain, open-circuit voltage, same instants t_s)"
PLANE_TX = "VCO / transmitter (Stage 1 waveform: instantaneous frequency and control voltage)"
PLANE_TRANSFER = "transfer from the mixer IF port to the chain output (if_cascade plane 'mixer')"
PLANE_TRANSFER_AMP = ("transfer from the amplifier input (the plane of e_n; HPF excluded) to the chain output "
                      "(if_cascade plane 'amplifier_input')")
TRANSFER_PLANES = MappingProxyType({"mixer": PLANE_TRANSFER, "amplifier_input": PLANE_TRANSFER_AMP})
PASS_LEVEL = 1.0 / math.sqrt(2.0)           # -3 dB display level used only to WORD a factor (passed / attenuated)
# wave 2 (step 1)
WAVEFORMS_X = ("sawtooth", "triangle", "cw", "sfcw")
DELAY_MODELS_X = ("exact", "first_order", "stop_and_hop")
RF_IMPEDANCE_EXAMPLE_OHM = 200.0            # RF port impedance of the declared RF noise: r_out of the EXAMPLE 1:4 stage
PLANE_AMP_IN = "amplifier input (plane of e_n: after the HPF, before G_v; R6.0-15)"
PLANE_CHAIN_OUT = "IF chain output (after the last section; ideal cascade, open circuit, D-3; same instants t_s)"
PLANE_SAMPLER = ("ideal instantaneous sampler at the chain output (EXAMPLE f_s; quantization and ADC effects are "
                 "Stage 7)")
PLANE_EQUIV_INPUT = ("equivalent IF-node input (R6.1A-06 (a), mixer IF port plane; not an end-to-end respiratory "
                     "target simulation)")

UNITS = MappingProxyType({
    "t_s": "s", "f_hz": "Hz", "voltage": "V", "phase_rad": "rad", "group_delay_s": "s", "mag_db": "dB re 1",
    "control_voltage_v": "V", "step": "1 (output / input step height)", "amplitude_v": "V (peak)",
    "dc_value_v": "V (instantaneous DC value, signed)", "bound_v": "V", "estimate_v": "V", "mask": "1",
    "B_n_one_sided_hz": "Hz", "beta_n_two_sided_hz": "Hz", "display_amplitude_v": "V (peak, display DFT)",
})
KINDS = MappingProxyType({
    "Series.x": "coordinate", "Series.y": "per series (Series.kind)", "values": "per value (value_kinds)",
    "Line": "deterministic_value", "SumBand": "deterministic_value",
})
CONVENTIONS = MappingProxyType({
    "composition": "engine calls only (listed in engine_calls); no equation is duplicated in the adapter",
    "status": "DETERMINISTIC / CERTIFIED (if_chain enclosure_basis certified) / NOT_CERTIFIED / ESTIMATED / "
              "INDICATOR / PARAMETER / DISPLAY_ONLY / BOUND (an exact-arithmetic bound under DERIVED or ASSUMED "
              "input declarations that its engine does not label certified; NOT CERTIFIED) / REALIZATION (one "
              "seeded pseudo-random realization, seed reported; not an expected value) / NOT_EVALUATED (a quantity "
              "the engine deliberately does not evaluate, reason given)",
    "noise_bandwidth": "B_n one-sided = int_0^inf |H|^2 df / max|H|^2; beta_n = 2 B_n two-sided (D-6, R6.0-10)",
    "phase": "6.1 continuous branch (never reduced modulo 2 pi); plus pi for a negative chain gain",
    "real_channel": "a single real channel observes |Delta f| only (Stage 5 observed_frequency_hz)",
    "masks": "masked stays masked (NaN); warm_up and reset_memory are indicators and mask nothing",
    "planes": "mixer IF port -> [ideal 6.1 filter or IF chain] -> filter output (open circuit, no loading, D-3)",
    "label": "SYNTHETIC: every value comes from the stated model and EXAMPLE parameters; nothing is measured",
})
SCOPE = ("UI-agnostic adapter, wave 2 steps 1 and 2. Wave-1 instruments: stationary targets, sawtooth FMCW or CW, real "
         "channel, no leakage, no noise; time-domain propagation through ONE 6.1 filter with unit gain "
         "(if_chain.propagate). Wave-2 instruments (engine increments 6.2b-6.5, composed only): moving targets / "
         "triangle / SFCW (6.2b propagate_extended, one filter), CW-respiration equivalent IF-node input (6.2b) and its "
         "cascade propagation (6.3 propagate_chain), I/Q branches and image ratio (6.3), DC-block transient and LPF vs "
         "LPF + HPF respiration distortion (6.3), noise PSD and variance (6.4a), one seeded observable realization and "
         "the filtered SNR meter (6.4b), anti-alias table, f_b,max, fold fraction and the ideal-sampler aliasing demo "
         "(6.5). Wave 2 step 2: the full Stage 6 chain (stage6.simulate, 6.6) as the stage6_simulate instrument "
         "(route table, every output with its kind, refusals propagated as refusals).")
VALIDITY_NOTE = ("SYNTHETIC. Scene and filter values are EXAMPLES (laboratory values UNKNOWN). CERTIFIED means: the "
                 "if_chain bound field is built from section 5.1 certified enclosures under the stated hypotheses; "
                 "floating-point evaluation of the bound formulas is not enclosed (if_chain validity_note). BOUND "
                 "means: an exact-arithmetic bound under DERIVED (or ASSUMED) declarations that its engine does not "
                 "label certified (NOT CERTIFIED). A bound "
                 "is never the size of the quantity it bounds. Estimates carry no guarantee. A display DFT is not an "
                 "estimator. Nothing here is a measurement or a physical validation.")

# EXAMPLE front end shared by every scene (values of NB-C2 Part 2; not laboratory hardware, which is UNKNOWN)
FRONT_END_EXAMPLE = MappingProxyType({
    "tx": "TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)",
    "tx_antenna": "AntennaConfig(directivity_dbi=20.0, efficiency=0.8)",
    "A_in_v": "0.3 V (transmit chain input amplitude)",
    "rx_antenna": "ReceiveAntennaConfig(gain=10.0, f_ref_hz=scene f0, law=scene antenna_law)",
    "rx_chain": "ReceiverChainConfig(50 ohm; LNA 20 dB, cable -3 dB, 1:4 transformer r_out 200 ohm, phase stage pi/3)",
    "mixer": "MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5) (g = 0.5)",
    "leakage": "none (LeakageConfig()); no noise block",
    "status": "EXAMPLE, ASSUMED; laboratory values UNKNOWN",
})

# wave 2 step 2: no hook remains (the last one, stage6_simulate, is the stage6_simulate instrument)
WAVE2_HOOKS = MappingProxyType({})
# former hooks integrated in wave 2 (steps 1 and 2): hook name -> (engine module, increment, adapter function)
INTEGRATED_HOOKS = MappingProxyType({
    "moving_target_view": ("fmcwsim.if_motion", "6.2b", "moving_target_view, respiration_view"),
    "cascade_propagation": ("fmcwsim.if_iq", "6.3", "cascade_propagation, dc_block_view, respiration_distortion"),
    "iq_view": ("fmcwsim.if_iq", "6.3", "iq_view, image_ratio_view"),
    "noise_psd": ("fmcwsim.if_noise", "6.4a", "noise_psd"),
    "snr_meter": ("fmcwsim.if_noise_paths", "6.4b", "observable_view, snr_meter"),
    "aaf_table": ("fmcwsim.if_aaf", "6.5", "aaf_table, aliasing_demo_view"),
    "stage6_simulate": ("fmcwsim.stage6", "6.6", "stage6_simulate, stage6_config, stage6_route_table"),
})


class NotIntegratedError(NotImplementedError):
    """Raised by the wave-2 hooks: the instrument needs an engine module that is not yet integrated."""


# ------------------------------------------------------------------------------------------------- small helpers
def _ro(a, dtype=None):
    """Read-only copy of an array (dtype preserved unless given)."""
    arr = np.array(a, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


def _ro_map(d):
    return MappingProxyType(dict(d))


def _real(name, x, lo=None, hi=None, lo_open=False, allow_zero=True):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if lo is not None and (v < lo or (lo_open and v == lo)):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo}, got {v!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{name} must be <= {hi}, got {v!r}")
    if not allow_zero and v == 0.0:
        raise ValueError(f"{name} must be non-zero")
    return v


# ------------------------------------------------------------------------------------------------- result types
@dataclass(frozen=True)
class Panel:
    """One axes of an instrument figure: title, axis labels and units, scales ('linear' | 'log'), optional x_range
    (x_min, x_max) for display."""
    title: str
    x_label: str
    x_unit: str
    y_label: str
    y_unit: str
    x_scale: str = "linear"
    y_scale: str = "linear"
    x_range: object = None


@dataclass(frozen=True, eq=False)
class Series:
    """One plotted quantity (read-only arrays). style: 'line' | 'band' (y_lower, y_upper) | 'stem' | 'mask' (boolean
    y, shaded where True) | 'vline' (x positions) | 'hline' (y[0]) | 'span' (x[0] .. x[1]) | 'marker'.
    kind: Stage 6 vocabulary; status: evidence status (STATUSES); plane: reference plane of y. SYNTHETIC."""
    name: str
    x: np.ndarray
    y: np.ndarray
    x_unit: str
    y_unit: str
    kind: str
    status: str
    plane: str
    panel: int = 0
    style: str = "line"
    y_lower: object = None
    y_upper: object = None
    note: str = ""
    color: str = ""
    width: float = 0.0
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class InstrumentResult:
    """Result of one virtual instrument. `values`: name -> scalar (or tuple of Line / SumBand); `value_units`,
    `value_kinds`, `value_status` per value name. `contract`: the Stage 6 visualization contract items (question,
    prediction, axes, meaning, comparison, interpretation, limitations, justified, not_justified,
    conceptual_question). `engine_calls`: the engine functions composed; `engine_result`: the engine object (e.g. the
    if_chain FilteredIF) for advanced use. SYNTHETIC."""
    instrument: str
    title: str
    panels: tuple
    series: tuple
    values: MappingProxyType
    value_units: MappingProxyType
    value_kinds: MappingProxyType
    value_status: MappingProxyType
    reference_planes: MappingProxyType
    contract: MappingProxyType
    assumptions: tuple
    engine_calls: tuple
    validity_note: str
    engine_result: object = None
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    scope: str = SCOPE
    label: str = LABEL


@dataclass(frozen=True)
class Line:
    """One difference-region line of target `target` (1-based) in the analytic line spectrum (NOT an FFT).
    Tone (is_dc False): frequency_hz = |Delta f| (real channel), input_min_v / input_max_v = range of the tone peak
    amplitude |target_difference_envelope_v| over the line's instants, output = |H_chain(f)| x input (peak).
    DC (is_dc True): frequency_hz = 0, input = range of the signed DC value target_difference_v, output =
    Re H_chain(0) x input (H(0) is real). dwell_fraction = share of the record's instants on this line.
    Kind deterministic_value (steady state of the LTI chain), status DETERMINISTIC. SYNTHETIC."""
    target: int
    frequency_hz: float
    is_dc: bool
    input_min_v: float
    input_max_v: float
    h_abs: float
    mag_db: float
    phase_rad: float
    group_delay_s: float
    output_min_v: float
    output_max_v: float
    n_instants: int
    dwell_fraction: float
    kind: str = "deterministic_value"
    status: str = STATUS_DETERMINISTIC
    label: str = LABEL


@dataclass(frozen=True)
class SumBand:
    """Sum region (frequency f_TX + f_echo, near 2 f0) of target `target`. f_low_hz / f_high_hz: range of Stage 5
    target_sum_frequency_hz; amplitude_max_v: max of target_sum_amplitude_v (peak). is_line: True when the range is
    one frequency (f_high - f_low <= LINE_REL_TOL x f_max, e.g. CW: 2 f0): the sum region is then a LINE and
    |H_chain(f)| x amplitude is its exact LTI steady state; otherwise (sawtooth) it is a CHIRP, not a line, and
    |H_chain| at the two band edges is only a steady-state factor there. In neither case is it a bound on the
    time-domain sum residual (that bound is if_chain residual_bound_v / total_deviation_bound_v). SYNTHETIC."""
    target: int
    f_low_hz: float
    f_high_hz: float
    amplitude_max_v: float
    h_abs_low: float
    h_abs_high: float
    mag_db_low: float
    mag_db_high: float
    is_line: bool = False
    kind: str = "deterministic_value"
    status: str = STATUS_DETERMINISTIC
    label: str = LABEL


# ------------------------------------------------------------------------------------------------------- scenes
@dataclass(frozen=True)
class Scene:
    """EXAMPLE radar scene for the instruments (all values EXAMPLE; laboratory values UNKNOWN). SYNTHETIC.

    waveform 'sawtooth' (f0_hz start frequency, bandwidth_hz B > 0, chirp_s T_c > 0, idle_s T_idle >= 0,
    k_v_hz_per_v VCO sensitivity) or 'cw' (f0_hz only; bandwidth_hz, chirp_s, idle_s must stay 0). c_m_per_s:
    propagation speed (educationally scaled scenes use 1000 m/s). targets: 1..MAX_TARGETS STATIONARY point targets
    (range_m > 0, reflection Gamma with |Gamma| <= 1); moving targets are wave 2 (6.2b). rx_delay_s, lo_delay_s:
    receiver and LO path delays (>= 0). Record: n_samples instants t_start_s + k t_step_s (MIN_SAMPLES ...
    MAX_SAMPLES). antenna_law: receive-antenna law. output_tolerance_v: the if_chain output tolerance eps_y (V)."""
    name: str
    waveform: str
    f0_hz: float
    bandwidth_hz: float = 0.0
    chirp_s: float = 0.0
    idle_s: float = 0.0
    k_v_hz_per_v: float = 1.0e3
    c_m_per_s: float = _tg.C0
    targets: tuple = ((1.0, 1.0),)
    rx_delay_s: float = 0.0
    lo_delay_s: float = 0.0
    t_start_s: float = 0.0
    t_step_s: float = 1.0e-6
    n_samples: int = 2001
    antenna_law: str = "constant_aperture"
    output_tolerance_v: float = 1.0e-3
    note: str = ""
    label: str = LABEL

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Scene.name must be a non-empty string")
        if self.waveform not in WAVEFORMS:
            raise ValueError(f"Scene.waveform must be one of {WAVEFORMS}, got {self.waveform!r} (triangle and SFCW: "
                             "use an ExtendedScene: wave 2 instruments, increment 6.2b)")
        _real("f0_hz", self.f0_hz, 0.0, lo_open=True)
        if self.waveform == "sawtooth":
            _real("bandwidth_hz", self.bandwidth_hz, 0.0, lo_open=True)
            _real("chirp_s", self.chirp_s, 0.0, lo_open=True)
            _real("idle_s", self.idle_s, 0.0)
            _real("k_v_hz_per_v", self.k_v_hz_per_v, 0.0, lo_open=True)
        else:
            for k in ("bandwidth_hz", "chirp_s", "idle_s"):
                if _real(k, getattr(self, k)) != 0.0:
                    raise ValueError(f"Scene.{k} is not used by a CW scene and must be 0 (it would be ignored)")
        _real("c_m_per_s", self.c_m_per_s, 0.0, lo_open=True)
        if not isinstance(self.targets, tuple) or not 1 <= len(self.targets) <= MAX_TARGETS:
            raise ValueError(f"Scene.targets must be a tuple of 1..{MAX_TARGETS} (range_m, reflection) pairs")
        norm = []
        for i, tgt in enumerate(self.targets):
            if not isinstance(tgt, tuple) or len(tgt) != 2:
                raise ValueError(f"Scene.targets[{i}] must be a (range_m, reflection) pair (stationary target; moving "
                                 "targets: ExtendedScene, wave 2 instruments, increment 6.2b)")
            r = _real(f"targets[{i}].range_m", tgt[0], 0.0, lo_open=True)
            g = tgt[1]
            if isinstance(g, bool) or not isinstance(g, (int, float, complex, np.number)):
                raise ValueError(f"targets[{i}].reflection must be a real or complex number")
            if not (math.isfinite(complex(g).real) and math.isfinite(complex(g).imag)) or abs(complex(g)) > 1.0:
                raise ValueError(f"targets[{i}].reflection must be finite with |Gamma| <= 1, got {g!r}")
            norm.append((r, g if isinstance(g, complex) else float(g)))
        object.__setattr__(self, "targets", tuple(norm))
        _real("rx_delay_s", self.rx_delay_s, 0.0)
        _real("lo_delay_s", self.lo_delay_s, 0.0)
        _real("t_start_s", self.t_start_s)
        _real("t_step_s", self.t_step_s, 0.0, lo_open=True)
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, (int, np.integer)):
            raise ValueError("Scene.n_samples must be an integer")
        if not MIN_SAMPLES <= int(self.n_samples) <= MAX_SAMPLES:
            raise ValueError(f"Scene.n_samples must be in [{MIN_SAMPLES}, {MAX_SAMPLES}] (adapter memory guard), got "
                             f"{self.n_samples}")
        if self.antenna_law not in ANTENNA_LAWS:
            raise ValueError(f"Scene.antenna_law must be one of {ANTENNA_LAWS}")
        _real("output_tolerance_v", self.output_tolerance_v, 0.0, lo_open=True)
        if not isinstance(self.note, str):
            raise ValueError("Scene.note must be a string")

    @property
    def t_stop_s(self):
        return float(self.t_start_s) + float(self.t_step_s) * (int(self.n_samples) - 1)

    @property
    def record_s(self):
        return float(self.t_step_s) * (int(self.n_samples) - 1)


def make_waveform(scene: Scene):
    """The engine Stage 1 waveform of the scene (waveform.SawtoothFMCW or waveform.CWWaveform; an ExtendedScene:
    make_waveform_x)."""
    if isinstance(scene, ExtendedScene):
        return make_waveform_x(scene)
    _check_scene(scene)
    if scene.waveform == "cw":
        return _wf.CWWaveform(scene.f0_hz)
    return _wf.SawtoothFMCW(scene.f0_hz, scene.bandwidth_hz, scene.chirp_s, T_idle=scene.idle_s,
                            K_v=scene.k_v_hz_per_v)


def stage5_config(scene: Scene) -> _s5.Stage5Config:
    """Stage 5 configuration of the scene: the Stage 1 waveform and the EXAMPLE front end FRONT_END_EXAMPLE
    (real channel, no leakage, no noise). Engine constructors only."""
    w = make_waveform(scene)
    txc = _tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
    ant = _an.AntennaConfig(20.0, 0.8)
    chain = _rc.ReceiverChainConfig(50.0, (_rc.RxStage.from_db("LNA", 20.0), _rc.RxStage.from_db("cable", -3.0),
                                           _rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                           _rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
    targets = tuple(_s3.TargetSpec(r, 0.0, g) for r, g in scene.targets)
    s3c = _s3.Stage3Config(w, txc, ant, 0.3, targets, c=scene.c_m_per_s,
                           phase_model=None if scene.waveform == "cw" else "vco")
    rxa = _rx.ReceiveAntennaConfig(10.0, scene.f0_hz, scene.antenna_law)
    cfg4 = _s4.Stage4Config(stage3=s3c, antenna=rxa, chain=chain, noise=None)
    mixer = _mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
    return _s5.Stage5Config(cfg4, mixer, None, _md.DelayConfig(scene.rx_delay_s, scene.lo_delay_s),
                            _ml.LeakageConfig())


def time_axis(scene: Scene) -> np.ndarray:
    """Mixer instants t_s = t_start_s + k t_step_s, k = 0 .. n_samples - 1 (s, read-only). Scene or ExtendedScene."""
    if not isinstance(scene, ExtendedScene):
        _check_scene(scene)
    return _ro(float(scene.t_start_s) + float(scene.t_step_s) * np.arange(int(scene.n_samples), dtype=np.float64))


@dataclass(frozen=True, eq=False)
class SceneRun:
    """A scene evaluated by the engine: `stage5` is the unchanged stage5.simulate result at `t_s`. SYNTHETIC."""
    scene: Scene
    t_s: np.ndarray
    stage5: object
    engine_calls: tuple = ("fmcwsim.stage5.simulate",)
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL


def simulate(scene: Scene) -> SceneRun:
    """Run Stage 5 (stage5.simulate) for the scene (Scene or ExtendedScene) at time_axis(scene). Engine refusals
    propagate unchanged."""
    t = time_axis(scene)
    cfg = stage5_config_x(scene) if isinstance(scene, ExtendedScene) else stage5_config(scene)
    r5 = _s5.simulate(cfg, np.array(t))
    return SceneRun(scene=scene, t_s=t, stage5=r5)


def _check_scene(scene):
    if not isinstance(scene, Scene):
        raise ValueError(f"expected an edusim.Scene, got {type(scene).__name__}")


def _check_run(run):
    if not isinstance(run, SceneRun):
        raise ValueError(f"expected an edusim.SceneRun (edusim.simulate(scene)), got {type(run).__name__}")


def _check_run_w1(run, who):
    """A run of a wave-1 Scene (the wave-1 oscilloscope and line spectrum); an ExtendedScene run is refused with the
    wave-2 instrument to use."""
    _check_run(run)
    if not isinstance(run.scene, Scene):
        raise ValueError(f"{who}: a run of an ExtendedScene belongs to the wave-2 instruments (moving_target_view, "
                         f"iq_view, noise_psd, observable_view, snr_meter, aaf_table)")


# ------------------------------------------------------------------------------------------- filters and chains
@dataclass(frozen=True)
class FilterSpec:
    """Parameters of one 6.1 design (if_filter.design validates them when design() is called). EXAMPLE values."""
    family: str
    order: int
    fc_hz: float
    kind: str = "lowpass"
    ripple_db: object = None
    bessel_norm: str = "mag"

    def design(self):
        return _f.design(self.family, self.order, self.fc_hz, kind=self.kind, ripple_db=self.ripple_db,
                         bessel_norm=self.bessel_norm)


def design_filter(family, order, fc_hz, kind="lowpass", ripple_db=None, bessel_norm="mag"):
    """if_filter.design, unchanged (its refusals propagate)."""
    return _f.design(family, order, fc_hz, kind=kind, ripple_db=ripple_db, bessel_norm=bessel_norm)


def make_chain(lpf=None, hpf=None, gain_v=1.0, post=(), name="", e_n_v_per_sqrt_hz=0.0):
    """if_cascade.IFChain, unchanged (topology mixer -> [HPF] -> G_v (input-referred one-sided e_n) -> [LPF] -> post,
    R6.0-15)."""
    return _ca.IFChain(hpf=hpf, gain_v=gain_v, lpf=lpf, post=tuple(post), e_n_v_per_sqrt_hz=e_n_v_per_sqrt_hz,
                       name=name)


def _as_chain(chain):
    """An IFChain, or a bare 6.1 AnalogFilter wrapped as IFChain(lpf=f) / IFChain(hpf=f) (CONTRACTS section 2)."""
    if isinstance(chain, _ca.IFChain):
        return chain
    if isinstance(chain, _f.AnalogFilter):
        return _ca.IFChain(lpf=chain) if chain.kind == "lowpass" else _ca.IFChain(hpf=chain)
    raise ValueError(f"expected an if_cascade.IFChain or an if_filter.AnalogFilter, got {type(chain).__name__}")


def filter_label(filt) -> str:
    """Short text description of a 6.1 design (family, order, kind, f_c, ripple)."""
    rip = f", ripple {filt.ripple_db:g} dB" if filt.ripple_db is not None else ""
    return f"{filt.family}-{filt.order} {filt.kind} f_c = {filt.fc_hz:g} Hz{rip}"


def chain_label(chain) -> str:
    ch = _as_chain(chain)
    parts = [f"{n}: {filter_label(s)}" for n, s in _ca.sections(ch, "mixer")]
    return "; ".join(parts + [f"G_v = {float(ch.gain_v):g}"])


# ----------------------------------------------------------------------------------------------------- presets
@dataclass(frozen=True)
class Preset:
    """A named EXAMPLE scenario: scene (Scene for the wave-1 instruments, ExtendedScene or None for wave 2) + IF chain
    parameters (FilterSpec for lpf / hpf / post sections, gain_v, amplifier e_n), optional lpf_q (Q-branch low-pass
    of an I/Q scene; None: same chain), respiration (RespirationSpec), options (instrument defaults, e.g. fs_hz,
    r_max_m, seed) and instruments (the instruments this preset serves; empty: the wave-1 INSTRUMENTS). SYNTHETIC;
    laboratory values UNKNOWN."""
    name: str
    title: str
    description: str
    scene: object
    lpf: object = None
    hpf: object = None
    gain_v: float = 1.0
    label: str = LABEL
    post: tuple = ()
    e_n_v_per_sqrt_hz: float = 0.0
    lpf_q: object = None
    respiration: object = None
    options: MappingProxyType = MappingProxyType({})
    instruments: tuple = ()

    def chain(self):
        return make_chain(lpf=None if self.lpf is None else self.lpf.design(),
                          hpf=None if self.hpf is None else self.hpf.design(), gain_v=self.gain_v,
                          post=tuple(x.design() for x in self.post), name=self.name,
                          e_n_v_per_sqrt_hz=self.e_n_v_per_sqrt_hz)

    def chain_q(self):
        """Q-branch chain of an I/Q preset: the same chain with lpf_q in place of lpf (None: chain())."""
        if self.lpf_q is None:
            return self.chain()
        return dataclasses.replace(self, lpf=self.lpf_q, lpf_q=None).chain()

    def chain_lpf_only(self):
        """The chain without its HPF (LPF vs LPF + HPF comparisons)."""
        return dataclasses.replace(self, hpf=None).chain()

    def applicable(self):
        return tuple(self.instruments) if self.instruments else INSTRUMENTS


_SCALED_NOTE = ("EDUCATIONALLY SCALED (audio-range carrier, c = 1000 m/s) so that every IF region, including the sum "
                "term, is resolved and filtered; same structure as a radar, NOT a physical radar configuration")


def _preset_scaled_single():
    sc = Scene("scaled sawtooth, single target", "sawtooth", 1.0e3, 4.0e3, 10e-3, 2.25e-3, 1.0e3, 1000.0,
               ((0.8, 1.0),), 0.25e-3, 0.1e-3, 27.5e-3, 2.5e-7, 20001, "constant_aperture", 1.0e-3, _SCALED_NOTE)
    return Preset("scaled_sawtooth_single_target", "Scaled sawtooth, one target at 0.8 m",
                  "waveform.example_scaled('sawtooth') (1 -> 5 kHz in 10 ms, idle 2.25 ms), one target 0.8 m, "
                  "tau_rx 0.25 ms, tau_lo 0.1 ms; beat 700 Hz; Butterworth-4 LPF 1.5 kHz (EXAMPLE); record 5 ms "
                  "inside one ramp", sc, FilterSpec("butterworth", 4, 1500.0))


def _preset_near_far():
    sc = Scene("scaled sawtooth, near and far targets", "sawtooth", 1.0e3, 4.0e3, 10e-3, 2.25e-3, 1.0e3, 1000.0,
               ((0.5, 1.0), (2.0, 1.0)), 0.25e-3, 0.1e-3, 28.8e-3, 3.0e-7, 18990, "constant_aperture", 5.0e-3,
               _SCALED_NOTE)
    return Preset("two_targets_near_far_vs_cutoff", "Scaled sawtooth, near (0.5 m) and far (2.0 m) target vs cutoff",
                  "same waveform; targets 0.5 m (beat 460 Hz) and 2.0 m (beat 1660 Hz); Butterworth-4 LPF 1 kHz "
                  "(EXAMPLE): the near beat passes, the far beat is attenuated; record 5.7 ms inside one ramp",
                  sc, FilterSpec("butterworth", 4, 1000.0))


def _preset_lab_like():
    cfg = _wf.example_lab_like()
    sc = Scene("lab-like sawtooth EXAMPLE", "sawtooth", cfg.f0, cfg.B, cfg.Tc, cfg.T_idle, cfg.K_v, _tg.C0,
               ((1.0, 1.0), (3.0, -0.6)), 0.0, 0.0, 5.0e-3, 1.0e-6, 10001, "constant_aperture", 5.0e-2,
               "EXAMPLE values of waveform.example_lab_like (2.1475 GHz, 505 MHz, 20 ms); NOT verified laboratory "
               "specifications; the laboratory radar, filter and ADC values are UNKNOWN")
    return Preset("lab_like_sawtooth_EXAMPLE", "Lab-like sawtooth (EXAMPLE values; laboratory values UNKNOWN)",
                  "waveform.example_lab_like() (2.1475 -> 2.6525 GHz in 20 ms), targets 1.0 m and 3.0 m (Gamma "
                  "-0.6), c = 299 792 458 m/s, no path delays; Butterworth-4 LPF 1 kHz (EXAMPLE; the laboratory IF "
                  "filter is UNKNOWN); the sum term (about 4.5-5.1 GHz) is not resolved on this grid and is BOUNDED, "
                  "not sampled", sc, FilterSpec("butterworth", 4, 1000.0))


def _preset_cw():
    sc = Scene("scaled CW, stationary target", "cw", 1.0e3, 0.0, 0.0, 0.0, 1.0e3, 1000.0, ((0.9, 1.0),),
               0.25e-3, 0.1e-3, 0.0, 1.5e-6, 20001, "constant_aperture", 2.0e-3, _SCALED_NOTE)
    return Preset("cw_stationary_target", "Scaled CW (1 kHz), one stationary target at 0.9 m",
                  "waveform.example_cw_scaled() (1 kHz), one target 0.9 m, tau_rx 0.25 ms, tau_lo 0.1 ms: the "
                  "difference term is DC, the sum term is at 2 kHz; Butterworth-4 LPF 250 Hz (EXAMPLE); record 30 ms",
                  sc, FilterSpec("butterworth", 4, 250.0))


_PRESET_FACTORIES = {
    "scaled_sawtooth_single_target": _preset_scaled_single,
    "two_targets_near_far_vs_cutoff": _preset_near_far,
    "lab_like_sawtooth_EXAMPLE": _preset_lab_like,
    "cw_stationary_target": _preset_cw,
}
PRESET_NAMES = tuple(_PRESET_FACTORIES)


def preset(name: str) -> Preset:
    """The named EXAMPLE preset (PRESET_NAMES of wave 1 or WAVE2_PRESET_NAMES)."""
    if name in _PRESET_FACTORIES:
        return _PRESET_FACTORIES[name]()
    if name in _PRESET_FACTORIES_X:
        return _PRESET_FACTORIES_X[name]()
    raise ValueError(f"unknown preset {name!r}; available: {PRESET_NAMES + WAVE2_PRESET_NAMES}")


def presets() -> tuple:
    return tuple(preset(n) for n in PRESET_NAMES)


# ------------------------------------------------------------------------------------------- result construction
def _result(instrument, title, panels, series, values, contract, assumptions, engine_calls, validity_note,
            planes, engine_result=None):
    """Assemble an InstrumentResult; `values` is {name: (value, unit, kind, status)}."""
    for s in series:
        if s.status not in STATUSES:
            raise RuntimeError(f"internal: unknown status {s.status!r}")
    return InstrumentResult(
        instrument=instrument, title=title, panels=tuple(panels), series=tuple(series),
        values=_ro_map({k: v[0] for k, v in values.items()}), value_units=_ro_map({k: v[1] for k, v in values.items()}),
        value_kinds=_ro_map({k: v[2] for k, v in values.items()}),
        value_status=_ro_map({k: v[3] for k, v in values.items()}), reference_planes=_ro_map(planes),
        contract=_ro_map(contract), assumptions=tuple(assumptions), engine_calls=tuple(engine_calls),
        validity_note=validity_note, engine_result=engine_result)


def _contract(question, prediction, axes, meaning, comparison, interpretation, limitations, justified, not_justified,
              conceptual_question):
    return {"question": question, "prediction": prediction, "axes": axes, "meaning": meaning,
            "comparison": comparison, "interpretation": interpretation, "limitations": limitations,
            "justified": justified, "not_justified": not_justified, "conceptual_question": conceptual_question}


# ----------------------------------------------------------------------------------- instrument 1: VCO / waveform
def vco_view(scene: Scene, *, t_start_s=None, duration_s=None, n_points=4001) -> InstrumentResult:
    """Stage 1 waveform view: instantaneous frequency f(t) (Hz) and, for the sawtooth, the VCO control voltage
    v(t) (V) from waveform.inst_frequency / control_voltage. Default window: the two repetitions that start at the
    repetition containing the scene record (sawtooth) or the scene record (CW). The scene record is an indicator."""
    _check_scene(scene)
    w = make_waveform(scene)
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)) or not 2 <= int(n_points) <= 200001:
        raise ValueError("n_points must be an integer in [2, 200001]")
    saw = scene.waveform == "sawtooth"
    if t_start_s is None:
        t0 = math.floor(scene.t_start_s / w.T_rep) * w.T_rep if saw else float(scene.t_start_s)
    else:
        t0 = _real("t_start_s", t_start_s)
    if duration_s is None:
        dur = 2.0 * w.T_rep if saw else max(scene.record_s, float(scene.t_step_s))
    else:
        dur = _real("duration_s", duration_s, 0.0, lo_open=True)
    t = np.linspace(t0, t0 + dur, int(n_points))
    f = w.inst_frequency(t)
    rec = (t >= scene.t_start_s) & (t <= scene.t_stop_s)
    series = [Series("f(t) instantaneous frequency", _ro(t), _ro(f), "s", "Hz", "deterministic_value",
                     STATUS_DETERMINISTIC, PLANE_TX, 0),
              Series("scene record window", _ro(t), _ro(rec), "s", "1", "indicator", STATUS_INDICATOR, PLANE_TX, 0,
                     "mask")]
    panels = [Panel("Instantaneous frequency (Stage 1)", "t", "s", "f", "Hz")]
    values = {"f_min_hz": (float(w.f_min), "Hz", "parameter", STATUS_PARAMETER),
              "f_max_hz": (float(w.f_max), "Hz", "parameter", STATUS_PARAMETER),
              "bandwidth_hz": (float(w.bandwidth), "Hz", "parameter", STATUS_PARAMETER),
              "T_rep_s": (float(w.T_rep), "s", "parameter", STATUS_PARAMETER)}
    calls = ["fmcwsim.waveform." + type(w).__name__, "fmcwsim.waveform.Waveform.inst_frequency"]
    if saw:
        v = w.control_voltage(t)
        series.append(Series("v(t) VCO control voltage", _ro(t), _ro(v), "s", "V", "deterministic_value",
                             STATUS_DETERMINISTIC, PLANE_TX, 1))
        panels.append(Panel("VCO control voltage (Stage 1)", "t", "s", "v", "V"))
        cfg = w.cfg
        values.update({"chirp_s": (float(cfg.Tc), "s", "parameter", STATUS_PARAMETER),
                       "idle_s": (float(cfg.T_idle), "s", "parameter", STATUS_PARAMETER),
                       "slope_hz_per_s": (float(cfg.slope), "Hz/s", "deterministic_value", STATUS_DETERMINISTIC),
                       "K_v_hz_per_v": (float(cfg.K_v), "Hz/V", "parameter", STATUS_PARAMETER),
                       "V_pp_v": (float(cfg.V_pp), "V", "deterministic_value", STATUS_DETERMINISTIC)})
        calls.append("fmcwsim.waveform.LinearFMWaveform.control_voltage")
        pred = (f"f rises linearly from f0 = {cfg.f0:g} Hz to f0 + B = {cfg.f_max:g} Hz in T_c = {cfg.Tc:g} s "
                f"(slope S = B/T_c = {cfg.slope:g} Hz/s), stays at f0 for T_idle = {cfg.T_idle:g} s and repeats every "
                f"T_rep = {cfg.T_rep:g} s; v(t) = (f(t) - f0)/K_v ramps from 0 to V_pp = {cfg.V_pp:g} V (linear VCO)")
    else:
        pred = f"CW: f(t) = f0 = {w.f_min:g} Hz at every instant; no ramp, no repetition (T_rep = inf), no control ramp"
    contract = _contract(
        "What frequency does the VCO transmit at each instant, and which part of it does the scene record cover?",
        pred,
        "x: time t (s, TX-referenced waveform time); y: instantaneous frequency f (Hz) [panel 1: control voltage v "
        "(V)]; plane: " + PLANE_TX,
        "f(t) is the derivative of the transmitted phase divided by 2 pi (Stage 1 definition), not a spectrum",
        "the plotted ramp end points and slope equal the configured f0, f0 + B and S (values table)",
        "the beat frequency of a stationary target is S times the differential delay inside a ramp (Stage 5); at a "
        "reset the frequency jumps and the beat is in transition",
        "ideal linear VCO, instantaneous reset (no settling), no phase noise (Stage 1 assumptions); EXAMPLE values; "
        "the shaded record window is the set of MIXER instants t: the TX frequencies mixed there are those at the "
        "delayed instants t - tau_lo (LO copy) and t - tau_rx - 2R/c (echo copy), not the shaded TX frequencies",
        "the waveform timing that every later stage uses",
        "anything about the laboratory VCO linearity, reset time or phase noise (UNKNOWN)",
        "Which beat frequency would a target at twice the range produce, and why does the idle time matter?")
    return _result("vco_view", "VCO / waveform view (Stage 1)", panels, series, values, contract,
                   ("ideal linear VCO and instantaneous reset (Stage 1 model)", scene.note or "EXAMPLE scene"),
                   calls, VALIDITY_NOTE, {"y": PLANE_TX})


# ----------------------------------------------------------------------------- analytic lines (shared by 2 and 3)
def _group(vals, tol):
    """Indices of `vals` (1-D) grouped into runs of the sorted values whose consecutive gaps are <= tol."""
    order = np.argsort(vals, kind="stable")
    sv = vals[order]
    cuts = np.flatnonzero(np.diff(sv) > tol) + 1
    return [order[g] for g in np.split(np.arange(sv.size), cuts)] if sv.size else []


def _lines(run, chain):
    """Analytic difference-region lines and sum-region bands of every target (see Line, SumBand), from the Stage 5
    per-target descriptors and if_cascade.chain_response (plane 'mixer')."""
    ch = _as_chain(chain)
    r5 = run.stage5
    tg = r5.signal.targets
    fo = np.atleast_2d(np.asarray(tg.observed_frequency_hz, dtype=float))
    env = np.atleast_2d(np.asarray(tg.target_difference_envelope_v))
    tdv = np.atleast_2d(np.asarray(tg.target_difference_v, dtype=float))
    itr = np.atleast_2d(np.asarray(tg.in_transition, dtype=bool))
    isdc = np.atleast_2d(np.asarray(tg.difference_is_dc, dtype=bool))
    sf = np.atleast_2d(np.asarray(tg.target_sum_frequency_hz, dtype=float))
    sa = np.atleast_2d(np.asarray(tg.target_sum_amplitude_v, dtype=float))
    unc = np.asarray(r5.uncertain, dtype=bool)
    n = fo.shape[1]
    tol_f = LINE_REL_TOL * float(make_waveform(run.scene).f_max)
    raw, notes = [], []
    for i in range(fo.shape[0]):
        ok = np.isfinite(fo[i]) & np.isfinite(env[i]) & np.isfinite(tdv[i]) & ~itr[i] & ~unc
        notes.append((i + 1, float(np.mean(itr[i])), float(np.mean(~ok))))
        if not np.any(ok):
            continue
        cnt = 0
        dc_idx = np.flatnonzero(ok & isdc[i])
        if dc_idx.size:
            v = tdv[i][dc_idx]
            for g in _group(v, VALUE_REL_TOL * (float(np.max(np.abs(v))) + np.finfo(float).tiny)):
                raw.append((i + 1, 0.0, True, float(np.min(v[g])), float(np.max(v[g])), int(g.size)))
                cnt += 1
        tone_idx = np.flatnonzero(ok & ~isdc[i])
        if tone_idx.size:
            fv = fo[i][tone_idx]
            av = np.abs(env[i][tone_idx])
            for g in _group(fv, tol_f):
                if float(np.max(fv[g]) - np.min(fv[g])) > tol_f:
                    raise ValueError(f"line_spectrum: target {i + 1} has a beat that sweeps from "
                                     f"{float(np.min(fv[g])):.9g} to {float(np.max(fv[g])):.9g} Hz in small steps "
                                     f"(spread above LINE_REL_TOL x f_max = {tol_f:.3g} Hz): a chirp, not a line; an "
                                     f"analytic line spectrum is not defined (moving targets: moving_target_view, 6.2b, wave 2)")
                raw.append((i + 1, float(np.mean(fv[g])), False, float(np.min(av[g])), float(np.max(av[g])),
                            int(g.size)))
                cnt += 1
        if cnt > MAX_LINES_PER_TARGET:
            raise ValueError(f"line_spectrum: target {i + 1} has {cnt} distinct beat values on the record (more than "
                             f"{MAX_LINES_PER_TARGET}): the beat is not piecewise constant here, so an analytic line "
                             "spectrum is not defined; shorten the record or keep it inside one ramp")
    lines = []
    if raw:
        cr = _ca.chain_response(ch, np.array([r[1] for r in raw]), "mixer")
        for k, (tgt, fq, dc, lo, hi, cnt) in enumerate(raw):
            h = complex(cr.h[k])
            if dc:
                g = h.real
                o1, o2 = sorted((g * lo, g * hi))
            else:
                o1, o2 = abs(h) * lo, abs(h) * hi
            lines.append(Line(tgt, fq, dc, lo, hi, abs(h), float(cr.mag_db[k]), float(cr.phase_rad[k]),
                              float(cr.group_delay_s[k]), o1, o2, cnt, cnt / n))
    bands = []
    for i in range(sf.shape[0]):
        ok = np.isfinite(sf[i]) & np.isfinite(sa[i]) & ~unc
        if not np.any(ok):
            continue
        flo, fhi = float(np.min(sf[i][ok])), float(np.max(sf[i][ok]))
        cr = _ca.chain_response(ch, np.array([flo, fhi]), "mixer")
        bands.append(SumBand(i + 1, flo, fhi, float(np.max(sa[i][ok])), float(abs(cr.h[0])), float(abs(cr.h[1])),
                             float(cr.mag_db[0]), float(cr.mag_db[1]), bool(fhi - flo <= tol_f)))
    return tuple(lines), tuple(bands), tuple(notes)


# ------------------------------------------------------------------------------- instrument 2: IF oscilloscope
def _bound_status(y, field):
    basis = y.enclosure_basis.get(field)
    if basis == _ic.ENCLOSURE_BASIS_CERTIFIED:
        return STATUS_CERTIFIED
    if field == "memory_horizon_s" and basis == _ic.ENCLOSURE_BASIS_NONE:
        return STATUS_DETERMINISTIC
    return STATUS_NOT_CERTIFIED


def _pass_word(h_low, h_high):
    """Wording of a steady-state factor from the COMPUTED |H| values (PASS_LEVEL = -3 dB; wording only)."""
    lo, hi = min(h_low, h_high), max(h_low, h_high)
    if lo >= PASS_LEVEL:
        return "passed (|H| >= -3 dB)"
    if hi < PASS_LEVEL:
        return "attenuated (|H| < -3 dB)"
    return "partly attenuated (|H| crosses -3 dB inside the band)"


_OSC_RESERVED = frozenset({"field", "initial_state", "output_tolerance_v", "residual_tolerance_v"})


def if_oscilloscope(run: SceneRun, chain, *, field="auto", initial_state="rest",
                    engine_options=None) -> InstrumentResult:
    """IF oscilloscope: the Stage 5 IF voltage at the mixer port and the filtered IF of if_chain.propagate (ONE 6.1
    filter, unit gain), with the CERTIFIED band output_v +- output_error_bound_v (and, for field 'difference',
    output_v +- total_deviation_bound_v, which also bounds the sum / fundamental-region residual), the ESTIMATED
    error fields, and the masks (masked, warm_up, reset_memory). field: 'auto' ('total' when Stage 5 resolved the sum
    term, otherwise 'difference'), 'total' or 'difference'. With 'difference' the residual is REPORTED, never refused
    (residual_tolerance_v = math.inf, residual_refusal_disabled). The output tolerance is scene.output_tolerance_v.
    engine_options: further keyword arguments passed UNCHANGED to if_chain.propagate (e.g. x0, x0_bound_v and
    provenance for initial_state 'explicit', transition_policy); the keys set by the adapter (field, initial_state,
    output_tolerance_v, residual_tolerance_v) are refused there. Engine refusals propagate unchanged."""
    _check_run_w1(run, "if_oscilloscope")
    opts = {} if engine_options is None else dict(engine_options)
    clash = sorted(_OSC_RESERVED & set(opts))
    if clash:
        raise ValueError(f"if_oscilloscope: engine_options may not set {clash} (set by the adapter / its arguments)")
    ch = _as_chain(chain)
    secs = _ca.sections(ch, "mixer")
    if len(secs) != 1 or float(ch.gain_v) != 1.0:
        raise ValueError(f"if_oscilloscope: wave 1 propagates ONE 6.1 filter with unit gain (if_chain.propagate); "
                         f"this chain has {len(secs)} filter section(s) and gain_v = {float(ch.gain_v):g}. The time-"
                         f"domain response of a multi-section chain or of a chain with gain is the 6.3 cascade "
                         f"propagation (wave 2): cascade_propagation (respiration equivalent input), iq_view (I/Q "
                         f"scene), dc_block_view (step); no block derives the declared input bounds of a multi-"
                         f"section chain for a Stage 5 REAL channel. Its steady-state transfer is shown by bode() "
                         f"and line_spectrum().")
    if field not in FIELDS:
        raise ValueError(f"field must be one of {FIELDS}, got {field!r}")
    sec_name, filt = secs[0]
    r5 = run.stage5
    fld = ("total" if r5.total_output_evaluated else "difference") if field == "auto" else field
    if fld == "total" and not r5.total_output_evaluated:
        raise ValueError("if_oscilloscope: field 'total' needs the Stage 5 total_v, which Stage 5 did not evaluate on "
                         "this grid (the instants do not resolve the sum term); use field 'difference': the sum and "
                         "fundamental regions are then BOUNDED (total_deviation_bound_v), not sampled")
    kw = {"residual_tolerance_v": math.inf} if fld == "difference" else {}
    y = _ic.propagate(filt, r5, field=fld, initial_state=initial_state,
                      output_tolerance_v=float(run.scene.output_tolerance_v), **kw, **opts)
    lines, bands, _notes = _lines(run, ch)
    t = run.t_s
    u = r5.total_v if fld == "total" else r5.difference_v
    out = np.asarray(y.output_v)
    oeb = np.asarray(y.output_error_bound_v)
    tdb = np.asarray(y.total_deviation_bound_v)
    st_oeb, st_tdb = _bound_status(y, "output_error_bound_v"), _bound_status(y, "total_deviation_bound_v")
    p_in = PLANE_MIXER
    p_out = PLANE_FILTER_OUT
    series = [
        Series(f"Stage 5 {('total_v' if fld == 'total' else 'difference_v')} (filter input)", t, _ro(u), "s", "V",
               "deterministic_value", STATUS_DETERMINISTIC, p_in, 0, color="0.55"),
        Series("filtered IF output_v", t, _ro(out), "s", "V", "deterministic_value", STATUS_DETERMINISTIC, p_out, 0,
               color="tab:blue"),
        Series("output_v +- output_error_bound_v", t, _ro(out), "s", "V", "bound", st_oeb, p_out, 0, "band",
               _ro(out - oeb), _ro(out + oeb), "if_chain bound (numerical, method P)", "tab:green"),
    ]
    if fld == "difference":
        series.append(Series("output_v +- total_deviation_bound_v (incl. sum/fundamental residual)", t, _ro(out), "s",
                             "V", "bound", st_tdb, p_out, 0, "band", _ro(out - tdb), _ro(out + tdb),
                             "deviation from the response to the full v_IF", "tab:olive"))
    series += [
        Series("warm_up (start-up memory may exceed eps_y)", t, _ro(y.warm_up), "s", "1", "indicator",
               STATUS_INDICATOR, p_out, 0, "mask", color="tab:orange"),
        Series("reset_memory", t, _ro(y.reset_memory), "s", "1", "indicator", STATUS_INDICATOR, p_out, 0, "mask",
               color="tab:purple"),
        Series("masked (output NaN)", t, _ro(y.masked), "s", "1", "indicator", STATUS_INDICATOR, p_out, 0, "mask",
               color="tab:red"),
        Series("output_error_bound_v", t, _ro(oeb), "s", "V", "bound", st_oeb, p_out, 1, color="tab:green"),
        Series("output_error_estimate_v", t, _ro(y.output_error_estimate_v), "s", "V", "estimate",
               STATUS_ESTIMATED, p_out, 1, color="tab:orange"),
        Series("roundoff_estimate_v", t, _ro(y.roundoff_estimate_v), "s", "V", "estimate", STATUS_ESTIMATED, p_out,
               1, color="tab:brown"),
        Series("output tolerance eps_y", _ro([t[0], t[-1]]), _ro([run.scene.output_tolerance_v] * 2), "s", "V",
               "parameter", STATUS_PARAMETER, p_out, 1, "hline", color="k"),
    ]
    if fld == "difference":
        series.append(Series("total_deviation_bound_v", t, _ro(tdb), "s", "V", "bound", st_tdb, p_out, 1,
                             color="tab:olive"))
    panels = [Panel("IF oscilloscope: mixer port and filter output", "t", "s", "voltage", "V"),
              Panel(f"Bounds ({st_oeb}) and estimates ({STATUS_ESTIMATED})", "t", "s", "|error|", "V", y_scale="log")]
    masked = np.asarray(y.masked)
    warm = np.asarray(y.warm_up)
    valid = ~masked & ~warm
    obs_peak = float(np.max(np.abs(out[valid]))) if np.any(valid) else None
    tones = [ln for ln in lines if not ln.is_dc]
    diff_peak = float(sum(ln.output_max_v for ln in tones) + sum(max(abs(ln.output_min_v), abs(ln.output_max_v))
                                                                  for ln in lines if ln.is_dc))
    # field 'total' also propagates the sum region (Rnb_sim-01): a sum LINE (CW, one frequency) has the exact LTI
    # steady state |H(f)| A_sum and enters the triangle-inequality sum; a sum CHIRP (sawtooth) has no steady state,
    # so its edge factor max|H(edges)| x A_max is reported separately (a wording aid, not a bound, not added)
    sum_lines = [b for b in bands if b.is_line] if fld == "total" else []
    sum_chirps = [b for b in bands if not b.is_line] if fld == "total" else []
    sum_line_peak = float(sum(b.h_abs_low * b.amplitude_max_v for b in sum_lines))
    pred_peak = diff_peak + sum_line_peak
    chirp_factor = tuple((b.target, max(b.h_abs_low, b.h_abs_high) * b.amplitude_max_v) for b in sum_chirps)
    res_max = {k: float(np.max(v)) for k, v in y.residual_bound_v.items()}
    st_res = _bound_status(y, "residual_bound_v")
    res_value = (_ro_map(res_max) if res_max else
                 "not applicable (field total: the sum region is propagated, not bounded)")
    values = {
        "field": (fld, "", "parameter", STATUS_PARAMETER),
        "filter": (f"{sec_name}: {filter_label(filt)}", "", "parameter", STATUS_PARAMETER),
        "initial_state_mode": (y.initial_state_mode, "", "parameter", STATUS_PARAMETER),
        "output_tolerance_v": (float(run.scene.output_tolerance_v), "V", "parameter", STATUS_PARAMETER),
        "max_output_error_bound_v": (float(np.max(oeb)), "V", "bound", st_oeb),
        "max_total_deviation_bound_v": (float(np.max(tdb)), "V", "bound", st_tdb),
        "memory_horizon_s": (float(y.memory_horizon_s), "s", "bound", _bound_status(y, "memory_horizon_s")),
        "residual_bound_max_v": (res_value, "V", "bound", st_res),
        "residual_refusal_disabled": (bool(y.residual_refusal_disabled), "", "indicator", STATUS_INDICATOR),
        "max_output_error_estimate_v": (float(np.max(y.output_error_estimate_v)), "V", "estimate",
                                        STATUS_ESTIMATED),
        "max_roundoff_estimate_v": (float(np.max(y.roundoff_estimate_v)), "V", "estimate", STATUS_ESTIMATED),
        "warm_up_fraction": (float(np.mean(y.warm_up)), "1", "indicator", STATUS_INDICATOR),
        "n_masked": (int(np.sum(y.masked)), "1", "indicator", STATUS_INDICATOR),
        "n_reset_memory": (int(np.sum(y.reset_memory)), "1", "indicator", STATUS_INDICATOR),
        "predicted_steady_state_peak_v": (pred_peak, "V", "deterministic_value", STATUS_DETERMINISTIC),
        "predicted_difference_lines_peak_v": (diff_peak, "V", "deterministic_value", STATUS_DETERMINISTIC),
        "predicted_sum_lines_peak_v": (sum_line_peak, "V", "deterministic_value", STATUS_DETERMINISTIC),
        "sum_chirp_edge_factor_v": (chirp_factor, "V", "indicator", STATUS_INDICATOR),
        "observed_peak_outside_warm_up_v": (obs_peak, "V", "deterministic_value", STATUS_DETERMINISTIC),
        "lines": (lines, "", "deterministic_value", STATUS_DETERMINISTIC),
        "sum_bands": (bands, "", "deterministic_value", STATUS_DETERMINISTIC),
    }
    pl = "; ".join(f"target {ln.target}: {'DC ' + format(ln.input_max_v, '.4g') + ' V' if ln.is_dc else format(ln.frequency_hz, '.6g') + ' Hz, A = ' + format(ln.input_max_v, '.4g') + ' V'}"
                   f" -> |H| = {ln.h_abs:.4g} -> {ln.output_max_v:.4g} V" for ln in lines) or "no line"
    def _sb(b):
        if b.is_line:
            return (f"target {b.target}: sum LINE at {b.f_low_hz:.6g} Hz, A = {b.amplitude_max_v:.4g} V -> |H| = "
                    f"{b.h_abs_low:.4g} -> {b.h_abs_low * b.amplitude_max_v:.4g} V, {_pass_word(b.h_abs_low, b.h_abs_low)}")
        return (f"target {b.target}: sum CHIRP {b.f_low_hz:.6g}-{b.f_high_hz:.6g} Hz (not a line), A_max = "
                f"{b.amplitude_max_v:.4g} V, |H| at the edges {b.h_abs_low:.3g} .. {b.h_abs_high:.3g}, "
                f"{_pass_word(b.h_abs_low, b.h_abs_high)}")
    sb = "; ".join(_sb(b) for b in bands) or "none"
    if fld == "total":
        sum_role = ("field 'total' propagates the sum region too: "
                    + ("its line(s) are included in the prediction" if sum_lines else "no sum line")
                    + ("; sum chirp edge factor max|H(edges)| x A_max = "
                       + ", ".join(f"target {k}: {v:.4g} V" for k, v in chirp_factor)
                       + " (steady-state factor, not a bound; NOT included in the prediction: a chirp has no steady "
                         "state)" if sum_chirps else ""))
    else:
        sum_role = ("field 'difference': the sum / fundamental regions are not propagated; they are BOUNDED by "
                    "total_deviation_bound_v (olive band)")
    if obs_peak is not None:
        obs_txt = format(obs_peak, ".4g") + " V"
    elif bool(np.all(masked)):
        obs_txt = "n/a: every instant of the record is masked"
    else:
        obs_txt = (f"n/a: warm_up covers every unmasked instant of the record (warm_up fraction "
                   f"{float(np.mean(warm)):.3f}, record {run.scene.record_s:.4g} s, memory horizon "
                   f"{float(y.memory_horizon_s):.4g} s): the start-up response of a REST start never falls below "
                   f"eps_y on this record, so no steady-state comparison is possible; lengthen the record or move f_c")
    contract = _contract(
        "What does the IF filter output look like for this scene, and how well is it known?",
        f"steady state from the analytic lines (stated before the run): {pl}; sum region: {sb}. Upper bound of the "
        f"steady-state peak (sum of the steady-state line amplitudes; equal to the peak for one line) = "
        f"{pred_peak:.4g} V ({sum_role}). A REST start has a start-up transient (warm_up) of about the memory "
        f"horizon.",
        "x: mixer time t (s, Stage 5 instants); y: voltage (V, instantaneous). Input plane: " + p_in + ". Output "
        "plane: " + p_out + ". Panel 2: bounds and estimates (V, log scale).",
        f"instantaneous voltages (not envelopes, not RMS); the band is the set of values allowed by the bound "
        f"[{st_oeb}]; shaded: indicators (warm_up, reset_memory, masked)",
        f"observed max |output_v| outside warm_up and masks = {obs_txt} vs the predicted upper bound of the "
        f"steady-state peak {pred_peak:.4g} V (field '{fld}'); max output_error_bound_v = {float(np.max(oeb)):.3g} V "
        f"[{st_oeb}]",
        f"after warm_up the output follows the beat lines scaled by |H| and phase-shifted (and, for field 'total', the "
        f"sum region as stated); inside warm_up the REST start-up response dominates; the band [{st_oeb}] shows how "
        f"far the propagated value may be from the exact response",
        "ideal LTI filter (no loading, no saturation); REST start (D-9) unless stated; wave 1: one filter, unit gain, "
        "real channel, stationary targets; the bound is conservative and is NOT the size of the error; estimates "
        "carry no guarantee; EXAMPLE values",
        "the filtered IF of this EXAMPLE scene and the stated bounds",
        "any statement about the laboratory IF filter or a measured IF waveform; any SNR (no noise is included)",
        "Why does the far target's beat reach the output later and weaker than the near one?")
    return _result("if_oscilloscope", "IF oscilloscope (Stage 5 IF and filtered IF, 6.2a)", panels, series, values,
                   contract, ("REST start with warm_up indicator (D-9)" if initial_state == "rest" else
                              f"initial state {initial_state!r}", run.scene.note or "EXAMPLE scene",
                              "front end: " + FRONT_END_EXAMPLE["status"]),
                   ("fmcwsim.stage5.simulate", "fmcwsim.if_cascade.sections", "fmcwsim.if_chain.propagate",
                    "fmcwsim.if_cascade.chain_response"),
                   VALIDITY_NOTE + " if_chain: " + y.validity_note,
                   {"input": p_in, "output": p_out, "if_chain_input": _ic.REFERENCE_PLANES["input"],
                    "if_chain_output": _ic.REFERENCE_PLANES["output"]}, engine_result=y)


# ---------------------------------------------------------------------------- instrument 3: analytic line spectrum
def line_spectrum(run: SceneRun, chain) -> InstrumentResult:
    """Analytic line spectrum of the IF (NOT an FFT): per target, the difference-region lines (beat |Delta f| and
    peak amplitude, or the DC value) read from the Stage 5 per-target descriptors at the instants that are neither
    in transition nor masked, before the chain and after it (|H_chain(f)| x amplitude; DC: H(0) x value), plus the
    sum-region chirp band of each target with |H_chain| at its edges. Works for any IFChain (steady state)."""
    _check_run_w1(run, "line_spectrum")
    ch = _as_chain(chain)
    lines, bands, notes = _lines(run, ch)
    if not lines:
        raise ValueError("line_spectrum: no instant of the record is outside the transition intervals and the masks; "
                         "no line can be read")
    fl = np.array([ln.frequency_hz for ln in lines])
    ain = np.array([ln.input_max_v if not ln.is_dc else max(abs(ln.input_min_v), abs(ln.input_max_v))
                    for ln in lines])
    aout = np.array([ln.output_max_v if not ln.is_dc else max(abs(ln.output_min_v), abs(ln.output_max_v))
                     for ln in lines])
    series = [Series("input lines (mixer port; peak amplitude, |DC value| at 0 Hz)", _ro(fl), _ro(ain), "Hz", "V",
                     "deterministic_value", STATUS_DETERMINISTIC, PLANE_MIXER, 0, "stem", color="0.45", width=6.0),
              Series("output lines (|H_chain(f)| x input)", _ro(fl), _ro(aout), "Hz", "V", "deterministic_value",
                     STATUS_DETERMINISTIC, PLANE_FILTER_OUT, 0, "stem", color="tab:blue")]
    fmax_line = float(np.max(fl)) if fl.size else 0.0
    secs = _ca.sections(ch, "mixer")
    fcs = [s.fc_hz for _n, s in secs]
    lo = min([x for x in list(fl[fl > 0]) + fcs] or [1.0]) / 20.0
    hi = max([x for x in list(fl) + fcs] or [1.0]) * 20.0
    for b in bands:
        hi = max(hi, b.f_high_hz * 2.0)
    fgrid = np.geomspace(lo, hi, 1201)
    cr = _ca.chain_response(ch, fgrid, "mixer")
    series.append(Series("|H_chain(f)| (dB)", _ro(fgrid), _ro(cr.mag_db), "Hz", "dB re 1", "deterministic_transfer",
                         STATUS_DETERMINISTIC, PLANE_TRANSFER, 1, color="tab:blue"))
    tl = fl > 0
    if np.any(tl):
        series.append(Series("beat lines", _ro(fl[tl]), _ro([ln.mag_db for ln in lines if ln.frequency_hz > 0]),
                             "Hz", "dB re 1", "deterministic_transfer", STATUS_DETERMINISTIC, PLANE_TRANSFER, 1,
                             "marker", color="tab:red"))
    for b in bands:
        what = "a line (one frequency)" if b.is_line else "chirp, not a line"
        series.append(Series(f"sum region, target {b.target} ({what})", _ro([b.f_low_hz, b.f_high_hz]),
                             _ro([b.mag_db_low, b.mag_db_high]), "Hz", "dB re 1", "deterministic_transfer",
                             STATUS_DETERMINISTIC, PLANE_TRANSFER, 1, "span", color="tab:orange"))
    for _n, s in secs:
        series.append(Series(f"f_c {_n}", _ro([s.fc_hz]), _ro([0.0]), "Hz", "dB re 1", "parameter",
                             STATUS_PARAMETER, PLANE_TRANSFER, 1, "vline", color="k"))
    xmax = 1.25 * max([fmax_line] + fcs + [1.0])
    panels = [Panel("Analytic line spectrum (model values, NOT an FFT)", "f", "Hz", "amplitude", "V",
                    x_range=(-0.03 * xmax, xmax)),
              Panel("Chain transfer at the lines (log f; DC not shown)", "f", "Hz", "|H_chain|", "dB re 1",
                    x_scale="log")]
    values = {"lines": (lines, "", "deterministic_value", STATUS_DETERMINISTIC),
              "sum_bands": (bands, "", "deterministic_value", STATUS_DETERMINISTIC),
              "chain": (chain_label(ch), "", "parameter", STATUS_PARAMETER),
              "transition_fraction_per_target": (tuple((n[0], n[1]) for n in notes), "1", "indicator",
                                                 STATUS_INDICATOR),
              "excluded_fraction_per_target": (tuple((n[0], n[2]) for n in notes), "1", "indicator",
                                               STATUS_INDICATOR),
              "max_line_frequency_hz": (fmax_line, "Hz", "deterministic_value", STATUS_DETERMINISTIC)}
    txt = "; ".join(f"target {ln.target}: {'DC' if ln.is_dc else format(ln.frequency_hz, '.6g') + ' Hz'} "
                    f"{ln.mag_db:.2f} dB" for ln in lines)
    contract = _contract(
        "At which frequencies does each target appear at the IF, and how much of each line survives the chain?",
        "each stationary target gives one beat line at |Delta f| = S D_i inside a ramp (DC for CW or when both "
        "instants are in the idle), of peak amplitude g V_i; after the chain the amplitude is |H_chain(f)| times it "
        "and the phase shifts by Phi(f); the sum term sits near 2 f0 (a chirp for a sawtooth, one line for CW), "
        "scaled by |H| there: " + ("; ".join(f"target {b.target} {_pass_word(b.h_abs_low, b.h_abs_high)}"
                                            for b in bands) or "no sum region"),
        "x: frequency f (Hz); y: peak amplitude (V) at the mixer port and at the filter output; panel 2: |H_chain| "
        "(dB) on a log frequency axis (DC not shown); plane: " + PLANE_TRANSFER,
        "line height = peak amplitude of a steady sinusoid (or |DC value|); this is a model spectrum, not a "
        "measurement and not the output of an FFT",
        "per line: " + txt,
        "lines above the cutoff lose amplitude (far targets); a DC line passes a low-pass with H(0) and is blocked "
        "by a high-pass; the sum region is far above the beat lines",
        "steady state only (no transients; see the oscilloscope); instants in transition (beat sweeping near B) are "
        "excluded and their fraction is reported; |H| at the sum-band edges is not a bound on the time-domain "
        "residual; single real channel (|Delta f| only); EXAMPLE values",
        "relative attenuation of each target's beat by this EXAMPLE chain",
        "a detection or range estimate (Stage 8); laboratory filter performance (UNKNOWN)",
        "How would the far line change if the cutoff were doubled, and what would that cost in noise (wave 2)?")
    return _result("line_spectrum", "Analytic IF line spectrum (model, not an FFT)", panels, series, values, contract,
                   (run.scene.note or "EXAMPLE scene", "lines from Stage 5 per-target descriptors at instants outside "
                    "transitions and masks; frequencies equal within LINE_REL_TOL x f_max are one line"),
                   ("fmcwsim.stage5.simulate", "fmcwsim.if_cascade.chain_response"), VALIDITY_NOTE,
                   {"input": PLANE_MIXER, "output": PLANE_FILTER_OUT, "transfer": PLANE_TRANSFER})


def display_spectrum(t_s, v_v, *, window="hann", n_fft=None, plane="", name="signal",
                     f_max_hz=None) -> InstrumentResult:
    """DISPLAY-ONLY one-sided DFT magnitude of uniformly sampled finite values (DISPLAY_FFT_LABEL): peak-amplitude
    scaling 2|X_k| / sum(w) (k > 0; |X_0| / sum(w) at DC), window 'hann' or 'rect', optional zero padding n_fft >= N
    (adds interpolated bins, NO resolution). Resolution 1/T_obs, T_obs = N dt. f_max_hz: display range only (bins
    above it are not returned). Never an estimator (Stage 8)."""
    t = np.asarray(t_s, dtype=float)
    v = np.asarray(v_v, dtype=float)
    if t.ndim != 1 or v.shape != t.shape or t.size < 8:
        raise ValueError("display_spectrum: t_s and v_v must be 1-D arrays of the same length >= 8")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(v))):
        raise ValueError("display_spectrum: masked or non-finite values; masked stays masked (no interpolation): pass "
                         "a contiguous unmasked run")
    dt = np.diff(t)
    d = float(np.mean(dt))
    if not d > 0.0 or float(np.max(np.abs(dt - d))) > 1e-6 * d:
        raise ValueError("display_spectrum: the instants are not uniformly spaced (a DFT needs a uniform grid)")
    if window not in ("hann", "rect"):
        raise ValueError("window must be 'hann' or 'rect'")
    n = t.size
    if n_fft is not None and (isinstance(n_fft, bool) or not isinstance(n_fft, (int, np.integer))):
        raise ValueError(f"n_fft must be an integer (or None), got {n_fft!r}")
    nf = n if n_fft is None else int(n_fft)
    if nf < n:
        raise ValueError("n_fft must be >= the number of samples (truncation is not offered)")
    # periodic (DFT-even) Hann window 0.5 - 0.5 cos(2 pi k / N): a bin-centred tone reads its peak amplitude exactly
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n) if window == "hann" else np.ones(n)
    X = np.fft.rfft(v * w, nf)
    amp = np.abs(X) / float(np.sum(w))
    amp[1:] *= 2.0
    if nf % 2 == 0:
        amp[-1] /= 2.0
    f = np.fft.rfftfreq(nf, d)
    if f_max_hz is not None:
        keep = f <= _real("f_max_hz", f_max_hz, 0.0, lo_open=True)
        f, amp = f[keep], amp[keep]
    t_obs = n * d
    series = [Series(f"display DFT of {name} ({DISPLAY_FFT_LABEL})", _ro(f), _ro(amp), "Hz", "V",
                     "representation", STATUS_DISPLAY_ONLY, plane, 0, color="tab:purple")]
    values = {"resolution_hz": (1.0 / t_obs, "Hz", "parameter", STATUS_DISPLAY_ONLY),
              "bin_spacing_hz": (1.0 / (nf * d), "Hz", "parameter", STATUS_DISPLAY_ONLY),
              "zero_padding_factor": (nf / n, "1", "parameter", STATUS_DISPLAY_ONLY),
              "window": (window, "", "parameter", STATUS_DISPLAY_ONLY),
              "T_obs_s": (t_obs, "s", "parameter", STATUS_DISPLAY_ONLY),
              "display_label": (DISPLAY_FFT_LABEL, "", "parameter", STATUS_DISPLAY_ONLY)}
    contract = _contract(
        "What does a DFT of this finite record look like (display only)?",
        "peaks near the analytic lines, broadened to about 1/T_obs; a Hann window lowers the side lobes and widens "
        "the main lobe; zero padding interpolates bins but adds no resolution",
        "x: frequency (Hz); y: display peak amplitude (V); plane: " + (plane or "as stated by the caller"),
        DISPLAY_FFT_LABEL, "compare with the analytic line spectrum (the model values)",
        "the display is a picture of a finite record, not a measurement of the lines",
        DISPLAY_FFT_LABEL + "; scalloping and leakage depend on the window and on the bin alignment",
        "a visual cross-check of where the lines are", "any frequency, amplitude or range ESTIMATE (Stage 8)",
        "Why does doubling n_fft not separate two lines closer than 1/T_obs?")
    return _result("display_spectrum", "Display DFT (" + DISPLAY_FFT_LABEL + ")",
                   [Panel("Display DFT (" + DISPLAY_FFT_LABEL + ")", "f", "Hz", "display amplitude", "V")], series,
                   values, contract, (DISPLAY_FFT_LABEL,), ("numpy.fft.rfft (display only)",), VALIDITY_NOTE,
                   {"y": plane or "caller"})


def oscilloscope_display_spectrum(osc: InstrumentResult, *, which="output", window="hann", n_fft=None,
                                  f_max_hz=None):
    """display_spectrum of the oscilloscope output_v on the LAST contiguous run of instants that are neither masked
    nor in warm_up, or of its input (the Stage 5 IF at the mixer port) on the last contiguous run of finite values
    (warm_up concerns the filter output only). Masked stays masked; nothing is interpolated. DISPLAY ONLY."""
    if not isinstance(osc, InstrumentResult) or osc.instrument != "if_oscilloscope":
        raise ValueError("expected an if_oscilloscope InstrumentResult")
    y = osc.engine_result
    ok = ~np.asarray(y.masked) & ~np.asarray(y.warm_up)
    if which == "output":
        v = np.asarray(y.output_v)
    elif which == "input":
        v = np.asarray(osc.series[0].y)
        ok = np.isfinite(v)
    else:
        raise ValueError("which must be 'output' or 'input'")
    idx = np.flatnonzero(ok)
    if idx.size < 8:
        raise ValueError("oscilloscope_display_spectrum: fewer than 8 instants outside warm_up and the masks; use a "
                         "longer record")
    brk = np.flatnonzero(np.diff(idx) > 1)
    start = idx[brk[-1] + 1] if brk.size else idx[0]
    sel = np.arange(start, idx[-1] + 1)
    plane = PLANE_FILTER_OUT if which == "output" else PLANE_MIXER
    what = "output outside warm_up" if which == "output" else "input (Stage 5 IF)"
    return display_spectrum(np.asarray(y.t_s)[sel], v[sel], window=window, n_fft=n_fft, plane=plane,
                            name=f"oscilloscope {what}", f_max_hz=f_max_hz)


# ------------------------------------------------------------------------------------ instrument 4: Bode / delay
def bode(chain, *, f_hz=None, f_min_hz=None, f_max_hz=None, n_points=801, plane="mixer", run=None) -> InstrumentResult:
    """Bode instrument: |H_chain| (dB), continuous phase (rad) and group delay (s) of if_cascade.chain_response at
    `plane`, and per 6.1 section the noise bandwidth of if_filter.noise_bandwidth: B_n one-sided and beta_n = 2 B_n
    two-sided (infinite with a reason for a standalone high-pass). The chain B_n is reported only when the plane
    holds exactly one low-pass section (the gain cancels in the max|H|^2 normalization); the cascade B_n is 6.4a
    (wave 2). Optional `run`: its analytic beat lines are marked."""
    ch = _as_chain(chain)
    if plane not in TRANSFER_PLANES:
        raise ValueError(f"plane must be one of {tuple(TRANSFER_PLANES)}, got {plane!r}")
    p_tr = TRANSFER_PLANES[plane]
    secs = _ca.sections(ch, plane)
    if f_hz is not None:
        f = np.asarray(f_hz, dtype=float)
        if f.ndim != 1 or f.size < 2:
            raise ValueError("f_hz must be a 1-D array of at least 2 frequencies")
    else:
        if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)) or not 2 <= n_points <= 100001:
            raise ValueError("n_points must be an integer in [2, 100001]")
        fcs = [s.fc_hz for _n, s in secs] or [1.0e3]
        lo = min(fcs) / 100.0 if f_min_hz is None else _real("f_min_hz", f_min_hz, 0.0, lo_open=True)
        hi = max(fcs) * 100.0 if f_max_hz is None else _real("f_max_hz", f_max_hz, 0.0, lo_open=True)
        if not hi > lo:
            raise ValueError("f_max_hz must be > f_min_hz")
        f = np.geomspace(lo, hi, int(n_points))
    r = _ca.chain_response(ch, f, plane)
    series = [Series("|H_chain| (dB)", _ro(r.frequencies_hz), _ro(r.mag_db), "Hz", "dB re 1",
                     "deterministic_transfer", STATUS_DETERMINISTIC, p_tr, 0, color="tab:blue"),
              Series("phase Phi (rad, continuous branch)", _ro(r.frequencies_hz), _ro(r.phase_rad), "Hz", "rad",
                     "deterministic_transfer", STATUS_DETERMINISTIC, p_tr, 1, color="tab:blue"),
              Series("group delay tau_g = -dPhi/domega", _ro(r.frequencies_hz), _ro(r.group_delay_s), "Hz", "s",
                     "deterministic_transfer", STATUS_DETERMINISTIC, p_tr, 2, color="tab:blue")]
    values = {"plane": (plane, "", "parameter", STATUS_PARAMETER),
              "chain": (chain_label(ch), "", "parameter", STATUS_PARAMETER),
              "gain_v": (float(ch.gain_v), "1", "parameter", STATUS_PARAMETER)}
    nb_conv = None
    for name, s in secs:
        nb = _f.noise_bandwidth(s)
        nb_conv = nb.convention
        values[f"{name}.fc_hz"] = (float(s.fc_hz), "Hz", "parameter", STATUS_PARAMETER)
        values[f"{name}.B_n_one_sided_hz"] = (float(nb.one_sided_hz), "Hz", "deterministic_value",
                                              STATUS_DETERMINISTIC)
        values[f"{name}.beta_n_two_sided_hz"] = (float(nb.two_sided_hz), "Hz", "deterministic_value",
                                                 STATUS_DETERMINISTIC)
        values[f"{name}.B_n_reason"] = (nb.reason, "", "parameter", STATUS_PARAMETER)
        for p in range(3):
            series.append(Series(f"f_c {name}", _ro([s.fc_hz]), _ro([0.0]), "Hz", "", "parameter", STATUS_PARAMETER,
                                 p_tr, p, "vline", color="k"))
    if len(secs) == 1 and secs[0][1].kind == "lowpass":
        nb = _f.noise_bandwidth(secs[0][1])
        values["chain.B_n_one_sided_hz"] = (float(nb.one_sided_hz), "Hz", "deterministic_value", STATUS_DETERMINISTIC)
        values["chain.beta_n_two_sided_hz"] = (float(nb.two_sided_hz), "Hz", "deterministic_value",
                                               STATUS_DETERMINISTIC)
        chain_nb_note = "chain B_n = B_n of its single low-pass section (G_v cancels in the max|H|^2 normalization)"
    else:
        values["chain.B_n_one_sided_hz"] = (None, "Hz", "deterministic_value", STATUS_DETERMINISTIC)
        values["chain.beta_n_two_sided_hz"] = (None, "Hz", "deterministic_value", STATUS_DETERMINISTIC)
        chain_nb_note = ("cascade noise bandwidth (several sections or HPF.LPF band-pass): 6.4a "
                         "if_noise.chain_noise_bandwidth, shown by the wave-2 instrument noise_psd")
    values["chain.B_n_note"] = (chain_nb_note, "", "parameter", STATUS_PARAMETER)
    values["B_n_convention"] = (nb_conv or _f.CONVENTIONS["noise_bandwidth"], "", "parameter", STATUS_PARAMETER)
    if run is not None:
        lines, _b, _n = _lines(run, ch)
        fl = [ln.frequency_hz for ln in lines if ln.frequency_hz > 0]
        if fl:
            for p in range(3):
                series.append(Series("beat lines of the run", _ro(fl), _ro([0.0] * len(fl)), "Hz", "",
                                     "deterministic_value",
                                     STATUS_DETERMINISTIC, p_tr, p, "vline", color="tab:red"))
    panels = [Panel("Magnitude", "f", "Hz", "|H_chain|", "dB re 1", x_scale="log"),
              Panel("Phase (continuous branch)", "f", "Hz", "Phi", "rad", x_scale="log"),
              Panel("Group delay", "f", "Hz", "tau_g", "s", x_scale="log")]
    bn_txt = "; ".join(f"{n}: B_n = {values[n + '.B_n_one_sided_hz'][0]:.6g} Hz one-sided, beta_n = "
                       f"{values[n + '.beta_n_two_sided_hz'][0]:.6g} Hz two-sided" for n, _s in secs) or "no section"
    contract = _contract(
        "How does the IF chain weight, delay and phase-shift each frequency, and what noise bandwidth does it have?",
        "low-pass: flat to f_c then roll-off of 20 n dB/decade; high-pass: the mirror image; phase from 0 to -n pi/2 "
        "(LP) and group delay largest near f_c (Butterworth / Chebyshev) or flattest (Bessel); B_n slightly above "
        "f_c (Butterworth-n: f_c (pi/2n)/sin(pi/2n))",
        "x: frequency f (Hz, log); y: |H| (dB re 1), Phi (rad), tau_g (s); plane: " + p_tr,
        "steady-state voltage ratio, phase shift and envelope delay of a sinusoid through the ideal chain",
        "noise bandwidths: " + bn_txt + " (D-6: B_n one-sided, beta_n = 2 B_n two-sided)",
        "the group delay at a beat frequency is a range-dependent delay / phase bias for phase-based displacement "
        "measurements; B_n (not f_c) sets the white-noise power that passes (wave 2)",
        "ideal LTI sections without loading (D-3); EXAMPLE designs; the laboratory filter is UNKNOWN",
        "the transfer of this EXAMPLE chain",
        "a noise power, SNR or detection statement (wave 2 / Stage 8); laboratory filter behaviour",
        "Why is B_n of a Butterworth-1 (RC) about 57 % larger than its cutoff while a Butterworth-8 is within 3 %?")
    return _result("bode", "Bode / phase / group delay of the IF chain", panels, series, values, contract,
                   ("ideal cascade, no loading (D-3)", "EXAMPLE designs"),
                   ("fmcwsim.if_cascade.chain_response", "fmcwsim.if_cascade.sections",
                    "fmcwsim.if_filter.noise_bandwidth"), VALIDITY_NOTE, {"transfer": p_tr},
                   engine_result=r)


# ------------------------------------------------------------------------------- instrument 5: step and settling
def step_response(chain, *, section=None, t_max_s=None, n_points=2001) -> InstrumentResult:
    """Unit-step response of ONE 6.1 section (if_filter.step_response, analytic residue sum) with the descriptive
    settling metrics of if_filter.settling (2 % and 1 %, LAST violation of the band; never a validity or warm-up
    mask). `chain`: an IFChain or a 6.1 filter; `section`: the section name when the chain has several ('hpf',
    'lpf', 'post0', ...). The cascade step response (with G_v) is the 6.3 cascade propagation (wave 2)."""
    ch = _as_chain(chain)
    secs = dict(_ca.sections(ch, "mixer"))
    if section is None:
        if len(secs) != 1:
            raise ValueError(f"step_response: the chain has {len(secs)} sections {tuple(secs)}; name one with "
                             f"section=... (the cascade step response is dc_block_view: 6.3 chain_step_response, wave 2)")
        section = next(iter(secs))
    if section not in secs:
        raise ValueError(f"step_response: no section {section!r} in this chain (sections {tuple(secs)})")
    filt = secs[section]
    m = _f.settling(filt)
    if t_max_s is None:
        tmax = 2.5 * float(m.t_s_1pct_s)
    else:
        tmax = _real("t_max_s", t_max_s, 0.0, lo_open=True)
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)) or not 2 <= n_points <= 200001:
        raise ValueError("n_points must be an integer in [2, 200001]")
    t = np.linspace(0.0, tmax, int(n_points))
    s = _f.step_response(filt, t)
    fin, ref = float(m.final_value), abs(float(m.reference_value))
    series = [Series("unit-step response s(t)", _ro(t), _ro(s), "s", "1", "deterministic_transfer",
                     STATUS_DETERMINISTIC, PLANE_FILTER_OUT, 0, color="tab:blue"),
              Series("2 % band around s(inf)", _ro([0.0, tmax]), _ro([fin, fin]), "s", "1", "parameter",
                     STATUS_PARAMETER, PLANE_FILTER_OUT, 0, "band", _ro([fin - 0.02 * ref] * 2),
                     _ro([fin + 0.02 * ref] * 2), "band |s - s(inf)| <= 0.02 |ref| (ref = H(0) LP, D HP)",
                     "tab:green"),
              Series("t_s (2 %), t_s (1 %)", _ro([m.t_s_2pct_s, m.t_s_1pct_s]), _ro([0.0, 0.0]), "s", "1",
                     "deterministic_value", STATUS_DETERMINISTIC, PLANE_FILTER_OUT, 0, "vline", color="tab:red")]
    values = {"section": (f"{section}: {filter_label(filt)}", "", "parameter", STATUS_PARAMETER),
              "final_value": (fin, "1", "deterministic_value", STATUS_DETERMINISTIC),
              "reference_value": (float(m.reference_value), "1", "deterministic_value", STATUS_DETERMINISTIC),
              "overshoot": (m.overshoot, "1 (fraction of H(0))", "deterministic_value", STATUS_DETERMINISTIC),
              "t_peak_s": (m.t_peak_s, "s", "deterministic_value", STATUS_DETERMINISTIC),
              "undershoot": (m.undershoot, "1 (fraction of |D|)", "deterministic_value", STATUS_DETERMINISTIC),
              "t_s_2pct_s": (float(m.t_s_2pct_s), "s", "deterministic_value", STATUS_DETERMINISTIC),
              "t_s_1pct_s": (float(m.t_s_1pct_s), "s", "deterministic_value", STATUS_DETERMINISTIC),
              "grazing_2pct": (bool(m.grazing_2pct), "", "indicator", STATUS_INDICATOR),
              "grazing_1pct": (bool(m.grazing_1pct), "", "indicator", STATUS_INDICATOR),
              "roundoff_ambiguous_2pct": (bool(m.roundoff_ambiguous_2pct), "", "indicator", STATUS_INDICATOR),
              "roundoff_ambiguous_1pct": (bool(m.roundoff_ambiguous_1pct), "", "indicator", STATUS_INDICATOR),
              "settling_definition": (m.definition, "", "parameter", STATUS_PARAMETER),
              "settling_note": (m.note, "", "parameter", STATUS_PARAMETER)}
    if len(secs) > 1 or float(ch.gain_v) != 1.0:
        values["cascade_note"] = ("section-only response (gain and other sections not applied); cascade step "
                                  "response: dc_block_view (6.3, wave 2)", "", "parameter", STATUS_PARAMETER)
    kind = filt.kind
    pred = (f"low-pass: s rises from 0 to s(inf) = H(0) = {fin:.6g} (if_filter.settling final_value; below 1 for an "
            f"even-order Chebyshev-I, whose DC gain sits at the ripple minimum); Butterworth / Chebyshev overshoot and "
            f"ring, Bessel barely overshoots, RC rises as 1 - exp(-t/tau)" if kind == "lowpass" else
            f"high-pass: s jumps to D = {float(m.reference_value):.6g} at t = 0+ and decays to s(inf) = {fin:.6g} (AC "
            f"coupling forgets a DC step); RC: exp(-t/tau)")
    contract = _contract(
        "How long does this filter take to forget an abrupt input change?",
        pred + f"; settling (descriptive) t_s(2 %) and t_s(1 %) scale as 1/f_c (f_c = {filt.fc_hz:g} Hz)",
        "x: time after the step t (s); y: output per unit input step (1); plane: " + PLANE_FILTER_OUT,
        "response of the ideal section to a unit step at its input; the band is |s - s(inf)| <= 2 % of |ref|",
        f"t_s(2 %) = {m.t_s_2pct_s:.4g} s, t_s(1 %) = {m.t_s_1pct_s:.4g} s; overshoot = {m.overshoot}; "
        f"undershoot = {m.undershoot}",
        "a sawtooth reset or a record start excites this kind of transient; the samples just after it are not yet "
        "the steady-state beat",
        "descriptive step metric (LAST violation of the band); NOT a validity or warm-up mask duration (if_chain "
        "masks are bound-based); one section only; EXAMPLE design",
        "the step behaviour of this EXAMPLE section",
        "how many laboratory samples to discard (laboratory filter UNKNOWN; if_chain warm_up / reset_memory are the "
        "bound-based indicators)",
        "Why does a higher-order filter with the same f_c settle later even though it rolls off faster?")
    return _result("step_response", "Step response and settling (6.1)",
                   [Panel("Unit-step response (descriptive settling)", "t", "s", "s(t)", "1")], series, values,
                   contract, ("ideal LTI section (6.1)", "EXAMPLE design"),
                   ("fmcwsim.if_filter.step_response", "fmcwsim.if_filter.settling", "fmcwsim.if_cascade.sections"),
                   VALIDITY_NOTE, {"output": PLANE_FILTER_OUT}, engine_result=m)


# ------------------------------------------------------------------------------------------- remaining hook (6.6)
def _hook(name):
    h = WAVE2_HOOKS[name]
    raise NotIntegratedError(f"{name}: {WAVE2_NOTE}. It needs {h['module']} (increment {h['increment']}): "
                             f"{h['needs']}. No result is produced in wave 2 step 1.")


# wave 2 step 2: empty (kept for API compatibility: a later hook would be listed here and raise NotIntegratedError)
HOOK_FUNCTIONS = MappingProxyType({})


# =============================================================================== WAVE 2 (step 1): extended scenes
@dataclass(frozen=True)
class ExtendedScene:
    """EXAMPLE scene of the wave-2 instruments (all values EXAMPLE; laboratory values UNKNOWN). SYNTHETIC.

    waveform 'sawtooth' | 'triangle' (f0_hz, bandwidth_hz B > 0, chirp_s T_c > 0 per ramp, idle_s >= 0 sawtooth only,
    k_v_hz_per_v), 'cw' (f0_hz only) or 'sfcw' (f0_hz, step_hz df > 0, n_steps N >= 1, dwell_s T_step > 0; phase
    convention of waveform.SteppedFrequencyWaveform's default). Unused waveform fields must stay 0 (Stage 5 rule C6:
    no silently ignored parameter). targets: 1..MAX_TARGETS (range_m > 0, reflection |Gamma| <= 1, velocity_mps
    > 0 receding, |v| < c) constant-radial-velocity point targets (Stage 3 TargetSpec, t_ref = 0). delay_model: Stage 3
    delay model ('exact', 'first_order', 'stop_and_hop'). iq: None (one real channel) or (gain_error,
    phase_error_rad, dc_offset_i_v, dc_offset_q_v) of iq.IQConfig (Stage 5 quadrature mixer). noise: None or
    (additive_density_v2_hz e^2 one-sided per branch, additive_band_hz, rf_density_w_hz, rf_f_low_hz, rf_f_high_hz):
    the Stage 5 mixer noise block (mixer_noise.MixerNoiseConfig with a declared rectangular RF noise spectrum at
    the mixer RF port referred to RF_IMPEDANCE_EXAMPLE_OHM; rf_density_w_hz = 0: no RF noise). Record: n_samples
    instants t_start_s + k t_step_s. Engine constructors validate every value (their refusals propagate)."""
    name: str
    waveform: str
    f0_hz: float
    bandwidth_hz: float = 0.0
    chirp_s: float = 0.0
    idle_s: float = 0.0
    k_v_hz_per_v: float = 1.0e3
    step_hz: float = 0.0
    n_steps: int = 0
    dwell_s: float = 0.0
    c_m_per_s: float = _tg.C0
    targets: tuple = ((1.0, 1.0, 0.0),)
    delay_model: str = "exact"
    rx_delay_s: float = 0.0
    lo_delay_s: float = 0.0
    t_start_s: float = 0.0
    t_step_s: float = 1.0e-6
    n_samples: int = 2001
    antenna_law: str = "constant_aperture"
    output_tolerance_v: float = 1.0e-3
    iq: object = None
    noise: object = None
    note: str = ""
    label: str = LABEL

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("ExtendedScene.name must be a non-empty string")
        if self.waveform not in WAVEFORMS_X:
            raise ValueError(f"ExtendedScene.waveform must be one of {WAVEFORMS_X}, got {self.waveform!r}")
        _real("f0_hz", self.f0_hz, 0.0, lo_open=True)
        linear = self.waveform in ("sawtooth", "triangle")
        used = {"sawtooth": ("bandwidth_hz", "chirp_s", "idle_s"), "triangle": ("bandwidth_hz", "chirp_s"),
                "sfcw": ("step_hz", "n_steps", "dwell_s"), "cw": ()}[self.waveform]
        for k in ("bandwidth_hz", "chirp_s", "idle_s", "step_hz", "dwell_s"):
            v = _real(k, getattr(self, k), 0.0)
            if k not in used and v != 0.0:
                raise ValueError(f"ExtendedScene.{k} is not used by a {self.waveform} scene and must be 0 (it would "
                                 f"be ignored)")
        if isinstance(self.n_steps, bool) or not isinstance(self.n_steps, (int, np.integer)) or self.n_steps < 0:
            raise ValueError("ExtendedScene.n_steps must be a non-negative integer")
        if "n_steps" not in used and self.n_steps != 0:
            raise ValueError(f"ExtendedScene.n_steps is not used by a {self.waveform} scene and must be 0")
        if linear:
            _real("bandwidth_hz", self.bandwidth_hz, 0.0, lo_open=True)
            _real("chirp_s", self.chirp_s, 0.0, lo_open=True)
            _real("k_v_hz_per_v", self.k_v_hz_per_v, 0.0, lo_open=True)
        if self.waveform == "sfcw":
            _real("step_hz", self.step_hz, 0.0, lo_open=True)
            _real("dwell_s", self.dwell_s, 0.0, lo_open=True)
            if self.n_steps < 1:
                raise ValueError("ExtendedScene.n_steps must be >= 1 for an SFCW scene")
        c = _real("c_m_per_s", self.c_m_per_s, 0.0, lo_open=True)
        if not isinstance(self.targets, tuple) or not 1 <= len(self.targets) <= MAX_TARGETS:
            raise ValueError(f"ExtendedScene.targets must be a tuple of 1..{MAX_TARGETS} (range_m, reflection, "
                             f"velocity_mps) triples")
        norm = []
        for i, tgt in enumerate(self.targets):
            if not isinstance(tgt, tuple) or len(tgt) != 3:
                raise ValueError(f"ExtendedScene.targets[{i}] must be a (range_m, reflection, velocity_mps) triple")
            r = _real(f"targets[{i}].range_m", tgt[0], 0.0, lo_open=True)
            g = tgt[1]
            if isinstance(g, bool) or not isinstance(g, (int, float, complex, np.number)):
                raise ValueError(f"targets[{i}].reflection must be a real or complex number")
            if not (math.isfinite(complex(g).real) and math.isfinite(complex(g).imag)) or abs(complex(g)) > 1.0:
                raise ValueError(f"targets[{i}].reflection must be finite with |Gamma| <= 1, got {g!r}")
            v = _real(f"targets[{i}].velocity_mps", tgt[2])
            if not abs(v) < c:
                raise ValueError(f"targets[{i}].velocity_mps must satisfy |v| < c")
            norm.append((r, g if isinstance(g, complex) else float(g), v))
        object.__setattr__(self, "targets", tuple(norm))
        if self.delay_model not in DELAY_MODELS_X:
            raise ValueError(f"ExtendedScene.delay_model must be one of {DELAY_MODELS_X}")
        _real("rx_delay_s", self.rx_delay_s, 0.0)
        _real("lo_delay_s", self.lo_delay_s, 0.0)
        _real("t_start_s", self.t_start_s)
        _real("t_step_s", self.t_step_s, 0.0, lo_open=True)
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, (int, np.integer)):
            raise ValueError("ExtendedScene.n_samples must be an integer")
        if not MIN_SAMPLES <= int(self.n_samples) <= MAX_SAMPLES:
            raise ValueError(f"ExtendedScene.n_samples must be in [{MIN_SAMPLES}, {MAX_SAMPLES}] (adapter memory "
                             f"guard), got {self.n_samples}")
        if self.antenna_law not in ANTENNA_LAWS:
            raise ValueError(f"ExtendedScene.antenna_law must be one of {ANTENNA_LAWS}")
        _real("output_tolerance_v", self.output_tolerance_v, 0.0, lo_open=True)
        if self.iq is not None:
            if not isinstance(self.iq, tuple) or len(self.iq) != 4:
                raise ValueError("ExtendedScene.iq must be None or (gain_error, phase_error_rad, dc_offset_i_v, "
                                 "dc_offset_q_v)")
            _iqm.IQConfig(*self.iq)                         # engine validation (refusals propagate)
        if self.noise is not None:
            if not isinstance(self.noise, tuple) or len(self.noise) != 5:
                raise ValueError("ExtendedScene.noise must be None or (additive_density_v2_hz, additive_band_hz, "
                                 "rf_density_w_hz, rf_f_low_hz, rf_f_high_hz)")
            _noise_config_x(self.noise)                     # engine validation (refusals propagate)
        if not isinstance(self.note, str):
            raise ValueError("ExtendedScene.note must be a string")

    @property
    def t_stop_s(self):
        return float(self.t_start_s) + float(self.t_step_s) * (int(self.n_samples) - 1)

    @property
    def record_s(self):
        return float(self.t_step_s) * (int(self.n_samples) - 1)

    @property
    def is_iq(self):
        return self.iq is not None

    @property
    def is_moving(self):
        return any(t[2] != 0.0 for t in self.targets)

    @property
    def lo_kind(self):
        """'cw' for a CW LO, 'swept' otherwise (6.4b LO_KINDS)."""
        return "cw" if self.waveform == "cw" else "swept"


def _noise_config_x(noise):
    e2, band, n0, fa, fb = noise
    rf = None
    if _real("rf_density_w_hz", n0, 0.0) > 0.0:
        rf = _mn.RFNoiseSpectrum(density_w_hz=float(n0), f_low_hz=float(fa), f_high_hz=float(fb),
                                 impedance_ohm=RF_IMPEDANCE_EXAMPLE_OHM)
    return _mn.MixerNoiseConfig(rf_noise=rf, additive_density_v2_hz=float(e2),
                                additive_band_hz=None if band is None or float(e2) == 0.0 else float(band))


def _front_end(f0_hz, antenna_law):
    """The EXAMPLE front end FRONT_END_EXAMPLE (engine constructors only)."""
    txc = _tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
    ant = _an.AntennaConfig(20.0, 0.8)
    chain = _rc.ReceiverChainConfig(50.0, (_rc.RxStage.from_db("LNA", 20.0), _rc.RxStage.from_db("cable", -3.0),
                                           _rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                           _rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
    rxa = _rx.ReceiveAntennaConfig(10.0, f0_hz, antenna_law)
    mixer = _mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
    return txc, ant, chain, rxa, mixer


def make_waveform_x(scene: ExtendedScene):
    """The engine Stage 1 waveform of an ExtendedScene (waveform.make_waveform(ChirpConfig) for sawtooth / triangle,
    CWWaveform, SteppedFrequencyWaveform)."""
    _check_scene_x(scene)
    if scene.waveform == "cw":
        return _wf.CWWaveform(scene.f0_hz)
    if scene.waveform == "sfcw":
        return _wf.SteppedFrequencyWaveform(scene.f0_hz, scene.step_hz, int(scene.n_steps), scene.dwell_s)
    return _wf.make_waveform(_wf.ChirpConfig(f0=scene.f0_hz, B=scene.bandwidth_hz, Tc=scene.chirp_s,
                                             T_idle=scene.idle_s, waveform=scene.waveform, K_v=scene.k_v_hz_per_v,
                                             V0=0.0))


def stage5_config_x(scene: ExtendedScene) -> _s5.Stage5Config:
    """Stage 5 configuration of an ExtendedScene: the EXAMPLE front end, the scene's targets (TargetSpec(range,
    velocity, reflection)), delay model, optional quadrature mixer and optional noise block; no leakage."""
    w = make_waveform_x(scene)
    txc, ant, chain, rxa, mixer = _front_end(scene.f0_hz, scene.antenna_law)
    targets = tuple(_s3.TargetSpec(r, v, g) for r, g, v in scene.targets)
    s3c = _s3.Stage3Config(w, txc, ant, 0.3, targets, delay_model=scene.delay_model, c=scene.c_m_per_s,
                           phase_model="vco" if scene.waveform in ("sawtooth", "triangle") else None)
    cfg4 = _s4.Stage4Config(stage3=s3c, antenna=rxa, chain=chain, noise=None)
    iq = None if scene.iq is None else _iqm.IQConfig(*scene.iq)
    noise = None if scene.noise is None else _noise_config_x(scene.noise)
    return _s5.Stage5Config(cfg4, mixer, iq, _md.DelayConfig(scene.rx_delay_s, scene.lo_delay_s),
                            _ml.LeakageConfig(), noise=noise)


def _check_scene_x(scene):
    if not isinstance(scene, ExtendedScene):
        raise ValueError(f"expected an edusim.ExtendedScene, got {type(scene).__name__}")


def _check_run_x(run, *, iq=None, noise=False, who="instrument"):
    _check_run(run)
    sc = run.scene
    if not isinstance(sc, ExtendedScene):
        raise ValueError(f"{who}: expected a run of an edusim.ExtendedScene (wave-2 presets), got a run of "
                         f"{type(sc).__name__}")
    if iq is True and not sc.is_iq:
        raise ValueError(f"{who}: needs a quadrature (I/Q) scene (ExtendedScene.iq set)")
    if iq is False and sc.is_iq:
        raise ValueError(f"{who}: needs a single real channel (ExtendedScene.iq None); the I/Q architecture is "
                         f"iq_view")
    if noise and sc.noise is None:
        raise ValueError(f"{who}: the scene has no noise block (ExtendedScene.noise None)")
    return sc


@dataclass(frozen=True)
class RespirationSpec:
    """EXAMPLE parameters of the CW-respiration EQUIVALENT IF-node input (R6.1A-06 (a); if_motion.RESPIRATION_MODEL:
    not an end-to-end respiratory target simulation): u(t) = dc_v + amplitude_v cos(phase0_rad + beta sin(2 pi
    rate_hz t)), beta from if_motion.respiration_if_input (wavelength_m, displacement_m). Record: n_samples instants
    t_start_s + k t_step_s; output_tolerance_v: eps_y of the propagation. SYNTHETIC; EXAMPLE values."""
    amplitude_v: float
    wavelength_m: float
    displacement_m: float
    rate_hz: float
    phase0_rad: float = 0.0
    dc_v: float = 0.0
    t_start_s: float = 0.0
    t_step_s: float = 2.0 ** -9
    n_samples: int = 4000
    output_tolerance_v: float = 1.0e-3
    label: str = LABEL

    def __post_init__(self):
        for k in ("amplitude_v", "wavelength_m", "displacement_m", "rate_hz", "phase0_rad", "dc_v", "t_start_s",
                  "t_step_s", "output_tolerance_v"):
            _real(k, getattr(self, k))
        _real("t_step_s", self.t_step_s, 0.0, lo_open=True)
        _real("output_tolerance_v", self.output_tolerance_v, 0.0, lo_open=True)
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, (int, np.integer)) or \
                not MIN_SAMPLES <= int(self.n_samples) <= MAX_SAMPLES:
            raise ValueError(f"RespirationSpec.n_samples must be an integer in [{MIN_SAMPLES}, {MAX_SAMPLES}]")

    def time_axis(self):
        return _ro(float(self.t_start_s) + float(self.t_step_s) * np.arange(int(self.n_samples), dtype=np.float64))

    def engine_input(self):
        """if_motion.respiration_if_input at time_axis() (the engine object; its refusals propagate)."""
        return _mo.respiration_if_input(np.array(self.time_axis()), amplitude_v=self.amplitude_v,
                                        wavelength_m=self.wavelength_m, displacement_m=self.displacement_m,
                                        rate_hz=self.rate_hz, phase0_rad=self.phase0_rad, dc_v=self.dc_v)


def _check_resp(spec):
    if not isinstance(spec, RespirationSpec):
        raise ValueError(f"expected an edusim.RespirationSpec, got {type(spec).__name__}")


def _single_section(chain, who):
    """(name, AnalogFilter) of a chain with exactly one section, gain 1 and no post (method P of 6.2a / 6.2b)."""
    ch = _as_chain(chain)
    secs = _ca.sections(ch, "mixer")
    if len(secs) != 1 or float(ch.gain_v) != 1.0:
        raise ValueError(f"{who}: this route propagates ONE 6.1 filter with unit gain (6.2a / 6.2b method P); this "
                         f"chain has {len(secs)} section(s) and gain_v = {float(ch.gain_v):g}. A multi-section chain "
                         f"with gain is propagated by cascade_propagation (6.3 propagate_chain) for the respiration "
                         f"equivalent input and by iq_view (6.3 filter_iq) for an I/Q scene; no block derives the "
                         f"declared input bounds of a multi-section chain for a Stage 5 REAL channel (6.6 route "
                         f"table)")
    return secs[0]


def _status_filtered(y, field, conditional=False):
    """Status of an if_chain FilteredIF bound field: CERTIFIED iff its enclosure basis is certified and the declared
    input bounds are unconditional (6.2b output_bound_conditional False); NOT_CERTIFIED otherwise."""
    st = _bound_status(y, field)
    if conditional and st == STATUS_CERTIFIED:
        return STATUS_NOT_CERTIFIED
    return st


def _nan_segments(pairs):
    """x, y arrays of short horizontal segments separated by NaN (display only): pairs of ((x0, x1), y)."""
    xs, ys = [], []
    for (a, b), v in pairs:
        xs += [a, b, math.nan]
        ys += [v, v, math.nan]
    return _ro(xs), _ro(ys)


def _filtered_series(t, y, st_oeb, plane, panel=0, name="output_v", color="tab:blue"):
    out = np.asarray(y.output_v)
    oeb = np.asarray(y.output_error_bound_v)
    return [Series(name, t, _ro(out), "s", "V", "deterministic_value", STATUS_DETERMINISTIC, plane, panel,
                   color=color),
            Series(f"{name} +- output_error_bound_v", t, _ro(out), "s", "V", "bound", st_oeb, plane, panel, "band",
                   _ro(out - oeb), _ro(out + oeb), "engine bound (numerical propagation)", "tab:green")]


def _mask_series(t, y, plane, panel=0, reset=True):
    s = [Series("warm_up (start-up memory may exceed eps_y)", t, _ro(y.warm_up), "s", "1", "indicator",
                STATUS_INDICATOR, plane, panel, "mask", color="tab:orange"),
         Series("masked (output NaN)", t, _ro(y.masked), "s", "1", "indicator", STATUS_INDICATOR, plane, panel,
                "mask", color="tab:red")]
    if reset and hasattr(y, "reset_memory"):
        s.insert(1, Series("reset_memory", t, _ro(y.reset_memory), "s", "1", "indicator", STATUS_INDICATOR, plane,
                           panel, "mask", color="tab:purple"))
    return s


def _wave2_validity(engine_note):
    return VALIDITY_NOTE + " Engine: " + str(engine_note)


# ------------------------------------------------------------- instrument W1: moving targets / triangle / SFCW (6.2b)
def moving_target_view(run: SceneRun, chain, *, field="difference", initial_state="rest", settling_policy="flag",
                       engine_options=None) -> InstrumentResult:
    """Moving-target / triangle / SFCW oscilloscope (6.2b if_motion.propagate_extended, method P of 6.2a through ONE
    6.1 filter with unit gain, REAL channel): Stage 5 IF at the mixer port, filtered output with its bound (CERTIFIED
    iff the engine's enclosure basis is certified AND output_bound_conditional is False), total_deviation_bound_v
    (field 'difference'), indicators, the per-segment closed-form predictions (SegmentPrediction: beat f_b at the
    window midpoint, Doppler f_D, |H(f_b)| x A, quasi-static bound, midpoint-transfer deviation bound, beat_check) and
    the SFCW dwell records. settling_policy 'flag' (default) shows a slow filter on an SFCW scene with settling_short
    instead of refusing. engine_options: further keywords passed UNCHANGED to propagate_extended (transition_policy,
    x0, ...). Engine refusals propagate unchanged."""
    sc = _check_run_x(run, iq=False, who="moving_target_view")
    name, filt = _single_section(chain, "moving_target_view")
    opts = {} if engine_options is None else dict(engine_options)
    clash = sorted({"field", "initial_state", "output_tolerance_v", "settling_policy"} & set(opts))
    if clash:
        raise ValueError(f"moving_target_view: engine_options may not set {clash}")
    ext = _mo.propagate_extended(filt, run.stage5, field=field, initial_state=initial_state,
                                 output_tolerance_v=float(sc.output_tolerance_v), settling_policy=settling_policy,
                                 **opts)
    y = ext.filtered
    t = run.t_s
    r5 = run.stage5
    cond = bool(ext.output_bound_conditional)
    st_oeb = _status_filtered(y, "output_error_bound_v", cond)
    st_tdb = (_status_filtered(y, "total_deviation_bound_v", cond) if field == "difference" else STATUS_NOT_CERTIFIED)
    u = r5.total_v if field == "total" else r5.difference_v
    tdb = np.asarray(ext.total_deviation_bound_v)
    out = np.asarray(y.output_v)
    series = [Series(f"Stage 5 {'total_v' if field == 'total' else 'difference_v'} (filter input)", t, _ro(u), "s",
                     "V", "deterministic_value", STATUS_DETERMINISTIC, PLANE_MIXER, 0, color="0.55")]
    series += _filtered_series(t, y, st_oeb, PLANE_FILTER_OUT)
    if field == "difference" and tdb.size == t.size:
        series.append(Series("output_v +- total_deviation_bound_v (incl. sum/fundamental residual)", t, _ro(out), "s",
                             "V", "bound", st_tdb, PLANE_FILTER_OUT, 0, "band", _ro(out - tdb), _ro(out + tdb),
                             "deviation from the response to the full v_IF", "tab:olive"))
    preds = tuple(ext.predictions)
    if preds:
        xs, ys = _nan_segments(((p.window_start_s, p.window_end_s), p.predicted_output_amplitude_v) for p in preds)
        series.append(Series("predicted |H(f_b)| A per segment (window midpoint)", xs, ys, "s", "V",
                             "deterministic_value", STATUS_DETERMINISTIC, PLANE_FILTER_OUT, 0, color="tab:red"))
        series.append(Series("-|H(f_b)| A", xs, _ro(-np.asarray(ys)), "s", "V", "deterministic_value",
                             STATUS_DETERMINISTIC, PLANE_FILTER_OUT, 0, color="tab:red"))
    dw = tuple(ext.dwells)
    if dw:
        xs, ys = _nan_segments(((d.window_start_s, d.window_end_s), d.predicted_output_v) for d in dw
                               if math.isfinite(d.predicted_output_v))
        series.append(Series("SFCW dwell prediction H(0) x level", xs, ys, "s", "V", "deterministic_value",
                             STATUS_DETERMINISTIC, PLANE_FILTER_OUT, 0, color="tab:red"))
    series += _mask_series(t, y, PLANE_FILTER_OUT)
    series += [Series("output_error_bound_v", t, _ro(y.output_error_bound_v), "s", "V", "bound", st_oeb,
                      PLANE_FILTER_OUT, 1, color="tab:green"),
               Series("output_error_estimate_v", t, _ro(y.output_error_estimate_v), "s", "V", "estimate",
                      STATUS_ESTIMATED, PLANE_FILTER_OUT, 1, color="tab:orange"),
               Series("output tolerance eps_y", _ro([t[0], t[-1]]), _ro([sc.output_tolerance_v] * 2), "s", "V",
                      "parameter", STATUS_PARAMETER, PLANE_FILTER_OUT, 1, "hline", color="k")]
    if field == "difference" and tdb.size == t.size:
        series.append(Series("total_deviation_bound_v", t, _ro(tdb), "s", "V", "bound", st_tdb, PLANE_FILTER_OUT, 1,
                             color="tab:olive"))
    seg_txt = tuple(
        f"target {p.target} segment {p.segment_label}#{p.segment_index}: window [{p.window_start_s:.6g}, "
        f"{p.window_end_s:.6g}) s, f_b = {p.beat_frequency_hz:.6g} Hz (f_D = {p.doppler_frequency_hz:.4g} Hz, range "
        f"beat {p.range_beat_hz:.6g} Hz, beat rate {p.beat_rate_hz_per_s:.4g} Hz/s), |H| = {p.amplitude_factor:.4g}, "
        f"A = {p.input_amplitude_v:.4g} V -> {p.predicted_output_amplitude_v:.4g} V; quasi-static bound "
        f"{p.quasi_static_bound_v:.3g} V, midpoint-transfer deviation bound {p.midpoint_transfer_deviation_bound:.3g}; "
        f"settled {p.settled}; beat_check {p.beat_check}" for p in preds)
    dwell_txt = tuple(
        f"dwell {d.dwell_index} (step {d.step}, {d.step_frequency_hz:.6g} Hz): settled {d.settled}, level "
        f"{d.level_v:.4g} V -> predicted {d.predicted_output_v:.4g} V, output {d.output_v:.4g} V +- "
        f"{d.output_error_bound_v:.3g} V (dc_level {d.dc_level})" for d in dw)
    valid = ~np.asarray(y.masked) & ~np.asarray(y.warm_up)
    values = {
        "waveform": (ext.waveform_kind, "", "parameter", STATUS_PARAMETER),
        "delay_model": (ext.delay_model, "", "parameter", STATUS_PARAMETER),
        "field": (ext.field, "", "parameter", STATUS_PARAMETER),
        "filter": (f"{name}: {filter_label(filt)}", "", "parameter", STATUS_PARAMETER),
        "transition_policy": (ext.transition_policy, "", "parameter", STATUS_PARAMETER),
        "output_tolerance_v": (float(sc.output_tolerance_v), "V", "parameter", STATUS_PARAMETER),
        "max_output_error_bound_v": (float(np.max(y.output_error_bound_v)), "V", "bound", st_oeb),
        "max_total_deviation_bound_v": (float(np.max(tdb)) if tdb.size else math.nan, "V", "bound", st_tdb),
        "output_bound_conditional": (cond, "", "indicator", STATUS_INDICATOR),
        "declared_bounds_basis": (_ro_map(ext.declared_bounds_basis), "", "parameter", STATUS_PARAMETER),
        # engine kind 'bound': inf{tau : 2 U_in Theta_bar(tau) <= tol} is built on the DERIVED Theta_bar tails, not a
        # certified enclosure and not a model value -> BOUND (front-end review RFE-05)
        "settling_time_s": (ext.settling_time_s, "s", "bound", STATUS_BOUND),
        "settling_short": (ext.settling_short, "", "indicator", STATUS_INDICATOR),
        "warm_up_fraction": (float(np.mean(y.warm_up)), "1", "indicator", STATUS_INDICATOR),
        "n_masked": (int(np.sum(y.masked)), "1", "indicator", STATUS_INDICATOR),
        "observed_peak_outside_warm_up_v": (float(np.max(np.abs(out[valid]))) if np.any(valid) else None, "V",
                                            "deterministic_value", STATUS_DETERMINISTIC),
        "segment_predictions": (seg_txt, "", "deterministic_value", STATUS_DETERMINISTIC),
        "sfcw_dwells": (dwell_txt, "", "deterministic_value", STATUS_DETERMINISTIC),
    }
    pred_txt = ("; ".join(seg_txt[:4]) + (f"; ... ({len(seg_txt)} segments)" if len(seg_txt) > 4 else "")
                if seg_txt else ("SFCW: each settled dwell level x H(0) (" + str(len(dw)) + " dwells)" if dw
                                 else "no segment prediction (stop_and_hop with v != 0, or no settled window)"))
    contract = _contract(
        "How does an IF filter treat a moving target, a triangle (up / down) sweep or an SFCW dwell sequence?",
        "per Stage 1 segment the beat is f_b = range beat + Doppler (closed forms of 6.2b, stated before the run): "
        + pred_txt + ". A moving target's beat drifts slowly (beat rate); the triangle's up and down ramps give two "
        "beats; an SFCW dwell is a DC level that the filter settles to H(0) x level.",
        "x: mixer time t (s); y: voltage (V, instantaneous). Input plane: " + PLANE_MIXER + ". Output plane: "
        + PLANE_FILTER_OUT + ". Panel 2: bounds and estimates (V, log scale).",
        f"filtered IF of the REAL channel; band = values allowed by the engine bound [{st_oeb}]; red segments: the "
        f"closed-form steady-state envelope per segment at the window MIDPOINT beat (deterministic)",
        f"max output_error_bound_v = {float(np.max(y.output_error_bound_v)):.3g} V [{st_oeb}]; output_bound_"
        f"conditional = {cond}; beat_check per segment: "
        + (", ".join(sorted({p.beat_check for p in preds})) if preds else "n/a")
        + "; compare the output envelope with the red segments after warm_up",
        "inside a settled window the output follows |H(f_b)| A (quasi-statically for a drifting beat); near segment "
        "boundaries (transitions, resets, dwell steps) the filter memory dominates",
        "ideal LTI filter, REST start (D-9), real channel, one 6.1 filter; constant-velocity targets only (no "
        "acceleration); the transfer is H at the window MIDPOINT beat (midpoint_transfer_deviation_bound beside it); "
        "beat_check is a cross-module consistency check, not an independent physics validation (R6.2b-09); bounds "
        "are conservative; EXAMPLE values",
        "the filtered IF of this EXAMPLE moving / triangle / SFCW scene and its stated bounds",
        "any laboratory statement; any velocity or range estimate (Stage 8); any SNR (no noise here)",
        "Why do the up- and down-ramp beats of a moving target differ, and which combination isolates the Doppler "
        "shift?")
    return _result("moving_target_view", "Moving targets / triangle / SFCW through the IF filter (6.2b)",
                   [Panel("Mixer port and filter output (red: closed-form segment envelope)", "t", "s", "voltage", "V"),
                    Panel(f"Bounds ({st_oeb}) and estimates ({STATUS_ESTIMATED})", "t", "s", "|error|", "V",
                          y_scale="log")], series, values, contract,
                   ("REST start with warm_up indicator (D-9)" if initial_state == "rest" else
                    f"initial state {initial_state!r}", sc.note or "EXAMPLE scene",
                    "front end: " + FRONT_END_EXAMPLE["status"]),
                   ("fmcwsim.stage5.simulate", "fmcwsim.if_cascade.sections", "fmcwsim.if_motion.propagate_extended"),
                   _wave2_validity(ext.validity_note), {"input": PLANE_MIXER, "output": PLANE_FILTER_OUT},
                   engine_result=ext)


# ---------------------------------------------------- instrument W2: CW respiration equivalent input (6.2b, oracle J)
def _harmonic_series(pred, panel):
    f = _ro(pred.harmonic_frequencies_hz)
    return [Series("input |a_n| (Jacobi-Anger, a_0 incl. dc)", f, _ro(np.abs(pred.input_coefficients_v)), "Hz", "V",
                   "deterministic_value", STATUS_DETERMINISTIC, PLANE_EQUIV_INPUT, panel, "stem", color="0.45"),
            Series("output |H(n f_r) a_n|", f, _ro(np.abs(pred.output_coefficients_v)), "Hz", "V",
                   "deterministic_value", STATUS_DETERMINISTIC, PLANE_FILTER_OUT, panel, "stem", color="tab:blue")]


def _resp_values(inp, pred):
    return {
        "model": (inp.model, "", "parameter", STATUS_PARAMETER),
        "beta_rad": (float(inp.beta_rad), "rad", "parameter", STATUS_PARAMETER),
        "rate_hz": (float(inp.rate_hz), "Hz", "parameter", STATUS_PARAMETER),
        "n_max": (int(pred.n_max), "1", "parameter", STATUS_PARAMETER),
        "harmonic_amplitude_factor": (tuple(float(x) for x in pred.amplitude_factor), "1", "deterministic_transfer",
                                      STATUS_DETERMINISTIC),
        "harmonic_phase_shift_rad": (tuple(float(x) for x in pred.phase_shift_rad), "rad", "deterministic_transfer",
                                     STATUS_DETERMINISTIC),
        "group_delay_dc_s": (float(pred.group_delay_dc_s), "s", "deterministic_transfer", STATUS_DETERMINISTIC),
        "truncation_output_bound_v": (float(pred.truncation_output_bound_v), "V", "bound", STATUS_BOUND),
        "coefficient_error_bound_v": (float(pred.coefficient_error_bound_v), "V", "bound", STATUS_BOUND),
        "butterworth_leading_order": (None if pred.butterworth_leading_order is None else
                                      tuple(float(x) for x in pred.butterworth_leading_order), "1", "estimate",
                                      STATUS_ESTIMATED),
        "butterworth_exact_ratio": (None if pred.butterworth_exact_ratio is None else
                                    tuple(float(x) for x in pred.butterworth_exact_ratio), "1",
                                    "deterministic_transfer", STATUS_DETERMINISTIC),
        "input_rounding_estimate_v": (float(inp.rounding_estimate_v), "V", "estimate", STATUS_ESTIMATED),
    }


def _resp_contract(inp, pred, who, st, extra_limit):
    n_show = min(5, pred.amplitude_factor.shape[0])
    ratios = ", ".join(f"n={k}: |H| = {pred.amplitude_factor[k]:.4g}" for k in range(n_show))
    return _contract(
        "What does an IF filter do to the slow phase-modulated CW baseband of a breathing-like displacement?",
        f"Jacobi-Anger (stated before the run): the input is a line spectrum at n f_r (f_r = {inp.rate_hz:g} Hz, beta "
        f"= {inp.beta_rad:.4g} rad, {pred.n_max + 1} harmonics kept); each line is scaled by H(n f_r): {ratios}; after "
        f"the start-up transient the output follows the filtered line sum",
        "x: time t (s); y: voltage (V). Input plane: " + PLANE_EQUIV_INPUT + ". Output plane: " + PLANE_FILTER_OUT
        + ". Panel 2: harmonic magnitudes |a_n| and |H a_n| (V) vs n f_r (Hz).",
        f"{inp.model}; band = output_v +- output_error_bound_v [{st}]",
        "after warm_up the output stays inside the band around the Jacobi-Anger steady state (the steady-state "
        "deviation bound covers the transient and the truncation)",
        "a low-pass with f_c well above the significant harmonics passes the waveform; a high-pass (DC block) removes "
        "a_0 and distorts the waveform when its corner is not far below f_r",
        "EQUIVALENT IF-node input (R6.1A-06 (a)): NOT an end-to-end respiratory target simulation; ideal LTI chain; "
        "REST start; EXAMPLE values; " + extra_limit,
        "the steady-state and transient effect of this EXAMPLE chain on this EXAMPLE equivalent input",
        "any respiration-rate estimate or physiological statement (Stage 8 / not modelled); any SNR (a slow phase "
        "modulation SNR is NOT EVALUATED by 6.4b)",
        f"Why does an AC-coupling high-pass well below f_r still change the waveform although it passes the "
        f"fundamental? ({who})")


def respiration_view(spec: RespirationSpec, chain, *, initial_state="rest", n_max=None) -> InstrumentResult:
    """CW-respiration equivalent-input instrument (6.2b): if_motion.respiration_if_input (DERIVED input bounds) through
    ONE 6.1 filter by if_motion.filter_equivalent_input (method P), with the Jacobi-Anger harmonic prediction
    (CWHarmonicPrediction) and the steady state y_ss. A multi-section chain: cascade_propagation."""
    _check_resp(spec)
    name, filt = _single_section(chain, "respiration_view")
    inp = spec.engine_input()
    eq = _mo.filter_equivalent_input(filt, inp, initial_state=initial_state,
                                     output_tolerance_v=float(spec.output_tolerance_v), n_max=n_max)
    y = eq.filtered
    pred = eq.prediction
    t = _ro(inp.t_s)
    st = _status_filtered(y, "output_error_bound_v", bool(eq.output_bound_conditional))
    series = [Series("equivalent input u(t)", t, _ro(inp.u_v), "s", "V", "deterministic_value", STATUS_DETERMINISTIC,
                     PLANE_EQUIV_INPUT, 0, color="0.55")]
    series += _filtered_series(t, y, st, PLANE_FILTER_OUT)
    series.append(Series("Jacobi-Anger steady state y_ss", t, _ro(eq.steady_state_v), "s", "V", "deterministic_value",
                         STATUS_DETERMINISTIC, PLANE_FILTER_OUT, 0, color="tab:red"))
    series += _mask_series(t, y, PLANE_FILTER_OUT)
    series += _harmonic_series(pred, 1)
    values = _resp_values(inp, pred)
    values.update({
        "filter": (f"{name}: {filter_label(filt)}", "", "parameter", STATUS_PARAMETER),
        "max_output_error_bound_v": (float(np.max(y.output_error_bound_v)), "V", "bound", st),
        "max_steady_state_deviation_bound_v": (None if eq.steady_state_deviation_bound_v is None else
                                               float(np.max(eq.steady_state_deviation_bound_v)), "V", "bound",
                                               STATUS_BOUND),
        "output_bound_conditional": (bool(eq.output_bound_conditional), "", "indicator", STATUS_INDICATOR),
        "warm_up_fraction": (float(np.mean(y.warm_up)), "1", "indicator", STATUS_INDICATOR),
    })
    return _result("respiration_view", "CW respiration: equivalent IF-node input through the IF filter (6.2b)",
                   [Panel("Equivalent input, filtered output and Jacobi-Anger steady state", "t", "s", "voltage",
                          "V"),
                    Panel("Harmonic lines n f_r (Jacobi-Anger)", "n f_r", "Hz", "|coefficient|", "V")],
                   series, values, _resp_contract(inp, pred, "respiration_view", st, "one 6.1 filter"),
                   (inp.model, "REST start (D-9)" if initial_state == "rest" else f"initial state {initial_state!r}"),
                   ("fmcwsim.if_motion.respiration_if_input", "fmcwsim.if_motion.filter_equivalent_input",
                    "fmcwsim.if_motion.cw_harmonic_prediction (inside)"),
                   _wave2_validity(eq.validity_note), {"input": PLANE_EQUIV_INPUT, "output": PLANE_FILTER_OUT},
                   engine_result=eq)


# --------------------------------------------------------------- instrument W3: cascade propagation (6.3, any chain)
def _vc06_bound_clause(contract):
    """VC-06 (nb_int): the cascade band is a BOUND; append the clause that excludes reading it as CERTIFIED."""
    contract["not_justified"] = contract["not_justified"] + "; reading the BOUND band as a CERTIFIED enclosure"
    return contract


def cascade_propagation(spec: RespirationSpec, chain, *, initial_state="rest", n_max=None) -> InstrumentResult:
    """Time-domain propagation of the respiration equivalent input through ANY IFChain (HPF, G_v, LPF, post) by
    6.3 if_iq.propagate_chain (the ONE realization if_cascade.combined_state_space), with the declared input bounds
    DERIVED by if_motion.respiration_if_input (sup |u|, sup |u'|, sup |u''|; 6.6 route ROUTE_63_RESP) and the
    Jacobi-Anger steady state of if_motion.cw_harmonic_prediction(chain, ...). Bounds: STATUS_BOUND (exact-arithmetic
    bounds under DERIVED declarations, 6.3 section 5; not labelled CERTIFIED by the engine)."""
    _check_resp(spec)
    ch = _as_chain(chain)
    inp = spec.engine_input()
    t = _ro(inp.t_s)
    res = _iqf.propagate_chain(ch, np.array(inp.t_s, dtype=np.float64), np.array(inp.u_v, dtype=np.float64),
                               initial_state=initial_state, input_sup_v=inp.sup_bound_v,
                               input_lipschitz_v_per_s=inp.lipschitz_bound_v_per_s,
                               curvature_v_per_s2=inp.curvature_bound_v_per_s2, input_error_bound_v=0.0,
                               output_tolerance_v=float(spec.output_tolerance_v))
    pred = _mo.cw_harmonic_prediction(ch, inp, n_max=n_max)
    yss = _ro(pred.evaluate(np.array(inp.t_s)))
    series = [Series("equivalent input u(t)", t, _ro(inp.u_v), "s", "V", "deterministic_value", STATUS_DETERMINISTIC,
                     PLANE_EQUIV_INPUT, 0, color="0.55")]
    series += _filtered_series(t, res, STATUS_BOUND, PLANE_CHAIN_OUT)
    series.append(Series("Jacobi-Anger steady state y_ss (chain)", t, yss, "s", "V", "deterministic_value",
                         STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, 0, color="tab:red"))
    series += _mask_series(t, res, PLANE_CHAIN_OUT, reset=False)
    series += _harmonic_series(pred, 1)
    values = _resp_values(inp, pred)
    values.update({
        "chain": (chain_label(ch), "", "parameter", STATUS_PARAMETER),
        "max_output_error_bound_v": (float(np.max(res.output_error_bound_v)), "V", "bound", STATUS_BOUND),
        "max_roundoff_estimate_v": (float(np.max(res.roundoff_estimate_v)), "V", "estimate", STATUS_ESTIMATED),
        "memory_horizon_s": (float(res.memory_horizon_s), "s", "bound", STATUS_BOUND),
        "warm_up_fraction": (float(np.mean(res.warm_up)), "1", "indicator", STATUS_INDICATOR),
        "declared_bounds": (_ro_map(res.declared), "", "parameter", STATUS_PARAMETER),
        "declared_bounds_status": ("DERIVED by if_motion.respiration_if_input (closed forms E2)", "", "parameter",
                                   STATUS_PARAMETER),
    })
    return _result("cascade_propagation", "Cascade propagation of the respiration equivalent input (6.3)",
                   [Panel("Equivalent input, chain output and Jacobi-Anger steady state", "t", "s", "voltage", "V"),
                    Panel("Harmonic lines n f_r (Jacobi-Anger, chain)", "n f_r", "Hz", "|coefficient|", "V")],
                   series, values, _vc06_bound_clause(_resp_contract(inp, pred, "cascade_propagation", STATUS_BOUND,
                                                  "multi-section chain (one realization, combined_state_space)")),
                   (inp.model, "REST start (D-9)" if initial_state == "rest" else f"initial state {initial_state!r}",
                    "ideal cascade, no loading (D-3)"),
                   ("fmcwsim.if_motion.respiration_if_input", "fmcwsim.if_iq.propagate_chain",
                    "fmcwsim.if_motion.cw_harmonic_prediction"),
                   _wave2_validity(res.validity_note), {"input": PLANE_EQUIV_INPUT, "output": PLANE_CHAIN_OUT},
                   engine_result=res)


# --------------------------------------------------------------------------- instrument W4: I/Q branches (6.3)
def iq_view(run: SceneRun, chain_i, chain_q=None, *, initial_state="rest", include_offsets=True) -> InstrumentResult:
    """I/Q filtering of a Stage 5 quadrature result (6.3 if_iq.filter_iq): the two PHYSICAL branch voltages (with the
    configured offsets) through chain_i and chain_q (chain_q None: chain_i), their bounds (STATUS_BOUND: DERIVED
    declarations), indicators, and the composed steady-state prediction (desired / image / image ratio per target,
    DC). Stationary targets, sawtooth or CW (engine refusals otherwise)."""
    sc = _check_run_x(run, iq=True, who="iq_view")
    ci = _as_chain(chain_i)
    cq = ci if chain_q is None else _as_chain(chain_q)
    res = _iqf.filter_iq(ci, cq, run.stage5, initial_state=initial_state,
                         output_tolerance_v=float(sc.output_tolerance_v), include_offsets=include_offsets)
    t = run.t_s
    zss = np.asarray(res.predicted_complex_steady_v)
    steady = np.asarray(res.steady_window, dtype=bool)
    series = []
    for k, (br, o, pred_part) in enumerate((("I", res.i, zss.real), ("Q", res.q, zss.imag))):
        series.append(Series(f"{br} branch input (Stage 5 + offset)", t, _ro(o.input_v), "s", "V",
                             "deterministic_value", STATUS_DETERMINISTIC, PLANE_MIXER, k, color="0.55"))
        series += _filtered_series(t, o, STATUS_BOUND, PLANE_CHAIN_OUT, k, f"{br} output_v")
        series.append(Series(f"{br} steady-state prediction (steady_window)", t, _ro(np.where(steady, pred_part,
                                                                                               np.nan)), "s", "V",
                             "deterministic_value", STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, k, color="tab:red"))
        series += _mask_series(t, o, PLANE_CHAIN_OUT, k, reset=False)
    pr_txt = tuple(
        f"{p.name}: f = {p.frequency_hz:.6g} Hz, A = {p.amplitude_v:.4g} V, desired factor "
        f"{abs(p.response.desired_factor[0]):.4g}, image factor {abs(p.response.image_factor[0]):.4g}, image ratio "
        f"{float(p.response.image_ratio_db[0]):.2f} dB" for p in res.predictions)
    values = {
        "chain_i": (chain_label(ci), "", "parameter", STATUS_PARAMETER),
        "chain_q": (chain_label(cq), "", "parameter", STATUS_PARAMETER),
        "coefficient_a": (complex(res.coefficient_a), "1", "parameter", STATUS_PARAMETER),
        "coefficient_b": (complex(res.coefficient_b), "1", "parameter", STATUS_PARAMETER),
        "offsets_v": (complex(res.coefficient_c_v), "V", "parameter", STATUS_PARAMETER),
        "image_ratio_mixer": (float(res.image_ratio_mixer), "1 (power ratio)", "deterministic_value",
                              STATUS_DETERMINISTIC),
        "target_predictions": (pr_txt, "", "deterministic_value", STATUS_DETERMINISTIC),
        "dc_prediction_v": (complex(res.dc_prediction_v), "V", "deterministic_value", STATUS_DETERMINISTIC),
        "prediction_complete": (bool(res.prediction_complete), "", "indicator", STATUS_INDICATOR),
        "prediction_omitted": (tuple(res.prediction_omitted), "", "indicator", STATUS_INDICATOR),
        "steady_horizon_s": (float(res.steady_horizon_s), "s", "bound", STATUS_BOUND),
        "steady_window_fraction": (float(np.mean(steady)), "1", "indicator", STATUS_INDICATOR),
        "max_output_error_bound_i_v": (float(np.max(res.i.output_error_bound_v)), "V", "bound", STATUS_BOUND),
        "max_output_error_bound_q_v": (float(np.max(res.q.output_error_bound_v)), "V", "bound", STATUS_BOUND),
        "excluded_regions": (tuple(res.excluded_regions), "", "parameter", STATUS_PARAMETER),
    }
    contract = _contract(
        "What do two (possibly mismatched) IF chains do to the I and Q branches, and how much image appears?",
        "composed steady state (stated before the run): " + "; ".join(pr_txt) + f"; DC {complex(res.dc_prediction_v):.4g}"
        f" V; mixer image ratio |b|^2/|a|^2 = {float(res.image_ratio_mixer):.4g}",
        "x: mixer time t (s); y: branch voltage (V). Input plane: " + PLANE_MIXER + " (physical I and Q ports). "
        "Output plane: " + PLANE_CHAIN_OUT + ".",
        "physical branch voltages (complex_difference_v is a representation and is not filtered, R6.0-03); bands = "
        "output +- bound [BOUND: DERIVED declarations, not certified]",
        "inside steady_window the outputs follow the red predictions (Re and Im of the composed complex steady "
        "state)",
        "equal chains keep the mixer image ratio; mismatched chains change it with frequency (image_ratio_view)",
        "stationary targets, sawtooth or CW; the u and s regions are not filtered here (excluded_regions); R5.4-01 "
        "OPEN: an HPF removes DC from leakage, offsets and self-mixing alike; EXAMPLE values",
        "the I/Q outputs and image of this EXAMPLE scene",
        "any laboratory I/Q imbalance (UNKNOWN); a complex spectrum estimate (Stage 8)"
        "; reading the BOUND band as a CERTIFIED enclosure",
        "Why does a gain or phase mismatch create an image at -f_b, and why can a chain mismatch make it worse at "
        "some frequencies only?")
    return _result("iq_view", "I/Q branches through two IF chains (6.3)",
                   [Panel("I branch", "t", "s", "voltage", "V"), Panel("Q branch", "t", "s", "voltage", "V")],
                   series, values, contract,
                   ("REST start (D-9)" if initial_state == "rest" else f"initial state {initial_state!r}",
                    sc.note or "EXAMPLE scene", "ideal cascade (D-3)"),
                   ("fmcwsim.stage5.simulate", "fmcwsim.if_iq.filter_iq"), _wave2_validity(res.validity_note),
                   {"input": PLANE_MIXER, "output": PLANE_CHAIN_OUT}, engine_result=res)


def image_ratio_view(chain_i, chain_q=None, *, gain_error=0.0, phase_error_rad=0.0, f_min_hz=1.0, f_max_hz=1.0e4,
                     n_points=801) -> InstrumentResult:
    """Image-to-desired power ratio after the two chains vs line frequency (6.3 if_iq.iq_line_response with the
    mixer coefficients a, b of iq.iq_coefficients(gain_error, phase_error_rad)), beside the mixer value |b|^2/|a|^2,
    and |H_I|, |H_Q| (dB). Deterministic transfer; no scene."""
    ci = _as_chain(chain_i)
    cq = ci if chain_q is None else _as_chain(chain_q)
    f1 = _real("f_min_hz", f_min_hz, 0.0, lo_open=True)
    f2 = _real("f_max_hz", f_max_hz, f1, lo_open=True)
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)) or not 2 <= n_points <= 100001:
        raise ValueError("n_points must be an integer in [2, 100001]")
    a, b, _c = _iqm.iq_coefficients(gain_error, phase_error_rad)
    f = np.logspace(math.log10(f1), math.log10(f2), int(n_points))
    resp = _iqf.iq_line_response(ci, cq, f, a, b)
    fr = _ro(f)
    mix_db = 10.0 * math.log10(resp.image_ratio_mixer) if resp.image_ratio_mixer > 0.0 else -math.inf
    series = [Series("image ratio after the chains", fr, _ro(resp.image_ratio_db), "Hz", "dB", "deterministic_transfer",
                     STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, 0, color="tab:blue"),
              Series("mixer image ratio |b|^2/|a|^2", _ro([f1, f2]), _ro([mix_db, mix_db]), "Hz", "dB",
                     "deterministic_value", STATUS_DETERMINISTIC, PLANE_MIXER, 0, "hline", color="k"),
              Series("|H_I| (dB)", fr, _ro(20.0 * np.log10(np.abs(resp.h_i))), "Hz", "dB", "deterministic_transfer",
                     STATUS_DETERMINISTIC, PLANE_TRANSFER, 1, color="tab:green"),
              Series("|H_Q| (dB)", fr, _ro(20.0 * np.log10(np.abs(resp.h_q))), "Hz", "dB", "deterministic_transfer",
                     STATUS_DETERMINISTIC, PLANE_TRANSFER, 1, color="tab:orange")]
    k = int(np.argmax(resp.image_ratio_db))
    values = {"chain_i": (chain_label(ci), "", "parameter", STATUS_PARAMETER),
              "chain_q": (chain_label(cq), "", "parameter", STATUS_PARAMETER),
              "gain_error": (float(gain_error), "1", "parameter", STATUS_PARAMETER),
              "phase_error_rad": (float(phase_error_rad), "rad", "parameter", STATUS_PARAMETER),
              "image_ratio_mixer": (float(resp.image_ratio_mixer), "1 (power ratio)", "deterministic_value",
                                    STATUS_DETERMINISTIC),
              "image_ratio_mixer_db": (mix_db, "dB", "deterministic_value", STATUS_DETERMINISTIC),
              "worst_image_ratio_db": (float(resp.image_ratio_db[k]), "dB", "deterministic_transfer",
                                       STATUS_DETERMINISTIC),
              "worst_image_frequency_hz": (float(f[k]), "Hz", "coordinate", STATUS_DETERMINISTIC),
              "formula": (resp.formula, "", "parameter", STATUS_PARAMETER)}
    contract = _contract(
        "How large is the image of a line at f after the I and Q chains, versus the mixer image alone?",
        f"equal chains: the mixer value {mix_db:.2f} dB at every f; mismatched chains: the image grows where H_I and "
        f"H_Q differ most (near and above the cutoffs)",
        "x: line frequency f (Hz, log); y: image-to-desired power ratio (dB); panel 2: |H_I|, |H_Q| (dB). Planes: "
        + PLANE_MIXER + " -> " + PLANE_CHAIN_OUT,
        "steady-state power ratio of the image line (-f) to the desired line (+f) of the complex output I' + j Q'",
        f"worst ratio {float(resp.image_ratio_db[k]):.2f} dB at {float(f[k]):.4g} Hz vs mixer {mix_db:.2f} dB",
        "chain matching matters as much as mixer balance near the cutoff",
        "steady state; ideal chains; composed formula of 6.3 (DERIVED); EXAMPLE imbalance and chains",
        "the image ratio of these EXAMPLE chains and imbalance", "any laboratory I/Q receiver (UNKNOWN)"
        "; anything beyond the steady-state ratio of one line (transients, noise and offsets are not in this figure; "
        "see iq_view)",
        "Why is the image ratio of two identical chains independent of frequency?")
    return _result("image_ratio_view", "Image ratio vs frequency (6.3)",
                   [Panel("Image-to-desired ratio", "f", "Hz", "ratio", "dB", x_scale="log"),
                    Panel("Branch transfers", "f", "Hz", "|H|", "dB", x_scale="log")], series, values, contract,
                   ("steady state", "EXAMPLE imbalance"), ("fmcwsim.iq.iq_coefficients", "fmcwsim.if_iq.iq_line_response"),
                   VALIDITY_NOTE, {"input": PLANE_MIXER, "output": PLANE_CHAIN_OUT}, engine_result=resp)


# --------------------------------------------------------------------------- instrument W5: DC-block transient (6.3)
def dc_block_view(chain, *, t_max_s=None, n_points=801, levels=(0.10, 0.01)) -> InstrumentResult:
    """AC coupling / DC block transient of a whole chain (6.3): exact unit-step response of the chain
    (if_iq.chain_step_response, combined_state_space), the DC transfer H_chain(0) (if_iq.dc_residual: 0 with an HPF),
    the descriptive settling times of if_iq.step_settling (grid based, an ESTIMATE) and, for a first-order (RC)
    high-pass section, the closed form of if_iq.first_order_settling."""
    ch = _as_chain(chain)
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)) or not 2 <= n_points <= 20001:
        raise ValueError("n_points must be an integer in [2, 20001]")
    sett = _iqf.step_settling(ch, levels=tuple(levels))
    dc = _iqf.dc_residual(ch)
    lev_t = [float(sett[f"t_{lv:g}"]) for lv in levels]
    if t_max_s is None:
        fin = [x for x in lev_t if math.isfinite(x) and x > 0.0]
        tmax = 1.5 * max(fin) if fin else float(sett["horizon_s"])
    else:
        tmax = _real("t_max_s", t_max_s, 0.0, lo_open=True)
    t = np.linspace(0.0, tmax, int(n_points))
    s = _iqf.chain_step_response(ch, t)
    fo = None
    if ch.hpf is not None and ch.hpf.order == 1:
        fo = _iqf.first_order_settling(ch.hpf.fc_hz)
    series = [Series("chain unit-step response s(t)", _ro(t), _ro(s), "s", "1", "deterministic_value",
                     STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, 0, color="tab:blue"),
              Series("s(inf) = H_chain(0)", _ro([0.0, tmax]), _ro([dc, dc]), "s", "1", "deterministic_transfer",
                     STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, 0, "hline", color="k"),
              Series("settling times (descriptive, grid)", _ro([x for x in lev_t if math.isfinite(x)]),
                     _ro([0.0] * sum(math.isfinite(x) for x in lev_t)), "s", "1", "estimate", STATUS_ESTIMATED,
                     PLANE_CHAIN_OUT, 0, "vline", color="tab:red")]
    values = {"chain": (chain_label(ch), "", "parameter", STATUS_PARAMETER),
              "dc_transfer": (dc, "1", "deterministic_transfer", STATUS_DETERMINISTIC),
              "settling_reference": (float(sett["reference"]), "1", "estimate", STATUS_ESTIMATED),
              "settling_reference_definition": (sett["reference_definition"], "", "parameter", STATUS_PARAMETER)}
    for lv, x in zip(levels, lev_t):
        values[f"t_settle_{lv:g}_s"] = (x, "s", "estimate", STATUS_ESTIMATED)
    if fo is not None:
        values.update({"rc_tau_s": (float(fo["tau_s"]), "s", "deterministic_value", STATUS_DETERMINISTIC),
                       "rc_t_10pct_s": (float(fo["t_10pct_s"]), "s", "deterministic_value", STATUS_DETERMINISTIC),
                       "rc_t_1pct_s": (float(fo["t_1pct_s"]), "s", "deterministic_value", STATUS_DETERMINISTIC)})
    contract = _contract(
        "How long does the chain take to forget a DC step (AC coupling), and what DC does it pass?",
        f"H_chain(0) = {dc:.6g} (0 with an HPF: the DC block forgets any DC step); a first-order RC DC block decays as "
        f"exp(-t/tau) and reaches 10 % at 2.303 tau, 1 % at 4.605 tau",
        "x: time after the step t (s); y: chain output per unit input step (1); plane: " + PLANE_CHAIN_OUT,
        "exact step response of the whole chain (HPF, G_v, LPF, post) from rest",
        ", ".join(f"t({lv:g}) = {x:.4g} s" for lv, x in zip(levels, lev_t)) + " [ESTIMATED, grid based]"
        + (f"; RC closed form tau = {float(fo['tau_s']):.4g} s" if fo is not None else ""),
        "a slow DC block needs many time constants before the beat of a CW / slowly modulated signal is undistorted",
        "descriptive settling (LAST violation of the band, grid + bisection); not a validity mask; EXAMPLE chain; "
        "R5.4-01 OPEN: a DC block removes DC from leakage, offsets and self-mixing alike and does not attribute it",
        "the step behaviour and DC transfer of this EXAMPLE chain",
        "which DC source (leakage, offset, self-mixing) is removed (not attributable, R5.4-01)",
        "Why does lowering the DC-block corner improve the waveform of a slow respiration signal but lengthen the "
        "start-up transient?")
    return _result("dc_block_view", "DC block (AC coupling) transient of the chain (6.3)",
                   [Panel("Chain unit-step response", "t", "s", "s(t)", "1")], series, values, contract,
                   ("ideal cascade from rest (D-3)", "EXAMPLE chain"),
                   ("fmcwsim.if_iq.chain_step_response", "fmcwsim.if_iq.step_settling", "fmcwsim.if_iq.dc_residual",
                    "fmcwsim.if_iq.first_order_settling"), VALIDITY_NOTE, {"output": PLANE_CHAIN_OUT},
                   engine_result=sett)


# --------------------------------------------------------- instrument W6: LPF vs LPF + HPF respiration distortion (6.3)
def respiration_distortion(spec: RespirationSpec, chain_lpf, chain_lpf_hpf, *, n_periods=2.0,
                           n_points=2001) -> InstrumentResult:
    """Steady-state per-harmonic CW-respiration prediction (6.3 if_iq.cw_respiration_prediction) through an LPF-only
    chain and an LPF + HPF chain: I(t) of the unfiltered and of both filtered line sums (RespirationPrediction
    .waveforms), and |H(n f_r)| per harmonic for both chains. beta from if_motion.respiration_if_input; complex A =
    amplitude_v exp(j phase0_rad) (static phase of the CW baseband). The dc_v of the spec is not part of this 6.3
    prediction (its output is H(0) dc_v, reported separately)."""
    _check_resp(spec)
    c1, c2 = _as_chain(chain_lpf), _as_chain(chain_lpf_hpf)
    n_periods = _real("n_periods", n_periods, 0.0, lo_open=True)
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)) or not 2 <= n_points <= 100001:
        raise ValueError("n_points must be an integer in [2, 100001]")
    inp = spec.engine_input()
    A = complex(spec.amplitude_v) * complex(math.cos(spec.phase0_rad), math.sin(spec.phase0_rad))
    p1 = _iqf.cw_respiration_prediction(c1, beta_rad=inp.beta_rad, amplitude_v=A, f_r_hz=spec.rate_hz)
    p2 = _iqf.cw_respiration_prediction(c2, beta_rad=inp.beta_rad, amplitude_v=A, f_r_hz=spec.rate_hz)
    t = np.linspace(0.0, n_periods / spec.rate_hz, int(n_points))
    i0, _q0 = p1.waveforms(t, filtered=False)
    i1, _q1 = p1.waveforms(t, filtered=True)
    i2, _q2 = p2.waveforms(t, filtered=True)
    tr = _ro(t)
    series = [Series("I(t) unfiltered line sum", tr, _ro(i0), "s", "V", "deterministic_value", STATUS_DETERMINISTIC,
                     PLANE_EQUIV_INPUT, 0, color="0.55"),
              Series("I(t) after LPF chain", tr, _ro(i1), "s", "V", "deterministic_value", STATUS_DETERMINISTIC,
                     PLANE_CHAIN_OUT, 0, color="tab:blue"),
              Series("I(t) after LPF + HPF chain", tr, _ro(i2), "s", "V", "deterministic_value", STATUS_DETERMINISTIC,
                     PLANE_CHAIN_OUT, 0, color="tab:red"),
              Series("|H(n f_r)| LPF", _ro(p1.frequency_hz), _ro(p1.amplitude_ratio), "Hz", "1",
                     "deterministic_transfer", STATUS_DETERMINISTIC, PLANE_TRANSFER, 1, "stem", color="tab:blue"),
              Series("|H(n f_r)| LPF + HPF", _ro(p2.frequency_hz), _ro(p2.amplitude_ratio), "Hz", "1",
                     "deterministic_transfer", STATUS_DETERMINISTIC, PLANE_TRANSFER, 1, "stem", color="tab:red")]
    nshow = min(6, p2.harmonics.shape[0])
    values = {"chain_lpf": (chain_label(c1), "", "parameter", STATUS_PARAMETER),
              "chain_lpf_hpf": (chain_label(c2), "", "parameter", STATUS_PARAMETER),
              "beta_rad": (float(inp.beta_rad), "rad", "parameter", STATUS_PARAMETER),
              "amplitude_v": (A, "V (complex, static phase included)", "parameter", STATUS_PARAMETER),
              "n_harmonics": (int(p1.harmonics.shape[0]), "1", "parameter", STATUS_PARAMETER),
              "amplitude_ratio_lpf": (tuple(float(x) for x in p1.amplitude_ratio), "1", "deterministic_transfer",
                                      STATUS_DETERMINISTIC),
              "amplitude_ratio_lpf_hpf": (tuple(float(x) for x in p2.amplitude_ratio), "1", "deterministic_transfer",
                                          STATUS_DETERMINISTIC),
              "phase_change_lpf_hpf_rad": (tuple(float(x) for x in p2.phase_change_rad), "rad",
                                           "deterministic_transfer", STATUS_DETERMINISTIC),
              "truncation_bound_lpf_v": (float(p1.truncation_bound_v), "V", "bound", STATUS_BOUND),
              "truncation_bound_lpf_hpf_v": (float(p2.truncation_bound_v), "V", "bound", STATUS_BOUND),
              "dc_output_lpf_v": (_iqf.dc_residual(c1) * float(spec.dc_v), "V", "deterministic_value",
                                  STATUS_DETERMINISTIC),
              "dc_output_lpf_hpf_v": (_iqf.dc_residual(c2) * float(spec.dc_v), "V", "deterministic_value",
                                      STATUS_DETERMINISTIC)}
    contract = _contract(
        "Does an AC-coupling high-pass distort a slow CW respiration-like baseband that a low-pass alone passes?",
        "per harmonic n f_r (stated before the run): LPF " + ", ".join(f"{p1.amplitude_ratio[k]:.3g}"
                                                                  for k in range(nshow))
        + "; LPF + HPF " + ", ".join(f"{p2.amplitude_ratio[k]:.3g}" for k in range(nshow))
        + " (n = 0 is the DC term, removed by the HPF)",
        "x: time t (s) over the stated periods; y: I branch voltage (V). Panel 2: |H(n f_r)| (1) vs n f_r (Hz). Planes: "
        + PLANE_EQUIV_INPUT + " -> " + PLANE_CHAIN_OUT,
        "steady-state line sums (no start-up transient: see cascade_propagation for the time-domain propagation)",
        "the LPF curve follows the unfiltered one; the LPF + HPF curve loses its DC term and its low harmonics are "
        "attenuated and phase-shifted",
        "an HPF corner near f_r distorts the waveform shape; a corner far below f_r mostly removes the DC term",
        "steady state; ideal chains; I branch only shown (Q in the engine result); EQUIVALENT input model "
        "(R6.1A-06 (a)); EXAMPLE values",
        "the per-harmonic distortion of this EXAMPLE pair of chains",
        "any respiration-rate estimate or physiological statement"
        "; reading the steady-state line sums as the start-up transient (see cascade_propagation) or as an "
        "end-to-end radar record (equivalent input)",
        "Why is removing the DC term not the same as removing the static phase of the CW baseband?")
    return _result("respiration_distortion", "CW respiration: LPF vs LPF + HPF distortion (6.3)",
                   [Panel("I branch (steady-state line sums)", "t", "s", "voltage", "V"),
                    Panel("Harmonic transfer", "n f_r", "Hz", "|H|", "1")], series, values, contract,
                   (_mo.RESPIRATION_MODEL, "steady state (no transient)"),
                   ("fmcwsim.if_motion.respiration_if_input", "fmcwsim.if_iq.cw_respiration_prediction",
                    "fmcwsim.if_iq.dc_residual"), VALIDITY_NOTE,
                   {"input": PLANE_EQUIV_INPUT, "output": PLANE_CHAIN_OUT}, engine_result=(p1, p2))


# ---------------------------------------------------------------------- instrument W7: noise PSD and variance (6.4a)
def _noise_sources_6p4a(run, chain):
    ch = _as_chain(chain)
    src = []
    if run.scene.noise is not None:
        src.append(_nz.stage5_noise_source(run.stage5))
    if float(ch.e_n_v_per_sqrt_hz) > 0.0:
        src.append(_nz.amplifier_source(ch))
    if not src:
        raise ValueError("noise_psd: no noise source (the scene has no noise block and the chain has e_n = 0)")
    return tuple(src)


def noise_psd(run: SceneRun, chain, *, f_min_hz=1.0, f_max_hz=None, n_points=601,
              truncation="label") -> InstrumentResult:
    """Noise PSD before and after the chain and the output variance (6.4a, time-averaged second-order statistics):
    sources = the Stage 5 mixer noise of the scene (if_noise.stage5_noise_source, plane 'mixer') and the amplifier
    e_n of the chain (if_noise.amplifier_source, plane 'amplifier_input'); input PSDs at their planes and output PSDs
    (if_noise.output_psd), variance per source and component (if_noise.output_variance), chain B_n one-sided and
    beta_n = 2 B_n two-sided (if_noise.chain_noise_bandwidth). Real channel (one-sided densities, f >= 0)."""
    sc = _check_run_x(run, iq=False, who="noise_psd")
    ch = _as_chain(chain)
    sources = _noise_sources_6p4a(run, ch)
    f1 = _real("f_min_hz", f_min_hz, 0.0, lo_open=True)
    if f_max_hz is None:
        fcs = [float(s.fc_hz) for _n, s in _ca.sections(ch, "mixer")] or [f1 * 10.0]
        f2 = 20.0 * max(fcs)
    else:
        f2 = _real("f_max_hz", f_max_hz, f1, lo_open=True)
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)) or not 2 <= n_points <= 20001:
        raise ValueError("n_points must be an integer in [2, 20001]")
    f = np.logspace(math.log10(f1), math.log10(f2), int(n_points))
    fr = _ro(f)
    psds = tuple(_nz.output_psd(ch, s, f) for s in sources)
    var = _nz.output_variance(ch, sources, truncation=truncation)
    bn = _nz.chain_noise_bandwidth(ch, "mixer")
    series = []
    cols = ("tab:blue", "tab:orange", "tab:green", "tab:red")
    for k, (s, p) in enumerate(zip(sources, psds)):
        plane_in = PLANE_MIXER if s.plane == "mixer" else PLANE_AMP_IN
        series.append(Series(f"{s.name}: input PSD (plane {s.plane})", fr, _ro(p.input_psd_v2_hz), "Hz", "V^2/Hz",
                             "time_averaged", STATUS_DETERMINISTIC, plane_in, 0, color=cols[k % 4]))
        series.append(Series(f"{s.name}: output PSD |H|^2 S", fr, _ro(p.output_psd_v2_hz), "Hz", "V^2/Hz",
                             "time_averaged", STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, 1, color=cols[k % 4]))
    rows = tuple(f"{n}: variance {v:.4g} V^2 (error {e:.2g}, ESTIMATED) [{st}; {m}]" for n, v, e, st, m in
                 zip(var.names, var.variance_v2, var.error_v2, var.status, var.methods))
    values = {
        "chain": (chain_label(ch), "", "parameter", STATUS_PARAMETER),
        "sources": (tuple(f"{s.name} ({s.kind}, plane {s.plane})" for s in sources), "", "parameter",
                    STATUS_PARAMETER),
        "variance_rows": (rows, "V^2", "time_averaged", STATUS_DETERMINISTIC),
        "total_variance_v2": (float(var.total_variance_v2), "V^2", "time_averaged", STATUS_DETERMINISTIC),
        "evaluated_variance_v2": (float(var.evaluated_variance_v2), "V^2", "time_averaged", STATUS_DETERMINISTIC),
        "total_error_v2": (float(var.total_error_v2), "V^2", "estimate", STATUS_ESTIMATED),
        "complete": (bool(var.complete), "", "indicator", STATUS_INDICATOR),
        "total_note": (var.total_note, "", "parameter", STATUS_PARAMETER),
        "B_n_one_sided_hz": (float(bn.one_sided_hz), "Hz", "deterministic_value", STATUS_DETERMINISTIC),
        "beta_n_two_sided_hz": (float(bn.two_sided_hz), "Hz", "deterministic_value", STATUS_DETERMINISTIC),
        "B_n_reason": (bn.reason or "", "", "parameter", STATUS_PARAMETER),
        "B_n_bracket_hz": (tuple(float(x) for x in bn.one_sided_bracket_hz) if bn.one_sided_bracket_hz is not None
                           else None, "Hz", "estimate", STATUS_ESTIMATED),
        "sides_psd": (psds[0].sides, "", "parameter", STATUS_PARAMETER),
        "sides_variance": (var.sides, "", "parameter", STATUS_PARAMETER),
        "white_two_sided_convention": ("a one-sided white density e^2 is the two-sided (SDE) intensity S0 = e^2/2 "
                                       "(D-6, R6.0-12); B_n one-sided, beta_n = 2 B_n two-sided", "", "parameter",
                                       STATUS_PARAMETER),
        "independence": (var.independence, "", "parameter", STATUS_PARAMETER),
        "excluded_sources": (tuple(var.excluded_sources), "", "parameter", STATUS_PARAMETER),
    }
    if float(ch.e_n_v_per_sqrt_hz) > 0.0:
        e2 = float(ch.e_n_v_per_sqrt_hz) ** 2
        values["amplifier_e_n_one_sided_v2_hz"] = (e2, "V^2/Hz (one-sided)", "parameter", STATUS_PARAMETER)
        values["amplifier_e_n_two_sided_s0_v2_hz"] = (e2 / 2.0, "V^2/Hz (two-sided S0 = e^2/2, D-6)", "parameter",
                                                      STATUS_PARAMETER)
    contract = _contract(
        "How much noise reaches the chain output, from which source, and with which side convention?",
        f"white input of one-sided density e^2 through the chain gives variance e^2 G^2 B_n-like integrals; chain B_n "
        f"= {float(bn.one_sided_hz):.6g} Hz (one-sided), beta_n = {float(bn.two_sided_hz):.6g} Hz (two-sided)",
        "x: frequency f (Hz, log); y: one-sided PSD (V^2/Hz, log). Panel 1: input PSDs at their planes (" + PLANE_MIXER
        + "; " + PLANE_AMP_IN + "); panel 2: output PSDs at " + PLANE_CHAIN_OUT,
        "time-averaged (steady-state) second-order statistics; sources independent and zero-mean (PROJECT "
        "ASSUMPTION), added in power",
        "total output variance " + f"{float(var.total_variance_v2):.4g} V^2 ({var.total_note})",
        "the chain shapes each input PSD by |H|^2 from its own plane; the amplifier e_n bypasses the HPF",
        "steady state (a REST start reaches it only after warm-up); excluded: " + "; ".join(var.excluded_sources)
        + "; swept-LO converted RF noise NOT EVALUATED (6.4c optional); EXAMPLE densities",
        "the output noise statistics of this EXAMPLE configuration",
        "a total receiver SNR (D-2) or any laboratory noise figure (UNKNOWN)",
        "Why is the amplifier noise not removed by the AC-coupling high-pass that precedes the amplifier?")
    return _result("noise_psd", "Noise PSD before / after the chain and output variance (6.4a)",
                   [Panel("Input PSDs (one-sided)", "f", "Hz", "PSD", "V^2/Hz", "log", "log"),
                    Panel("Output PSDs (one-sided)", "f", "Hz", "PSD", "V^2/Hz", "log", "log")], series, values,
                   contract, ("time average over the LO period commutes with the LTI chain (D4.1)",
                              "independent zero-mean sources (PROJECT ASSUMPTION)", sc.note or "EXAMPLE scene"),
                   ("fmcwsim.if_noise.stage5_noise_source", "fmcwsim.if_noise.amplifier_source",
                    "fmcwsim.if_noise.output_psd", "fmcwsim.if_noise.output_variance",
                    "fmcwsim.if_noise.chain_noise_bandwidth"), _wave2_validity(var.validity_note),
                   {"input_mixer": PLANE_MIXER, "input_amplifier": PLANE_AMP_IN, "output": PLANE_CHAIN_OUT},
                   engine_result=(sources, psds, var, bn))


# ------------------------------------------------------------- instrument W8: one seeded observable realization (6.4b)
def white_sources(run: SceneRun, chain, *, include_converted=True):
    """The 6.4b WhiteNoiseSource tuple of a noisy real-channel scene and chain, and the notes of what is not a white
    source: additive_if (one-sided density sqrt(e^2) of the scene, band edge = additive band; plane mixer), amplifier
    (if_noise_paths.amplifier_source, when e_n > 0), converted_rf for a CW LO only (6.4a stage5_noise_source level of
    'converted_difference', accepted only when it is ONE constant positive level on [0, W) and zero above: band edge
    W). A swept-LO converted RF noise is not a white source (NOT EVALUATED, OQ-5.5-1)."""
    sc = _check_run_x(run, iq=False, who="white_sources")
    ch = _as_chain(chain)
    out, notes = [], []
    if sc.noise is not None and float(sc.noise[0]) > 0.0:
        out.append(_nzp.WhiteNoiseSource("Stage 5 additive IF noise", "mixer", math.sqrt(float(sc.noise[0])),
                                         "additive_if", band_edge_hz=float(sc.noise[1])))
    if float(ch.e_n_v_per_sqrt_hz) > 0.0:
        out.append(_nzp.amplifier_source(ch))
    if sc.noise is not None and float(sc.noise[2]) > 0.0:
        if not include_converted:
            notes.append("converted RF noise: excluded by the caller")
        elif sc.lo_kind == "swept":
            notes.append("converted RF noise for a swept LO: not a white source (NOT EVALUATED; OQ-5.5-1, 6.4c)")
        else:
            src = _nz.stage5_noise_source(run.stage5)
            lv = np.asarray(src.levels_v2_hz["converted_difference"], dtype=float)
            ed = np.asarray(src.edges_hz, dtype=float)
            pos = np.flatnonzero(np.isfinite(lv) & (lv > 0.0))
            if (pos.size == 1 and pos[0] == 0 and np.all(np.isfinite(lv)) and np.all(lv[1:] == 0.0)
                    and math.isfinite(ed[1])):
                out.append(_nzp.WhiteNoiseSource("Stage 5 converted RF noise (CW LO)", "mixer", math.sqrt(lv[0]),
                                                 "converted_rf", band_edge_hz=float(ed[1])))
            else:
                notes.append("converted RF noise (CW LO): the 6.4a level is not one constant level on [0, W); not "
                             "represented as a white source here")
    return tuple(out), tuple(notes)


def _deterministic_part(run, chain, who):
    """(engine result with output_v, its kind of route) of the SAME single-filter chain: if_chain.propagate for
    stationary sawtooth / CW, if_motion.propagate_extended otherwise (field 'difference', REST start)."""
    sc = run.scene
    _name, filt = _single_section(chain, who)
    tol = float(sc.output_tolerance_v)
    if not sc.is_moving and sc.waveform in ("sawtooth", "cw"):
        r5 = run.stage5
        fld = "total" if r5.total_output_evaluated else "difference"
        kw = {"residual_tolerance_v": math.inf} if fld == "difference" else {}
        return _ic.propagate(filt, r5, field=fld, output_tolerance_v=tol, **kw), "fmcwsim.if_chain.propagate"
    ext = _mo.propagate_extended(filt, run.stage5, output_tolerance_v=tol, settling_policy="flag")
    return ext.filtered, "fmcwsim.if_motion.propagate_extended"


def observable_view(run: SceneRun, chain, *, seed=20261126, start="rest", include_converted=True) -> InstrumentResult:
    """One seeded realization of the observable IF at the chain output (6.4b if_noise_paths.observable_if): the
    deterministic filtered signal of the SAME single-filter chain (6.2a propagate or 6.2b propagate_extended, REST
    start) plus the filtered white noise of white_sources(run, chain) drawn from numpy PCG64(seed). Kind realization
    (with its seed); the predicted steady-state noise variance (Lyapunov) is shown as a +-1 sigma band
    (expected_value); the +-3 sigma Gaussian range is stated in words in the contract only (PROJECT ASSUMPTION),
    not drawn."""
    sc = _check_run_x(run, iq=False, noise=False, who="observable_view")
    ch = _as_chain(chain)
    srcs, notes = white_sources(run, ch, include_converted=include_converted)
    if not srcs:
        raise ValueError("observable_view: no white noise source (scene noise block and chain e_n absent)")
    det, route = _deterministic_part(run, ch, "observable_view")
    ob = _nzp.observable_if(ch, np.array(run.t_s), det, sources=srcs, seed=seed, start=start,
                            deterministic_provenance=f"{route} of the same single-filter chain (edusim adapter)")
    t = run.t_s
    sig = math.sqrt(float(ob.noise_variance_v2))
    series = [Series("observable IF = deterministic + noise (one realization)", t, _ro(ob.observable_v), "s", "V",
                     "realization", STATUS_REALIZATION, PLANE_CHAIN_OUT, 0, color="tab:blue"),
              Series("deterministic filtered IF", t, _ro(ob.deterministic_v), "s", "V", "deterministic_value",
                     STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, 0, color="k"),
              Series("noise realization", t, _ro(ob.noise_v), "s", "V", "realization", STATUS_REALIZATION,
                     PLANE_CHAIN_OUT, 1, color="tab:gray"),
              Series("+-1 sigma (steady-state prediction)", t, _ro(np.zeros(t.shape)), "s", "V", "expected_value",
                     STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, 1, "band", _ro(np.full(t.shape, -sig)),
                     _ro(np.full(t.shape, sig)), "", "tab:green"),
              Series("noise warm_up", t, _ro(ob.noise_warm_up), "s", "1", "indicator", STATUS_INDICATOR,
                     PLANE_CHAIN_OUT, 1, "mask", color="tab:orange"),
              Series("masked", t, _ro(ob.masked), "s", "1", "indicator", STATUS_INDICATOR, PLANE_CHAIN_OUT, 0, "mask",
                     color="tab:red")]
    values = {
        "seed": (int(ob.seed), "", "parameter", STATUS_PARAMETER),
        "rng": (ob.rng, "", "parameter", STATUS_PARAMETER),
        "start": (ob.start, "", "parameter", STATUS_PARAMETER),
        "sources": (tuple(f"{s.name} ({s.category}, plane {s.plane}, {s.density_v_per_sqrt_hz:.4g} V/sqrt(Hz) "
                          f"one-sided)" for s in srcs), "", "parameter", STATUS_PARAMETER),
        "not_included": (notes, "", "parameter", STATUS_PARAMETER),
        "noise_variance_v2": (float(ob.noise_variance_v2), "V^2", "expected_value", STATUS_DETERMINISTIC),
        "per_source_v2": (_ro_map({k: float(v) for k, v in ob.per_source_v2.items()}), "V^2", "expected_value",
                          STATUS_DETERMINISTIC),
        "white_approximation_error_fraction_total": (ob.white_approximation_error_fraction_total, "1", "estimate",
                                                     STATUS_ESTIMATED),
        "deterministic_route": (route, "", "parameter", STATUS_PARAMETER),
        "deterministic_provenance": (ob.deterministic_provenance, "", "parameter", STATUS_PARAMETER),
        "noise_warm_up_fraction": (float(np.mean(ob.noise_warm_up)), "1", "indicator", STATUS_INDICATOR),
    }
    contract = _contract(
        "What does one noisy realization of the filtered IF look like, and how wide is the noise predicted to be?",
        f"steady-state noise standard deviation sigma = {sig:.4g} V at the chain output (Lyapunov, white input model); "
        f"about 99.7 % of the steady-state noise samples within +-3 sigma IF Gaussian (PROJECT ASSUMPTION)",
        "x: mixer time t (s); y: voltage (V). Plane: " + PLANE_CHAIN_OUT + ". Panel 2: the noise realization alone "
        "with the +-1 sigma band.",
        f"ONE realization (seed {int(ob.seed)}, {ob.rng}); a different seed gives a different realization with the "
        f"same statistics",
        "after the noise warm-up the realization spreads around the deterministic IF with the predicted sigma",
        "the filter narrows the noise bandwidth and smooths the realization",
        "Gaussian white input model (PROJECT ASSUMPTION; band-limited sources approximated as white, fraction "
        "reported); excluded noise kinds: TX/LO phase noise, leakage-path noise, 1/f; EXAMPLE densities",
        "this SYNTHETIC realization and its predicted variance",
        "a measured IF record; a detection or estimation result (Stage 8); a total receiver SNR (D-2)"
        "; reading this one realization as an expected or typical record; reading the +-1 sigma band as a bound "
        "(samples outside it are expected)",
        "Why do two realizations with different seeds look different although they have the same variance?")
    return _result("observable_view", "One seeded realization of the observable IF (6.4b)",
                   [Panel("Observable IF (realization) and its deterministic part", "t", "s", "voltage", "V"),
                    Panel("Noise realization and predicted +-1 sigma", "t", "s", "voltage", "V")], series, values,
                   contract, ("Gaussian white sources (PROJECT ASSUMPTION, R6.0-14)", "independent sources",
                              sc.note or "EXAMPLE scene"),
                   (route, "fmcwsim.if_noise_paths.WhiteNoiseSource", "fmcwsim.if_noise_paths.amplifier_source",
                    "fmcwsim.if_noise.stage5_noise_source", "fmcwsim.if_noise_paths.observable_if"),
                   _wave2_validity(ob.validity_note), {"output": PLANE_CHAIN_OUT}, engine_result=ob)


# ----------------------------------------------------------------------------------- instrument W9: SNR meter (6.4b)
def _target_signal(run, chain, target):
    """('tone', f_b, A) or ('dc', None, d) of `target` (1-based) from the analytic lines (_lines): the tone line with
    the largest dwell, or the DC line (value constant within VALUE_REL_TOL)."""
    lines, _bands, _notes = _lines(run, chain)
    mine = [ln for ln in lines if ln.target == target]
    if not mine:
        raise ValueError(f"snr_meter: target {target} has no steady line in the record")
    ln = max(mine, key=lambda x: x.dwell_fraction)
    if ln.is_dc:
        return "dc", None, ln.input_max_v, ln
    return "tone", ln.frequency_hz, ln.input_max_v, ln


def snr_meter(run: SceneRun, chain, *, target=1, include_converted=True, respiration=False) -> InstrumentResult:
    """Filtered SNR at the chain output (6.4b if_noise_paths.filtered_snr, R6.0-06, D-2): case 'dc' (CW, stationary)
    or 'tone' (swept LO, the target's longest-dwell beat line), noise = white_sources(run, chain). NOT EVALUATED (with
    the engine reason) for respiration=True (case 'cw_respiration', a slow phase modulation) and for a swept LO
    whose converted RF noise is included (case 'swept_lo_converted', OQ-5.5-1). The engine's included / excluded
    lists and label are shown verbatim; an additive-noise-only SNR is never the total receiver SNR (D-2)."""
    sc = _check_run_x(run, iq=False, noise=True, who="snr_meter")
    ch = _as_chain(chain)
    r_if = float(run.stage5.if_impedance_ohm)
    lo = sc.lo_kind
    rf_noise = float(sc.noise[2]) > 0.0
    line = None
    if respiration:
        if lo != "cw":
            raise ValueError("snr_meter: respiration=True needs a CW scene (case 'cw_respiration' implies lo 'cw')")
        snr = _nzp.filtered_snr(ch, case="cw_respiration", lo=lo, r_if_ohm=r_if)
        srcs, notes = (), ()
    elif lo == "swept" and rf_noise and include_converted:
        snr = _nzp.filtered_snr(ch, case="swept_lo_converted", lo=lo, r_if_ohm=r_if)
        srcs, notes = (), ()
    else:
        srcs, notes = white_sources(run, ch, include_converted=include_converted)
        if not srcs:
            raise ValueError("snr_meter: no white noise source to include")
        case, fb, amp, line = _target_signal(run, ch, int(target))
        if case == "tone":
            snr = _nzp.filtered_snr(ch, case="tone", lo=lo, r_if_ohm=r_if, noise=srcs, f_b_hz=fb, amplitude_v=amp,
                                    excluded_noise=notes)
        else:
            snr = _nzp.filtered_snr(ch, case="dc", lo=lo, r_if_ohm=r_if, noise=srcs, dc_v=amp, excluded_noise=notes)
    ev = snr.status == _nzp.EVALUATED
    series = []
    if ev:
        series = [Series("signal power S", _ro([0.0]), _ro([snr.signal_power_w]), "1", "W", "deterministic_value",
                         STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, 0, "stem", color="tab:blue"),
                  Series("noise power N (included sources)", _ro([1.0]), _ro([snr.noise_power_w]), "1", "W",
                         "expected_value", STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, 0, "stem", color="tab:red")]
    values = {
        "status": (snr.status, "", "indicator", STATUS_INDICATOR),
        "reason": (snr.reason or "", "", "parameter", STATUS_PARAMETER),
        "case": (snr.case, "", "parameter", STATUS_PARAMETER),
        "lo": (snr.lo, "", "parameter", STATUS_PARAMETER),
        "snr": (snr.snr, "1", "deterministic_value", STATUS_DETERMINISTIC if ev else STATUS_NOT_EVALUATED),
        "snr_db": (snr.snr_db, "dB", "deterministic_value", STATUS_DETERMINISTIC if ev else STATUS_NOT_EVALUATED),
        "signal_power_w": (snr.signal_power_w, "W", "deterministic_value",
                           STATUS_DETERMINISTIC if ev else STATUS_NOT_EVALUATED),
        "noise_power_w": (snr.noise_power_w, "W", "expected_value",
                          STATUS_DETERMINISTIC if ev else STATUS_NOT_EVALUATED),
        "included_noise": (tuple(snr.included_noise), "", "parameter", STATUS_PARAMETER),
        "excluded_noise": (tuple(snr.excluded_noise), "", "parameter", STATUS_PARAMETER),
        "snr_label": (snr.snr_label, "", "parameter", STATUS_PARAMETER),
        "plane": (snr.plane + " (signal input plane " + snr.signal_input_plane + ")", "", "parameter",
                  STATUS_PARAMETER),
        "r_if_ohm": (r_if, "ohm", "parameter", STATUS_PARAMETER),
        "white_approximation_error_fraction": (snr.white_approximation_error_fraction, "1", "estimate",
                                               STATUS_ESTIMATED),
        "not_total_receiver_snr": ("this is the filtered SNR at the stated plane with the listed noise only; it is "
                                   "NOT the total receiver SNR (D-2)", "", "parameter", STATUS_PARAMETER),
    }
    if line is not None:
        values["signal_line"] = (_fmt_line(line), "", "deterministic_value", STATUS_DETERMINISTIC)
    title_status = f"SNR {snr.status}" + ("" if ev else f": {snr.reason}")
    contract = _contract(
        "What filtered SNR does this chain give at its output, with which noise included, and when is it NOT "
        "EVALUATED?",
        "S = |H(f_b)|^2 A^2 / (2 R_IF) (tone) or (H(0) d)^2 / R_IF (DC); N = sigma^2 / R_IF of the included white "
        "sources; NOT EVALUATED for a slow phase modulation (respiration) and for swept-LO converted RF noise",
        "panel: signal and noise powers (W) at the chain output, referred to R_IF; plane: " + PLANE_CHAIN_OUT,
        "ratio of a deterministic steady-state power to the steady-state noise power of the INCLUDED sources",
        title_status + (f"; SNR = {snr.snr_db:.2f} dB" if ev and snr.snr_db is not None else ""),
        "the filter lowers N (bandwidth) more than S when the line lies in its passband",
        "white-input model; listed exclusions (" + "; ".join(snr.excluded_noise) + "); EXAMPLE densities; "
        "steady state",
        "the filtered SNR at the stated plane for the listed noise (when EVALUATED)",
        "the total receiver SNR (D-2); any detection probability (Stage 8); any laboratory value (UNKNOWN)",
        "Why is an SNR built only from additive IF noise not the receiver SNR of an FMCW radar?")
    return _result("snr_meter", f"Filtered SNR meter (6.4b) - {snr.status}",
                   [Panel(title_status, "quantity (0 = S, 1 = N)", "1", "power", "W", y_scale="log")], series,
                   values, contract, ("white input model", "steady state", sc.note or "EXAMPLE scene"),
                   ("fmcwsim.if_noise_paths.filtered_snr", "fmcwsim.if_noise_paths.WhiteNoiseSource"),
                   _wave2_validity(snr.validity_note), {"output": PLANE_CHAIN_OUT, "signal_input": PLANE_MIXER},
                   engine_result=snr)


# --------------------------------------------------------------- instrument W10: anti-alias table, f_b,max (6.5)
def _target_delays(run):
    """Per-target echo delay tau_i (s): the max over finite instants of Stage 3 delays_s (engine field)."""
    d = np.atleast_2d(np.asarray(run.stage5.stage4.stage3.delays_s, dtype=float))
    return [float(np.nanmax(row)) for row in d]


def aaf_table(run: SceneRun, chain, *, fs_hz, r_max_m, v_max_mps=0.0, guard_hz=0.0,
              band_of_interest_hz=None) -> InstrumentResult:
    """Anti-alias view for a parametric ideal sampler f_s (EXAMPLE; 6.5): if_aaf.fb_max of the scene (S = B / T_c,
    tau_max = 2 R_max / c, tau_rx, tau_lo, |f_D|max = if_aaf.doppler_max_hz(v_max, f_max), guard), the out-of-band
    components built by the 6.5 constructors from the Stage 5 run (per target: beyond-range echo when tau_i > tau_max,
    the reset / turn-around transition beat, the sum region), if_aaf.alias_table (zones, folded images, aliased
    amplitudes) and if_aaf.noise_fold_fraction, with the chain magnitude vs f. Real channel; sawtooth, triangle or
    CW. Quantization and ADC effects are Stage 7; digital filtering after sampling is NOT equivalent to an analog
    anti-alias filter."""
    sc = _check_run_x(run, iq=False, who="aaf_table")
    if sc.waveform == "sfcw":
        raise ValueError("aaf_table: the 6.5 component constructors cover sawtooth, triangle and CW scenes")
    ch = _as_chain(chain)
    fs = _real("fs_hz", fs_hz, 0.0, lo_open=True)
    rmax = _real("r_max_m", r_max_m, 0.0, lo_open=True)
    w = make_waveform_x(sc)
    lin = sc.waveform in ("sawtooth", "triangle")
    S = float(w.cfg.B) / float(w.cfg.Tc) if lin else 0.0
    if float(v_max_mps) > 0.0 and float(sc.c_m_per_s) != float(_aa.C0):
        # coordinator fix NEW-01 (2026-11-26): if_aaf.doppler_max_hz hard-codes the vacuum C0, so for a scene with
        # another propagation speed its |f_D|max would be c0/c times off; refuse instead of displaying a wrong term
        raise ValueError(f"aaf_table: v_max_mps = {float(v_max_mps):g} m/s needs the vacuum propagation speed: "
                         f"if_aaf.doppler_max_hz uses c0 = {float(_aa.C0):g} m/s but this scene has c_m_per_s = "
                         f"{float(sc.c_m_per_s):g} m/s (EXAMPLE scaled scene); use v_max_mps = 0 or a scene with "
                         f"c_m_per_s = c0 (the moving-target views use the scene's c)")
    fdm = _aa.doppler_max_hz(float(v_max_mps), float(w.f_max)) if float(v_max_mps) > 0.0 else 0.0
    tau_max = 2.0 * rmax / float(sc.c_m_per_s)
    bud = _aa.fb_max(S, tau_max, tau_rx_s=sc.rx_delay_s, tau_lo_s=sc.lo_delay_s, f_doppler_max_hz=fdm,
                     guard_hz=float(guard_hz))
    if not lin and band_of_interest_hz is None and not float(bud.fb_max_hz) > 0.0:
        # nb_int fix V-04: the engine would refuse the empty band [0, 0] without naming a parameter
        raise ValueError(f"aaf_table: r_max_m = {rmax:g} m sets no band of interest for a CW scene (S = 0: range term "
                         f"0 Hz; f_b,max = {float(bud.fb_max_hz):g} Hz with v_max_mps = {float(v_max_mps):g}, guard_hz "
                         f"= {float(guard_hz):g}): give guard_hz > 0 or band_of_interest_hz (if_aaf.alias_table needs "
                         f"f_lo < f_hi; stage6_simulate refuses range_of_interest_m with a CW scene, rule C6)")
    boi = (0.0, float(bud.fb_max_hz)) if band_of_interest_hz is None else tuple(float(x) for x in band_of_interest_hz)
    tg = run.stage5.signal.targets
    env = np.atleast_2d(np.abs(np.asarray(tg.target_difference_envelope_v)))
    sam = np.atleast_2d(np.asarray(tg.target_sum_amplitude_v, dtype=float))
    comps, refused = [], []
    for i, tau in enumerate(_target_delays(run)):
        A = float(np.nanmax(env[i]))
        nm = f"target {i + 1}"
        if lin and tau > tau_max:
            comps.append(_aa.beyond_range_echo(f"{nm} beyond-range echo", S, tau, A, tau_max_s=tau_max,
                                               tau_rx_s=sc.rx_delay_s, tau_lo_s=sc.lo_delay_s))
        if lin:
            try:
                comps.append(_aa.transition_beat(f"{nm} transition beat", float(w.cfg.B), float(w.cfg.Tc), tau, A,
                                                 tau_rx_s=sc.rx_delay_s, tau_lo_s=sc.lo_delay_s,
                                                 waveform=sc.waveform, t_idle_s=float(sc.idle_s)))
            except ValueError as exc:
                refused.append(f"{nm} transition beat: REFUSED by if_aaf ({exc})")
        As = float(np.nanmax(sam[i]))
        comps.append(_aa.sum_component(f"{nm} sum region", float(sc.f0_hz), float(sc.bandwidth_hz), As,
                                       f_doppler_max_hz=fdm))
    tab = _aa.alias_table(ch, fs, tuple(comps), boi)
    try:
        fold = _aa.noise_fold_fraction(ch, fs)
        fold_v, fold_st = float(fold.fold_fraction), STATUS_DETERMINISTIC
    except ValueError as exc:
        fold, fold_v, fold_st = None, f"not evaluated: {exc}", STATUS_NOT_EVALUATED
    fhi = max([fs] + [float(r.f_hi_hz) for r in tab.rows if math.isfinite(r.f_hi_hz) and r.f_hi_hz < 50.0 * fs])
    f = np.linspace(0.0, 1.1 * fhi, 2001)
    resp = _ca.chain_response(ch, f, "mixer")
    series = [Series("|H_chain| (dB)", _ro(f), _ro(resp.mag_db), "Hz", "dB", "deterministic_transfer",
                     STATUS_DETERMINISTIC, PLANE_TRANSFER, 0, color="tab:blue"),
              Series("f_s / 2 (Nyquist, EXAMPLE f_s)", _ro([fs / 2.0]), _ro([0.0]), "Hz", "dB", "parameter",
                     STATUS_PARAMETER, PLANE_SAMPLER, 0, "vline", color="k"),
              Series("band of interest [0, f_b,max]", _ro(list(boi)), _ro([0.0, 0.0]), "Hz", "dB", "parameter",
                     STATUS_PARAMETER, PLANE_SAMPLER, 0, "span", color="tab:green")]
    for r in tab.rows:
        if r.is_tone and math.isfinite(r.gain_db):
            series.append(Series(f"{r.name} at {r.f_lo_hz:.5g} Hz -> alias {float(r.alias_frequency_hz):.5g} Hz",
                                 _ro([r.f_lo_hz]), _ro([r.gain_db]), "Hz", "dB", "deterministic_transfer",
                                 STATUS_DETERMINISTIC, PLANE_TRANSFER, 0, "marker", color="tab:red"))
    rows = tuple(
        f"{r.name} [{r.source}]: {r.f_lo_hz:.6g}"
        + ("" if r.is_tone else f"-{r.f_hi_hz:.6g}") + f" Hz, zones {r.zone_lo}-{r.zone_hi}, gain {r.gain_db:.2f} dB "
        f"(attenuation {r.attenuation_db:.2f} dB re |G_v|), lands in band {r.lands_in_band}, aliased into band "
        f"{r.aliased_into_band}, aliased amplitude {r.aliased_amplitude_v:.4g} V, steady state applicable "
        f"{r.steady_state_applicable}" for r in tab.rows)
    values = {
        "fs_hz": (fs, "Hz", "parameter", STATUS_PARAMETER),
        "nyquist_hz": (float(tab.nyquist_hz), "Hz", "parameter", STATUS_PARAMETER),
        "fb_max_hz": (float(bud.fb_max_hz), "Hz", "deterministic_value", STATUS_DETERMINISTIC),
        "nyquist_rate_min_hz": (float(bud.nyquist_rate_min_hz), "Hz", "deterministic_value", STATUS_DETERMINISTIC),
        "fb_max_terms": (f"range term {bud.range_term_hz:.6g} Hz + Doppler term {bud.doppler_term_hz:.6g} Hz + guard "
                         f"{bud.guard_hz:.6g} Hz; case {bud.case}", "", "deterministic_value", STATUS_DETERMINISTIC),
        "r_max_m": (rmax, "m", "parameter", STATUS_PARAMETER),
        "band_of_interest_hz": (boi, "Hz", "parameter", STATUS_PARAMETER),
        "alias_rows": (rows, "", "deterministic_transfer", STATUS_DETERMINISTIC),
        "components_refused": (tuple(refused), "", "indicator", STATUS_INDICATOR),
        "aliased_into_band": (tuple(r.name for r in tab.rows if r.aliased_into_band), "", "indicator",
                              STATUS_INDICATOR),
        "noise_fold_fraction": (fold_v, "1", "deterministic_value", fold_st),
        "sampler": (_aa.SCOPE_SAMPLING, "", "parameter", STATUS_PARAMETER),
        "not_equivalent_note": (_aa.NOT_EQUIVALENT_NOTE, "", "parameter", STATUS_PARAMETER),
    }
    contract = _contract(
        "Which out-of-band IF components fold into the band of interest at this sampling rate, and how much does the "
        "analog chain attenuate them first?",
        f"f_b,max = {float(bud.fb_max_hz):.6g} Hz -> minimum real-channel Nyquist rate {float(bud.nyquist_rate_min_hz):.6g}"
        f" Hz vs f_s = {fs:.6g} Hz (EXAMPLE); a component at f folds to |f - k f_s| (Nyquist zones)",
        "x: frequency f (Hz); y: |H_chain| (dB) from the mixer plane; markers: components; vertical line: f_s/2. Planes: "
        + PLANE_TRANSFER + " -> " + PLANE_SAMPLER,
        "steady-state chain gain at each component (tones) or band (chirps / bursts with their stated basis)",
        "components aliased into the band: " + (", ".join(r.name for r in tab.rows if r.aliased_into_band) or "none"),
        "only the ANALOG chain before the sampler can attenuate what would fold; after sampling the alias is "
        "indistinguishable from an in-band line",
        "ideal instantaneous sampler (quantization, jitter, aperture and ADC effects are Stage 7); EXAMPLE f_s; "
        "laboratory ADC UNKNOWN; " + _aa.NOT_EQUIVALENT_NOTE,
        "the alias bookkeeping of this EXAMPLE chain and f_s",
        "any laboratory ADC statement; that a digital filter after sampling could replace the analog anti-alias "
        "filter",
        "Why can a beyond-range echo appear as a false in-range target after sampling?")
    return _result("aaf_table", "Anti-alias table, f_b,max and fold fraction (6.5)",
                   [Panel("Chain magnitude and out-of-band components", "f", "Hz", "|H|", "dB")], series, values,
                   contract, ("ideal sampler (Stage 7 owns the ADC)", sc.note or "EXAMPLE scene"),
                   ("fmcwsim.if_aaf.fb_max", "fmcwsim.if_aaf.doppler_max_hz", "fmcwsim.if_aaf.beyond_range_echo",
                    "fmcwsim.if_aaf.transition_beat", "fmcwsim.if_aaf.sum_component", "fmcwsim.if_aaf.alias_table",
                    "fmcwsim.if_aaf.noise_fold_fraction", "fmcwsim.if_cascade.chain_response"),
                   VALIDITY_NOTE + " " + _aa.SCOPE_SAMPLING, {"transfer": PLANE_TRANSFER, "sampler": PLANE_SAMPLER},
                   engine_result=(bud, tuple(comps), tab, fold))


def aliasing_demo_view(chain, *, f_tone_hz, amplitude_v, fs_hz, n=64, phase_rad=0.0,
                       t_start_s=None) -> InstrumentResult:
    """Ideal-sampler aliasing demonstration (6.5 if_aaf.aliasing_demo): (a) the samples of an out-of-band tone equal
    those of its alias tone; (b) the analog chain attenuates the tone BEFORE sampling (samples of the chain output vs
    the predicted alias); (c) a digital filter after sampling treats the alias exactly like a true in-band tone - the
    explicit statement: digital filtering after sampling is NOT equivalent to analog anti-aliasing."""
    ch = _as_chain(chain)
    d = _aa.aliasing_demo(ch, f_tone_hz, amplitude_v, fs_hz, n, phase_rad=phase_rad, t_start_s=t_start_s)
    t = _ro(d.t_s)
    series = [Series("(a) samples of the out-of-band tone", t, _ro(d.samples_unfiltered_v), "s", "V",
                     "deterministic_value", STATUS_DETERMINISTIC, PLANE_SAMPLER, 0, "marker", color="tab:blue"),
              Series("(a) samples of the alias tone", t, _ro(d.samples_alias_tone_v), "s", "V", "deterministic_value",
                     STATUS_DETERMINISTIC, PLANE_SAMPLER, 0, color="tab:red"),
              Series("(b) samples of the ANALOG chain output", t, _ro(d.analog_output_samples_v), "s", "V",
                     "deterministic_value", STATUS_DETERMINISTIC, PLANE_SAMPLER, 1, "marker", color="tab:blue"),
              Series("(b) predicted alias |H(f)| A", t, _ro(d.predicted_alias_samples_v), "s", "V",
                     "deterministic_value", STATUS_DETERMINISTIC, PLANE_SAMPLER, 1, color="tab:red"),
              Series("(c) digital filter output: alias", t, _ro(d.digital_output_alias_v), "s", "V",
                     "deterministic_value", STATUS_DETERMINISTIC, PLANE_SAMPLER, 2, "marker", color="tab:blue"),
              Series("(c) digital filter output: true in-band tone", t, _ro(d.digital_output_true_v), "s", "V",
                     "deterministic_value", STATUS_DETERMINISTIC, PLANE_SAMPLER, 2, color="tab:red")]
    values = {"f_tone_hz": (float(d.f_tone_hz), "Hz", "parameter", STATUS_PARAMETER),
              "fs_hz": (float(d.fs_hz), "Hz", "parameter", STATUS_PARAMETER),
              "alias_hz": (float(d.alias_hz), "Hz", "deterministic_value", STATUS_DETERMINISTIC),
              "zone": (int(d.zone), "1", "deterministic_value", STATUS_DETERMINISTIC),
              "inverted": (bool(d.inverted), "", "deterministic_value", STATUS_DETERMINISTIC),
              "max_abs_diff_a_v": (float(d.max_abs_diff_a_v), "V", "deterministic_value", STATUS_DETERMINISTIC),
              "h_magnitude": (float(d.h_magnitude), "1", "deterministic_transfer", STATUS_DETERMINISTIC),
              "predicted_alias_amplitude_v": (float(d.predicted_alias_amplitude_v), "V", "deterministic_value",
                                              STATUS_DETERMINISTIC),
              "analog_discrimination_db": (float(d.analog_discrimination_db), "dB", "deterministic_value",
                                           STATUS_DETERMINISTIC),
              "digital_discrimination_db": (float(d.digital_discrimination_db), "dB", "deterministic_value",
                                            STATUS_DETERMINISTIC),
              "max_abs_diff_c_v": (float(d.max_abs_diff_c_v), "V", "deterministic_value", STATUS_DETERMINISTIC),
              "not_equivalent_note": (d.not_equivalent_note, "", "parameter", STATUS_PARAMETER)}
    contract = _contract(
        "Can anything after the sampler tell an aliased out-of-band tone from a true in-band tone?",
        f"a tone at {float(d.f_tone_hz):.6g} Hz sampled at {float(d.fs_hz):.6g} Hz has the samples of a tone at "
        f"{float(d.alias_hz):.6g} Hz (zone {int(d.zone)}); only the analog chain BEFORE the sampler attenuates it "
        f"(|H| = {float(d.h_magnitude):.4g})",
        "x: sample instants t_k (s); y: sample values (V); panels (a) raw samples, (b) analog chain output samples, "
        "(c) digital filter outputs. Plane: " + PLANE_SAMPLER,
        "ideal instantaneous samples (no quantization; Stage 7)",
        f"(a) max |difference| {float(d.max_abs_diff_a_v):.3g} V (identical up to rounding); (c) max |difference| "
        f"{float(d.max_abs_diff_c_v):.3g} V: the digital filter cannot discriminate (digital discrimination "
        f"{float(d.digital_discrimination_db):.3g} dB vs analog {float(d.analog_discrimination_db):.3g} dB)",
        d.not_equivalent_note,
        "ideal sampler; EXAMPLE tone, f_s and digital filter; " + _aa.SCOPE_SAMPLING,
        "the aliasing identities of an ideal sampler for this EXAMPLE",
        "that any post-sampling processing can undo aliasing; any laboratory ADC statement",
        "Why must the anti-alias filter be analog and placed before the sampler?")
    return _result("aliasing_demo_view", "Ideal-sampler aliasing demonstration (6.5)",
                   [Panel("(a) out-of-band tone vs alias tone: same samples", "t_k", "s", "sample", "V"),
                    Panel("(b) analog chain before the sampler", "t_k", "s", "sample", "V"),
                    Panel("(c) digital filter after the sampler: NOT equivalent", "t_k", "s", "sample", "V")],
                   series, values, contract, ("ideal sampler", "EXAMPLE values"), ("fmcwsim.if_aaf.aliasing_demo",),
                   VALIDITY_NOTE + " " + _aa.SCOPE_SAMPLING, {"sampler": PLANE_SAMPLER}, engine_result=d)


# ======================================================================= WAVE 2 (step 2): the full Stage 6 chain (6.6)
STAGE6_REQUEST = ("auto", "yes", "no")       # snr / realization / aaf requests of the stage6_simulate instrument
STAGE6_SETTLING = ("auto", "flag", "refuse")
STAGE6_TRUNCATION = ("auto", "refuse", "label")
STAGE6_DEFAULT_SEED = 20261126               # used only when the preset declares no seed and none is given


def stage6_route_table() -> tuple:
    """The 6.6 route table (stage6 module docstring and docs/reviews/6.6_integration_record.md section 2) as rows
    (input, chain, scene, block); the block text is the stage6 ROUTE_* constant the engine reports in
    Stage6Result.route, or the refusal. Kind parameter (a description of the engine, not a result)."""
    s = _s6
    return (
        ("Stage 5 real", "single filter (one 6.1 section, gain 1, no post)", "stationary sawtooth / CW",
         s.ROUTE_62A),
        ("Stage 5 real", "single filter", "moving targets, triangle, SFCW", s.ROUTE_62B),
        ("Stage 5 real", "multi-section (HPF and LPF, gain != 1, post)", "stationary sawtooth / CW",
         s.ROUTE_63_REAL),
        ("Stage 5 real", "multi-section", "moving targets, triangle, SFCW",
         "REFUSED (6.2b takes ONE filter; the 6.2a constituent catalogue is stationary-only)"),
        ("Stage 5 I/Q", "chain (I), chain_q (Q; default chain)", "stationary sawtooth / CW", s.ROUTE_63_IQ),
        ("Stage 5 I/Q", "any", "moving targets, triangle, SFCW", "REFUSED (no I/Q block for them)"),
        ("CW respiration equivalent IF-node input", "single filter", "-", s.ROUTE_62B_RESP),
        ("CW respiration equivalent IF-node input", "multi-section", "-", s.ROUTE_63_RESP),
        ("noise statistics", "any real chain", "Stage 5 noise block and / or chain e_n", s.ROUTE_NOISE),
        ("noise cross-check", "any real chain", "chain e_n", s.ROUTE_XCHECK),
        ("filtered SNR (requested)", "any real chain", "with a noise source", s.ROUTE_SNR),
        ("realization (requested)", "any real chain", "chain e_n only (REFUSED with the 5.5 mixer-noise PSD)",
         s.ROUTE_REAL),
        ("anti-alias analysis (requested)", "one real chain", "stationary real Stage 5 scene (REFUSED for moving "
         "targets, SFCW, I/Q)", s.ROUTE_AAF),
    )


def _preset_of(p):
    return preset(p) if isinstance(p, str) else p


def stage6_config(p, *, field=None, settling_policy=None, noise_truncation=None, snr="auto", snr_target=1,
                  realization="auto", seed=None, aaf="auto", fs_hz=None, r_max_m=None, run=None):
    """(stage6.Stage6Config, t) of a wave-2 preset (name or Preset): composition of engine constructors only.

    input: the preset's RespirationSpec as stage6.RespirationInput (t = its time axis), else the Stage 5
    configuration stage5_config_x(scene) (t = time_axis(scene)); chain = preset chain; chain_q = the Q-branch chain of
    an I/Q preset with lpf_q; output_tolerance_v = the scene's (or the respiration spec's) value.
    field None -> the stage6 default 'difference'. settling_policy 'auto'/None -> 'flag' on the 6.2b route (as
    moving_target_view), else the stage6 default 'refuse'. noise_truncation 'auto'/None -> the preset option
    'noise_truncation' when there is a noise source (noisy_sawtooth_swept_lo: 'label', as noise_psd), else the stage6
    default 'refuse'; an explicit value is passed unchanged (stage6 refuses it without a noise source, rule C6).
    snr: 'auto' requests it iff the input is a Stage 5 scene with a noise source (scene noise block or chain e_n);
    the signal is the target `snr_target` line of the analytic line spectrum (_lines: 'tone' f_b and peak amplitude,
    or 'dc' value), from `run` (a SceneRun of the scene; computed if None). 'yes' without a noise source passes a bare
    SNRSpec('tone') so that stage6 issues its own refusal. 'no': not requested.
    realization: 'auto' requests it iff the chain e_n > 0 and there is no Stage 5 noise block (6.6 refuses a
    realization with the 5.5 PSD); 'yes' always requests it (the refusal propagates). seed: the given seed, else the
    preset option 'seed', else STAGE6_DEFAULT_SEED.
    aaf: 'auto' requests it iff the preset declares fs_hz (option); 'yes' needs fs_hz (control or option).
    fs_hz / r_max_m override the preset options; the band of interest is [0, f_b,max] with f_b,max from
    if_aaf.fb_max(S, 2 R_max / c, tau_rx, tau_lo) for a linear FMCW scene with R_max (same rule as aaf_table), else
    [0, f_s / 2]. Every refusal of stage6.Stage6Config propagates unchanged (Stage6Refusal is a ValueError)."""
    p = _preset_of(p)
    for nm, v, opts in (("snr", snr, STAGE6_REQUEST), ("realization", realization, STAGE6_REQUEST),
                        ("aaf", aaf, STAGE6_REQUEST)):
        if v not in opts:
            raise ValueError(f"stage6_config: {nm} must be one of {opts}, got {v!r}")
    if settling_policy is not None and settling_policy not in STAGE6_SETTLING:
        raise ValueError(f"stage6_config: settling_policy must be one of {STAGE6_SETTLING}")
    if noise_truncation is not None and noise_truncation not in STAGE6_TRUNCATION:
        raise ValueError(f"stage6_config: noise_truncation must be one of {STAGE6_TRUNCATION}")
    chain = p.chain()
    rs = p.respiration
    sc = p.scene
    if rs is not None:
        _check_resp(rs)
        base = dict(respiration=_s6.RespirationInput(rs.amplitude_v, rs.wavelength_m, rs.displacement_m, rs.rate_hz,
                                                     rs.phase0_rad, rs.dc_v))
        t = rs.time_axis()
        tol = float(rs.output_tolerance_v)
    else:
        _check_scene_x(sc)
        base = dict(stage5=stage5_config_x(sc))
        t = time_axis(sc)
        tol = float(sc.output_tolerance_v)
        if sc.is_iq and p.lpf_q is not None:
            base["chain_q"] = p.chain_q()
    if field is not None:
        base["field"] = field
    route0 = _s6.plan_route(_s6.Stage6Config(chain=chain, output_tolerance_v=tol, **base))["deterministic"]
    if settling_policy in (None, "auto"):
        if route0 == _s6.ROUTE_62B:
            base["settling_policy"] = "flag"
    else:
        base["settling_policy"] = settling_policy
    has_s5_noise = sc is not None and rs is None and sc.noise is not None
    has_noise = has_s5_noise or float(chain.e_n_v_per_sqrt_hz) > 0.0
    if noise_truncation in (None, "auto"):
        if has_noise and "noise_truncation" in p.options:
            base["noise_truncation"] = p.options["noise_truncation"]
    else:
        base["noise_truncation"] = noise_truncation
    if snr == "yes" or (snr == "auto" and has_noise and rs is None):
        if not has_noise or rs is not None:
            base["snr"] = _s6.SNRSpec("tone")                  # stage6 refuses (no noise source / no r_if_ohm)
        else:
            r = _preset_run(p, run)
            case, fb, amp, _line = _target_signal(r, chain, int(snr_target))
            base["snr"] = (_s6.SNRSpec("tone", f_b_hz=fb, amplitude_v=amp) if case == "tone"
                           else _s6.SNRSpec("dc", dc_v=amp))
            del r
    if realization == "yes" or (realization == "auto" and float(chain.e_n_v_per_sqrt_hz) > 0.0
                                and not has_s5_noise):
        sd = seed if seed is not None else p.options.get("seed", STAGE6_DEFAULT_SEED)
        base["realization"] = _s6.RealizationSpec(int(sd))
    fs = fs_hz if fs_hz is not None else p.options.get("fs_hz")
    if aaf == "yes" or (aaf == "auto" and "fs_hz" in p.options):
        if fs is None:
            raise ValueError("stage6_config: aaf requested but no sampling rate (fs_hz control or preset option)")
        fs = _real("fs_hz", fs, 0.0, lo_open=True)
        rmax = r_max_m if r_max_m is not None else p.options.get("r_max_m")
        band = (0.0, fs / 2.0)
        if rmax is not None and sc is not None and sc.waveform in ("sawtooth", "triangle"):
            w = make_waveform_x(sc)
            bud = _aa.fb_max(float(w.cfg.B) / float(w.cfg.Tc), 2.0 * float(rmax) / float(sc.c_m_per_s),
                             tau_rx_s=sc.rx_delay_s, tau_lo_s=sc.lo_delay_s)
            band = (0.0, float(bud.fb_max_hz))
        base["aaf"] = _s6.AAFSpec(fs, band, range_of_interest_m=None if rmax is None else float(rmax))
    return _s6.Stage6Config(chain=chain, output_tolerance_v=tol, **base), t


def stage6_unused_controls(config, *, seed=None, fs_hz=None, r_max_m=None, snr_target=None, **_ignored):
    """Controls given to stage6_config that the resulting configuration does not use (stated in the result, never
    silently dropped): a seed without a realization, f_s / R_max without the AAF analysis or R_max without a range
    of interest, an SNR target without an SNR."""
    out = []
    if seed is not None and config.realization is None:
        out.append(f"seed = {seed!r}: not used (no realization requested)")
    if fs_hz is not None and config.aaf is None:
        out.append(f"fs_hz = {fs_hz!r}: not used (no AAF analysis requested)")
    if r_max_m is not None and (config.aaf is None or config.aaf.range_of_interest_m is None):
        out.append(f"r_max_m = {r_max_m!r}: not used (no AAF range of interest)")
    if snr_target not in (None, 1) and config.snr is None:
        out.append(f"snr_target = {snr_target!r}: not used (no SNR requested)")
    return tuple(out)


def _s6_bound_status(route, det, field):
    """Status of a routed bound field: 6.2a enclosure basis; 6.2b basis AND unconditional declared bounds; the 6.3
    routes give exact-arithmetic bounds under DERIVED declarations (STATUS_BOUND)."""
    if route == _s6.ROUTE_62A:
        return _bound_status(det, field)
    if route in (_s6.ROUTE_62B, _s6.ROUTE_62B_RESP):
        return _status_filtered(det.filtered, field, bool(det.output_bound_conditional))
    return STATUS_BOUND


def _s6_outputs(res):
    """One text line per Stage6Result output: field, kind (stage6 KINDS) and whether it is present."""
    out = []
    for k, kind in res.kinds.items():
        v = getattr(res, k, None)
        if k in res.route:
            state = "route: " + str(res.route[k])
        elif v is None or (isinstance(v, (tuple, str)) and len(v) == 0):
            state = "none" + (" (I/Q: see deterministic.i / .q)" if k == "output_v" and
                              res.route["deterministic"] == _s6.ROUTE_63_IQ else "")
        else:
            state = "present"
        out.append(f"{k}: kind {kind}; {state}")
    return tuple(out)


def stage6_simulate(config, t, *, preset_name="", unused=()) -> InstrumentResult:
    """Full Stage 6 chain (6.6 stage6.simulate, composition only): Stage 5 (or the labelled CW-respiration equivalent
    IF-node input) -> the routed deterministic block -> 6.4a noise statistics and the 6.4b cross-check -> optional
    filtered SNR, seeded realization and 6.5 anti-alias analysis. The result shows the route used for every output
    (stage6 ROUTE_* text) next to the route table (stage6_route_table), every output with its stage6 kind, and keeps
    the block statuses: CERTIFIED only from a certified 6.2a / 6.2b enclosure basis with unconditional declarations,
    BOUND for the 6.3 routes, NOT_EVALUATED for a NaN 6.4a total and for an SNR that is not computed. engine_result is
    the unchanged Stage6Result. Refusals (stage6.Stage6Refusal, a ValueError) propagate unchanged."""
    if not isinstance(config, _s6.Stage6Config):
        raise ValueError(f"stage6_simulate: expected a stage6.Stage6Config (edusim.stage6_config), got "
                         f"{type(config).__name__}")
    res = _s6.simulate(config, np.array(t, dtype=np.float64))
    rt = res.route
    det_route = rt["deterministic"]
    det = res.deterministic
    tt = _ro(res.t_s)
    K = res.kinds
    series, panels = [], []
    values = {"route_table": (stage6_route_table(), "", "parameter", STATUS_PARAMETER),
              "outputs_and_kinds": (_s6_outputs(res), "", "parameter", STATUS_PARAMETER)}
    for k, v in rt.items():
        values[f"route:{k}"] = (v, "", K["route"], STATUS_INDICATOR)
    values["route_note"] = (res.route_note or "(none for this route)", "", K["route_note"], STATUS_INDICATOR)
    values["chain"] = (chain_label(config.chain), "", "parameter", STATUS_PARAMETER)
    if config.chain_q is not None:
        values["chain_q"] = (chain_label(config.chain_q), "", "parameter", STATUS_PARAMETER)
    values["output_tolerance_v"] = (float(config.output_tolerance_v), "V", "parameter", STATUS_PARAMETER)
    values["field"] = (config.field, "", "parameter", STATUS_PARAMETER)
    values["residual_tolerance_v"] = (config.residual_tolerance_v, "V", "parameter", STATUS_PARAMETER)
    values["settling_policy"] = (config.settling_policy, "", "parameter", STATUS_PARAMETER)
    values["noise_truncation"] = (config.noise_truncation, "", "parameter", STATUS_PARAMETER)
    planes = {"output": PLANE_CHAIN_OUT}
    if det_route == _s6.ROUTE_63_IQ:
        planes["input"] = PLANE_MIXER
        for k, (br, o) in enumerate((("I", det.i), ("Q", det.q))):
            series.append(Series(f"{br} branch input (Stage 5 + offset)", tt, _ro(o.input_v), "s", "V",
                                 "deterministic_value", STATUS_DETERMINISTIC, PLANE_MIXER, k, color="0.55"))
            series += _filtered_series(tt, o, STATUS_BOUND, PLANE_CHAIN_OUT, k, f"{br} output_v")
            series += _mask_series(tt, o, PLANE_CHAIN_OUT, k, reset=False)
            panels.append(Panel(f"{br} branch: input and chain output (6.3 filter_iq)", "t", "s", "voltage", "V"))
            values[f"max_output_error_bound_{br.lower()}_v"] = (float(np.max(o.output_error_bound_v)), "V", "bound",
                                                               STATUS_BOUND)
        values["excluded_regions"] = (tuple(det.excluded_regions), "", "parameter", STATUS_PARAMETER)
    else:
        obj = det.filtered if det_route in (_s6.ROUTE_62B, _s6.ROUTE_62B_RESP) else det
        if res.respiration_input is not None:
            u, uname, uplane = res.respiration_input.u_v, "equivalent input u(t)", PLANE_EQUIV_INPUT
        else:
            fld = config.field if det_route in (_s6.ROUTE_62A, _s6.ROUTE_62B) else "difference"
            u = res.stage5.total_v if fld == "total" else res.stage5.difference_v
            uname, uplane = f"Stage 5 {fld}_v (chain input)", PLANE_MIXER
        planes["input"] = uplane
        st = _s6_bound_status(det_route, det, "output_error_bound_v")
        series.append(Series(uname, tt, _ro(u), "s", "V", "deterministic_value", STATUS_DETERMINISTIC, uplane, 0,
                             color="0.55"))
        series += _filtered_series(tt, obj, st, PLANE_CHAIN_OUT)
        series += _mask_series(tt, obj, PLANE_CHAIN_OUT, reset=hasattr(obj, "reset_memory"))
        panels.append(Panel("Chain input and output_v +- output_error_bound_v (" + det_route.split(" (")[0] + ")",
                            "t", "s", "voltage", "V"))
        values["max_output_error_bound_v"] = (float(np.max(obj.output_error_bound_v)), "V", "bound", st)
        values["warm_up_fraction"] = (float(np.mean(obj.warm_up)), "1", "indicator", STATUS_INDICATOR)
        if det_route in (_s6.ROUTE_62A, _s6.ROUTE_62B):
            tdb = np.asarray(det.total_deviation_bound_v, dtype=float)
            tdb = tdb[np.isfinite(tdb)]
            values["max_total_deviation_bound_v"] = (
                float(np.max(tdb)) if tdb.size else math.nan, "V", "bound",
                _s6_bound_status(det_route, det, "total_deviation_bound_v") if config.field == "difference"
                else STATUS_NOT_CERTIFIED)
    if res.declared_input is None:
        values["declared_input"] = ("none: the routed 6.2a / 6.2b block derives its own input bounds", "",
                                    K["declared_input"], STATUS_INDICATOR)
    else:
        dk = tuple(sorted(str(k) for k in dict(res.declared_input)))
        values["declared_input"] = (dk, "", K["declared_input"], STATUS_BOUND)
    # ---- noise statistics (6.4a) and the 6.4b cross-check
    nz = res.noise
    if nz is None:
        values["noise"] = (_s6.NOT_REQUESTED + " (no Stage 5 noise block and chain e_n = 0)", "", K["noise"],
                           STATUS_INDICATOR)
    else:
        tot = float(nz.total_variance_v2)
        values["noise_total_variance_v2"] = (tot, "V^2", K["noise"],
                                             STATUS_DETERMINISTIC if math.isfinite(tot) else STATUS_NOT_EVALUATED)
        values["noise_total_note"] = (str(nz.total_note), "", "indicator", STATUS_INDICATOR)
        values["noise_rows"] = (tuple(f"{n}: {float(v):.6g} V^2 [{s}; {m}]" for n, v, s, m in
                                      zip(nz.names, np.asarray(nz.variance_v2), nz.status, nz.methods)),
                                "V^2", K["noise"], STATUS_DETERMINISTIC if math.isfinite(tot) else
                                STATUS_NOT_EVALUATED)
        values["noise_sides"] = (nz.sides, "", "parameter", STATUS_PARAMETER)
        xa = res.noise_cross_check.get("amplifier_e_n")
        if xa is not None:
            values["xcheck_relative_difference_independent"] = (float(xa["relative_difference_independent"]), "1",
                                                                K["noise_cross_check"], STATUS_ESTIMATED)
            values["xcheck_relative_difference_plumbing"] = (float(xa["relative_difference"]), "1",
                                                             K["noise_cross_check"], STATUS_ESTIMATED)
        xs = res.noise_cross_check.get("stage5_noise")
        if xs is not None:
            values["xcheck_stage5_noise"] = (str(xs["status"]), "", "indicator", STATUS_INDICATOR)
    values["excluded_noise_sources"] = (tuple(res.excluded_noise_sources), "", K["excluded_noise_sources"],
                                        STATUS_INDICATOR)
    # ---- filtered SNR (6.4b)
    s = res.snr
    ev = s is not None and s.status == _nzp.EVALUATED
    values["snr_note"] = (res.snr_note, "", K["snr_note"], STATUS_INDICATOR)
    if config.snr is not None:
        values["snr_case"] = (config.snr.case, "", "parameter", STATUS_PARAMETER)
        values["snr"] = (s.snr if ev else None, "1", K["snr"], STATUS_DETERMINISTIC if ev else STATUS_NOT_EVALUATED)
        values["snr_db"] = (s.snr_db if ev else None, "dB", K["snr"],
                            STATUS_DETERMINISTIC if ev else STATUS_NOT_EVALUATED)
        if s is not None:
            values["snr_label"] = (s.snr_label, "", "parameter", STATUS_PARAMETER)
        values["not_total_receiver_snr"] = ("a filtered SNR at the stated plane with the listed noise only; NEVER the "
                                            "total receiver SNR (D-2)", "", "parameter", STATUS_PARAMETER)
    # ---- one seeded realization (6.4b)
    ob = res.realization
    if ob is not None:
        k = len(panels)
        series += [Series("observable IF (one realization)", tt, _ro(ob.observable_v), "s", "V", K["realization"],
                          STATUS_REALIZATION, PLANE_CHAIN_OUT, k, color="tab:blue"),
                   Series("deterministic part (routed block output_v)", tt, _ro(ob.deterministic_v), "s", "V",
                          "deterministic_value", STATUS_DETERMINISTIC, PLANE_CHAIN_OUT, k, color="k"),
                   Series("noise warm_up", tt, _ro(ob.noise_warm_up), "s", "1", "indicator", STATUS_INDICATOR,
                          PLANE_CHAIN_OUT, k, "mask", color="tab:orange")]
        panels.append(Panel(f"One seeded realization (seed {int(ob.seed)}, 6.4b observable_if)", "t", "s",
                            "voltage", "V"))
        values["seed"] = (int(ob.seed), "", "parameter", STATUS_PARAMETER)
        values["rng"] = (ob.rng, "", "parameter", STATUS_PARAMETER)
        values["realization_noise_variance_v2"] = (float(ob.noise_variance_v2), "V^2", "expected_value",
                                                   STATUS_DETERMINISTIC)
    # ---- anti-alias analysis (6.5)
    if res.alias_table is not None:
        a = config.aaf
        values["fs_hz"] = (float(a.fs_hz), "Hz", "parameter", STATUS_PARAMETER)
        values["band_of_interest_hz"] = (tuple(float(x) for x in a.band_of_interest_hz), "Hz", "parameter",
                                         STATUS_PARAMETER)
        values["alias_rows"] = (tuple(
            f"{r.name}: [{r.f_lo_hz:.6g}, {r.f_hi_hz:.6g}] Hz -> alias {r.alias_frequency_hz:.6g} Hz, attenuation "
            f"{r.attenuation_db:.4g} dB, aliased amplitude {r.aliased_amplitude_v:.4g} V"
            + (", LANDS IN BAND" if r.lands_in_band else "") for r in res.alias_table.rows), "", K["alias_table"],
            STATUS_DETERMINISTIC)
        values["fold_fraction_white_mixer_plane"] = (float(res.fold.fold_fraction), "1", K["fold"],
                                                     STATUS_DETERMINISTIC)
        if res.fb_max is not None:
            values["fb_max_hz"] = (float(res.fb_max.fb_max_hz), "Hz", K["fb_max"], STATUS_DETERMINISTIC)
    tail = []
    for nm, req in (("snr", config.snr), ("realization", config.realization), ("aaf", config.aaf)):
        if req is None:
            tail.append(f"{nm} not requested")
    values["not_requested"] = (tuple(tail), "", "indicator", STATUS_INDICATOR)
    values["controls_not_used"] = (tuple(unused), "", "indicator", STATUS_INDICATOR)
    contract = _contract(
        "Which engine block does the integrated Stage 6 chain use for this scene, and what does each output (with its "
        "kind) say?",
        "route (from the 6.6 route table, before the run): " + det_route + "; noise: " + rt["noise"] + "; SNR: "
        + rt["snr"] + "; realization: " + rt["realization"] + "; AAF: " + rt["aaf"],
        "x: time t (s); y: voltage (V). Input plane: " + planes["input"] + ". Output plane: " + PLANE_CHAIN_OUT
        + ". Bands: output_v +- output_error_bound_v.",
        "a composition of the unchanged 6.2a-6.5 blocks; every output keeps its block's kind, bounds, masks and "
        "warm-up",
        "the route printed in the values equals the route-table row of this scene; " + (res.snr_note or ""),
        "the chain output follows the input filtered by the routed block; noise, SNR and aliasing are the stated "
        "analyses of the same chain",
        "EXAMPLE scene and chain; 6.4c not wired (swept-LO converted noise NOT EVALUATED); I/Q noise, multi-section "
        "chains for moving / triangle / SFCW and AAF of I/Q or moving scenes are REFUSED; " + (res.route_note or
                                                                                                 "no route caveat"),
        "the outputs of this SYNTHETIC composition with their kinds and statuses",
        "a measurement; a total receiver SNR (D-2); a digital filter after sampling as an analog anti-alias filter; "
        "any laboratory value (UNKNOWN)",
        "Why does the same Stage 5 scene need a different engine block when the chain gains a second section?")
    calls = ("fmcwsim.stage6.simulate", "fmcwsim.stage6.plan_route") + tuple(
        "fmcwsim." + v.split(" ")[1].split("(")[0] for k, v in rt.items() if v != _s6.NOT_REQUESTED)
    return _result("stage6_simulate", "Full Stage 6 chain (6.6 stage6.simulate)" +
                   (f" - {preset_name}" if preset_name else ""), panels, series, values, contract,
                   ("composition only (6.6): no new bound, transfer or statistic", "REST start (D-9)",
                    "ideal cascade (D-3)", "EXAMPLE values; laboratory values UNKNOWN"), calls,
                   _wave2_validity(res.validity_note), planes, engine_result=res)


# ------------------------------------------------------------------------------------------ wave-2 EXAMPLE presets
_T0_BIN = 3.0 * 2.0 ** -24                  # exact binary record start (6.2b test grids; every cell width bitwise equal)
_DT_BIN = 2.0 ** -17                        # 7.63 us exact binary step
_DT_SFCW = 2.0 ** -14                       # 61 us exact binary step


def _xp(name, title, description, scene, lpf, instruments, **kw):
    return Preset(name, title, description, scene, lpf, instruments=tuple(instruments), **kw)


def _preset_moving_saw():
    sc = ExtendedScene("scaled sawtooth, moving target", "sawtooth", 1.0e3, 4.0e3, 10e-3, 2.25e-3, 1.0e3,
                       c_m_per_s=1000.0, targets=((0.8, 1.0, 0.3),), rx_delay_s=0.25e-3, lo_delay_s=0.1e-3,
                       t_start_s=_T0_BIN, t_step_s=_DT_BIN, n_samples=3000, output_tolerance_v=0.05,
                       note=_SCALED_NOTE)
    return _xp("moving_target_sawtooth", "Scaled sawtooth, target at 0.8 m receding at 0.3 m/s",
               "waveform.example_scaled('sawtooth'); one target 0.8 m, v = +0.3 m/s (receding), exact delay model; "
               "record 22.9 ms (one reset and idle inside); Butterworth-4 LPF 1.5 kHz (EXAMPLE)", sc,
               FilterSpec("butterworth", 4, 1500.0), ("moving_target_view", "stage6_simulate"))


def _preset_triangle():
    sc = ExtendedScene("scaled triangle, moving target", "triangle", 1.0e3, 4.0e3, 10e-3, 0.0, 1.0e3,
                       c_m_per_s=1000.0, targets=((0.8, 1.0, 1.0),), rx_delay_s=0.25e-3, lo_delay_s=0.1e-3,
                       t_start_s=_T0_BIN, t_step_s=_DT_BIN, n_samples=3000, output_tolerance_v=0.05,
                       note=_SCALED_NOTE)
    return _xp("triangle_moving_target", "Scaled triangle, target at 0.8 m receding at 1 m/s",
               "waveform.example_scaled('triangle') (up 10 ms, down 10 ms); one target 0.8 m, v = +1 m/s: the up and "
               "down beats differ by twice the Doppler shift; Butterworth-4 LPF 1.5 kHz (EXAMPLE)", sc,
               FilterSpec("butterworth", 4, 1500.0), ("moving_target_view", "stage6_simulate"))


def _preset_sfcw():
    sc = ExtendedScene("scaled SFCW, stationary target", "sfcw", 1.0e3, step_hz=500.0, n_steps=8, dwell_s=25e-3,
                       c_m_per_s=1000.0, targets=((0.3, 1.0, 0.0),), rx_delay_s=0.25e-3, lo_delay_s=0.1e-3,
                       t_start_s=_T0_BIN, t_step_s=_DT_SFCW, n_samples=1700, output_tolerance_v=0.01,
                       note=_SCALED_NOTE)
    return _xp("sfcw_stationary_target", "Scaled SFCW (8 steps of 500 Hz, 25 ms dwells), target at 0.3 m",
               "waveform.example_sfcw_scaled(T_step = 25 ms); each dwell gives a DC level that the Butterworth-4 LPF "
               "2 kHz (EXAMPLE) settles to H(0) x level; settling_policy 'flag'", sc,
               FilterSpec("butterworth", 4, 2000.0), ("moving_target_view", "stage6_simulate"))


def _preset_iq():
    sc = ExtendedScene("scaled sawtooth, I/Q with imbalance", "sawtooth", 1.0e3, 4.0e3, 10e-3, 2.25e-3, 1.0e3,
                       c_m_per_s=1000.0, targets=((0.8, 1.0, 0.0),), rx_delay_s=0.25e-3, lo_delay_s=0.1e-3,
                       t_start_s=27.5e-3, t_step_s=1.0e-6, n_samples=5001, output_tolerance_v=5.0e-3,
                       iq=(0.04, 0.07, 0.01, -0.02), note=_SCALED_NOTE)
    return _xp("iq_imbalanced_sawtooth", "Scaled sawtooth, I/Q mixer with 4 % gain and 0.07 rad phase error",
               "one stationary target 0.8 m (beat 700 Hz); quadrature mixer EXAMPLE imbalance (gain error 0.04, phase "
               "error 0.07 rad, offsets 10 / -20 mV); I chain Butterworth-4 LPF 1.5 kHz, Q chain Butterworth-4 LPF "
               "1.6 kHz (EXAMPLE chain mismatch); record 5 ms inside one ramp", sc,
               FilterSpec("butterworth", 4, 1500.0), ("iq_view", "image_ratio_view", "stage6_simulate"),
               lpf_q=FilterSpec("butterworth", 4, 1600.0), options=MappingProxyType({"f_max_hz": 2.0e4}))


def _preset_respiration():
    rs = RespirationSpec(0.8, 0.125, 0.02, 0.25, 0.6, 0.1, 0.0, 2.0 ** -9, 4000, 1.0e-3)
    return _xp("respiration_cw_equivalent_input",
               "CW respiration EQUIVALENT IF-node input (0.25 Hz, 2 cm, lambda 12.5 cm)",
               "if_motion.respiration_if_input: A = 0.8 V, lambda = 0.125 m, x_r = 0.02 m (beta = 2.01 rad), f_r = 0.25 "
               "Hz, phi0 = 0.6 rad, dc 0.1 V; record 7.8 s. LPF Butterworth-4 1 Hz; DC block Butterworth-2 HPF 0.1 Hz "
               "(EXAMPLE). R6.1A-06 (a): an equivalent input, NOT an end-to-end respiratory target simulation", None,
               FilterSpec("butterworth", 4, 1.0),
               ("respiration_view", "cascade_propagation", "respiration_distortion", "dc_block_view",
                "stage6_simulate"),
               hpf=FilterSpec("butterworth", 2, 0.1, kind="highpass"), respiration=rs)


_NOISE_NOTE = ("EXAMPLE noise densities chosen LARGE so that the noise is visible next to the scaled IF signal (not a "
               "receiver noise figure; laboratory values UNKNOWN)")


def _preset_noisy_cw():
    sc = ExtendedScene("scaled CW with noise", "cw", 1.0e3, c_m_per_s=1000.0, targets=((0.9, 1.0, 0.0),),
                       rx_delay_s=0.25e-3, lo_delay_s=0.1e-3, t_start_s=0.0, t_step_s=1.5e-6, n_samples=20001,
                       output_tolerance_v=2.0e-3, noise=(1.0e-5, 3000.0, 1.0e-9, 800.0, 1200.0),
                       note=_SCALED_NOTE + "; " + _NOISE_NOTE)
    return _xp("noisy_cw_target", "Scaled CW (1 kHz), target at 0.9 m, additive + converted RF noise, amplifier e_n",
               "CW LO: the converted RF noise (declared RF band 800-1200 Hz around f0 = 1 kHz) folds to [0, 200 Hz] at "
               "the IF and is a white source with a band edge; additive IF noise e^2 = 1e-5 V^2/Hz over [0, 3 kHz]; "
               "amplifier e_n = 1 mV/sqrt(Hz); Butterworth-4 LPF 250 Hz (EXAMPLE)", sc,
               FilterSpec("butterworth", 4, 250.0), ("noise_psd", "observable_view", "snr_meter", "stage6_simulate"),
               e_n_v_per_sqrt_hz=1.0e-3, options=MappingProxyType({"seed": 20261126}))


def _preset_noisy_saw():
    sc = ExtendedScene("scaled sawtooth with noise (swept LO)", "sawtooth", 1.0e3, 4.0e3, 10e-3, 2.25e-3, 1.0e3,
                       c_m_per_s=1000.0, targets=((0.8, 1.0, 0.0),), rx_delay_s=0.25e-3, lo_delay_s=0.1e-3,
                       t_start_s=27.5e-3, t_step_s=1.0e-6, n_samples=5001, output_tolerance_v=1.0e-2,
                       noise=(1.0e-5, 3000.0, 1.0e-9, 800.0, 1200.0), note=_SCALED_NOTE + "; " + _NOISE_NOTE)
    return _xp("noisy_sawtooth_swept_lo", "Scaled sawtooth (swept LO), target at 0.8 m, with noise",
               "same noise block as noisy_cw_target but a SWEPT LO: the converted RF noise is NOT EVALUATED (OQ-5.5-1, "
               "6.4c optional), so an SNR that includes it is NOT EVALUATED; excluding it gives an additive + "
               "amplifier SNR that is NOT the total receiver SNR (D-2); Butterworth-4 LPF 1.5 kHz (EXAMPLE)", sc,
               FilterSpec("butterworth", 4, 1500.0), ("noise_psd", "observable_view", "snr_meter", "stage6_simulate"),
               e_n_v_per_sqrt_hz=1.0e-3, options=MappingProxyType({"seed": 20261127, "noise_truncation": "label"}))


def _preset_aaf():
    sc = ExtendedScene("scaled sawtooth, beyond-range target", "sawtooth", 1.0e3, 4.0e3, 10e-3, 0.0, 1.0e3,
                       c_m_per_s=1000.0, targets=((0.5, 1.0, 0.0), (1.2, 1.0, 0.0), (3.0, 1.0, 0.0)),
                       rx_delay_s=0.25e-3, lo_delay_s=0.1e-3, t_start_s=21.0e-3, t_step_s=1.0e-6, n_samples=2001,
                       output_tolerance_v=1.0e-2, note=_SCALED_NOTE)
    return _xp("aaf_beyond_range_echo", "Scaled sawtooth (no idle), targets 0.5 / 1.2 m and a beyond-range echo at 3 m",
               "range of interest R_max = 1.5 m (f_b,max = S (2 R_max / c + tau_rx - tau_lo) = 1.26 kHz); EXAMPLE ideal "
               "sampler f_s = 3.2 kHz (Nyquist 1.6 kHz); the 3 m echo beats at 2.46 kHz and folds to 740 Hz, inside "
               "the band; chain Butterworth-6 LPF 1.4 kHz as an analog anti-alias filter (EXAMPLE)", sc,
               FilterSpec("butterworth", 6, 1400.0), ("aaf_table", "aliasing_demo_view", "stage6_simulate"),
               options=MappingProxyType({"fs_hz": 3200.0, "r_max_m": 1.5, "f_tone_hz": 2460.0, "amplitude_v": 1.0,
                                         "n": 64}))


def _preset_stage6_cw_en():
    sc = ExtendedScene("scaled CW, amplifier noise only", "cw", 1.0e3, c_m_per_s=1000.0, targets=((0.9, 1.0, 0.0),),
                       rx_delay_s=0.25e-3, lo_delay_s=0.1e-3, t_start_s=0.0, t_step_s=1.5e-6, n_samples=20001,
                       output_tolerance_v=2.0e-3, note=_SCALED_NOTE + "; " + _NOISE_NOTE)
    return _xp("stage6_cw_amplifier_noise", "Scaled CW (1 kHz), target at 0.9 m, amplifier e_n only (full Stage 6)",
               "no Stage 5 noise block; amplifier e_n = 1 mV/sqrt(Hz) (EXAMPLE, LARGE for visibility); Butterworth-4 "
               "LPF 250 Hz (EXAMPLE): stage6.simulate gives the 6.2a output, the 6.4a variance with the 6.4b "
               "cross-check, the DC filtered SNR and one seeded realization (6.6 realizes the chain e_n only)", sc,
               FilterSpec("butterworth", 4, 250.0), ("stage6_simulate",), e_n_v_per_sqrt_hz=1.0e-3,
               options=MappingProxyType({"seed": 20261128}))


_PRESET_FACTORIES_X = {
    "moving_target_sawtooth": _preset_moving_saw,
    "triangle_moving_target": _preset_triangle,
    "sfcw_stationary_target": _preset_sfcw,
    "iq_imbalanced_sawtooth": _preset_iq,
    "respiration_cw_equivalent_input": _preset_respiration,
    "noisy_cw_target": _preset_noisy_cw,
    "noisy_sawtooth_swept_lo": _preset_noisy_saw,
    "aaf_beyond_range_echo": _preset_aaf,
    "stage6_cw_amplifier_noise": _preset_stage6_cw_en,
}
WAVE2_PRESET_NAMES = tuple(_PRESET_FACTORIES_X)
ALL_PRESET_NAMES = PRESET_NAMES + WAVE2_PRESET_NAMES


def wave2_presets() -> tuple:
    return tuple(preset(n) for n in WAVE2_PRESET_NAMES)


# ------------------------------------------------------------------------------ UI-agnostic controls and dispatch
@dataclass(frozen=True)
class ControlSpec:
    """UI-agnostic description of one control (the notebook maps it to ipywidgets, the GUI to tkinter).
    widget: 'choice' | 'int' | 'float' | 'float_log' | 'bool'. Defaults that depend on a preset are None (taken
    from the preset, preset_controls)."""
    name: str
    widget: str
    default: object = None
    minimum: object = None
    maximum: object = None
    step: object = None
    options: tuple = ()
    unit: str = ""
    help: str = ""


_FILTER_CONTROLS = (
    ControlSpec("family", "choice", None, options=_f.FAMILIES, help="6.1 family (EXAMPLE)"),
    ControlSpec("order", "int", None, 1, _f.MAX_ORDER, 1, help="filter order (rc: 1)"),
    ControlSpec("fc_hz", "float_log", None, 1.0e-3, 1.0e6, unit="Hz", help="cutoff (Chebyshev: ripple-band edge)"),
    ControlSpec("kind", "choice", None, options=_f.FILTER_KINDS, help="low-pass or high-pass (AC coupling)"),
    ControlSpec("ripple_db", "float", 1.0, 0.1, _f.RIPPLE_MAX_DB, 0.1, unit="dB", help="Chebyshev-I ripple only"),
)
INSTRUMENTS = ("vco_view", "if_oscilloscope", "line_spectrum", "bode", "step_response")
WAVE2_INSTRUMENTS = ("moving_target_view", "respiration_view", "cascade_propagation", "iq_view", "image_ratio_view",
                     "dc_block_view", "respiration_distortion", "noise_psd", "observable_view", "snr_meter",
                     "aaf_table", "aliasing_demo_view", "stage6_simulate")
ALL_INSTRUMENTS = INSTRUMENTS + WAVE2_INSTRUMENTS
CONTROLS = MappingProxyType({
    "common": (ControlSpec("preset", "choice", PRESET_NAMES[0], options=PRESET_NAMES, help="EXAMPLE scenario"),)
              + _FILTER_CONTROLS,
    "vco_view": (),
    "if_oscilloscope": (ControlSpec("field", "choice", "auto", options=FIELDS,
                                    help="'total' filters every IF region; 'difference' bounds the sum region"),),
    "line_spectrum": (),
    "bode": (ControlSpec("f_min_hz", "float_log", 1.0, 1.0e-3, 1.0e9, unit="Hz"),
             ControlSpec("f_max_hz", "float_log", 1.0e6, 1.0e-3, 1.0e12, unit="Hz")),
    "step_response": (ControlSpec("t_max_s", "float_log", None, 1.0e-9, 1.0e3, unit="s",
                                  help="None: 2.5 x t_s(1 %)"),),
    # wave 2 (step 1): the preset list of each instrument is instrument_presets(instrument)
    "moving_target_view": (ControlSpec("field", "choice", "difference", options=("difference", "total"),
                                       help="'difference' bounds the sum region; 'total' needs a resolved sum term"),
                           ControlSpec("settling_policy", "choice", "flag", options=("flag", "refuse"),
                                       help="SFCW: flag or refuse a slow filter")),
    "respiration_view": (),
    "cascade_propagation": (),
    "iq_view": (),
    "image_ratio_view": (ControlSpec("f_min_hz", "float_log", 1.0, 1.0e-3, 1.0e9, unit="Hz"),
                         ControlSpec("f_max_hz", "float_log", None, 1.0e-3, 1.0e12, unit="Hz",
                                     help="None: preset option")),
    "dc_block_view": (ControlSpec("t_max_s", "float_log", None, 1.0e-9, 1.0e4, unit="s",
                                  help="None: 1.5 x the slowest settling time"),),
    "respiration_distortion": (),
    "noise_psd": (),
    "observable_view": (ControlSpec("seed", "int", None, 0, 2 ** 31 - 1, 1, help="None: preset seed"),),
    "snr_meter": (ControlSpec("target", "int", 1, 1, MAX_TARGETS, 1),
                  ControlSpec("include_converted", "bool", True, help="include the converted RF noise"),
                  ControlSpec("respiration", "bool", False, help="CW respiration case (NOT EVALUATED by design)")),
    "aaf_table": (ControlSpec("fs_hz", "float_log", None, 1.0, 1.0e12, unit="Hz", help="None: preset f_s"),
                  ControlSpec("r_max_m", "float", None, 0.0, 1.0e6, unit="m", help="None: preset R_max")),
    "aliasing_demo_view": (ControlSpec("f_tone_hz", "float_log", None, 1.0, 1.0e12, unit="Hz"),
                           ControlSpec("fs_hz", "float_log", None, 1.0, 1.0e12, unit="Hz")),
    # wave 2 step 2: the full Stage 6 chain (stage6_config documents every rule)
    "stage6_simulate": (ControlSpec("field", "choice", "difference", options=("difference", "total"),
                                    help="Stage 5 field of the 6.2a / 6.2b routes (refused elsewhere, rule C6)"),
                        ControlSpec("settling_policy", "choice", "auto", options=STAGE6_SETTLING,
                                    help="auto: 'flag' on the 6.2b route, else 'refuse'"),
                        ControlSpec("noise_truncation", "choice", "auto", options=STAGE6_TRUNCATION,
                                    help="6.4a rule; auto: preset option with a noise source, else 'refuse'"),
                        ControlSpec("snr", "choice", "auto", options=STAGE6_REQUEST,
                                    help="auto: requested with a noise source"),
                        ControlSpec("snr_target", "int", 1, 1, MAX_TARGETS, 1, help="target of the SNR signal line"),
                        ControlSpec("realization", "choice", "auto", options=STAGE6_REQUEST,
                                    help="auto: requested with chain e_n and no 5.5 noise block"),
                        ControlSpec("seed", "int", None, 0, 2 ** 31 - 1, 1, help="None: preset seed"),
                        ControlSpec("aaf", "choice", "auto", options=STAGE6_REQUEST,
                                    help="auto: requested when the preset declares f_s"),
                        ControlSpec("fs_hz", "float_log", None, 1.0, 1.0e12, unit="Hz", help="None: preset f_s"),
                        ControlSpec("r_max_m", "float", None, 0.0, 1.0e6, unit="m", help="None: preset R_max")),
})


def instrument_presets(instrument) -> tuple:
    """Names of the presets that serve `instrument` (wave-1 presets serve the wave-1 INSTRUMENTS)."""
    if instrument not in ALL_INSTRUMENTS:
        raise ValueError(f"unknown instrument {instrument!r}; available: {ALL_INSTRUMENTS}")
    return tuple(n for n in ALL_PRESET_NAMES if instrument in preset(n).applicable())


def preset_controls(name: str) -> dict:
    """Default control values of a preset: its primary filter section (lpf, else hpf) and its options."""
    return _preset_controls_of(preset(name), name)


def _controlled_preset(p, family, order, fc_hz, kind, ripple_db, bessel_norm):
    """The preset with the section of the controlled kind (lowpass -> lpf, highpass -> hpf) replaced by the 6.1
    design of the controls (wave-2 presets; the other sections, gain, post and e_n are kept)."""
    base = p.lpf if p.lpf is not None else p.hpf
    knd = base.kind if kind is None else kind
    ref = (p.lpf if knd == "lowpass" else p.hpf) or base
    fam = ref.family if family is None else family
    if order is None:
        order = 1 if fam == "rc" else ref.order
    spec = FilterSpec(fam, order, ref.fc_hz if fc_hz is None else fc_hz, knd,
                      ((ref.ripple_db or 1.0) if ripple_db is None else ripple_db) if fam == "chebyshev1" else None,
                      bessel_norm)
    spec.design()                                   # engine validation before use
    return dataclasses.replace(p, lpf=spec) if knd == "lowpass" else dataclasses.replace(p, hpf=spec)


def _opt(options, p, key, default=None):
    v = options.pop(key, None)
    if v is None:
        v = p.options.get(key, default)
    return v


def run_instrument(instrument, preset_name, *, family=None, order=None, fc_hz=None, kind=None, ripple_db=None,
                   bessel_norm="mag", run=None, scene_overrides=None, **options) -> InstrumentResult:
    """Dispatch used by the notebook widgets and the GUI: build the preset (and, if any filter control is given, the
    chain from those controls: wave 1 a single-section chain; wave 2 the preset chain with the section of that kind
    replaced) and run one instrument (ALL_INSTRUMENTS). `run`: a precomputed SceneRun of the same preset scene. A
    preset that does not serve the instrument is refused (instrument_presets). Refusals are ValueError.
    scene_overrides (nb_int, additive): a mapping of SCENE_CONTROLS overrides; when given (even empty) the run is
    run_scenario(instrument, custom_preset(preset_name, **scene_overrides), ...) (None: the unchanged behaviour)."""
    if instrument not in ALL_INSTRUMENTS:
        raise ValueError(f"unknown instrument {instrument!r}; available: {ALL_INSTRUMENTS}; remaining hook: "
                         f"{tuple(HOOK_FUNCTIONS)}")
    if scene_overrides is not None:
        if not isinstance(scene_overrides, (dict, MappingProxyType)):
            raise ValueError(f"run_instrument: scene_overrides must be a mapping of SCENE_CONTROLS names, got "
                             f"{type(scene_overrides).__name__}")
        return run_scenario(instrument, custom_preset(preset_name, **dict(scene_overrides)), family=family,
                            order=order, fc_hz=fc_hz, kind=kind, ripple_db=ripple_db, bessel_norm=bessel_norm,
                            run=run, **options)
    p = preset(preset_name)
    if instrument not in p.applicable():
        raise ValueError(f"run_instrument: preset {preset_name!r} does not serve {instrument!r}; presets for it: "
                         f"{instrument_presets(instrument)}")
    controlled = any(v is not None for v in (family, order, fc_hz, kind))
    if instrument in WAVE2_INSTRUMENTS:
        if controlled:
            p = _controlled_preset(p, family, order, fc_hz, kind, ripple_db, bessel_norm)
        return _run_wave2(instrument, p, run, dict(options))
    if controlled:
        d = preset_controls(preset_name)
        fam = d["family"] if family is None else family
        if order is None:
            order = 1 if fam == "rc" else d["order"]       # the 6.1 RC section is first order by definition
        spec = FilterSpec(fam, order, d["fc_hz"] if fc_hz is None else fc_hz,
                          d["kind"] if kind is None else kind,
                          (d["ripple_db"] if ripple_db is None else ripple_db) if fam == "chebyshev1" else None,
                          bessel_norm)
        chain = _as_chain(spec.design())
    else:
        chain = p.chain()
    if instrument == "vco_view":
        return vco_view(p.scene, **options)
    if instrument == "bode":
        return bode(chain, **options)
    if instrument == "step_response":
        return step_response(chain, **options)
    run = _preset_run(p, run)
    if instrument == "if_oscilloscope":
        return if_oscilloscope(run, chain, **options)
    return line_spectrum(run, chain, **options)


def _preset_run(p, run):
    if run is None:
        return simulate(p.scene)
    _check_run(run)
    if run.scene != p.scene:
        raise ValueError("run_instrument: the given run is not a run of this preset's scene")
    return run


def _run_wave2(instrument, p, run, options):
    ch = p.chain()
    if instrument == "respiration_view":
        return respiration_view(p.respiration, p.chain_lpf_only(), **options)
    if instrument == "cascade_propagation":
        return cascade_propagation(p.respiration, ch, **options)
    if instrument == "respiration_distortion":
        return respiration_distortion(p.respiration, p.chain_lpf_only(), ch, **options)
    if instrument == "dc_block_view":
        return dc_block_view(ch, **options)
    if instrument == "image_ratio_view":
        gi, ph = p.scene.iq[0], p.scene.iq[1]
        f2 = _opt(options, p, "f_max_hz", 1.0e4)
        return image_ratio_view(ch, p.chain_q(), gain_error=gi, phase_error_rad=ph, f_max_hz=f2, **options)
    if instrument == "stage6_simulate":
        cfg, t = stage6_config(p, run=run, **options)
        return stage6_simulate(cfg, t, preset_name=p.name, unused=stage6_unused_controls(cfg, **options))
    if instrument == "aliasing_demo_view":
        return aliasing_demo_view(ch, f_tone_hz=_opt(options, p, "f_tone_hz"),
                                  amplitude_v=_opt(options, p, "amplitude_v", 1.0), fs_hz=_opt(options, p, "fs_hz"),
                                  n=_opt(options, p, "n", 64), **options)
    run = _preset_run(p, run)
    if instrument == "moving_target_view":
        return moving_target_view(run, ch, **options)
    if instrument == "iq_view":
        return iq_view(run, ch, p.chain_q(), **options)
    if instrument == "noise_psd":
        return noise_psd(run, ch, **options)
    if instrument == "observable_view":
        return observable_view(run, ch, seed=_opt(options, p, "seed", 0), **options)
    if instrument == "snr_meter":
        return snr_meter(run, ch, **options)
    return aaf_table(run, ch, fs_hz=_opt(options, p, "fs_hz"), r_max_m=_opt(options, p, "r_max_m"), **options)


# --------------------------------------------------------------------------------------------- text and figures
def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (tuple, list)) and v and isinstance(v[0], (Line, SumBand)):
        return "\n" + "\n".join("      " + _fmt_line(x) for x in v)
    if isinstance(v, MappingProxyType):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) + "}"
    return str(v)


def _fmt_line(x):
    if isinstance(x, Line):
        what = (f"DC value {x.input_min_v:.6g} .. {x.input_max_v:.6g} V" if x.is_dc else
                f"f = {x.frequency_hz:.8g} Hz, A = {x.input_min_v:.6g} .. {x.input_max_v:.6g} V")
        return (f"target {x.target}: {what}; |H| = {x.h_abs:.6g} ({x.mag_db:.3f} dB), Phi = {x.phase_rad:.4f} rad, "
                f"tau_g = {x.group_delay_s:.4g} s -> output {x.output_min_v:.6g} .. {x.output_max_v:.6g} V; dwell "
                f"{x.dwell_fraction:.3f} [{x.status}]")
    if x.is_line:
        return (f"target {x.target}: sum LINE {x.f_low_hz:.8g} Hz, A = {x.amplitude_max_v:.6g} V; |H| = {x.h_abs_low:.6g} "
                f"({x.mag_db_low:.3f} dB) -> output {x.h_abs_low * x.amplitude_max_v:.6g} V [{x.status}; exact LTI "
                f"steady state of the line; not a bound on the residual]")
    return (f"target {x.target}: sum chirp {x.f_low_hz:.8g} .. {x.f_high_hz:.8g} Hz, A_max = {x.amplitude_max_v:.6g} "
            f"V; |H| at edges {x.h_abs_low:.4g} / {x.h_abs_high:.4g} ({x.mag_db_low:.2f} / {x.mag_db_high:.2f} dB) "
            f"[{x.status}; steady-state factor, not a bound]")


def describe(result: InstrumentResult) -> str:
    """Plain-text (ASCII) visualization contract of a result: the nine items, then every value with unit, kind and
    status, then the planes, assumptions, engine calls and the label."""
    if not isinstance(result, InstrumentResult):
        raise ValueError("expected an InstrumentResult")
    c = result.contract
    out = [f"{result.title}  [{result.label}]",
           f"1. Question: {c['question']}",
           f"2. Prediction (stated before the result): {c['prediction']}",
           f"3. Axes, units, planes: {c['axes']}",
           f"4. Physical meaning: {c['meaning']}",
           f"5. Prediction vs result: {c['comparison']}",
           f"6. Interpretation: {c['interpretation']}",
           f"7. Artifacts, assumptions, limitations: {c['limitations']}",
           f"8. Justified: {c['justified']}  |  NOT justified: {c['not_justified']}",
           f"9. Conceptual question: {c['conceptual_question']}",
           "Values:"]
    for k, v in result.values.items():
        u = result.value_units[k]
        out.append(f"   {k} = {_fmt(v)}{(' ' + u) if u and not isinstance(v, tuple) else ''}  "
                   f"[{result.value_kinds[k]}; {result.value_status[k]}]")
    out.append("Reference planes: " + "; ".join(f"{k}: {v}" for k, v in result.reference_planes.items()))
    out.append("Assumptions: " + "; ".join(result.assumptions))
    out.append("Engine calls: " + ", ".join(result.engine_calls))
    out.append("Label: " + result.label)
    out.extend(_describe_extra(result))             # nb_int (VC-01/02/03/07/08/09/12): appended, nothing above changed
    return "\n".join(out)


_STATUS_COLOR = {STATUS_CERTIFIED: "tab:green", STATUS_ESTIMATED: "tab:orange", STATUS_DISPLAY_ONLY: "tab:purple",
                 STATUS_INDICATOR: "tab:gray", STATUS_NOT_CERTIFIED: "tab:red", STATUS_BOUND: "tab:olive",
                 STATUS_REALIZATION: "tab:cyan", STATUS_NOT_EVALUATED: "k"}


def plot(result: InstrumentResult, fig=None):
    """Draw an InstrumentResult with matplotlib (imported here, not at module import). `fig`: an existing
    matplotlib Figure (e.g. matplotlib.figure.Figure for a tkinter GUI) or None (pyplot figure). Returns the
    Figure. Every legend entry carries the evidence status; the suptitle carries the label SYNTHETIC."""
    if not isinstance(result, InstrumentResult):
        raise ValueError("expected an InstrumentResult")
    n = max(1, len(result.panels))
    if fig is None:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(11.0, 2.9 * n + 0.8))
    axes = [fig.add_subplot(n, 1, k + 1) for k in range(n)]
    for s in result.series:
        _draw(axes[s.panel], s)
    for ax, p in zip(axes, result.panels):
        ax.set_title(p.title, fontsize=10)
        ax.set_xlabel(f"{p.x_label} [{p.x_unit}]")
        ax.set_ylabel(f"{p.y_label} [{p.y_unit}]")
        if p.x_scale == "log":
            ax.set_xscale("log")
        if p.y_scale == "log":
            ax.set_yscale("log", nonpositive="mask")
        if p.x_range is not None:
            ax.set_xlim(*p.x_range)
        ax.grid(alpha=0.3, which="both")
        h, lab = ax.get_legend_handles_labels()
        if h:
            ax.legend(fontsize=7, loc="best")
    fig.suptitle(f"{result.title}  [{result.label}]", fontsize=11)
    fig.tight_layout()
    return fig


def _draw(ax, s):
    col = s.color or _STATUS_COLOR.get(s.status) or None
    lab = f"{s.name} [{s.status}]"
    x, y = np.asarray(s.x), np.asarray(s.y)
    if s.style == "line":
        ax.plot(x, y, lw=1.0, color=col, label=lab)
    elif s.style == "band":
        lo, hi = np.asarray(s.y_lower, float), np.asarray(s.y_upper, float)
        ok = np.isfinite(lo) & np.isfinite(hi)
        ax.fill_between(x, np.where(ok, lo, np.nan), np.where(ok, hi, np.nan), color=col, alpha=0.3, lw=0,
                        label=lab)
    elif s.style == "stem":
        wide = s.width > 0.0
        ax.vlines(x, 0.0, y, color=col, lw=s.width if wide else 2.0, alpha=0.4 if wide else 1.0)
        ax.plot(x, y, "o", mfc="none" if wide else col, mec=col, ms=10 if wide else 6, label=lab)
    elif s.style == "mask":
        m = y.astype(bool)
        if np.any(m):
            ax.fill_between(x, 0, 1, where=m, transform=ax.get_xaxis_transform(), color=col, alpha=0.12, lw=0,
                            label=lab)
    elif s.style == "vline":
        for k, xv in enumerate(x):
            ax.axvline(float(xv), color=col, ls=":", lw=1.0, label=lab if k == 0 else None)
    elif s.style == "hline":
        ax.axhline(float(y[0]), color=col, ls="--", lw=0.8, label=lab)
    elif s.style == "span":
        if float(x[0]) == float(x[1]):                  # a CW sum term is one frequency: draw it as a line
            ax.axvline(float(x[0]), color=col, lw=2.0, alpha=0.6, label=lab)
            ax.plot(x[:1], y[:1], "s", color=col)
        else:
            ax.axvspan(float(x[0]), float(x[1]), color=col, alpha=0.15, label=lab)
    elif s.style == "marker":
        ax.plot(x, y, "o", color=col, label=lab)
    else:
        raise ValueError(f"unknown series style {s.style!r}")


def credits() -> str:
    """The copyright notice for an application's credits / about box (exact text, two lines)."""
    return COPYRIGHT_NOTICE



# ============================================================ NOTEBOOK-FIRST STEP (nb_int): interactive scenarios
# Additive layer (workstream nb_int, 2026-11-26). SCENE_CONTROLS describe every scene / chain / respiration / sampling
# field of a scenario (UI-agnostic, with units, bounds and the engine field reached); custom_preset builds a CUSTOM
# scenario from a preset by dataclasses.replace and validates it with the engine constructors; scenario_applicability
# is the documented STRUCTURAL rule of which instrument a scenario can serve; run_scenario runs any instrument on a
# custom scenario through the existing dispatch. No equation is added: every number still comes from an engine call.
# Records: build_stage6/nb_int/adapter/IMPLEMENTATION_NOTES.md.
SCENE_CONTROL_GROUPS = ("TX waveform", "Targets", "Propagation and RX delays", "Mixer / I/Q", "Noise", "IF chain",
                        "Record", "Sampling / AAF", "Respiration")
CUSTOM_SUFFIX = "+custom"                   # name suffix of a custom scenario (it is not a registered preset)
CUSTOM_MARK = "; CUSTOM scenario"           # description marker followed by the overrides and the adjustments
MAX_POST_CONTROLS = 1                       # post sections addressed by the flat controls (post0_*)
# nb_int fix (build_stage6/nb_int/fix/RESOLUTION.md): what a control does where no served instrument observes it
KV_DISPLAY_NOTE = ("K_v is displayed only by vco_view (the VCO control voltage, wave 1); on a wave-2 ExtendedScene it "
                   "reaches the waveform object but no wave-2 instrument uses it (the Stage 5 IF does not depend on "
                   "K_v), and the custom scenario reports this (V-03)")
EN_WAVE1_NOTE = ("not used by a wave-1 Scene: no wave-1 instrument models noise, so an e_n override there is REFUSED "
                 "(rule C6); read by the wave-2 noise instruments and stage6_simulate (V-02)")
CW_RMAX_NOTE = ("a CW scene has no range-to-beat mapping (S = 0: the range term S tau_max of f_b,max is 0), so "
                "aaf_table on a CW scene needs guard_hz > 0 or band_of_interest_hz and refuses otherwise with the "
                "parameters named; stage6_simulate refuses range_of_interest_m with a CW scene (rule C6) (V-04)")
def _iq_gain_edge(nominal, direction):
    """The float edge of the iq.IQConfig gain-error validator (|20 log10(1 + eps)| <= GAIN_MISMATCH_DB_MAX) next to
    its nominal value 10^(+-dB/20) - 1: the last float the ENGINE constructor accepts, stepping outward from the
    nominal (the rounding of log10 moves the edge by a few ulps). No adapter rule: the engine decides each step."""
    def ok(x):
        try:
            _iqm.IQConfig(gain_error=float(x))
            return True
        except ValueError:
            return False
    x = float(nominal)
    while not ok(x):
        x = float(np.nextafter(x, 0.0))
    for _ in range(4096):
        nxt = float(np.nextafter(x, direction))
        if not ok(nxt):
            return x
        x = nxt
    raise RuntimeError("iq.IQConfig gain-error edge not found")      # pragma: no cover (validator changed)


IQ_GAIN_ERROR_MIN = _iq_gain_edge(10.0 ** (-_iqm.GAIN_MISMATCH_DB_MAX / 20.0) - 1.0, -math.inf)   # about -0.99
IQ_GAIN_ERROR_MAX = _iq_gain_edge(10.0 ** (_iqm.GAIN_MISMATCH_DB_MAX / 20.0) - 1.0, math.inf)     # about 99


@dataclass(frozen=True)
class SceneControlSpec(ControlSpec):
    """One control of the interactive scenario: `name` is the custom_preset override key. Inherits ControlSpec
    (widget 'choice' | 'int' | 'float' | 'float_log' | 'bool'; default None: the value comes from the preset,
    scene_controls). minimum / maximum: the per-field bounds that the validator named in `validated_by` enforces
    (minimum_open / maximum_open True: strict inequality; None: no bound); they are neither tighter nor looser than
    that validator (tests/test_edusim.py checks both sides of every finite bound). ui_minimum / ui_maximum: a suggested
    DISPLAY range for a slider only, never a validation bound. group: one of SCENE_CONTROL_GROUPS. engine_field: the
    field the value reaches. part: 'scene' | 'chain' | 'respiration' | 'option' (the part of the Preset it changes).
    waveforms: the waveforms that use the field (empty: all; rule C6: an override that the final waveform does not use
    is REFUSED). scene_types: 'Scene' and / or 'ExtendedScene' (empty: any scenario). constraint: cross-field rules
    enforced by the validator (text)."""
    group: str = ""
    engine_field: str = ""
    part: str = "scene"
    minimum_open: bool = False
    maximum_open: bool = False
    ui_minimum: object = None
    ui_maximum: object = None
    waveforms: tuple = ()
    scene_types: tuple = ()
    validated_by: str = ""
    constraint: str = ""


def _bounds_text(lo, hi, lo_open, hi_open):
    if lo is None and hi is None:
        return "any finite value"
    a = "(-inf" if lo is None else ("(" if lo_open else "[") + format(lo, ".10g")
    b = "inf)" if hi is None else format(hi, ".10g") + (")" if hi_open else "]")
    return a + ", " + b


def _sc(name, widget, group, part, engine_field, text, *, unit="", minimum=None, maximum=None, minimum_open=False,
        maximum_open=False, ui=(None, None), options=(), step=None, waveforms=(), scene_types=(), validated_by="",
        constraint=""):
    if widget in ("float", "float_log", "int"):
        btxt = "; bounds " + _bounds_text(minimum, maximum, minimum_open, maximum_open)
    elif widget == "choice":
        btxt = "; options " + ", ".join(options)
    else:
        btxt = ""
    hlp = (f"{text} -> {engine_field}{btxt}" + (f" ({validated_by})" if validated_by else "")
           + (f"; {constraint}" if constraint else ""))
    return SceneControlSpec(name=name, widget=widget, default=None, minimum=minimum, maximum=maximum, step=step,
                            options=tuple(options), unit=unit, help=hlp, group=group, engine_field=engine_field,
                            part=part, minimum_open=minimum_open, maximum_open=maximum_open, ui_minimum=ui[0],
                            ui_maximum=ui[1], waveforms=tuple(waveforms), scene_types=tuple(scene_types),
                            validated_by=validated_by, constraint=constraint)


_BOTH = ("Scene", "ExtendedScene")
_XONLY = ("ExtendedScene",)
_LIN = ("sawtooth", "triangle")
_SV = "ExtendedScene / Scene __post_init__"
_TARGET_FIELDS = ("range_m", "reflection", "velocity_mps")
_IQ_FIELDS = ("gain_error", "phase_error_rad", "dc_offset_i_v", "dc_offset_q_v")
_NOISE_FIELDS = ("additive_density_v2_hz", "additive_band_hz", "rf_density_w_hz", "rf_f_low_hz", "rf_f_high_hz")
_SLOTS = (("lpf", "lowpass", "IFChain.lpf (low-pass after G_v)"),
          ("hpf", "highpass", "IFChain.hpf (DC block / AC coupling before G_v)"),
          ("post0", "lowpass", "IFChain.post[0] (first post section after the LPF)"),
          ("lpf_q", "lowpass", "Preset.lpf_q (Q-branch low-pass of an I/Q scene; disabled: Q chain = I chain)"))
_SLOT_FIELDS = ("family", "order", "fc_hz", "ripple_db", "bessel_norm")
_RESP_FIELDS = ("amplitude_v", "wavelength_m", "displacement_m", "rate_hz", "phase0_rad", "dc_v", "t_start_s",
                "t_step_s", "n_samples", "output_tolerance_v")
_WF_FIELDS = MappingProxyType({"sawtooth": ("bandwidth_hz", "chirp_s", "idle_s", "k_v_hz_per_v"),
                               "triangle": ("bandwidth_hz", "chirp_s", "k_v_hz_per_v"), "cw": (),
                               "sfcw": ("step_hz", "n_steps", "dwell_s")})
_WF_ALL = ("bandwidth_hz", "chirp_s", "idle_s", "k_v_hz_per_v", "step_hz", "n_steps", "dwell_s")
_SCENE_PLAIN = ("f0_hz",) + _WF_ALL + ("c_m_per_s", "delay_model", "rx_delay_s", "lo_delay_s", "antenna_law",
                                      "t_start_s", "t_step_s", "n_samples", "output_tolerance_v")


def _build_scene_controls():
    g = {}
    W = "waveform.make_waveform(ChirpConfig) / CWWaveform / SteppedFrequencyWaveform"
    g["TX waveform"] = (
        _sc("waveform", "choice", "TX waveform", "scene", "ExtendedScene.waveform / Scene.waveform -> " + W,
            "Stage 1 waveform", options=WAVEFORMS_X, scene_types=_BOTH, validated_by=_SV,
            constraint="a wave-1 Scene accepts 'sawtooth' and 'cw' only; fields the final waveform does not use are "
                       "cleared to 0 and reported (never silently kept)"),
        _sc("f0_hz", "float_log", "TX waveform", "scene", "ChirpConfig.f0 / CWWaveform.f0 / "
            "SteppedFrequencyWaveform.f0", "start (or carrier) frequency f0", unit="Hz", minimum=0.0,
            minimum_open=True, ui=(1.0, 1.0e11), scene_types=_BOTH, validated_by=_SV + " and waveform"),
        _sc("bandwidth_hz", "float_log", "TX waveform", "scene", "ChirpConfig.B", "sweep bandwidth B", unit="Hz",
            minimum=0.0, minimum_open=True, ui=(1.0, 1.0e10), waveforms=_LIN, scene_types=_BOTH, validated_by=_SV),
        _sc("chirp_s", "float_log", "TX waveform", "scene", "ChirpConfig.Tc", "ramp duration T_c (per ramp)",
            unit="s", minimum=0.0, minimum_open=True, ui=(1.0e-7, 10.0), waveforms=_LIN, scene_types=_BOTH,
            validated_by=_SV),
        _sc("idle_s", "float", "TX waveform", "scene", "ChirpConfig.T_idle", "idle time after each ramp", unit="s",
            minimum=0.0, waveforms=("sawtooth",), scene_types=_BOTH, validated_by=_SV),
        _sc("k_v_hz_per_v", "float_log", "TX waveform", "scene", "ChirpConfig.K_v", "VCO sensitivity K_v",
            unit="Hz/V", minimum=0.0, minimum_open=True, ui=(1.0, 1.0e10), waveforms=_LIN, scene_types=_BOTH,
            validated_by=_SV, constraint=KV_DISPLAY_NOTE),
        _sc("step_hz", "float_log", "TX waveform", "scene", "SteppedFrequencyWaveform.df", "SFCW frequency step df",
            unit="Hz", minimum=0.0, minimum_open=True, ui=(1.0, 1.0e9), waveforms=("sfcw",), scene_types=_XONLY,
            validated_by=_SV),
        _sc("n_steps", "int", "TX waveform", "scene", "SteppedFrequencyWaveform.N", "SFCW number of steps N",
            minimum=1, step=1, ui=(1, 4096), waveforms=("sfcw",), scene_types=_XONLY, validated_by=_SV),
        _sc("dwell_s", "float_log", "TX waveform", "scene", "SteppedFrequencyWaveform.T_step", "SFCW dwell T_step",
            unit="s", minimum=0.0, minimum_open=True, ui=(1.0e-7, 10.0), waveforms=("sfcw",), scene_types=_XONLY,
            validated_by=_SV),
    )
    tg = [_sc("n_targets", "int", "Targets", "scene", "Stage3Config.targets (number of point targets)",
              "number of point targets", minimum=1, maximum=MAX_TARGETS, step=1, scene_types=_BOTH,
              validated_by=_SV, constraint="a new target needs every one of its fields (no target value is invented); "
                                           "targets above n_targets are removed")]
    for k in range(1, MAX_TARGETS + 1):
        tg += [_sc(f"target{k}_range_m", "float_log", "Targets", "scene", f"stage3.TargetSpec.range_m (target {k})",
                   f"range of target {k} at t = 0", unit="m", minimum=0.0, minimum_open=True, ui=(1.0e-3, 1.0e6),
                   scene_types=_BOTH, validated_by=_SV + " (> 0: the adapter scene rule, stricter than target.py's "
                                                         "R >= 0; existing rule kept)"),
               _sc(f"target{k}_reflection", "float", "Targets", "scene", f"stage3.TargetSpec.reflection (target {k})",
                   f"reflection coefficient Gamma of target {k}", unit="1", minimum=-1.0, maximum=1.0,
                   scene_types=_BOTH, validated_by=_SV, constraint="|Gamma| <= 1; a complex Gamma is accepted "
                                                                   "through the API"),
               _sc(f"target{k}_velocity_mps", "float", "Targets", "scene",
                   f"stage3.TargetSpec.velocity_mps (target {k})", f"radial velocity of target {k} (> 0 receding)",
                   unit="m/s", scene_types=_XONLY, validated_by="ExtendedScene __post_init__",
                   constraint="|v| < c_m_per_s (strict, cross-field); constant velocity (no acceleration)")]
    g["Targets"] = tuple(tg)
    g["Propagation and RX delays"] = (
        _sc("c_m_per_s", "float_log", "Propagation and RX delays", "scene", "stage3.Stage3Config.c",
            "propagation speed c (educationally scaled scenes use 1000 m/s)", unit="m/s", minimum=0.0,
            minimum_open=True, ui=(1.0, 1.0e9), scene_types=_BOTH, validated_by=_SV),
        _sc("delay_model", "choice", "Propagation and RX delays", "scene", "stage3.Stage3Config.delay_model",
            "Stage 3 delay model of a moving target", options=DELAY_MODELS_X, scene_types=_XONLY,
            validated_by="ExtendedScene __post_init__"),
        _sc("rx_delay_s", "float", "Propagation and RX delays", "scene", "mixer_delay.DelayConfig.rx_delay_s",
            "receiver-path delay tau_rx (antenna port -> mixer RF input)", unit="s", minimum=0.0,
            maximum=_md.DELAY_MAX_S, scene_types=_BOTH, validated_by=_SV + " (>= 0) and mixer_delay.DelayConfig "
                                                                       "(<= DELAY_MAX_S)"),
        _sc("lo_delay_s", "float", "Propagation and RX delays", "scene", "mixer_delay.DelayConfig.lo_delay_s",
            "LO-path delay tau_lo (TX phase reference -> mixer LO input)", unit="s", minimum=0.0,
            maximum=_md.DELAY_MAX_S, scene_types=_BOTH, validated_by=_SV + " (>= 0) and mixer_delay.DelayConfig "
                                                                       "(<= DELAY_MAX_S)"),
        _sc("antenna_law", "choice", "Propagation and RX delays", "scene", "receiver.ReceiveAntennaConfig.law",
            "receive-antenna frequency law", options=ANTENNA_LAWS, scene_types=_BOTH, validated_by=_SV),
    )
    iqv = "iq.IQConfig"
    g["Mixer / I/Q"] = (
        _sc("iq_enabled", "bool", "Mixer / I/Q", "scene", "stage5.Stage5Config.iq (False: one real channel; True: "
            "iq.IQConfig, quadrature mixer)", "quadrature (I/Q) mixer", scene_types=_XONLY,
            constraint="enabling it takes the iq.IQConfig defaults (ideal quadrature, no offsets) for the fields "
                       "not given"),
        _sc("iq_gain_error", "float", "Mixer / I/Q", "scene", "iq.IQConfig.gain_error", "I/Q gain error eps",
            unit="1", minimum=IQ_GAIN_ERROR_MIN, maximum=IQ_GAIN_ERROR_MAX, scene_types=_XONLY,
            validated_by=iqv + " (1 + eps > 0, |20 log10(1 + eps)| <= GAIN_MISMATCH_DB_MAX dB)"),
        _sc("iq_phase_error_rad", "float", "Mixer / I/Q", "scene", "iq.IQConfig.phase_error_rad",
            "I/Q phase error phi_e", unit="rad", minimum=-math.pi / 2, maximum=math.pi / 2, minimum_open=True,
            maximum_open=True, scene_types=_XONLY, validated_by=iqv + " (|phi_e| < pi/2)"),
        _sc("iq_dc_offset_i_v", "float", "Mixer / I/Q", "scene", "iq.IQConfig.dc_offset_i_v", "I-branch DC offset",
            unit="V", minimum=-_iqm.DC_OFFSET_MAX_V, maximum=_iqm.DC_OFFSET_MAX_V, scene_types=_XONLY,
            validated_by=iqv),
        _sc("iq_dc_offset_q_v", "float", "Mixer / I/Q", "scene", "iq.IQConfig.dc_offset_q_v", "Q-branch DC offset",
            unit="V", minimum=-_iqm.DC_OFFSET_MAX_V, maximum=_iqm.DC_OFFSET_MAX_V, scene_types=_XONLY,
            validated_by=iqv),
    )
    mnv = "mixer_noise.MixerNoiseConfig / RFNoiseSpectrum"
    g["Noise"] = (
        _sc("noise_enabled", "bool", "Noise", "scene", "stage5.Stage5Config.noise (mixer_noise.MixerNoiseConfig)",
            "Stage 5 mixer noise block", scene_types=_XONLY,
            constraint="enabling it takes the MixerNoiseConfig defaults (no additive noise, no RF noise) for the "
                       "fields not given"),
        _sc("noise_additive_density_v2_hz", "float", "Noise", "scene", "MixerNoiseConfig.additive_density_v2_hz",
            "additive IF noise density e^2 (one-sided, per branch)", unit="V^2/Hz", minimum=0.0,
            scene_types=_XONLY, validated_by=mnv, constraint="> 0 needs noise_additive_band_hz; a positive density "
                                                             "must be a normal float64 with e^2 x 1e12 finite "
                                                             "(R5.5C-02)"),
        _sc("noise_additive_band_hz", "float_log", "Noise", "scene", "MixerNoiseConfig.additive_band_hz",
            "band [0, W] of the additive noise", unit="Hz", minimum=0.0, maximum=_mn.F_MAX_HZ, minimum_open=True,
            ui=(1.0, 1.0e9), scene_types=_XONLY, validated_by=mnv,
            constraint="used only with a positive additive density (rule C6)"),
        _sc("noise_rf_density_w_hz", "float", "Noise", "scene", "mixer_noise.RFNoiseSpectrum.density_w_hz",
            "declared rectangular RF noise density at the mixer RF port (impedance RF_IMPEDANCE_EXAMPLE_OHM; 0: no "
            "RF noise)", unit="W/Hz", minimum=0.0, scene_types=_XONLY, validated_by=mnv,
            constraint="> 0 needs noise_rf_f_low_hz and noise_rf_f_high_hz; density x impedance must be a normal "
                       "float64"),
        _sc("noise_rf_f_low_hz", "float_log", "Noise", "scene", "mixer_noise.RFNoiseSpectrum.f_low_hz",
            "lower edge of the RF noise band", unit="Hz", minimum=0.0, maximum=_mn.F_MAX_HZ, minimum_open=True,
            ui=(1.0, 1.0e11), scene_types=_XONLY, validated_by=mnv,
            constraint="used only with a positive RF density (rule C6); f_high > f_low"),
        _sc("noise_rf_f_high_hz", "float_log", "Noise", "scene", "mixer_noise.RFNoiseSpectrum.f_high_hz",
            "upper edge of the RF noise band", unit="Hz", minimum=0.0, maximum=_mn.F_MAX_HZ, minimum_open=True,
            ui=(1.0, 1.0e11), scene_types=_XONLY, validated_by=mnv,
            constraint="used only with a positive RF density (rule C6); f_high > f_low"),
        _sc("e_n_v_per_sqrt_hz", "float", "Noise", "chain", "if_cascade.IFChain.e_n_v_per_sqrt_hz",
            "amplifier input-referred one-sided white noise e_n (plane: amplifier input, after the HPF)",
            unit="V/sqrt(Hz)", minimum=0.0, validated_by="if_cascade.IFChain", constraint=EN_WAVE1_NOTE),
    )
    ch = []
    for slot, knd, field in _SLOTS:
        dv = f"if_filter.design ({knd} section)"
        extra = "; I/Q scenes only (rule C6)" if slot == "lpf_q" else ""
        ch += [_sc(f"{slot}_enabled", "bool", "IF chain", "chain", field, f"{slot} section present",
                   constraint=("a new section needs family, order and fc_hz" + extra)),
               _sc(f"{slot}_family", "choice", "IF chain", "chain", f"FilterSpec.family of {slot}",
                   f"{slot} filter family", options=_f.FAMILIES, validated_by=dv),
               _sc(f"{slot}_order", "int", "IF chain", "chain", f"FilterSpec.order of {slot}", f"{slot} filter order",
                   minimum=1, maximum=_f.MAX_ORDER, step=1, validated_by=dv,
                   constraint="rc: 1 (an RC section is first order; a switch to rc without an order takes 1)"),
               _sc(f"{slot}_fc_hz", "float_log", "IF chain", "chain", f"FilterSpec.fc_hz of {slot}",
                   f"{slot} cutoff (Chebyshev: ripple-band edge)", unit="Hz", minimum=_f.FC_MIN_HZ,
                   maximum=_f.FC_MAX_HZ, ui=(1.0e-3, 1.0e8), validated_by=dv),
               _sc(f"{slot}_ripple_db", "float", "IF chain", "chain", f"FilterSpec.ripple_db of {slot}",
                   f"{slot} Chebyshev-I ripple", unit="dB", minimum=0.0, maximum=_f.RIPPLE_MAX_DB, minimum_open=True,
                   validated_by=dv, constraint="chebyshev1 only (rule C6)"),
               _sc(f"{slot}_bessel_norm", "choice", "IF chain", "chain", f"FilterSpec.bessel_norm of {slot}",
                   f"{slot} Bessel normalization", options=_f.BESSEL_NORMS, validated_by=dv,
                   constraint="bessel only (rule C6; if_filter.design ignores it for the other families)")]
    ch.append(_sc("gain_v", "float", "IF chain", "chain", "if_cascade.IFChain.gain_v", "amplifier voltage gain G_v",
                  unit="1", validated_by="if_cascade.IFChain",
                  constraint="finite and non-zero (a negative gain inverts the output)"))
    g["IF chain"] = tuple(ch)
    g["Record"] = (
        _sc("t_start_s", "float", "Record", "scene", "ExtendedScene.t_start_s / Scene.t_start_s (first mixer "
            "instant)", "record start", unit="s", scene_types=_BOTH, validated_by=_SV),
        _sc("t_step_s", "float_log", "Record", "scene", "ExtendedScene.t_step_s / Scene.t_step_s (instant spacing)",
            "record step", unit="s", minimum=0.0, minimum_open=True, ui=(1.0e-10, 1.0), scene_types=_BOTH,
            validated_by=_SV),
        _sc("n_samples", "int", "Record", "scene", "ExtendedScene.n_samples / Scene.n_samples (number of instants)",
            "record length", minimum=MIN_SAMPLES, maximum=MAX_SAMPLES, step=1, scene_types=_BOTH,
            validated_by=_SV + " (ADAPTER MEMORY GUARD MIN_SAMPLES .. MAX_SAMPLES, not an engine limit)"),
        _sc("output_tolerance_v", "float_log", "Record", "scene", "output tolerance eps_y of if_chain / if_motion / "
            "if_iq propagation", "output tolerance eps_y", unit="V", minimum=0.0, minimum_open=True,
            ui=(1.0e-9, 10.0), scene_types=_BOTH, validated_by=_SV),
    )
    g["Sampling / AAF"] = (
        _sc("fs_hz", "float_log", "Sampling / AAF", "option", "Preset.options['fs_hz'] -> aaf_table / "
            "aliasing_demo_view (if_aaf) and stage6.AAFSpec.fs_hz", "EXAMPLE ideal-sampler rate f_s", unit="Hz",
            minimum=0.0, minimum_open=True, ui=(1.0, 1.0e12), scene_types=_XONLY,
            validated_by="aaf_table / if_aaf (f_s > 0)",
            constraint="declaring f_s makes aliasing / AAF instruments applicable (scenario_applicability)"),
        _sc("r_max_m", "float", "Sampling / AAF", "option", "Preset.options['r_max_m'] -> if_aaf.fb_max (tau_max = "
            "2 R_max / c) and stage6.AAFSpec.range_of_interest_m", "range of interest R_max", unit="m", minimum=0.0,
            minimum_open=True, scene_types=_XONLY, validated_by="aaf_table (R_max > 0)",
            constraint="needs fs_hz in the scenario (rule C6); " + CW_RMAX_NOTE),
        _sc("f_tone_hz", "float_log", "Sampling / AAF", "option", "Preset.options['f_tone_hz'] -> "
            "if_aaf.aliasing_demo", "out-of-band demonstration tone", unit="Hz", minimum=0.0, ui=(1.0, 1.0e12),
            scene_types=_XONLY, validated_by="if_aaf (f >= 0)",
            constraint="needs fs_hz in the scenario (rule C6); if_aaf.aliasing_demo refuses f_tone_hz <= f_s / 2"),
    )
    rv = "RespirationSpec __post_init__ and if_motion.respiration_if_input"
    g["Respiration"] = (
        _sc("resp_amplitude_v", "float", "Respiration", "respiration", "if_motion.respiration_if_input(amplitude_v)",
            "CW baseband amplitude A", unit="V", validated_by=rv),
        _sc("resp_wavelength_m", "float", "Respiration", "respiration",
            "if_motion.respiration_if_input(wavelength_m)", "carrier wavelength lambda", unit="m", minimum=0.0,
            minimum_open=True, validated_by=rv),
        _sc("resp_displacement_m", "float", "Respiration", "respiration",
            "if_motion.respiration_if_input(displacement_m)", "peak displacement x_r", unit="m", validated_by=rv),
        _sc("resp_rate_hz", "float_log", "Respiration", "respiration", "if_motion.respiration_if_input(rate_hz)",
            "respiration-like rate f_r", unit="Hz", minimum=0.0, minimum_open=True, ui=(1.0e-3, 10.0),
            validated_by=rv),
        _sc("resp_phase0_rad", "float", "Respiration", "respiration", "if_motion.respiration_if_input(phase0_rad)",
            "static phase phi0", unit="rad", validated_by=rv),
        _sc("resp_dc_v", "float", "Respiration", "respiration", "if_motion.respiration_if_input(dc_v)",
            "DC level of the equivalent input", unit="V", validated_by=rv),
        _sc("resp_t_start_s", "float", "Respiration", "respiration", "RespirationSpec.t_start_s", "record start",
            unit="s", validated_by=rv),
        _sc("resp_t_step_s", "float_log", "Respiration", "respiration", "RespirationSpec.t_step_s", "record step",
            unit="s", minimum=0.0, minimum_open=True, ui=(1.0e-6, 1.0), validated_by=rv),
        _sc("resp_n_samples", "int", "Respiration", "respiration", "RespirationSpec.n_samples", "record length",
            minimum=MIN_SAMPLES, maximum=MAX_SAMPLES, step=1,
            validated_by="RespirationSpec (ADAPTER MEMORY GUARD MIN_SAMPLES .. MAX_SAMPLES)"),
        _sc("resp_output_tolerance_v", "float_log", "Respiration", "respiration", "RespirationSpec.output_tolerance_v "
            "(eps_y of the propagation)", "output tolerance eps_y", unit="V", minimum=0.0, minimum_open=True,
            ui=(1.0e-9, 10.0), validated_by=rv),
    )
    return MappingProxyType({k: g[k] for k in SCENE_CONTROL_GROUPS})


SCENE_CONTROLS = _build_scene_controls()
SCENE_CONTROL_SPECS = MappingProxyType({c.name: c for grp in SCENE_CONTROLS.values() for c in grp})


def _slot_spec(p, slot):
    if slot == "lpf":
        return p.lpf
    if slot == "hpf":
        return p.hpf
    if slot == "post0":
        return p.post[0] if p.post else None
    return p.lpf_q


def _control_value(p, c):
    """Value of control c in the scenario p, or None when the scenario's current structure does not use it."""
    sc, rs, n = p.scene, p.respiration, c.name
    if c.part == "chain":
        if n == "gain_v":
            return float(p.gain_v)
        if n == "e_n_v_per_sqrt_hz":
            if isinstance(sc, Scene) and float(p.e_n_v_per_sqrt_hz) == 0.0:
                return None                         # V-02: no wave-1 instrument models noise (custom_preset refuses)
            return float(p.e_n_v_per_sqrt_hz)
        slot, fld = next((s, n[len(s) + 1:]) for s, _k, _f in sorted(_SLOTS, key=lambda x: -len(x[0]))
                         if n.startswith(s + "_"))
        spec = _slot_spec(p, slot)
        if fld == "enabled":
            return spec is not None
        if spec is None or (fld == "ripple_db" and spec.family != "chebyshev1") or \
                (fld == "bessel_norm" and spec.family != "bessel"):
            return None
        return getattr(spec, fld)
    if c.part == "respiration":
        return None if rs is None else getattr(rs, n[len("resp_"):])
    if sc is None or (c.scene_types and type(sc).__name__ not in c.scene_types):
        return None
    if c.part == "option":
        return p.options.get(n)
    if n == "n_targets":
        return len(sc.targets)
    if n.startswith("target"):
        k, fld = n[len("target"):].split("_", 1)
        k = int(k)
        return sc.targets[k - 1][_TARGET_FIELDS.index(fld)] if k <= len(sc.targets) else None
    if n == "iq_enabled":
        return sc.iq is not None
    if n.startswith("iq_"):
        return None if sc.iq is None else sc.iq[_IQ_FIELDS.index(n[3:])]
    if n == "noise_enabled":
        return sc.noise is not None
    if n.startswith("noise_"):
        return None if sc.noise is None else sc.noise[_NOISE_FIELDS.index(n[6:])]
    if c.waveforms and sc.waveform not in c.waveforms:
        return None
    return getattr(sc, n)


def scene_controls(preset_name) -> dict:
    """Current values of every SCENE_CONTROLS control for a preset (name) or a scenario (Preset): name -> value, None
    where the scenario's current structure does not use the control (a field of the other waveforms, a target above
    n_targets, the fields of a disabled I/Q mixer, noise block or filter section, a scene field of a respiration
    scenario, ...). Passing a value back unchanged is a no-op; a non-None value for a None entry is an override that
    custom_preset checks (it may need a structural switch: waveform, n_targets or *_enabled)."""
    p = _preset_of(preset_name)
    return {c.name: _control_value(p, c) for grp in SCENE_CONTROLS.values() for c in grp}


def _c6(key, why):
    return ValueError(f"custom_preset: {key}: {why} (rule C6: a parameter the scenario does not use is refused, never "
                      f"silently ignored)")


def _check_override_type(key, v, c):
    if v is None:
        return
    if c.widget == "bool":
        if not isinstance(v, (bool, np.bool_)):
            raise ValueError(f"custom_preset: {key} must be a bool, got {v!r}")
    elif c.widget == "int":
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"custom_preset: {key} must be an integer, got {v!r}")
    elif c.widget == "choice":
        if not isinstance(v, str) or v not in c.options:
            raise ValueError(f"custom_preset: {key} must be one of {c.options}, got {v!r}")
    else:
        ok = (int, float, np.integer, np.floating) + ((complex, np.complexfloating) if key.endswith("_reflection")
                                                      else ())
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, ok):
            raise ValueError(f"custom_preset: {key} must be a real number, got {v!r}")


def _same_value(v, cur):
    """True when an override equals the scenario's current value (same kind: a bool never equals a number)."""
    if cur is None or isinstance(v, (bool, np.bool_)) != isinstance(cur, (bool, np.bool_)):
        return False
    if isinstance(v, str) or isinstance(cur, str):
        return isinstance(v, str) and isinstance(cur, str) and v == cur
    return bool(v == cur)


def _custom_scene(sc, ov, report):
    """The scene with the scene overrides applied (structural rules of custom_preset); not yet validated."""
    is_x = isinstance(sc, ExtendedScene)
    d = {f.name: getattr(sc, f.name) for f in dataclasses.fields(sc)}
    wf = ov.get("waveform", sc.waveform)
    used = _WF_FIELDS.get(wf, ())
    for k in _WF_ALL:
        if k in ov and k not in used:
            raise _c6(k, f"not used by a {wf!r} waveform")
    if wf != sc.waveform:
        for k in _WF_ALL:
            if k in d and k != "k_v_hz_per_v" and k not in used and d[k] != 0:
                report.append(f"{k} cleared ({d[k]!r} -> 0: not used by the {wf} waveform)")
                d[k] = 0 if k == "n_steps" else 0.0
    for k in _SCENE_PLAIN + ("waveform",):
        if k in ov:
            d[k] = ov[k]
    width = 3 if is_x else 2
    flds = _TARGET_FIELDS[:width]
    old = list(sc.targets)
    n = ov.get("n_targets", len(old))
    if not 1 <= int(n) <= MAX_TARGETS:
        raise ValueError(f"custom_preset: n_targets must be in [1, {MAX_TARGETS}] (scene targets: 1..MAX_TARGETS "
                         f"point targets), got {n!r}")
    n = int(n)
    for k in range(n + 1, MAX_TARGETS + 1):
        for f in flds:
            if f"target{k}_{f}" in ov:
                raise _c6(f"target{k}_{f}", f"the scenario has n_targets = {n}")
    new = []
    for i in range(n):
        base = list(old[i]) if i < len(old) else [None] * width
        for j, f in enumerate(flds):
            if f"target{i + 1}_{f}" in ov:
                base[j] = ov[f"target{i + 1}_{f}"]
        miss = [f"target{i + 1}_{f}" for j, f in enumerate(flds) if base[j] is None]
        if miss:
            raise ValueError(f"custom_preset: target {i + 1} is new (n_targets = {n}, the preset has {len(old)}): "
                             f"give {miss} (no target value is invented)")
        new.append(tuple(base))
    if n < len(old):
        report.append(f"targets {n + 1}..{len(old)} removed (n_targets = {n})")
    d["targets"] = tuple(new)
    if is_x:
        iq_keys = [f"iq_{f}" for f in _IQ_FIELDS if f"iq_{f}" in ov]
        on = bool(ov.get("iq_enabled", sc.iq is not None))
        if not on:
            if iq_keys:
                raise _c6(iq_keys[0], "the scene has no I/Q mixer (iq_enabled False)")
            if sc.iq is not None:
                report.append("I/Q mixer removed (one real channel)")
            d["iq"] = None
        else:
            if sc.iq is None:
                cfg = _iqm.IQConfig()
                base = [getattr(cfg, f) for f in _IQ_FIELDS]
                report.append("I/Q mixer added (iq.IQConfig defaults for the fields not given)")
            else:
                base = list(sc.iq)
            for j, f in enumerate(_IQ_FIELDS):
                if f"iq_{f}" in ov:
                    base[j] = ov[f"iq_{f}"]
            d["iq"] = tuple(base)
        nz_keys = [f"noise_{f}" for f in _NOISE_FIELDS if f"noise_{f}" in ov]
        on = bool(ov.get("noise_enabled", sc.noise is not None))
        if not on:
            if nz_keys:
                raise _c6(nz_keys[0], "the scene has no noise block (noise_enabled False)")
            if sc.noise is not None:
                report.append("noise block removed")
            d["noise"] = None
        else:
            if sc.noise is None:
                cfg = _mn.MixerNoiseConfig()
                base = [cfg.additive_density_v2_hz, cfg.additive_band_hz, 0.0, None, None]
                report.append("noise block added (mixer_noise.MixerNoiseConfig defaults for the fields not given)")
            else:
                base = list(sc.noise)
            for j, f in enumerate(_NOISE_FIELDS):
                if f"noise_{f}" in ov:
                    base[j] = ov[f"noise_{f}"]
            if float(base[0]) == 0.0:
                if "noise_additive_band_hz" in ov:
                    raise _c6("noise_additive_band_hz", "the additive density is 0")
                if base[1] is not None:
                    report.append("noise_additive_band_hz cleared (additive density 0)")
                    base[1] = None
            if float(base[2]) == 0.0:
                for k in ("noise_rf_f_low_hz", "noise_rf_f_high_hz"):
                    if k in ov:
                        raise _c6(k, "the RF noise density is 0")
                if base[3] is not None or base[4] is not None:
                    report.append("RF noise band edges cleared (RF density 0)")
                    base[3] = base[4] = None
            else:
                miss = [k for k, v in (("noise_rf_f_low_hz", base[3]), ("noise_rf_f_high_hz", base[4])) if v is None]
                if miss:
                    raise ValueError(f"custom_preset: a positive RF noise density needs {miss}")
            d["noise"] = tuple(base)
    return type(sc)(**d)


def _custom_section(slot, kind, cur, ov, report):
    keys = [f"{slot}_{f}" for f in _SLOT_FIELDS if f"{slot}_{f}" in ov]
    on = bool(ov.get(f"{slot}_enabled", cur is not None))
    if not on:
        if keys:
            raise _c6(keys[0], f"the {slot} section is disabled")
        if cur is not None:
            report.append(f"{slot} section removed")
        return None
    fam = ov.get(f"{slot}_family", None if cur is None else cur.family)
    order = ov.get(f"{slot}_order")
    if order is None:
        order = 1 if fam == "rc" else (None if cur is None else cur.order)
    fc = ov.get(f"{slot}_fc_hz", None if cur is None else cur.fc_hz)
    miss = [f"{slot}_{k}" for k, v in (("family", fam), ("order", order), ("fc_hz", fc)) if v is None]
    if miss:
        raise ValueError(f"custom_preset: the {slot} section is new: give {miss} (no filter value is invented)")
    if fam == "chebyshev1":
        rip = ov.get(f"{slot}_ripple_db", None if cur is None else cur.ripple_db)
        if rip is None:
            raise ValueError(f"custom_preset: {slot}_ripple_db is required by a chebyshev1 {slot} section "
                             f"(if_filter.design)")
    else:
        if f"{slot}_ripple_db" in ov:
            raise _c6(f"{slot}_ripple_db", f"ripple applies to a chebyshev1 section only ({slot} family {fam!r})")
        rip = None
    if fam == "bessel":
        bn = ov.get(f"{slot}_bessel_norm", "mag" if cur is None else cur.bessel_norm)
    else:
        if f"{slot}_bessel_norm" in ov:
            raise _c6(f"{slot}_bessel_norm", f"the Bessel normalization applies to a bessel section only ({slot} "
                                             f"family {fam!r})")
        bn = "mag" if cur is None else cur.bessel_norm
    spec = FilterSpec(fam, order, fc, kind, rip, bn)
    if cur is not None and spec == cur:
        return cur
    if cur is None:
        report.append(f"{slot} section added")
    try:
        spec.design()                               # engine validation (if_filter.design)
    except (ValueError, ArithmeticError) as exc:    # ArithmeticError: if_filter ZeroDivisionError, ripple <~ 1e-323 dB
        raise ValueError(f"custom_preset: {slot} section ({', '.join(keys) or f'{slot}_enabled'}): {exc}") from exc
    return spec


def custom_preset(preset_name, **overrides) -> Preset:
    """A CUSTOM scenario: the preset (name, or a Preset) with the SCENE_CONTROLS overrides applied by
    dataclasses.replace of its scene (ExtendedScene of a wave-2 preset; a wave-1 Scene accepts only Scene fields),
    its chain sections (FilterSpec), gain_v, amplifier e_n, respiration spec and sampling options, VALIDATED by the
    engine constructors (Scene / ExtendedScene, stage5_config / stage5_config_x, if_filter.design, if_cascade.IFChain,
    RespirationSpec.engine_input); their refusals propagate as ValueError naming the override key(s).
    Rules: an unknown override name is refused; an override that the final scenario does not use is REFUSED (Stage 5
    rule C6: a field of another waveform, a target above n_targets, a field of a disabled I/Q mixer / noise block /
    section, a ripple of a non-Chebyshev section, a Bessel normalization of a non-Bessel section, a scene field of a
    respiration scenario, a Q-branch section of a real-channel scene, R_max or a demonstration tone without f_s, an
    amplifier e_n on a noiseless wave-1 Scene); a K_v override on a wave-2 scene is reported as not displayed;
    switching the waveform clears the fields the new waveform does not use, removing a part clears its dependants, and
    each adjustment is reported in the description; a new target or section needs all its fields (no value is
    invented). An override value None, or equal to the current value (scene_controls), is a no-op (so a
    complete scene_controls dict can be passed back); with no effective change the preset itself is returned
    (bitwise-identical results). Otherwise the result is named <preset>+custom, its description lists the overrides
    and adjustments, and its instruments are the ones scenario_applicability serves (a scenario that serves
    no instrument is refused with the reasons). SYNTHETIC; every value is a user-chosen EXAMPLE."""
    p = _preset_of(preset_name)
    if not isinstance(p, Preset):
        raise ValueError(f"custom_preset: expected a preset name or an edusim.Preset, got {type(p).__name__}")
    unknown = sorted(set(overrides) - set(SCENE_CONTROL_SPECS))
    if unknown:
        raise ValueError(f"custom_preset: unknown override(s) {unknown}; the controls are SCENE_CONTROLS "
                         f"({len(SCENE_CONTROL_SPECS)} names, e.g. f0_hz, target1_range_m, lpf_fc_hz)")
    ov = {}
    current = scene_controls(p)
    for k, v in overrides.items():
        _check_override_type(k, v, SCENE_CONTROL_SPECS[k])
        if v is not None and not _same_value(v, current[k]):
            ov[k] = v                                   # an override equal to the current value is a no-op
    sc, rs = p.scene, p.respiration
    by_part = {}
    for k in ov:
        by_part.setdefault(SCENE_CONTROL_SPECS[k].part, []).append(k)
    report = []
    if by_part.get("scene") and sc is None:
        raise _c6(by_part["scene"][0], f"preset {p.name!r} has no Stage 5 scene (CW-respiration equivalent IF-node "
                                       f"input)")
    if by_part.get("respiration") and rs is None:
        raise _c6(by_part["respiration"][0], f"preset {p.name!r} has no RespirationSpec")
    if by_part.get("option") and not isinstance(sc, ExtendedScene):
        raise _c6(by_part["option"][0], "sampling options are read by the wave-2 Stage 5 instruments only (aaf_table, "
                                        "aliasing_demo_view, stage6_simulate)")
    for k in by_part.get("scene", ()):
        c = SCENE_CONTROL_SPECS[k]
        if c.scene_types and type(sc).__name__ not in c.scene_types:
            raise _c6(k, f"a wave-1 Scene has no such field (moving targets, triangle / SFCW, delay models, I/Q and "
                         f"noise are wave-2 ExtendedScene fields: use a wave-2 preset)")
    sc2 = sc
    if sc is not None and by_part.get("scene"):
        keys = ", ".join(by_part["scene"])
        try:
            sc2 = _custom_scene(sc, ov, report)
            (stage5_config_x if isinstance(sc2, ExtendedScene) else stage5_config)(sc2)   # engine constructors
        except (TypeError, ArithmeticError) as exc:
            raise ValueError(f"custom_preset: scene override(s) {keys}: {exc}") from exc
        except ValueError as exc:
            if str(exc).startswith("custom_preset:"):
                raise
            raise ValueError(f"custom_preset: scene override(s) {keys}: {exc}") from exc
    if "e_n_v_per_sqrt_hz" in ov and isinstance(sc2, Scene):
        raise _c6("e_n_v_per_sqrt_hz", "a wave-1 Scene is noiseless: no wave-1 instrument (vco_view, if_oscilloscope, "
                                       "line_spectrum, bode, step_response) models the amplifier noise e_n; use a "
                                       "wave-2 preset (noise_psd, observable_view, snr_meter, stage6_simulate)")
    if "k_v_hz_per_v" in ov and isinstance(sc2, ExtendedScene):
        report.append("k_v_hz_per_v reaches ChirpConfig.K_v but no wave-2 instrument displays it (the VCO control "
                      "voltage is shown by vco_view, wave 1 only; the Stage 5 IF does not depend on K_v)")
    rs2 = rs
    if by_part.get("respiration"):
        keys = by_part["respiration"]
        try:
            rs2 = dataclasses.replace(rs, **{k[len("resp_"):]: ov[k] for k in keys})
            with np.errstate(over="ignore", invalid="ignore"):     # a non-finite input is refused just below
                x = rs2.engine_input()                  # if_motion.respiration_if_input validation
            if not np.all(np.isfinite(np.asarray(x.u_v))):
                # adapter guard (IMPLEMENTATION_NOTES): the engine accepts e.g. a subnormal wavelength whose beta
                # overflows and returns a non-finite input; a non-finite input is refused, never displayed
                raise ValueError("the equivalent input u_v is not finite (beta = 4 pi x_r / lambda overflows: "
                                 "wavelength_m too small or displacement_m too large)")
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise ValueError(f"custom_preset: respiration override(s) {', '.join(keys)}: {exc}") from exc
    iq_final = sc2 is not None and isinstance(sc2, ExtendedScene) and sc2.iq is not None
    secs = {}
    for slot, knd, _fld in _SLOTS:
        cur = _slot_spec(p, slot)
        if slot == "lpf_q" and not iq_final:
            if f"lpf_q_enabled" in ov and ov["lpf_q_enabled"] or any(f"lpf_q_{f}" in ov for f in _SLOT_FIELDS):
                raise _c6(next(k for k in ov if k.startswith("lpf_q_")), "a Q-branch section is used by an I/Q "
                                                                         "scene only")
            if cur is not None:
                report.append("lpf_q removed (no I/Q mixer)")
            secs[slot] = None
            continue
        secs[slot] = _custom_section(slot, knd, cur, ov, report)
    post = ((secs["post0"],) if secs["post0"] is not None else ()) + tuple(p.post[1:])
    opts = dict(p.options)
    for k in by_part.get("option", ()):
        opts[k] = _real(k, ov[k], 0.0, lo_open=(k != "f_tone_hz"))
    for k in ("r_max_m", "f_tone_hz"):
        if k in ov and "fs_hz" not in opts:
            raise _c6(k, "the scenario declares no sampling rate fs_hz")
    core = dataclasses.replace(p, scene=sc2, respiration=rs2, lpf=secs["lpf"], hpf=secs["hpf"], post=post,
                               lpf_q=secs["lpf_q"], gain_v=ov.get("gain_v", p.gain_v),
                               e_n_v_per_sqrt_hz=ov.get("e_n_v_per_sqrt_hz", p.e_n_v_per_sqrt_hz),
                               options=MappingProxyType(opts))
    ck = [k for k in ov if SCENE_CONTROL_SPECS[k].part == "chain"]
    try:
        core.chain()                                    # if_cascade.IFChain validation
        if iq_final:
            core.chain_q()
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ValueError(f"custom_preset: chain override(s) {', '.join(ck) or '(sections)'}: {exc}") from exc
    if core == p:
        return p
    name = p.name if p.name.endswith(CUSTOM_SUFFIX) else p.name + CUSTOM_SUFFIX
    txt = "; ".join(f"{k} = {ov[k]!r}" for k in sorted(ov))
    core = dataclasses.replace(core, name=name, title=p.title + " [CUSTOM]",
                               description=p.description + CUSTOM_MARK + ": " + txt
                               + (" | adjusted: " + "; ".join(report) if report else "")
                               + " (user-chosen EXAMPLE values; SYNTHETIC)", instruments=())
    app = scenario_applicability(core)
    served = tuple(i for i in ALL_INSTRUMENTS if not app[i])
    if not served:
        raise ValueError("custom_preset: the custom scenario serves no instrument (the structure set by the "
                         "override(s) " + txt + " is refused by every instrument): "
                         + "; ".join(f"{i}: {app[i]}" for i in ALL_INSTRUMENTS))
    return dataclasses.replace(core, instruments=served)


_R_WAVE1 = ("a wave-1 instrument: it needs a wave-1 Scene preset (stationary sawtooth / CW, real channel); the "
            "Stage 5 + IF chain of this scenario is shown by stage6_simulate")
_R_WAVE2 = "a wave-2 instrument: it needs a wave-2 scenario (ExtendedScene or RespirationSpec); this is a wave-1 Scene"
_R_RESP = "needs the CW-respiration equivalent IF-node input (RespirationSpec); this scenario is a Stage 5 scene"
_R_S5 = ("needs a Stage 5 scene; this scenario is the CW-respiration equivalent IF-node input (no Stage 5 scene, "
         "R6.1A-06 (a))")
_R_SINGLE = "the chain must be ONE 6.1 section with unit gain (method P of 6.2a / 6.2b)"


def scenario_applicability(p) -> MappingProxyType:
    """STRUCTURAL applicability rule of a scenario (preset name or Preset): instrument -> '' when served, else the
    reason. It reads only the structure (scene type, I/Q present, noise block present, moving targets, waveform,
    respiration spec, number of chain sections and gain, declared sampling options) and reproduces the instruments of
    every registered preset (tested):
      wave-1 Scene: vco_view, line_spectrum, bode, step_response; if_oscilloscope iff ONE section with unit gain.
      RespirationSpec: cascade_propagation, respiration_distortion, dc_block_view, stage6_simulate (6.2b-resp / 6.3-resp
        routes); respiration_view iff the chain without its HPF is ONE section with unit gain.
      ExtendedScene (S = stationary targets and a sawtooth or CW waveform; R = real channel):
        moving_target_view: R and (moving targets or triangle / SFCW) and ONE section with unit gain (6.2b scope);
        iq_view: I/Q and S;  image_ratio_view: I/Q;
        noise_psd, snr_meter: R and a Stage 5 noise block and S (the chain e_n alone is shown by stage6_simulate);
        observable_view: as noise_psd plus ONE section with unit gain and at least one white source (additive density
          > 0, chain e_n > 0, or RF noise with a CW LO);
        aaf_table: R and stationary targets and waveform sawtooth / triangle / CW and options fs_hz and r_max_m (a CW
          scene also needs the instrument option guard_hz > 0 or band_of_interest_hz: an option-level refusal of
          aaf_table naming them, V-04);
        aliasing_demo_view: options fs_hz and f_tone_hz (chain-only demonstration);
        stage6_simulate: the 6.6 route table (I/Q needs S; a real multi-section chain needs S).
    Option-level refusals (e.g. a realization with the 5.5 noise PSD) and NOT_EVALUATED results stay with the engine."""
    p = _preset_of(p)
    sc, rs = p.scene, p.respiration
    n_sec = (p.lpf is not None) + (p.hpf is not None) + len(p.post)
    unit = float(p.gain_v) == 1.0
    single = n_sec == 1 and unit
    out = {}
    if rs is not None:
        single_lpf = (p.lpf is not None) + len(p.post) == 1 and unit
        for i in ALL_INSTRUMENTS:
            out[i] = _R_WAVE1 if i in INSTRUMENTS else _R_S5
        for i in ("cascade_propagation", "respiration_distortion", "dc_block_view", "stage6_simulate"):
            out[i] = ""
        out["respiration_view"] = "" if single_lpf else ("the chain without its HPF must be ONE 6.1 section with unit "
                                                         "gain (6.2b method P); use cascade_propagation")
        return MappingProxyType(out)
    if isinstance(sc, Scene):
        for i in ALL_INSTRUMENTS:
            out[i] = "" if i in INSTRUMENTS else _R_WAVE2
        if not single:
            out["if_oscilloscope"] = (f"wave 1 propagates {_R_SINGLE[4:]}; this chain has {n_sec} section(s) and gain_v"
                                      f" = {float(p.gain_v):g} (multi-section time response: a wave-2 scenario, "
                                      f"stage6_simulate)")
        return MappingProxyType(out)
    if not isinstance(sc, ExtendedScene):
        raise ValueError(f"scenario_applicability: the scenario has neither a scene nor a RespirationSpec")
    moving, wf, iq = sc.is_moving, sc.waveform, sc.is_iq
    stat_sc = not moving and wf in ("sawtooth", "cw")
    noise = sc.noise is not None
    for i in ALL_INSTRUMENTS:
        out[i] = _R_WAVE1 if i in INSTRUMENTS else (_R_RESP if i in ("respiration_view", "cascade_propagation",
                                                                    "respiration_distortion", "dc_block_view") else "")

    def need(inst, cond, why):
        if not out[inst] and not cond:
            out[inst] = why
    need("moving_target_view", not iq, "needs a single real channel (iq_enabled False); the I/Q architecture is iq_view")
    need("moving_target_view", moving or wf in ("triangle", "sfcw"),
         "the 6.2b scope: moving targets, a triangle or an SFCW waveform (a stationary sawtooth / CW scene is the 6.2a "
         "route of stage6_simulate)")
    need("moving_target_view", single, _R_SINGLE)
    need("iq_view", iq, "needs a quadrature (I/Q) scene (iq_enabled True)")
    need("iq_view", stat_sc, "6.3 filter_iq: stationary targets and a sawtooth or CW waveform")
    need("image_ratio_view", iq, "needs the gain / phase error of an I/Q mixer (iq_enabled True)")
    for i in ("noise_psd", "observable_view", "snr_meter"):
        need(i, not iq, "a real-channel noise instrument (I/Q noise is REFUSED by the route table)")
        need(i, noise, "needs a Stage 5 noise block (noise_enabled True); the chain e_n alone is shown by "
                       "stage6_simulate")
        need(i, stat_sc, "the 6.4a / 6.4b scope of the adapter: stationary targets and a sawtooth or CW LO")
    need("observable_view", single, _R_SINGLE + " (the deterministic part)")
    if noise:
        white = float(sc.noise[0]) > 0.0 or float(p.e_n_v_per_sqrt_hz) > 0.0 or (wf == "cw" and
                                                                                  float(sc.noise[2]) > 0.0)
        need("observable_view", white, "no white noise source (additive density 0, chain e_n 0 and no CW-LO RF noise)")
    need("aaf_table", not iq, "the 6.5 anti-alias analysis of an I/Q scene is REFUSED (route table)")
    need("aaf_table", not moving and wf in ("sawtooth", "triangle", "cw"),
         "the 6.5 component constructors: stationary targets and a sawtooth, triangle or CW waveform")
    need("aaf_table", "fs_hz" in p.options and "r_max_m" in p.options, "needs the options fs_hz and r_max_m")
    need("aliasing_demo_view", "fs_hz" in p.options and "f_tone_hz" in p.options,
         "needs the options fs_hz and f_tone_hz")
    if iq:
        need("stage6_simulate", stat_sc, "6.6 route table: an I/Q scene with moving targets / triangle / SFCW is "
                                         "REFUSED (no I/Q block for them)")
    else:
        need("stage6_simulate", single or stat_sc, "6.6 route table: a multi-section chain with moving targets / "
                                                   "triangle / SFCW is REFUSED (6.2b takes ONE filter)")
    return MappingProxyType(out)


def _preset_controls_of(p, name):
    spec = p.lpf if p.lpf is not None else p.hpf
    d = {"preset": name, "family": spec.family, "order": int(spec.order), "fc_hz": float(spec.fc_hz),
         "kind": spec.kind, "ripple_db": 1.0 if spec.ripple_db is None else float(spec.ripple_db)}
    d.update(dict(p.options))
    return d


def _mark_custom(res, p):
    if CUSTOM_MARK not in p.description:
        return res
    return dataclasses.replace(res, assumptions=tuple(res.assumptions) + (
        f"CUSTOM scenario {p.name}: " + p.description.split(CUSTOM_MARK + ": ", 1)[1],))


def _controls_given(family, order, fc_hz, kind, ripple_db, bessel_norm):
    named = (("family", family), ("order", order), ("fc_hz", fc_hz), ("kind", kind), ("ripple_db", ripple_db))
    out = [f"{k} = {v!r}" for k, v in named if v is not None]
    if bessel_norm != "mag":
        out.append(f"bessel_norm = {bessel_norm!r}")
    return ", ".join(out)


def _check_filter_controls_structure(p, instrument, family, order, fc_hz, kind, ripple_db, bessel_norm):
    """nb_int fix V-01 (run_scenario only; run_instrument without scene_overrides is unchanged): the flat filter
    controls address the primary lpf / hpf section. A wave-1 instrument rebuilds the chain as that ONE unit-gain
    section, so a scenario whose chain is anything else is REFUSED, naming what would be discarded; a scenario
    without an lpf or hpf section has nothing the controls can address (refused for both waves)."""
    given = _controls_given(family, order, fc_hz, kind, ripple_db, bessel_norm)
    if p.lpf is None and p.hpf is None:
        raise ValueError(f"run_scenario: the filter controls ({given}) address the lpf / hpf section, but scenario "
                         f"{p.name!r} has neither (lpf_enabled False, hpf_enabled False): set its sections through the "
                         f"scene controls and run without filter controls")
    if instrument in WAVE2_INSTRUMENTS:
        return
    lost = []
    if float(p.gain_v) != 1.0:
        lost.append(f"gain_v = {float(p.gain_v):g}")
    if p.lpf is not None and p.hpf is not None:
        lost.append("hpf_enabled (the hpf section)")
    if p.post:
        lost.append("post0_enabled (the post section" + (f"s 1..{len(p.post)}" if len(p.post) > 1 else "") + ")")
    if float(p.e_n_v_per_sqrt_hz) != 0.0:
        lost.append(f"e_n_v_per_sqrt_hz = {float(p.e_n_v_per_sqrt_hz):g}")
    if lost:
        n_sec = (p.lpf is not None) + (p.hpf is not None) + len(p.post)
        raise ValueError(f"run_scenario: the filter controls ({given}) rebuild the chain of the wave-1 instrument "
                         f"{instrument!r} as ONE 6.1 section with unit gain, but scenario {p.name!r} has {n_sec} "
                         f"section(s) and gain_v = {float(p.gain_v):g}: they would silently discard "
                         f"{'; '.join(lost)} (rule C6): set the chain through the scene controls (lpf_*, hpf_*, "
                         f"post0_*, gain_v) and run without filter controls")


def _slot_keys(slot):
    return tuple(f"{slot}_{f}" for f in ("enabled",) + _SLOT_FIELDS)


def _custom_chain_overrides(p, slots):
    """Chain override keys of a CUSTOM scenario on the given section slots: the keys whose scene_controls value
    differs from the registered base preset's (every non-None key of those slots when the base is not registered)."""
    if CUSTOM_MARK not in p.description:
        return []
    keys = [k for s in slots for k in _slot_keys(s)]
    cur = scene_controls(p)
    base = p.name[:-len(CUSTOM_SUFFIX)] if p.name.endswith(CUSTOM_SUFFIX) else None
    if base not in ALL_PRESET_NAMES:
        return [k for k in keys if cur[k] not in (None, False)]
    ref = scene_controls(base)
    out = []
    for s in slots:
        en = f"{s}_enabled"
        if not _same_value(cur[en], ref[en]):
            out.append(en)                          # a section added or removed: its fields follow from that switch
            continue
        out.extend(k for k in _slot_keys(s)[1:] if not (cur[k] is None and ref[k] is None)
                   and not _same_value(cur[k], ref[k]))
    return out


def _check_filter_controls_custom(p, new, slot, controls):
    """nb_int fix V-01: a filter control must not overwrite a section value that a CUSTOM override set (the result's
    assumptions list the overrides, so they would misstate the chain). `new`: the section the controls produce;
    `slot`: the section it replaces (lpf / hpf). Refused with the conflicting override keys named."""
    old = _slot_spec(p, slot)
    if old is None or new.kind != old.kind:
        other = "hpf" if slot == "lpf" else "lpf"
        changed = set(_slot_keys(slot)) | (set(_slot_keys(other)) if old is not None else set())
    else:
        changed = {f"{slot}_{f}" for f in _SLOT_FIELDS if getattr(old, f) != getattr(new, f)}
    conflict = [k for k in _custom_chain_overrides(p, ("lpf", "hpf")) if k in changed]
    if conflict:
        raise ValueError(f"run_scenario: the filter controls ({_controls_given(*controls)}) would overwrite the "
                         f"CUSTOM override(s) {conflict} of scenario {p.name!r} (its assumptions would then misstate "
                         f"the chain): change the section through the scene controls ({slot}_*) and run without "
                         f"filter controls")


def run_scenario(instrument, scenario, *, family=None, order=None, fc_hz=None, kind=None, ripple_db=None,
                 bessel_norm="mag", run=None, **options) -> InstrumentResult:
    """run_instrument for a scenario object: `scenario` is a Preset (custom_preset) or a preset name. The same
    dispatch as run_instrument (filter controls, run reuse, instrument options); an instrument the scenario does not
    serve is refused with the reason of scenario_applicability. A custom scenario's result carries one more
    assumption listing its overrides. Engine refusals and NOT_EVALUATED results are kept unchanged.
    Filter controls (nb_int fix V-01) are REFUSED, naming what they would discard or overwrite, when the instrument is
    a wave-1 one and the chain is not ONE unit-gain section, when the scenario has no lpf / hpf section, or when they
    would change a section value that a CUSTOM override set; otherwise they act as in run_instrument."""
    if instrument not in ALL_INSTRUMENTS:
        raise ValueError(f"unknown instrument {instrument!r}; available: {ALL_INSTRUMENTS}")
    p0 = _preset_of(scenario)
    if not isinstance(p0, Preset):
        raise ValueError(f"run_scenario: expected a Preset (custom_preset) or a preset name, got "
                         f"{type(p0).__name__}")
    if instrument not in p0.applicable():
        why = scenario_applicability(p0)[instrument] or "not listed in the scenario's instruments"
        raise ValueError(f"run_scenario: scenario {p0.name!r} does not serve {instrument!r}: {why}")
    p = p0
    controlled = any(v is not None for v in (family, order, fc_hz, kind))
    ctl = (family, order, fc_hz, kind, ripple_db, bessel_norm)  # as given (named in a V-01 refusal)
    if controlled:
        _check_filter_controls_structure(p0, instrument, *ctl)
    if instrument in WAVE2_INSTRUMENTS:
        if controlled:
            p = _controlled_preset(p, family, order, fc_hz, kind, ripple_db, bessel_norm)
            knd = kind if kind is not None else (p0.lpf if p0.lpf is not None else p0.hpf).kind
            slot = "lpf" if knd == "lowpass" else "hpf"        # the slot _controlled_preset replaced
            _check_filter_controls_custom(p0, getattr(p, slot), slot, ctl)
        return _mark_custom(_run_wave2(instrument, p, run, dict(options)), p0)
    if controlled:
        d = _preset_controls_of(p, p.name)
        fam = d["family"] if family is None else family
        if order is None:
            order = 1 if fam == "rc" else d["order"]
        spec = FilterSpec(fam, order, d["fc_hz"] if fc_hz is None else fc_hz, d["kind"] if kind is None else kind,
                          (d["ripple_db"] if ripple_db is None else ripple_db) if fam == "chebyshev1" else None,
                          bessel_norm)
        _check_filter_controls_custom(p0, spec, "lpf" if p0.lpf is not None else "hpf", ctl)
        chain = _as_chain(spec.design())
    else:
        chain = p.chain()
    if instrument == "vco_view":
        res = vco_view(p.scene, **options)
    elif instrument == "bode":
        res = bode(chain, **options)
    elif instrument == "step_response":
        res = step_response(chain, **options)
    else:
        run = _preset_run(p, run)
        res = (if_oscilloscope(run, chain, **options) if instrument == "if_oscilloscope" else
               line_spectrum(run, chain, **options))
    return _mark_custom(res, p0)


# -------------------------------------------------------------------- describe(): Method / Encoding / keys (VC-01..12)
STATUS_MEANING = MappingProxyType({
    STATUS_DETERMINISTIC: "a deterministic value or transfer of the stated model (no guarantee needed beyond the "
                          "model)",
    STATUS_CERTIFIED: "an if_chain bound field built from section 5.1 certified enclosures under the stated "
                      "hypotheses (floating-point evaluation of the bound formulas is not enclosed)",
    STATUS_NOT_CERTIFIED: "an if_chain / if_motion bound field with any other basis, or a conditional 6.2b bound: NOT "
                          "a certified enclosure",
    STATUS_ESTIMATED: "an estimate: no guarantee",
    STATUS_INDICATOR: "a mask or flag (masked: the output is NaN there; warm_up, reset_memory, record window and "
                      "route texts are indicators that mask nothing)",
    STATUS_PARAMETER: "a declared parameter (cutoff, tolerance, EXAMPLE value, descriptive band)",
    STATUS_DISPLAY_ONLY: "display DFT: resolution 1/T_obs, zero padding adds no resolution, not an estimator",
    STATUS_BOUND: "an exact-arithmetic bound under DERIVED (or ASSUMED) input declarations that its engine does not "
                  "label certified: NOT CERTIFIED",
    STATUS_REALIZATION: "one seeded pseudo-random realization (seed shown): one draw, not an expected value",
    STATUS_NOT_EVALUATED: "a quantity the engine deliberately does not evaluate (reason given); a None or nan printed "
                          "for it is not a value",
})
KIND_MEANING = MappingProxyType({
    "deterministic_value": "a value of the deterministic model (instantaneous voltage, frequency, line amplitude)",
    "deterministic_transfer": "a transfer quantity of the LTI chain (|H|, phase, group delay, step response, ratio)",
    "bound": "an upper bound on the size of an error or deviation (never the size of the quantity itself)",
    "estimate": "an estimate without guarantee",
    "indicator": "a mask, flag or descriptive text of the engine",
    "parameter": "a declared input of the model or of the display",
    "coordinate": "an axis coordinate (time or frequency)",
    "representation": "a display representation (display DFT), not a model quantity",
    "realization": "one sample path of a random quantity (seeded)",
    "expected_value": "an ensemble (expected) value of a random quantity, e.g. a predicted variance or sigma",
    "time_averaged": "a time-averaged second-order statistic (PSD or variance) over the LO period",
})
INSTRUMENT_METHOD = MappingProxyType({
    "vco_view": "evaluates the Stage 1 waveform object (waveform.inst_frequency and, for a linear FM sweep, "
                "control_voltage) on a uniform display grid; the record window is an indicator of the scene's mixer "
                "instants; no signal processing",
    "if_oscilloscope": "runs Stage 5 (stage5.simulate) at the scene instants and propagates the chosen Stage 5 field "
                       "through ONE 6.1 filter by if_chain.propagate (numerical propagation, method P, with the bound "
                       "fields labelled as the engine's enclosure basis says); the stated prediction is the sum of the "
                       "analytic line amplitudes |H(f)| A read from the Stage 5 per-target descriptors "
                       "(if_cascade.chain_response)",
    "line_spectrum": "reads the Stage 5 per-target descriptors at the instants outside transitions and masks, groups "
                     "equal frequencies into lines and weights each line by |H_chain(f)| from "
                     "if_cascade.chain_response (steady state of the LTI chain; NOT an FFT)",
    "bode": "evaluates if_cascade.chain_response (magnitude, continuous phase, group delay) on a frequency grid at "
            "the chosen plane, and if_filter.noise_bandwidth per 6.1 section (B_n one-sided, beta_n two-sided)",
    "step_response": "exact unit-step response of ONE 6.1 section by if_filter.step_response (analytic residue sum) "
                     "and the descriptive settling metrics of if_filter.settling (LAST violation of the 2 % / 1 % "
                     "band)",
    "moving_target_view": "runs Stage 5 and propagates its field through ONE 6.1 filter by "
                          "if_motion.propagate_extended (method P of 6.2a extended to moving targets, triangle and "
                          "SFCW), beside the 6.2b per-segment closed-form predictions at the window MIDPOINT beat and "
                          "the SFCW dwell records",
    "respiration_view": "builds the CW-respiration equivalent IF-node input by if_motion.respiration_if_input "
                        "(DERIVED input bounds) and propagates it through ONE 6.1 filter by "
                        "if_motion.filter_equivalent_input (method P), beside the Jacobi-Anger harmonic prediction",
    "cascade_propagation": "propagates the respiration equivalent input through the whole IF chain by "
                           "if_iq.propagate_chain (one combined state-space realization) with DERIVED declared input "
                           "bounds, beside the Jacobi-Anger steady state of if_motion.cw_harmonic_prediction",
    "iq_view": "runs a Stage 5 quadrature scene and filters the two physical branch voltages by if_iq.filter_iq "
               "through chain_i and chain_q, beside the composed steady-state prediction inside the steady window",
    "image_ratio_view": "evaluates the steady-state image-to-desired power ratio of a line after the two chains by "
                        "if_iq.iq_line_response with the mixer coefficients of iq.iq_coefficients (composed formula "
                        "of 6.3)",
    "dc_block_view": "exact unit-step response of the whole chain by if_iq.chain_step_response, its DC transfer by "
                     "if_iq.dc_residual, descriptive settling times by if_iq.step_settling (grid + bisection, "
                     "ESTIMATED) and, for an RC high-pass, the closed form of if_iq.first_order_settling",
    "respiration_distortion": "per-harmonic steady-state prediction of the CW respiration baseband by "
                              "if_iq.cw_respiration_prediction through an LPF-only chain and an LPF + HPF chain "
                              "(Jacobi-Anger line sums; no start-up transient)",
    "noise_psd": "builds the noise sources (if_noise.stage5_noise_source, if_noise.amplifier_source), shapes each "
                 "input PSD by |H|^2 from its own plane (if_noise.output_psd) and integrates the output variance per "
                 "source (if_noise.output_variance; time-averaged second-order statistics)",
    "observable_view": "adds to the deterministic filtered IF of the same single-filter chain (if_chain.propagate or "
                       "if_motion.propagate_extended) one seeded realization of the filtered white sources by "
                       "if_noise_paths.observable_if; the +-1 sigma band is the predicted steady-state standard "
                       "deviation (Lyapunov), not a bound",
    "snr_meter": "filtered SNR at the chain output by if_noise_paths.filtered_snr: signal = the target's analytic "
                 "line (tone or DC), noise = the included white sources; the NOT EVALUATED cases are the engine's",
    "aaf_table": "if_aaf.fb_max of the scene and range of interest, out-of-band components from the 6.5 "
                 "constructors (beyond-range echo, transition beat, sum region) folded by if_aaf.alias_table for the "
                 "ideal sampler f_s, and the white-noise fold fraction by if_aaf.noise_fold_fraction",
    "aliasing_demo_view": "ideal-sampler identities by if_aaf.aliasing_demo: samples of the out-of-band tone vs its "
                          "alias tone, samples of the analog chain output vs the predicted alias, and a digital filter "
                          "applied after sampling",
    "stage6_simulate": "stage6.simulate composes the routed block (stage6.plan_route: 6.2a / 6.2b / 6.3) with the "
                       "6.4a noise statistics, the 6.4b cross-check, filtered SNR and realization, and the 6.5 "
                       "anti-alias analysis; the adapter only displays its fields",
    "display_spectrum": "one-sided DFT magnitude (numpy.fft.rfft) of a finite uniformly sampled record with a Hann or "
                        "rectangular window and peak-amplitude scaling; DISPLAY ONLY, not an estimator",
})
ENCODING_COLOUR_RULE = ("Colour rule: colours identify the series of this figure only; they are NOT evidence-status "
                        "codes (the same colour can carry different statuses in different figures); the status is the "
                        "[bracket] of each legend entry and of each Encoding line.")
_STYLE_WORDS = MappingProxyType({
    "line": "solid line", "band": "shaded band between its lower and upper curves",
    "stem": "stems with circle markers", "mask": "light shaded vertical region where the indicator is True",
    "vline": "dotted vertical line(s)", "hline": "dashed horizontal line",
    "span": "translucent vertical span (a vertical line when its two edges coincide)", "marker": "circle markers"})
_COLOUR_WORDS = MappingProxyType({"tab:blue": "blue", "tab:orange": "orange", "tab:green": "green", "tab:red": "red",
                                  "tab:purple": "purple", "tab:brown": "brown", "tab:gray": "grey",
                                  "tab:olive": "olive", "tab:cyan": "cyan", "k": "black"})


def _colour_word(s):
    col = s.color or _STATUS_COLOR.get(s.status) or ""
    if not col:
        return "default colour cycle"
    try:
        return f"grey level {float(col):g}"
    except ValueError:
        return _COLOUR_WORDS.get(col, col)


def _ascii(text):
    return str(text).encode("ascii", "backslashreplace").decode("ascii")


def encoding_lines(result: InstrumentResult) -> tuple:
    """The auto-generated Encoding block of describe(): per panel its title, axes with units and scales, then per
    series how it is drawn (style), its effective colour (the rule of plot()), name, evidence status with its
    meaning, kind, reference plane and note; a 'NOT DRAWN' line for a total-deviation bound that is a value but not
    a band; the colour rule. SYNTHETIC."""
    out = ["Encoding (what each drawn element means):"]
    for k, p in enumerate(result.panels):
        out.append(f"  Panel {k + 1} '{p.title}': x = {p.x_label} [{p.x_unit}] ({p.x_scale} scale), y = {p.y_label} "
                   f"[{p.y_unit}] ({p.y_scale} scale)" + (f", x display range {p.x_range}" if p.x_range else ""))
        ss = [s for s in result.series if s.panel == k]
        if not ss:
            out.append("    (no series drawn in this panel)")
        for s in ss:
            st = _STYLE_WORDS.get(s.style, s.style)
            if s.style == "stem" and s.width > 0.0:
                st = "wide translucent stems with open circles"
            out.append(f"    - {st}, {_colour_word(s)}: {s.name} [{s.status}: {STATUS_MEANING.get(s.status, '?')}]; "
                       f"kind {s.kind}; plane {s.plane or 'not stated'}" + (f"; note: {s.note}" if s.note else ""))
    if not result.panels:
        out.append("  (no panel)")
    if "max_total_deviation_bound_v" in result.values and not any("total_deviation_bound_v" in s.name
                                                                   for s in result.series):
        v = result.values["max_total_deviation_bound_v"]
        out.append(f"  NOT DRAWN: output_v +- total_deviation_bound_v (max {_fmt(v)} V "
                   f"[{result.value_status['max_total_deviation_bound_v']}]): the response to the FULL v_IF can differ "
                   f"from output_v by up to this bound; the drawn output_error_bound_v band does not enclose it.")
    out.append("  " + ENCODING_COLOUR_RULE)
    return tuple(_ascii(x) for x in out)


def _describe_extra(result):
    """Lines appended by describe() after the Label line (nb_int): Method (VC-03), Encoding (VC-02/07/08/09), status
    and kind keys of the statuses / kinds used (VC-12) and the validity note (VC-01)."""
    out = ["Method: " + INSTRUMENT_METHOD.get(result.instrument, "UNKNOWN (no method text registered for this "
                                                                  "instrument)")]
    out.extend(encoding_lines(result))
    used = []
    for st in tuple(s.status for s in result.series) + tuple(result.value_status.values()):
        if st not in used:
            used.append(st)
    out.append("Status key (statuses used here): " + "; ".join(f"{st} = {STATUS_MEANING.get(st, '?')}"
                                                              for st in used))
    kinds = []
    for kd in tuple(s.kind for s in result.series) + tuple(result.value_kinds.values()):
        if kd not in kinds:
            kinds.append(kd)
    out.append("Kind key (kinds used here): " + "; ".join(f"{kd} = {KIND_MEANING.get(kd, 'see the engine')}"
                                                          for kd in kinds))
    out.append("Validity: " + str(result.validity_note))
    return [_ascii(x) for x in out]
