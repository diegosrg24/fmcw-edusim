"""A0c - the ENGINE FACADE of the nine-scope FMCW laboratory (fmcwsim/lab_chain.py). SYNTHETIC.

Notes: build_lab/A0c/IMPLEMENTATION_NOTES.md. This module only COMPOSES fmcwsim: it maps a `lab_core.LabState` to the engine objects (ext_chain.Scenario, the accepted
Stage 1-8 configurations, the E1-E8 / PB1-PB4 extensions), runs ONLY the stale blocks through the very functions that `ext_chain.run` calls (reusing the cached upstream
results of `lab_core.ResultCache`) and returns, for each of the nine blocks, a `BlockOut`: read-only arrays with units and kinds, derived quantities with statuses, the list of
fmcwsim calls used, warnings, REFUSED / NOT_EVALUATED reasons and a SEPARATE ground-truth mapping. It contains NO signal, filter, quantizer or estimator of its own: the only
arithmetic is display arithmetic (axes, unit conversion, dB, a sum of the per-target phasors, differences of two engine arrays) and the declaration of the DSP hypotheses
(wavelength c / f, sweep slope, repetition period, kept window) from the generator / time-base parameters.

BLOCKS. B1 generator / VCO (E1), B2 transmitter + antenna (Stage 2 TransmitChain, E2 patterns), B3 propagation (E3b echoes, Stage 3), B4 targets (kinematics = scene definition),
B5 receiver (Stage 4), B6 mixer + I/Q (+ E4 seeded noise through E5), B7 IF chain (E6 / PB1), B8 ADC (E7), B9 digital processing (E8 / PB3 / Stage 8) on the DIGITALIZED record only.

ONE FORMULATION. The lab-class scene is the accepted repetition-local DIFFERENCE-CHANNEL formulation (E5): the 2.1 GHz carrier is never sampled, the beat / settled dwell values
live on a slow grid (f_s = 2 kHz sawtooth / triangle / SFCW, 40 Hz CW). A scene that needs RF-rate sampling (an IF chain on a stepped carrier, the settled-dwell staircase through a
chain, the sum component of the mixer) is the EDUCATIONALLY SCALED scene (c = 1000 m/s, kHz carrier). Every BlockOut states which formulation it holds (`formulation`).

MODES. integrated: every upstream block is the user's. isolated: block B is evaluated with the CANONICAL STANDARD upstream blocks of the scale (lab_core.canonical_state: the
default sawtooth I/Q single-target reference preset), the user's shared scene (targets, time base) and its own parameters; changing another block does not move it.

THE ESTIMATOR RULE. B9 hands the estimators ONLY the `dsp_record.SampledRecord` built from the ADC output; during the estimator calls `motion_scene.ground_truth` is replaced by a
function that refuses (a runtime guard, tested); the simulated truth is computed AFTER the estimates, stored in `BlockOut.truth` / `ChainRun.truth` (separate objects) and used only to
be drawn next to them.

COST CLASSES. Every BlockOut carries `cost_class` ('auto' | 'run', lab_core.cost_class) and the measured `elapsed_s`. A block of class 'run' is NOT computed by `ChainRunner.run`
unless `explicit=True` (the Run button); it is then reported with status 'NEEDS_RUN' (never an obsolete result presented as current). Nothing is certified.

C1 MAPPINGS (campaign C, build_lab/C1/IMPLEMENTATION_NOTES.md; no physics added): tx.line_loss_db -> TxConfig(gain_db - line_loss_db) (B2 reports the PowerBudget of that equivalent
configuration plus the line / antenna dissipation split); tx / rx.boresight_* -> antenna_pattern.PlacedAntenna(pattern, Orientation(az, el, 0)) (`tx_antenna` / `rx_antenna`);
rx.polarization_model 'states' -> polarization.monostatic_link(...).plf as the ONE pol_factor (`effective_plf`); mixer.leakage_* -> ExtendedMixerConfig.leakage (`build_leakage`);
if_chain.post_sections -> IFChain.post. Each mapping takes exactly the pre-C1 code path at its neutral value.

ACTIVE FIELDS ONLY (B1a, campaign C, RV-AUD-01; build_lab/B1a/IMPLEMENTATION_NOTES.md): every builder (decorator `_engine_input`) and every block computation of `ChainRunner` receive
`lab_core.engine_view(state)`, in which each INACTIVE field (registry `when` not satisfied: a field the block hash leaves out) holds its declared default, so a leftover value of an
inactive field can never reach an engine object, and an equal hash means an equal engine configuration. `design_if_chain` is the one documented exception for `if_chain.enabled`:
the scope-7 theory preview of the designed filters with the chain switched off (no chain run, no B7 result). An engine refusal without its own parameter is reported with the lab
field it names (`lab_field_of`), never with the exception class.

SIGNED CONVENTIONS. R(t) radar-target range, v = dR/dt > 0 RECEDING, f_D = -2 v / lambda, complex beat f_b = f_echo - f_TX = -S tau + f_D, I/Q line at +f_b, echo phase -4 pi R / lambda;
R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m) (f_m is the MECHANICAL frequency, not the Doppler frequency).
"""
from __future__ import annotations

import dataclasses
import functools
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from . import adc as _adc
from . import adc_nonideal as _an
from . import antenna as _ant
from . import antenna_pattern as _ap
from . import dsp_detect as _dd
from . import dsp_record as _rec
from . import dsp_sfcw as _sf
from . import dsp_spectrum as _dsp_sp
from . import dsp_tf as _tf
from . import dsp_window as _dwin
from . import ext_chain as _ec
from . import ext_if as _ei
from . import ext_mixer as _em
from . import if_cascade as _cas
from . import if_filter as _flt
from . import if_iq as _iiq
from . import iq as _iq
from . import lab_core as L
from . import mixer as _mx
from . import mixer_delay as _md
from . import mixer_leakage as _ml
from . import motion_scene as _ms
from . import motion_target as _mt
from . import radar_equation as _req
from . import receiver as _rx
from . import rx_chain as _rc
from . import rx_noise as _rn
from . import stage8 as _s8
from . import target as _tg
from . import transmitter as _tx
from . import tx_chain as _txc
from . import wave_spectrum as _ws
from . import waveform as _wf
from .lab_core import LabRefusal, LabState

LABEL = "SYNTHETIC"
BLOCKS = L.BLOCKS
BLOCK_STATUSES = ("EVALUATED", "NOT_REQUESTED", "NOT_EVALUATED", "REFUSED", "NEEDS_RUN")
DERIVED_STATUSES = ("EVALUATED", "MODEL", "DERIVED_CONDITIONAL", "NOT_EVALUATED", "REFUSED")
KINDS = MappingProxyType({
    "parameter": "an input value of the state", "deterministic_value": "exact relation / accepted block output", "model_prediction": "MODEL value (assumption stated)",
    "realization": "one seeded random realization", "estimate": "estimator output from the digitalized record", "ground_truth": "simulated truth (evaluation only, never an estimator input)",
    "bound": "numerical bound (DERIVED / DERIVED_CONDITIONAL, never certified)", "indicator": "flag / status", "representation": "a representation of another array",
    "coordinate": "an axis",
})
UNITS_NOTE = "SI base units in the data layer (s, Hz, V, m, rad, W); engineering prefixes only in labels"
VALIDITY_NOTE = ("SYNTHETIC. Every number is an EXAMPLE or UNKNOWN (laboratory values UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case; ADC examples are synthetic "
                 "educational examples, not laboratory measurements). Nothing is certified; every bound is DERIVED / DERIVED_CONDITIONAL numerical bound of the accepted blocks, never a "
                 "model error; clutter is DEFERRED (REFUSED by name). No hardware claim.")
CONVENTIONS = MappingProxyType({
    "signs": "R(t) radar-target range, v = dR/dt > 0 receding; f_D = -2 v / lambda; f_b = f_echo - f_TX = -S tau + f_D; I/Q line at +f_b; echo phase -4 pi R / lambda",
    "oscillation": "R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m); f_m is the MECHANICAL frequency, f_D(t) = -2 v(t) / lambda varies at f_m",
    "grids": "dense analog grid t0 + j / (M f_s), j = -guard ... n M + guard - 1 (M = record.oversample when the ADC is enabled, else 1; guard samples only for ADC jitter / aperture: the time base of lab_core); nominal ADC grid t0 + k / f_s",
    "truth": "ground truth is computed after the estimates, stored apart (BlockOut.truth, ChainRun.truth) and never handed to an estimator",
    "formulation": "lab-class scene = accepted repetition-local difference-channel formulation (no RF-rate sampling); RF-rate needs the scaled educational scene",
    "scene_factors": "B3 (propagation) carries the TX pattern factor only (gamma sqrt(f_t)); the echo amplitudes of B4 and B5 ... B9 carry gamma sqrt(f_t f_r PLF) (E2); identical when the RX pattern is 'none' and PLF = 1",
    "certified": "never",
})

ISOLATED_UPSTREAM_NOTE = ("ISOLATED study: every block upstream of this one is the CANONICAL standard block of the scale (lab_core.canonical_state: the default sawtooth, I/Q, single "
                          "oscillating target reference preset without IF chain), the target list and the time base are the user's, the block's own parameters are the user's")


class LabChainError(LabRefusal):
    """Alias class kept for readability: every error of this module is a LabRefusal (ValueError) with `.parameter`."""


def _refuse(parameter: str, message: str, *, cause=None):
    err = LabRefusal(parameter, message)
    if cause is not None:
        err.__cause__ = cause
    return err


def _engine_refusal(exc, block: str, default="scenario") -> LabRefusal:
    """A LabRefusal that carries the engine's NAMED parameter (exc.parameter) and the engine's message; `.engine_class` names the exception class."""
    p = getattr(exc, "parameter", None)
    err = LabRefusal(str(p) if p else default, f"[{block}] {L.clean_message(exc, p)}")
    err.engine_class = type(exc).__name__
    err.block = block
    err.__cause__ = exc
    return err


def lab_field_of(block: str, exc) -> str:
    """B1a (RV-AUD-01, 'a refusal names the lab field'): the LAB parameter of an engine refusal of block `block`: the exception's own `.parameter` when it has one; otherwise the
    lab field of that block whose name occurs in the engine message (lab_core._guess_parameter: the longest field name first, e.g. 'if_chain.initial_state' for "initial_state
    'rest' takes no x0, x0_bound_v or period_s"), else the block's section ('if_chain', 'adc', ...). Never the exception class name."""
    p = getattr(exc, "parameter", None)
    if p:
        return str(p)
    attr = L.BLOCK_ATTR[block]
    names = [n for n in L.BLOCK_CLASSES[attr].specs()] if attr != "targets" else [n for n in L.TargetSpec.specs()]
    return L._guess_parameter(attr, exc, names)


def _engine_input(fn):
    """B1a (RV-AUD-01 fixed at the cause): a builder decorated with this receives `lab_core.engine_view(state)`: every INACTIVE field (the fields the block hash leaves out)
    at its declared default, so a leftover value can never reach an engine object. A state without leftovers is passed as the same object (bit-identical path)."""
    @functools.wraps(fn)
    def wrapper(state, *args, **kw):
        return fn(L.engine_view(state) if isinstance(state, LabState) else state, *args, **kw)
    wrapper.engine_input = True
    return wrapper


# ====================================================================================================== result containers
def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _share(a):
    """A read-only view of the SAME data when `a` is already read-only (identity is preserved), else a read-only copy."""
    if isinstance(a, np.ndarray) and not a.flags.writeable:
        return a
    return _ro(a)


@dataclass(frozen=True)
class Derived:
    """One derived quantity with its status. status in DERIVED_STATUSES; kind in KINDS; value: float / int / bool / str / tuple."""
    name: str
    value: object
    unit: str
    status: str = "EVALUATED"
    kind: str = "deterministic_value"
    note: str = ""


@dataclass(frozen=True)
class Reason:
    """Why a block (or a quantity) is REFUSED / NOT_EVALUATED: status, the engine's NAMED parameter, the text, the source."""
    status: str
    parameter: object
    text: str
    source: str = "lab_chain"


@dataclass(frozen=True, eq=False)
class BlockOut:
    """The result of one block. arrays: {name: read-only ndarray} (SI units in `units`, kinds in `kinds`); derived: {name: Derived}; truth: {name: ndarray} GROUND TRUTH kept
    apart (units in `truth_units`); objects: the engine objects the next block consumes (SIMULATION side, never an estimator input except the record); engine_calls: the fmcwsim
    calls used; warnings; reasons (REFUSED / NOT_EVALUATED); formulation / standard_upstream / notes document how the block was evaluated. status in BLOCK_STATUSES."""
    block: str
    title: str
    status: str
    mode: str
    scale: str
    state_hash: str
    cost_class: str
    elapsed_s: float
    arrays: MappingProxyType
    units: MappingProxyType
    kinds: MappingProxyType
    derived: MappingProxyType
    truth: MappingProxyType
    truth_units: MappingProxyType
    objects: MappingProxyType
    engine_calls: tuple
    warnings: tuple
    reasons: tuple
    formulation: str
    standard_upstream: object = None
    notes: tuple = ()
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    role: str = "SIMULATION side: arrays for plotting; the estimators of B9 receive the digitalized record only"

    @property
    def evaluated(self) -> bool:
        return self.status == "EVALUATED"

    def array(self, name: str) -> np.ndarray:
        try:
            return self.arrays[name]
        except KeyError:
            raise _refuse("array", f"{self.block} has no array {name!r}; arrays: {sorted(self.arrays)}") from None

    def value(self, name: str):
        try:
            return self.derived[name].value
        except KeyError:
            raise _refuse("derived", f"{self.block} has no derived quantity {name!r}; derived: {sorted(self.derived)}") from None

    def trace(self, y: str, x: str, *, name=None, truth: bool = False, index=None) -> L.Trace:
        """A lab_core.Trace of two 1-D arrays (or row `index` of a 2-D array) with their units, for snapshot / export."""
        src_y = self.truth if truth else self.arrays
        yy = src_y[y]
        if index is not None:
            yy = yy[index]
        unit_y = (self.truth_units if truth else self.units).get(y, "1")
        return L.Trace(name or (f"{self.block}.{y}" + (f"[{index}]" if index is not None else "")), self.arrays[x], yy, self.units.get(x, "1"), unit_y, self.block,
                       "ground_truth" if truth else self.kinds.get(y, "deterministic_value"))

    def scalars(self) -> tuple:
        """The numeric derived quantities as lab_core.Scalar items (for snapshot / export)."""
        out = []
        for d in self.derived.values():
            if isinstance(d.value, (int, float, np.integer, np.floating)) and not isinstance(d.value, bool) and math.isfinite(float(d.value)):
                out.append(L.Scalar(f"{self.block}.{d.name}", float(d.value), d.unit, self.block, d.kind))
        return tuple(out)

    def summary(self) -> str:
        lines = [f"{self.block} {self.title}: {self.status} [{self.mode}, {self.scale}] cost {self.cost_class}, {self.elapsed_s * 1e3:.1f} ms",
                 f"  formulation: {self.formulation}", f"  engine calls: {len(self.engine_calls)}; arrays {len(self.arrays)}; derived {len(self.derived)}; truth {len(self.truth)}"]
        lines += [f"  REASON {r.status} ({r.parameter}): {r.text}" for r in self.reasons]
        lines += [f"  WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class TruthOut:
    """GROUND TRUTH of the shared scene on the NOMINAL grid (per target, input order of the enabled targets): position R(t), displacement, radial velocity v = dR/dt (> 0
    receding), Doppler f_D, two-way delay tau. EVALUATION ONLY: drawn next to an estimate, never an estimator input (a separate object by construction)."""
    t_s: np.ndarray
    position_m: np.ndarray
    displacement_m: np.ndarray
    radial_velocity_mps: np.ndarray
    doppler_hz: np.ndarray
    delay_s: np.ndarray
    target_ids: tuple
    units: MappingProxyType = MappingProxyType({"t_s": "s", "position_m": "m", "displacement_m": "m", "radial_velocity_mps": "m/s", "doppler_hz": "Hz", "delay_s": "s"})
    role: str = "GROUND TRUTH (evaluation only, AFTER the estimates): never an input of any estimator"
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class ChainRun:
    """The result of `ChainRunner.run`: blocks {B: BlockOut} for the requested blocks, the validation report of the state, which blocks were computed / reused / need the Run
    button, the separate ground truth (None when not requested)."""
    state: LabState
    mode: str
    upto: str
    blocks: MappingProxyType
    validation: object
    computed: tuple
    reused: tuple
    needs_run: tuple
    truth: object
    label: str = LABEL

    def status(self, block: str) -> str:
        return self.blocks[block].status

    def __getitem__(self, block: str) -> BlockOut:
        return self.blocks[block]

    @property
    def ok(self) -> bool:
        return all(b.status in ("EVALUATED", "NOT_REQUESTED") for b in self.blocks.values())

    def report(self) -> str:
        out = [f"ChainRun [{self.mode}] up to {self.upto}: computed {self.computed}, reused {self.reused}, needs Run {self.needs_run}"]
        out += [b.summary() for b in self.blocks.values()]
        return "\n".join(out)


class _Out:
    """Mutable collector of one block (frozen into a BlockOut)."""

    def __init__(self, block: str, state: LabState):
        self.block, self.state = block, state
        self.arrays, self.units, self.kinds = {}, {}, {}
        self.derived, self.truth, self.truth_units, self.objects = {}, {}, {}, {}
        self.calls, self.warnings, self.reasons, self.notes = [], [], [], []
        self.status = "EVALUATED"

    def arr(self, name, a, unit, kind="deterministic_value"):
        a = np.asarray(a) if not isinstance(a, np.ndarray) else a
        if a.dtype.kind not in "biufc":
            raise _refuse("array", f"{self.block}: array {name!r} is not numeric (dtype {a.dtype})")
        self.arrays[name] = _share(a)
        self.units[name] = unit
        self.kinds[name] = kind
        return self.arrays[name]

    def alias(self, name, array, unit, kind="deterministic_value"):
        """Store an ALREADY read-only array under another name (same object)."""
        self.arrays[name] = array
        self.units[name] = unit
        self.kinds[name] = kind

    def tru(self, name, a, unit):
        self.truth[name] = _share(np.asarray(a))
        self.truth_units[name] = unit

    def val(self, name, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        if status not in DERIVED_STATUSES:
            raise _refuse("status", f"derived status {status!r} not in {DERIVED_STATUSES}")
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self.derived[name] = Derived(name, value, unit, status, kind, note)

    def call(self, text):
        self.calls.append(text)

    def warn(self, text):
        if text and text not in self.warnings:
            self.warnings.append(str(text))

    def reason(self, status, parameter, text, source="lab_chain"):
        self.reasons.append(Reason(status, parameter, text, source))

    def freeze(self, title, formulation, elapsed, cost_cls, *, standard_upstream=None, status=None) -> BlockOut:
        st = self.state
        return BlockOut(self.block, title, status or self.status, st.mode, st.scale, L.block_hash(st, self.block), cost_cls, float(elapsed), MappingProxyType(dict(self.arrays)),
                        MappingProxyType(dict(self.units)), MappingProxyType(dict(self.kinds)), MappingProxyType(dict(self.derived)), MappingProxyType(dict(self.truth)),
                        MappingProxyType(dict(self.truth_units)), MappingProxyType(dict(self.objects)), tuple(self.calls), tuple(dict.fromkeys(self.warnings)), tuple(self.reasons),
                        formulation, standard_upstream, tuple(self.notes))


_SUFFIX_UNITS = (("_mps2", "m/s^2"), ("_hz_per_s", "Hz/s"), ("_v2_per_hz", "V^2/Hz"), ("_w_m2", "W/m^2"), ("_mps", "m/s"), ("_hz", "Hz"), ("_rad", "rad"), ("_db", "dB"),
                 ("_dbm", "dBm"), ("_v2", "V^2"), ("_w", "W"), ("_m2", "m^2"), ("_ohm", "ohm"), ("_k", "K"), ("_v", "V"), ("_s", "s"), ("_m", "m"))


def suffix_unit(name: str) -> str:
    """The unit of an engine field from its name suffix (the fmcwsim naming convention: _m, _s, _hz, _v, _rad, _db, _mps ...); '1' when there is none."""
    n = name.lower()
    for suf, u in _SUFFIX_UNITS:
        if n.endswith(suf):
            return u
    return "1"


# ====================================================================================================== engine builders (LabState -> fmcwsim objects; no physics)
def _norm_phase_model(g) -> str:
    return g.phase_model


@_engine_input
def build_waveform(state: LabState):
    """The Stage 1 waveform of B1 (CWWaveform | SawtoothFMCW | TriangleFMCW | SteppedFrequencyWaveform)."""
    g = state.generator
    try:
        if g.kind == "cw":
            return _wf.CWWaveform(g.f0_hz)
        if g.kind == "sfcw":
            return _wf.SteppedFrequencyWaveform(g.f0_hz, g.sfcw_step_hz, g.sfcw_n_steps, g.sfcw_t_step_s)
        return _wf.make_waveform(_wf.ChirpConfig(g.f0_hz, g.bandwidth_hz, g.chirp_s, g.idle_s if g.kind == "sawtooth" else 0.0, g.kind, g.k_v_hz_per_v, g.v0_v))
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B1", "generator") from exc


def pattern_wavelength_m(state: LabState) -> float:
    """The wavelength at which the E2 apertures are evaluated: c / f0 with f0 the LOWEST generator frequency (lab_core.pattern_wavelength_m: the single-wavelength idealization of the patterns)."""
    return float(L.pattern_wavelength_m(state))


class _UnitPattern(_ap.AntennaPattern):
    """F = 1 in every direction: the 'none' pattern (no angular factor). An adapter of the engine's abstract class, not a physical model."""
    kind = "none"
    status = "NO PATTERN (factor 1)"
    source = "lab: pattern 'none'"
    validity = "all directions"

    def _f(self, u):
        return np.ones(u.shape[:-1])


def _build_pattern(kind: str, width, height, diameter, lam: float, prefix: str):
    try:
        if kind == "none":
            return _UnitPattern()
        if kind == "rectangular_aperture":
            return _ap.RectangularAperturePattern(width, height, lam)
        return _ap.CircularAperturePattern(diameter, lam)
    except _ap.PatternRefusal as exc:
        field_name = {"width_m": "pattern_width_m", "height_m": "pattern_height_m", "diameter_m": "pattern_diameter_m"}.get(exc.parameter, "pattern")
        err = LabRefusal(f"{prefix}.{field_name}", str(exc).split(": ", 1)[-1])
        err.engine_parameter = exc.parameter
        err.__cause__ = exc
        raise err from exc


@_engine_input
def tx_pattern(state: LabState):
    t = state.tx
    return _build_pattern(t.pattern, t.pattern_width_m, t.pattern_height_m, t.pattern_diameter_m, pattern_wavelength_m(state), "tx")


@_engine_input
def rx_pattern(state: LabState):
    r = state.rx
    return _build_pattern(r.pattern, r.pattern_width_m, r.pattern_height_m, r.pattern_diameter_m, pattern_wavelength_m(state), "rx")


def _placed(pat, side_params):
    """C1: the pattern placed with the boresight orientation of its block (antenna_pattern.PlacedAntenna(pattern, Orientation(az, el, 0))); the BARE pattern at the identity
    orientation (lab_core.antenna_orientation None), so a state without a boresight rotation takes exactly the pre-C1 path (the engine wraps it in the identity PlacedAntenna)."""
    ori = L.antenna_orientation(side_params)
    return pat if ori is None else _ap.PlacedAntenna(pat, ori)


@_engine_input
def tx_antenna(state: LabState):
    """The transmit pattern as the E2 effective reflection receives it: PlacedAntenna with the tx.boresight_* orientation (bare pattern at the identity)."""
    return _placed(tx_pattern(state), state.tx)


@_engine_input
def rx_antenna(state: LabState):
    """The receive pattern as the E2 effective reflection receives it: PlacedAntenna with the rx.boresight_* orientation (bare pattern at the identity)."""
    return _placed(rx_pattern(state), state.rx)


@_engine_input
def placed_antenna(state: LabState, side: str):
    """C1 fix sci-C1-R01: the antenna of `side` ('tx' / 'rx') as an antenna_pattern.PlacedAntenna in the RADAR frame, ALWAYS placed (the identity Orientation when the boresight is
    0 / 0, the pre-C1 PlacedAntenna(pattern) that B2 builds): the object a display must use for a factor toward a target (`pattern_factor`) or an angle off the boresight
    (`off_boresight_angle`) so that it agrees with the B2 / B5 arrays and the echoes. Rebuilding PlacedAntenna(tx_pattern(state)) WITHOUT the orientation is the unrotated antenna."""
    if side not in ("tx", "rx"):
        raise LabRefusal("side", f"must be 'tx' or 'rx', got {side!r}")
    pat = tx_pattern(state) if side == "tx" else rx_pattern(state)
    ori = L.antenna_orientation(getattr(state, side))
    return _ap.PlacedAntenna(pat) if ori is None else _ap.PlacedAntenna(pat, ori)


@_engine_input
def target_antenna_geometry(state: LabState, side: str) -> tuple:
    """C1 fix sci-C1-R01: per ENABLED target (list order) the geometry of the target as the ROTATED antenna of `side` sees it (engine calls only: PlacedAntenna of `placed_antenna`,
    antenna_pattern.angles_from_direction): {'id', 'antenna_azimuth_deg', 'antenna_elevation_deg' (the target direction in the ANTENNA frame: where its marker belongs on the
    antenna-frame pattern cuts of B2), 'off_boresight_deg' (PlacedAntenna.off_boresight_angle), 'valid' (AntennaPattern.is_valid_direction in the antenna frame: the
    L-PATTERN-DIRECTION rule), 'pattern_factor' (PlacedAntenna.pattern_factor, the B2 / B5 per-target factor; NaN when not valid)}. At boresight 0 / 0 the antenna frame is the
    radar frame."""
    placed = placed_antenna(state, side)
    out = []
    for t in state.targets.enabled:
        u = _direction(t)
        u_a = placed.direction_in_antenna_frame(u)
        az, el = _ap.angles_from_direction(u_a)
        ok = bool(placed.pattern.is_valid_direction(u_a / np.linalg.norm(u_a)))
        out.append({"id": t.id, "antenna_azimuth_deg": float(np.degrees(az)), "antenna_elevation_deg": float(np.degrees(el)),
                    "off_boresight_deg": float(np.degrees(placed.off_boresight_angle(u))), "valid": ok,
                    "pattern_factor": float(placed.pattern_factor(u)) if ok else math.nan})
    return tuple(out)


@_engine_input
def effective_plf(state: LabState) -> float:
    """C1: the ONE polarization loss factor fed to antenna_pattern.effective_target_reflection: rx.pol_factor (model 'scalar') or polarization.monostatic_link(...).plf (model
    'states', lab_core.polarization_link); never both (double counting)."""
    return float(L.effective_plf(state.rx))


def _trajectory(t):
    if t.motion == "static":
        return _mt.StaticTrajectory(t.range_m)
    if t.motion == "constant_velocity":
        return _mt.ConstantVelocityTrajectory(t.range_m, t.velocity_mps)
    return _mt.SinusoidalTrajectory(t.range_m, t.osc_amplitude_m, t.osc_frequency_hz, t.osc_phase_rad, 0.0)


def _direction(t):
    return _ap.direction_from_angles(math.radians(t.azimuth_deg), math.radians(t.elevation_deg))


def antenna_factors_active(state: LabState, *, rx_factors: bool) -> bool:
    """True when the E2 effective reflection replaces the bare Gamma: a pattern is selected on the transmit side (always) or on the receive side (B5 ... B9), or PLF != 1 (B5 ...)."""
    if state.tx.pattern != "none":
        return True
    return bool(rx_factors and (state.rx.pattern != "none" or effective_plf(state) != 1.0))


@_engine_input
def build_target_specs(state: LabState, *, rx_factors: bool):
    """(MotionTargetSpec tuple, EffectiveReflection tuple) of the ENABLED targets in list order. With no E2 factor the reflection is the bare Gamma (bit for bit the reference
    scenarios); otherwise `ext_chain.patterned_targets` (Gamma_eff = Gamma sqrt(f_t f_r PLF) of antenna_pattern.effective_target_reflection). C1: the patterns are placed with
    their boresight orientation (tx_antenna / rx_antenna) and the PLF is `effective_plf` (scalar or derived from the polarization states)."""
    en = state.targets.enabled
    if not antenna_factors_active(state, rx_factors=rx_factors):
        return tuple(_mt.MotionTargetSpec(_trajectory(t), t.reflection, t.rcs_m2) for t in en), ()
    txp = tx_antenna(state)
    rxp = rx_antenna(state) if rx_factors else _UnitPattern()
    plf = effective_plf(state) if rx_factors else 1.0
    items = []
    for t in en:
        items.append((_trajectory(t), t.reflection, t.rcs_m2, _direction(t)))
    try:
        return _ec.patterned_targets(items, txp, rxp, plf)
    except _ap.PatternRefusal as exc:
        p = getattr(exc, "parameter", "pattern")
        who = ", ".join(f"targets[{t.id}].azimuth_deg / elevation_deg" for t in en) if p == "direction" else p
        if p == "direction" and (L.antenna_orientation(state.tx) is not None or (rx_factors and L.antenna_orientation(state.rx) is not None)):
            who += " (judged in the antenna frame of the rotated pattern: tx / rx.boresight_azimuth_deg / boresight_elevation_deg)"
        err = LabRefusal("direction" if p == "direction" else str(p), f"{exc} (a target outside the validity of the antenna pattern: {who})")
        err.__cause__ = exc
        raise err from exc


@_engine_input
def build_scene(state: LabState, *, rx_factors: bool = True, delay_model=None):
    """(MotionSceneConfig, EffectiveReflection tuple): waveform + TX chain + the enabled targets. rx_factors False: the B3 / B4 scene (TX pattern factor only). `delay_model` (default:
    the state's propagation.delay_model) is overridden ONLY by B2, which never reads the delay model: the engine's refusal of an unsupported delay model belongs to B3 (propagation),
    so the status does not depend on which blocks were cached (VAL fix sci-VAL-02)."""
    g, t, p = state.generator, state.tx, state.propagation
    dm = p.delay_model if delay_model is None else delay_model
    w = build_waveform(state)
    specs, effs = build_target_specs(state, rx_factors=rx_factors)
    try:
        # C1: the feed-line loss is folded into the EQUIVALENT amplifier gain (lab_core.TxParams.effective_gain_db = gain_db - line_loss_db; gain_db itself without a loss)
        tx_cfg = _tx.TxConfig(gain_db=t.effective_gain_db, phase_rad=t.phase_rad, R_load=t.r_load_ohm) if t.chain_declared else None
        ant_cfg = _ant.AntennaConfig(t.antenna_directivity_dbi, t.antenna_efficiency) if t.chain_declared else None
        pm = None if (g.kind == "cw" and g.phase_model == "vco") else g.phase_model              # the CW waveform has the one model 'vco': the reference scenarios pass None
        cfg = _ms.MotionSceneConfig(w, tx_cfg, ant_cfg, t.a_in_v, specs, dm, pm, g.phi0_rad, p.c_mps)
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B3", "scene") from exc
    return cfg, effs


@_engine_input
def build_receive_antenna(state: LabState):
    """receiver.ReceiveAntennaConfig of B5 and B6. G1 (B2x-REV-01 root cause; build_lab/G1/PHYSICS.md): `aperture_size_m` (the LARGEST receive aperture dimension, used by the
    engine ONLY for its far-field indicator and the masks derived from it) is the largest DECLARED receive dimension: rx.aperture_size_m and, when an RX pattern is selected,
    that pattern's antenna_pattern `aperture_size_m` (the pattern is the Fraunhofer pattern of that aperture). R >= max(2 d^2 / lambda, N_LAMBDA lambda) is monotone in d, so the
    larger d is the exact conjunction of both far-field conditions (the size lab_text_b V4/V5-FARFIELD judge). Pattern 'none': rx.aperture_size_m alone (the pre-G1 path). The
    pattern is built OUTSIDE the try, so a refused pattern keeps its own lab field name."""
    r = state.rx
    d = r.aperture_size_m
    if r.pattern != "none":
        d_p = rx_pattern(state).aperture_size_m
        if d_p is not None:
            d = d_p if d is None else max(d, d_p)
    try:
        return _rx.ReceiveAntennaConfig(10.0 ** (r.gain_dbi / 10.0), r.f_ref_hz, r.law, aperture_size_m=d)
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B5", "rx") from exc


def _tx_aperture_kw(state: LabState) -> dict:
    """G1 (B2x-REV-01): {'tx_aperture_size_m': d} with d the selected TX pattern's antenna_pattern `aperture_size_m` (the lab has no other TX size declaration), passed to BOTH
    engine paths that evaluate the Stage-4 port - ext_mixer.build_stage4 (B5) and ext_mixer.ExtendedMixerConfig (B6, whose masks reach B7-B9). {} with tx.pattern 'none': the
    keyword is not passed (engine default None, the TX far field is not evaluated: the pre-G1 path)."""
    if state.tx.pattern == "none":
        return {}
    d = tx_pattern(state).aperture_size_m
    return {} if d is None else {"tx_aperture_size_m": d}


@_engine_input
def build_receive_chain(state: LabState):
    """rx_chain.ReceiverChainConfig: LNA, cable, [impedance-changing stage], phase stage (the order of the reference scenarios)."""
    r = state.rx
    stages = [_rc.RxStage.from_db("LNA", r.lna_gain_db), _rc.RxStage.from_db("cable", -r.cable_loss_db)]
    if r.matching_r_out_ohm is not None:
        stages.append(_rc.RxStage("1:4 transformer", 1.0, r_out_ohm=r.matching_r_out_ohm))
    stages.append(_rc.RxStage("phase stage", 1.0, insertion_phase_rad=r.phase_stage_rad))
    try:
        return _rc.ReceiverChainConfig(r.reference_impedance_ohm, tuple(stages))
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B5", "rx") from exc


T_PHYSICAL_PASSIVE_K = 290.0   # DECLARED assumption: passive stages (cable, transformer, phase stage) at the standard temperature T0 (not a lab field)


@_engine_input
def build_stage4_noise(state: LabState):
    """rx_noise.NoiseConfig of the Stage 4 budget (None when the budget is not declared): LNA active (noise figure), the other stages passive at T_PHYSICAL_PASSIVE_K."""
    r = state.rx
    if not r.noise_enabled:
        return None
    items = [_rn.StageNoise.active_nf("LNA", r.lna_noise_figure_db), _rn.StageNoise.passive("cable", T_PHYSICAL_PASSIVE_K)]
    if r.matching_r_out_ohm is not None:
        items.append(_rn.StageNoise.passive("1:4 transformer", T_PHYSICAL_PASSIVE_K))
    items.append(_rn.StageNoise.passive("phase stage", T_PHYSICAL_PASSIVE_K))
    try:
        centre = _ws.baseband_carrier(build_waveform(state))                         # the declared spectral position of the receiver passband: the band centre of the generator
        return _rn.NoiseConfig(r.noise_bandwidth_hz, r.antenna_temperature_k, tuple(items), passband_center_hz=centre)
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B5", "rx") from exc


@_engine_input
def build_noise_insertion(state: LabState):
    """ext_mixer.NoiseInsertion of B6 (None when noise_mode is 'off'). A declared Stage 4 budget that the user chose NOT to realize (noise_stage4_budget False) is set aside
    explicitly (allow_unrealized_stage4_noise=True), stated in the B6 warnings: it is never realized silently."""
    m, r = state.mixer, state.rx
    if m.noise_mode == "off":
        return None
    try:
        centre = _ws.baseband_carrier(build_waveform(state)) if m.noise_stage4_budget else None       # the declared spectral position of the Stage 4 budget: the band centre of the generator (instrument knowledge)
        return _em.NoiseInsertion(m.noise_mode, m.noise_seed, stage4_budget=m.noise_stage4_budget, stage4_passband_center_hz=centre,
                                  additive_density_v2_hz=m.noise_additive_density_v2_hz, additive_band_hz=m.noise_additive_band_hz,
                                  allow_unrealized_stage4_noise=bool(r.noise_enabled and not m.noise_stage4_budget))
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B6", "mixer") from exc


@_engine_input
def build_mixer_config(state: LabState, scene) -> "_em.ExtendedMixerConfig":
    """ext_mixer.ExtendedMixerConfig (scene, receive antenna, mixer, receiver chain, Stage 4 noise, I/Q, delays, noise insertion, output)."""
    m = state.mixer
    try:
        if m.model == "multiplier":
            mixer = _mx.MixerConfig("multiplier", k_m_per_v=m.k_m_per_v, lo_amplitude_v=m.lo_amplitude_v, if_impedance_ohm=m.if_impedance_ohm, lo_phase_rad=m.lo_phase_rad)
        else:
            mixer = _mx.MixerConfig("conversion_gain", conversion_gain_db=m.conversion_gain_db, if_impedance_ohm=m.if_impedance_ohm, lo_phase_rad=m.lo_phase_rad,
                                    sum_to_difference_ratio=m.sum_to_difference_ratio)
        iq = _iq.IQConfig(m.iq_gain_error, m.iq_phase_error_rad, m.iq_dc_offset_i_v, m.iq_dc_offset_q_v) if m.architecture == "iq" else None
        delays = _md.DelayConfig(m.rx_delay_s, m.lo_delay_s)
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B6", "mixer") from exc
    leak = build_leakage(state)
    try:
        kw = {} if leak is None else {"leakage": leak}                   # no leakage: the keyword is not passed at all (the engine default, exactly as before C1)
        kw.update(_tx_aperture_kw(state))                                # G1: the TX pattern's far-field size (B6 -> B7-B9 masks); none: not passed (pre-G1 path)
        return _em.ExtendedMixerConfig(scene, build_receive_antenna(state), mixer, chain=build_receive_chain(state), stage4_noise=build_stage4_noise(state), iq=iq, delays=delays,
                                       noise=build_noise_insertion(state), output=m.output, **kw)
    except (_em.ExtMixerRefusal, ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B6", "mixer") from exc


@_engine_input
def build_leakage(state: LabState):
    """C1: mixer_leakage.LeakageConfig of the mixer block (ONE LeakagePath named 'leak', optionally ONE FeedthroughPath named 'feed'); None when mixer.leakage_enabled is False.
    The engine's refusals of the combinations (ExtMixerRefusal 'leakage') are raised by ExtendedMixerConfig and reported before a run by lab_core.validate."""
    m = state.mixer
    if not m.leakage_enabled:
        return None
    try:
        paths, feed = m.leakage_paths()
        return _ml.LeakageConfig(paths=paths, feedthrough=feed)
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B6", "mixer") from exc


@_engine_input
def build_if_chain(state: LabState):
    """if_cascade.IFChain (HPF if enabled, gain, LPF) of B7 (None when the IF chain is disabled)."""
    if not state.if_chain.enabled:
        return None
    return design_if_chain(state)


def design_if_chain(state: LabState):
    """The if_cascade.IFChain designed from the IF-chain controls of `state` WHETHER OR NOT the chain is enabled (the analytic response of the designed filters needs no chain run:
    the theory preview of scope 7). Refusals: the engine's filter-design refusals with their named parameter (VAL fix ped-VAL-01)."""
    f = state.if_chain
    try:
        rip = f.lpf_ripple_db if f.lpf_family == "chebyshev1" else None
        lpf = _flt.design(f.lpf_family, f.lpf_order, f.lpf_fc_hz, kind="lowpass", ripple_db=rip)
        hpf = None
        if f.hpf_enabled:
            hrip = f.lpf_ripple_db if f.hpf_family == "chebyshev1" else None
            hpf = _flt.design(f.hpf_family, f.hpf_order, f.hpf_fc_hz, kind="highpass", ripple_db=hrip)
        if f.post_sections == 0:                                          # C1: no post section: exactly the pre-C1 chain (post keyword not passed)
            return _cas.IFChain(hpf=hpf, gain_v=f.gain_v, lpf=lpf, e_n_v_per_sqrt_hz=f.e_n_v_per_sqrt_hz)
        return _cas.IFChain(hpf=hpf, gain_v=f.gain_v, lpf=lpf, post=f.design_post(), e_n_v_per_sqrt_hz=f.e_n_v_per_sqrt_hz)
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B7", "if_chain") from exc


@_engine_input
def build_if_spec(state: LabState):
    """ext_chain.IFSpec (CW or opt-in 'refuse') / OscSweptIFSpec (swept / stepped waveform with oscillating_swept='derived'); None when the IF chain is disabled."""
    f = state.if_chain
    chain = build_if_chain(state)
    if chain is None:
        return None
    # B1a (RV-AUD-01): period_s reaches IFSpec ONLY while it is active (initial_state 'periodic': the lab_core `when` that also decides whether the B7 hash carries it); an
    # inactive leftover period is None here, exactly the engine configuration the hash describes (the decorator already hands this builder lab_core.engine_view(state))
    kw = dict(output_tolerance_v=f.output_tolerance_v, initial_state=f.initial_state, period_s=f.period_s if f.is_active("period_s") else None,
              input_error_bound_v=f.input_error_bound_v, noise=f.noise, settling_ratio=f.settling_ratio, settling_policy=f.settling_policy)
    try:
        if state.generator.kind != "cw" and f.oscillating_swept == "derived":
            return _ec.OscSweptIFSpec(chain, oscillating_swept="derived", **kw)
        return _ec.IFSpec(chain, **kw)
    except (_ec.ExtChainRefusal, ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B7", "if_spec") from exc


@_engine_input
def build_adc_spec(state: LabState):
    """ext_chain.ADCSpec of B8 (None when the ADC is disabled). Impairments: gaussian jitter (seed = impairment_seed), aperture, gain / offset, TPDF dither (DECLARED choice:
    ADCParams has no dither kind); the Q channel takes the engine's derived seed (impairments_q=None)."""
    a, rec = state.adc, state.record
    if not a.enabled:
        return None
    try:
        cfg = _adc.ADCConfig(a.n_bits, a.v_ref_v, a.input_range)
        imp = None
        if a.impairments_active:
            jit = _an.JitterSpec("gaussian", a.jitter_sigma_s, seed=a.impairment_seed) if a.jitter_sigma_s > 0.0 else _an.JitterSpec()
            ap = _an.ApertureSpec(a.aperture_t_a_s) if a.aperture_t_a_s > 0.0 else _an.ApertureSpec()
            go = _an.GainOffsetSpec(a.gain_error, a.offset_v)
            dith = (_an.DitherSpec("tpdf", a.dither_amplitude_lsb, a.dither_subtractive, seed=a.impairment_seed) if a.dither_amplitude_lsb > 0.0 else _an.DitherSpec())
            imp = _an.Impairments(jit, ap, go, dith)
        return _ec.ADCSpec(cfg, None, imp, None, a.clock, rec.oversample, a.analog_noise_sigma_v)
    except (_an.ADCNonidealRefusal, _ec.ExtChainRefusal, ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B8", "adc") from exc


@_engine_input
def _generator_spec(state: LabState, w):
    g = state.generator
    fc = None
    if g.spectrum_representation == "envelope":
        fc = g.spectrum_f_c_hz if g.spectrum_f_c_hz is not None else _ws.baseband_carrier(w)
    return _ec.GeneratorSpec(g.spectrum_fs_hz, g.spectrum_representation, n_samples=g.spectrum_n_samples, t0_s=0.0, window=g.spectrum_window, f_c_hz=fc, strict=True)


# ---- DSP hypotheses: the lab DSP block DECLARES them (keep window, bracket, STFT segment / hop, SFCW settle / max range); what the compute layer derives from the other blocks is the
# wavelength / carrier of the route (the generator's frequency at the kept window), t_rep, the slope, c, the SFCW phase convention and delays. NEVER from the simulated truth, and no
# default is invented: an undeclared REQUIRED hypothesis is simply absent from the DSPStep and the engine refuses it by name (lab_core.validate reports the same earlier).
def _bracket(d):
    if d.f_bracket_lo_hz is not None and d.f_bracket_hi_hz is not None:
        return (float(d.f_bracket_lo_hz), float(d.f_bracket_hi_hz))
    return None


# ---- VAL2 fix sci-VAL2-04 / ui-VALF-01: the oscillation fit is searched INSIDE the declared bracket; a bracket that does not contain the oscillation returns a good-looking fit of a wrong
# line (cost ~ 0, status EVALUATED). The check below reads the RECORD side only (the fit and the motion spectrum of the same record, and the declared bracket): never the simulated truth.
FIT_EDGE_FRACTION = 0.05      # EMPIRICAL teaching policy: a fit within 5 % of the bracket width of an edge is reported as bracket-limited (never a certified bound)


def fit_consistency(fit_f_hz: float, bracket, peak_hz=None, resolution_hz=None) -> tuple:
    """Record-side consistency of an oscillation fit with its declared bracket and with the motion spectrum of the SAME record: a tuple of (code, text), empty when consistent.
    Codes: 'peak_outside_bracket' (the dominant line of the motion spectrum lies outside the declared bracket [lo, hi]: the fit cannot see it), 'fit_off_peak' (|f_fit - f_peak| above one
    Fourier cell 1/T_obs: two estimates of one line must agree within a cell, otherwise the fit sits on another line or on the search boundary; DERIVED, the cell is the resolution of
    the spectrum) and 'fit_at_bracket_edge' (the fit lies within FIT_EDGE_FRACTION of the bracket width from an edge: the optimum is limited by the bracket). Nothing here reads the
    simulated truth."""
    out = []
    f = float(fit_f_hz)
    if bracket is not None:
        lo, hi = float(bracket[0]), float(bracket[1])
        if peak_hz is not None and not (lo <= float(peak_hz) <= hi):
            out.append(("peak_outside_bracket", f"the largest line of the motion spectrum ({float(peak_hz):.6g} Hz) lies OUTSIDE the declared fit bracket [{lo:.6g}, {hi:.6g}] Hz: the fit searches the wrong "
                        "interval; set dsp.f_bracket_lo_hz / dsp.f_bracket_hi_hz around the spectral line"))
        edge = FIT_EDGE_FRACTION * (hi - lo)
        if min(f - lo, hi - f) <= edge:
            out.append(("fit_at_bracket_edge", f"the fitted frequency {f:.6g} Hz is within {FIT_EDGE_FRACTION:.0%} of the bracket width from an edge of [{lo:.6g}, {hi:.6g}] Hz: the optimum is "
                        "limited by the bracket, not by the record"))
    if peak_hz is not None and resolution_hz is not None and abs(f - float(peak_hz)) > float(resolution_hz):
        out.append(("fit_off_peak", f"the fitted frequency {f:.6g} Hz differs from the motion-spectrum peak {float(peak_hz):.6g} Hz by more than one Fourier cell 1/T_obs = {float(resolution_hz):.6g} Hz: "
                    "the fit and the spectrum report different lines"))
    return tuple(out)


SIDEBAND_MIN_LSB = 100.0      # EMPIRICAL advisory: below ~100 LSB of first-sideband amplitude the quantization error is visible in x_r (probe f09e: 74 LSB read +7.5 %, 12-bit real CW)


def sideband_review(sb, state, bracket=None) -> tuple:
    """(code, text) advisories of the Bessel-sideband route (cw_sidebands), record side only. 'constant_amplitude' is ALWAYS reported: the estimator fits |J_k(beta)| lines of a record with
    a CONSTANT echo amplitude, whereas the scene echo has the 1/R(t)^2 amplitude modulation of the oscillating range (relative depth 2 x_r / R); on the first harmonic of a REAL channel it adds,
    relative to the phase term beta |sin psi0|, about (lambda / (2 pi R)) |cot psi0| (DERIVED first-order estimate; psi0 is the static phase, unknown to the estimator, so the bias is unbounded
    near the quadrature null sin psi0 -> 0: a few percent at R of metres, seen up to 5-8 % in probes). 'adc_step' when the first line is below SIDEBAND_MIN_LSB ADC steps (EMPIRICAL);
    'fit_at_bracket_edge' when f_m sits at an edge of the declared bracket."""
    out = [("constant_amplitude", "the Bessel-sideband estimate of x_r assumes a CONSTANT echo amplitude; the echo of an oscillating range has a 1/R^2 amplitude modulation (relative depth 2 x_r / R) "
            "that biases x_r by about (lambda / (2 pi R)) |cot psi0| of itself (first-order estimate, psi0 the static phase: unbounded near the quadrature null): a few percent at metre ranges; "
            "not corrected here, so the value is the estimate of that model, not a bound")]
    try:
        orders, mag = np.asarray(sb.orders), np.asarray(sb.line_magnitude_v)
        first = float(np.max(mag[np.abs(orders) == 1]))
        a = state.adc
        step = float(_adc.ADCConfig(a.n_bits, a.v_ref_v, a.input_range).step_v) if a.enabled else None
        if step is not None and step > 0.0 and first / step < SIDEBAND_MIN_LSB:
            out.append(("adc_step", f"the first sideband line is {first / step:.3g} ADC steps ({first:.3g} V against a step of {step:.3g} V): the quantization error is comparable to the line "
                        f"(advisory below {SIDEBAND_MIN_LSB:g} steps, EMPIRICAL): x_r reads high; use more bits or a smaller V_ref"))
    except (ValueError, TypeError, AttributeError):
        pass
    if bracket is not None:
        out += [c for c in fit_consistency(float(sb.f_hz), bracket) if c[0] == "fit_at_bracket_edge"]
    return tuple(out)


def _review_sidebands(o, name: str, res: dict, state) -> None:
    sb = res.get("sidebands")
    if sb is None or not hasattr(sb, "f_hz"):
        return
    found = sideband_review(sb, state, _bracket(state.dsp))
    o.val(f"{name}.sideband_review", ", ".join(c for c, _ in found), "1", "DERIVED_CONDITIONAL", "indicator", "; ".join(t for _, t in found))
    for _, t in found:
        o.warn(f"step {name!r}: {t}")


def _review_oscillation_fit(o, name: str, res: dict, state) -> None:
    """Flag (DERIVED_CONDITIONAL + warning, never a silent EVALUATED) a fit that disagrees with its bracket / the motion spectrum of the same record (see `fit_consistency`)."""
    osc = res.get("oscillation")
    fit = res.get("fit") if res.get("fit") is not None else getattr(osc, "fit", None)
    spec = res.get("spectrum") if res.get("spectrum") is not None and hasattr(res.get("spectrum"), "peak_hz") else getattr(osc, "spectrum", None)
    if fit is None or not hasattr(fit, "f_hz"):
        return
    peak = float(spec.peak_hz) if spec is not None and hasattr(spec, "peak_hz") else None
    cell = float(spec.resolution_hz) if spec is not None and hasattr(spec, "resolution_hz") else None
    found = fit_consistency(float(fit.f_hz), _bracket(state.dsp), peak, cell)
    o.val(f"{name}.fit_consistency", "CONSISTENT" if not found else "FLAGGED: " + ", ".join(c for c, _ in found), "1", "EVALUATED" if not found else "DERIVED_CONDITIONAL", "indicator",
          "the fit agrees with the declared bracket and with the motion-spectrum peak of the same record" if not found else "; ".join(t for _, t in found))
    if not found:
        return
    for key in ("fit_f_hz", "fit_amplitude_m", "fit_status"):
        d = o.derived.get(f"{name}.{key}")
        if d is not None:
            o.val(d.name, d.value, d.unit, "DERIVED_CONDITIONAL", d.kind, "; ".join(t for _, t in found))
    for _, t in found:
        o.warn(f"step {name!r}: {t}")


def _keep_window(state: LabState, ramp_offset_s: float = 0.0):
    d = state.dsp
    if d.keep_start_s is not None and d.keep_stop_s is not None:
        return (d.keep_start_s + ramp_offset_s, d.keep_stop_s + ramp_offset_s)
    return None


@_engine_input
def sfcw_plan_of(state: LabState) -> "_sf.SfcwPlan":
    """The DECLARED dsp_sfcw.SfcwPlan of the stepped waveform: settle_s and max_range_m are lab fields of the DSP block (REQUIRED by the SFCW routes: LabRefusal 'plan' when not declared);
    the phase convention follows the generator phase model ('vco' = 'continuous'), the delays the mixer block, c the propagation block."""
    d, g, m = state.dsp, state.generator, state.mixer
    if d.sfcw_settle_s is None or d.sfcw_max_range_m is None:
        raise _refuse("plan", "the SFCW routes REQUIRE the declared plan: dsp.sfcw_settle_s and dsp.sfcw_max_range_m")
    conv = "continuous" if g.phase_model == "vco" else g.phase_model
    try:
        return _sf.SfcwPlan.from_waveform(build_waveform(state), phase_convention=conv, settle_s=d.sfcw_settle_s, max_range_m=d.sfcw_max_range_m, c_mps=state.propagation.c_mps,
                                          min_samples_per_dwell=1, rx_delay_s=m.rx_delay_s, lo_delay_s=m.lo_delay_s)
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B9", "plan") from exc


@_engine_input
def build_dsp_steps(state: LabState) -> tuple:
    """The ext_chain.DSPStep tuple of B9 (empty for route 'none'): each lab DSP field reaches the engine parameter(s) named in lab_core.DSP_FIELD_ENGINE. Companion steps of the reference
    scenarios are expanded (decision 6 of A0a): CW displacement + sidebands, triangle up + down ramps."""
    d, g = state.dsp, state.generator
    if d.route == "none":
        return ()
    c = state.propagation.c_mps
    w = build_waveform(state)
    iq = state.mixer.architecture == "iq"
    br = _bracket(d)
    steps = []
    rw = {}
    if d.record_start_s is not None and d.record_stop_s is not None:
        rw["record_window_s"] = (float(d.record_start_s), float(d.record_stop_s))

    def step(name, route, params):
        steps.append(_ec.DSPStep(name, route, dict(params, **rw)))

    def if_set(p, key, value):
        if value is not None:
            p[key] = value

    r = d.route
    if r == "cw_displacement":
        p = dict(wavelength_m=c / g.f0_hz, dc=d.dc, spectrum_window=d.window)
        if_set(p, "spectrum_n_fft", d.n_fft)
        if br is not None:
            p.update(fit_bracket_hz=br, t_ref_s=0.0)
        step("disp", "cw_displacement", p)
        if iq and br is not None:
            step("side", "cw_sidebands", dict(wavelength_m=c / g.f0_hz, f_bracket_hz=br, t_ref_s=0.0))
    elif r == "cw_sidebands":
        p = dict(wavelength_m=c / g.f0_hz)
        if br is not None:
            p.update(f_bracket_hz=br, t_ref_s=0.0)
        step("side", "cw_sidebands", p)
    elif r in ("fmcw_displacement", "range_time", "range_doppler"):
        s_hz = float(w.cfg.B / w.cfg.Tc)
        t_rep = float(w.T_rep)
        ramps = [("sawtooth" if g.kind == "sawtooth" else "triangle_up", 0.0, s_hz)]
        if g.kind == "triangle" and r == "fmcw_displacement":
            ramps.append(("triangle_down", g.chirp_s, -s_hz))
        for ramp, off, slope in ramps:
            kw_ = _keep_window(state, off)
            p = dict(t_rep_s=t_rep, slope_hz_per_s=slope)
            if kw_ is not None:
                p.update(t_keep_start_s=kw_[0], t_keep_stop_s=kw_[1])
            f_c = float(w.inst_frequency(np.array([0.5 * (kw_[0] + kw_[1])]))[0]) if kw_ is not None else g.f0_hz     # the declared carrier of the kept window (instrument knowledge)
            real_sign = None
            if not iq and d.beat_sign != "none":
                proj = -1 if slope > 0 else 1
                real_sign = proj if d.beat_sign == "project_convention" else -proj
            if r == "fmcw_displacement":
                p.update(c_mps=c, dc=d.dc, ramp=ramp, taper_correction=bool(d.taper_correction), window=d.window)
                if kw_ is not None:
                    p["carrier_hz_at_window_centre"] = f_c
                if_set(p, "n_fft", d.n_fft)
                if_set(p, "range_m", d.declared_range_m)
                if_set(p, "beat_sign", real_sign)
                if br is not None:
                    p.update(fit_bracket_hz=br, t_ref_s=0.0)
                nm = "disp" if g.kind == "sawtooth" else ("disp_up" if ramp == "triangle_up" else "disp_down")
                step(nm, "fmcw_displacement", p)
            elif r == "range_time":
                p.update(window=d.window, c_mps=c)
                if_set(p, "n_fft", d.n_fft)
                step("range_time", "range_time", p)
            else:
                p.update(wavelength_m=c / f_c, window_range=d.window, window_doppler=d.window, c_mps=c)
                if d.n_fft is not None:
                    p.update(n_fft_range=int(d.n_fft), n_fft_doppler=int(d.n_fft))
                if_set(p, "beat_sign", real_sign)
                if d.iq_imbalance_correction == "requested":
                    p["iq_imbalance_correction"] = "requested"
                if state.propagation.clutter == "requested":
                    p["clutter"] = "requested"
                if state.adc.enabled:
                    p["quantization_step_v"] = float(_adc.ADCConfig(state.adc.n_bits, state.adc.v_ref_v, state.adc.input_range).step_v)
                step("range_doppler", "range_doppler", p)
    elif r == "stft_ridge":
        p = dict(window=d.window)
        if d.stft_segment_length is not None:
            p["segment_length"] = int(d.stft_segment_length)
        if d.stft_hop is not None:
            p["hop"] = int(d.stft_hop)
        if_set(p, "n_fft", d.n_fft)
        step("stft_ridge", "stft_ridge", p)
    elif r == "sfcw_profile":
        p = dict(window=d.window)
        if d.sfcw_settle_s is not None and d.sfcw_max_range_m is not None:
            p["plan"] = sfcw_plan_of(state)
        if_set(p, "n_fft", d.n_fft)
        step("sfcw_profile", "sfcw_profile", p)
    elif r == "sfcw_displacement":
        n_targets = len(state.targets.enabled)
        p = dict(window=d.window, dc=d.dc, centroid="measured_taper" if n_targets == 1 else "weights")
        if d.sfcw_settle_s is not None and d.sfcw_max_range_m is not None:
            p["plan"] = sfcw_plan_of(state)
        if_set(p, "n_fft", d.n_fft)
        if_set(p, "range_m", d.declared_range_m)
        if br is not None:
            p.update(f_bracket_hz=br, t_ref_s=0.0)
        step("disp", "sfcw_displacement", p)
    elif r == "iq_identifiability":
        step("iq_identifiability", "iq_identifiability", dict(window=d.window))
    return tuple(steps)

@_engine_input
def masked_policy_of(state: LabState) -> str:
    """'placeholder_zero' for the chirp waveforms (their segment boundaries mask instants, as in the reference scenarios), 'refuse' otherwise. DECLARED, stated in B8."""
    return "placeholder_zero" if state.generator.kind in ("sawtooth", "triangle") else "refuse"


@_engine_input
def build_scenario(state: LabState, upto: str = "B9"):
    """The ext_chain.Scenario equivalent to `state` truncated after block `upto` ('B1' ... 'B9'): IF chain from B7, ADC from B8 (oversample = record.oversample), DSP steps at B9. SIMULATION
    side. The scene carries the E2 factors of B5 ... B9 (the full Gamma_eff), also for upto in B1 ... B4 (use `build_scene(state, rx_factors=False)` for the B3 / B4 scene)."""
    if upto not in BLOCKS:
        raise _refuse("upto", f"must be one of {BLOCKS}, got {upto!r}")
    k = BLOCKS.index(upto)
    scene, effs = build_scene(state, rx_factors=True)
    cfg = build_mixer_config(state, scene)
    rec = state.record
    w = scene.waveform
    ifs = build_if_spec(state) if k >= BLOCKS.index("B7") else None
    adc = build_adc_spec(state) if k >= BLOCKS.index("B8") else None
    dsp = build_dsp_steps(state) if (k >= BLOCKS.index("B9") and adc is not None) else ()
    try:
        return _ec.Scenario(cfg, rec.fs_hz, rec.n_samples, rec.t0_s, state.name or "lab", _generator_spec(state, w), ifs, adc, dsp, effs, masked_policy_of(state))
    except _ec.ExtChainRefusal as exc:
        raise _engine_refusal(exc, upto, "scenario") from exc


def dense_grid(rec, guard: int = 0, factor=None):
    """(t_dense_s, t_nominal_s) of a time base: dense instants t0 + j / (M f_s), j = -guard ... n M + guard - 1 (M = `factor`, default record.oversample); nominal instants
    t0 + k / f_s. The same expressions as ext_chain._grid (the arrays are bit-identical); with M = 1 and no guard the two are the SAME array."""
    M, n = int(rec.oversample if factor is None else factor), int(rec.n_samples)
    j = np.arange(-guard, n * M + guard, dtype=float)
    t_dense = _ro(rec.t0_s + j / (M * rec.fs_hz))
    t_nom = _ro(rec.t0_s + np.arange(n, dtype=float) / rec.fs_hz)
    if guard == 0 and M == 1:
        t_nom = t_dense
    return t_dense, t_nom


@dataclass(frozen=True, eq=False)
class TimeBase:
    """The time base of B3 ... B9 as ext_chain.run sees it: `oversample` M (record.oversample only when the ADC is enabled, else 1: lab_core.dense_factor), `guard` samples on both
    sides of the dense analog grid (jitter / aperture: lab_core.dense_guard_samples), the dense instants, the nominal (ADC) instants and `nominal_index` = guard + M k (the dense
    index of nominal instant k)."""
    oversample: int
    guard: int
    t_dense_s: np.ndarray
    t_nominal_s: np.ndarray
    nominal_index: np.ndarray


@_engine_input
def time_base(state: LabState) -> TimeBase:
    """The TimeBase of a state (refusals: n_samples / adc.oversample against the memory bound, t0_s when the guard samples would start before t = 0: as ext_chain.run)."""
    rec = state.record
    M, guard = int(L.dense_factor(state)), int(L.dense_guard_samples(state))
    n_dense = rec.n_samples * M + 2 * guard
    if rec.n_samples > _ec.MAX_DENSE:
        raise _ec.ExtChainRefusal("n_samples", f"at most {_ec.MAX_DENSE} (memory bound), got {rec.n_samples}")
    if n_dense > _ec.MAX_DENSE:
        raise _ec.ExtChainRefusal("adc.oversample", f"the dense analog record would hold {n_dense} > {_ec.MAX_DENSE} samples")
    t_dense, t_nom = dense_grid(rec, guard, M)
    if guard and float(t_dense[0]) < 0.0:
        raise _ec.ExtChainRefusal("t0_s", f"jitter / aperture need {guard} guard samples before t0: t0_s must be >= {guard / (M * rec.fs_hz):.9g} s (the generator and the scene are defined for t >= 0)")
    return TimeBase(M, guard, t_dense, t_nom, _ro(guard + M * np.arange(rec.n_samples)))


N_LAW = 1201


def generator_law_grid(w) -> np.ndarray:
    """The default time axis of the frequency law: 3 repetitions (a repeating waveform) or 1 ms (CW), N_LAW points."""
    T = float(w.T_rep)
    span = 3.0 * T if math.isfinite(T) else 1.0e-3
    return np.linspace(0.0, span, N_LAW)


# ====================================================================================================== B1 generator
def _compute_b1(state: LabState, **_) -> _Out:
    o = _Out("B1", state)
    g = state.generator
    w = build_waveform(state)
    o.objects["waveform"] = w
    pm, phi0 = g.phase_model, g.phi0_rad
    t = generator_law_grid(w)
    o.call(f"waveform.{type(w).__name__}.inst_frequency / phase(model={pm!r}, phi0)")
    o.arr("law_t_s", t, "s", "coordinate")
    o.arr("law_frequency_hz", w.inst_frequency(t), "Hz")
    o.arr("law_phase_rad", w.phase(t, model=pm, phi0=phi0), "rad")
    if isinstance(w, _wf.LinearFMWaveform):
        o.call("waveform.LinearFMWaveform.control_voltage")
        o.arr("law_control_voltage_v", w.control_voltage(t), "V")
    o.val("f_min_hz", float(w.f_min), "Hz")
    o.val("f_max_hz", float(w.f_max), "Hz")
    o.val("bandwidth_hz", float(w.bandwidth), "Hz")
    o.val("t_rep_s", float(w.T_rep), "s")
    if isinstance(w, _wf.LinearFMWaveform):
        o.val("slope_hz_per_s", float(w.cfg.slope), "Hz/s")
        o.val("control_voltage_swing_v", float(g.bandwidth_hz / g.k_v_hz_per_v), "V", note="B / K_v (display arithmetic)")
    if isinstance(w, _wf.SteppedFrequencyWaveform):
        o.call("waveform.SteppedFrequencyWaveform.step_frequencies")
        o.arr("sfcw_step_frequencies_hz", w.step_frequencies(), "Hz")
        o.val("unambiguous_range_m", float(state.propagation.c_mps / (2.0 * g.sfcw_step_hz)), "m", note="c / (2 df) (display arithmetic)")
    o.val("t_lim_s", float(w.t_lim), "s")
    # E1 window (the local view fields spectrum_*)
    try:
        spec_kw = dict(representation=g.spectrum_representation, n_samples=g.spectrum_n_samples, t0_s=0.0, amplitude_v=1.0, model=pm, phi0_rad=phi0,
                       window=g.spectrum_window, strict=True)
        if g.spectrum_representation == "envelope":
            spec_kw["f_c_hz"] = g.spectrum_f_c_hz if g.spectrum_f_c_hz is not None else _ws.baseband_carrier(w)
        spec = _ws.signal_spectrum(w, g.spectrum_fs_hz, **spec_kw)
        o.call("wave_spectrum.signal_spectrum (E1, unit amplitude generator output)")
        tt = 0.0 + np.arange(spec.n_samples) / g.spectrum_fs_hz
        x = _ws._samples(w, g.spectrum_representation, tt, 1.0, pm, phi0, spec.f_c_hz, g.spectrum_fs_hz, True)
        o.arr("window_t_s", tt, "s", "coordinate")
        o.arr("window_signal_v", x, "V (unit-amplitude generator)", "deterministic_value")
        o.arr("spectrum_freq_hz", spec.freq_hz, "Hz", "coordinate")
        o.arr("spectrum_amplitude_v", spec.amplitude_spectrum_v, "V", "deterministic_value")
        o.arr("spectrum_psd_v2_per_hz", spec.psd_v2_per_hz, "V^2/Hz", "deterministic_value")
        o.val("spectrum_resolution_hz", float(spec.bin_spacing_hz), "Hz", note="1 / T_obs: zero padding never improves it")
        o.val("spectrum_grid_spacing_hz", float(spec.grid_spacing_hz), "Hz")
        o.val("spectrum_total_power_v2", float(spec.total_power_v2), "V^2")
        o.val("spectrum_window", spec.window_name, "1")
        o.val("spectrum_aliasing_guard", spec.aliasing_guard_status, "1", "EVALUATED", "indicator")
        o.val("spectrum_t_obs_s", float(spec.t_obs_s), "s")
        o.val("spectrum_reference_carrier_hz", spec.f_c_hz if spec.f_c_hz is not None else float("nan"), "Hz")
        o.notes.append(spec.resolution_statement)
        o.objects["spectrum"] = spec
        try:
            ls = _ws.line_spectrum(w, g.spectrum_fs_hz, representation=g.spectrum_representation, f_c_hz=spec_kw.get("f_c_hz"), amplitude_v=1.0, phi0_rad=phi0, strict=True,
                                   model=pm)
            o.call("wave_spectrum.line_spectrum (E1)")
            o.arr("line_freq_hz", ls.freq_hz, "Hz", "coordinate")
            o.arr("line_amplitude_v", ls.amplitude_v, "V", "model_prediction")
            o.val("line_spectrum_status", "EVALUATED", "1", "EVALUATED", "indicator")
        except _ws.WaveSpectrumRefusal as exc:
            o.val("line_spectrum_status", f"NOT_EVALUATED: {exc}", "1", "NOT_EVALUATED", "indicator")
            o.reason("NOT_EVALUATED", getattr(exc, "parameter", "line_spectrum"), str(exc), "wave_spectrum.line_spectrum")
    except _ws.WaveSpectrumRefusal as exc:
        o.val("spectrum_status", f"REFUSED: {exc}", "1", "REFUSED", "indicator")
        o.reason("REFUSED", getattr(exc, "parameter", "spectrum"), str(exc), "wave_spectrum.signal_spectrum (the frequency law is still evaluated)")
    return o


# ====================================================================================================== B2 transmitter + antenna
def _compute_b2(state: LabState, **_) -> _Out:
    o = _Out("B2", state)
    scene, effs = build_scene(state, rx_factors=False, delay_model="exact")        # B2 does not read the delay model (B3 owns its refusal)
    w = scene.waveform
    chain = scene.build_chain()
    o.objects.update(chain=chain, scene=scene)
    bud = chain.budget()
    o.call("tx_chain.TransmitChain.budget")
    for nm, v, u in (("a_in_v", bud.A_in, "V"), ("a_out_v", bud.A_out, "V"), ("p_in_w", bud.P_in, "W"), ("p_t_w", bud.P_t, "W"), ("p_rad_w", bud.P_rad, "W"), ("p_loss_w", bud.P_loss, "W"),
                     ("eirp_w", bud.eirp, "W"), ("gain_pa_db", bud.gain_pa_db, "dB"), ("directivity_dbi", bud.directivity_dbi, "dBi"), ("gain_t_dbi", bud.gain_t_dbi, "dBi"),
                     ("efficiency", bud.efficiency, "1"), ("r_load_ohm", bud.R_load, "ohm")):
        o.val(nm, float(v), u)
    for nm in ("P_t", "P_rad", "eirp"):
        try:
            o.val(f"{nm.lower()}_dbm", float(bud.dbm(nm)), "dBm", note="10 log10(P / 1 mW)")
        except ValueError:
            pass
    if state.tx.chain_declared:
        # C1: the feed-line loss. The engine budget above is tx_chain.PowerBudget of the EQUIVALENT configuration (gain_db - line_loss_db): its P_t is the power AT THE ANTENNA
        # TERMINALS, P_rad = eta P_t, eirp = G_t P_t, P_loss the ANTENNA dissipation. The amplifier output and the line dissipation are display arithmetic on the same budget:
        # P_PA = P_t L (L = 10^(line_loss_db / 10)), P_line = P_PA - P_t; total dissipation P_line + P_loss = P_PA - P_rad.
        ll = float(state.tx.line_loss_db)
        lin = 10.0 ** (ll / 10.0)
        p_pa = float(bud.P_t) * lin if ll != 0.0 else float(bud.P_t)
        o.val("line_loss_db", ll, "dB", kind="parameter")
        o.val("gain_pa_nominal_db", float(state.tx.gain_db), "dB", kind="parameter", note="the amplifier's own gain; gain_pa_db is that of the equivalent amplifier (gain_db - line_loss_db)")
        o.val("p_pa_out_w", p_pa, "W", note="power at the amplifier output = P_t x 10^(line_loss_db / 10) (display arithmetic on the engine budget)")
        o.val("p_line_loss_w", p_pa - float(bud.P_t), "W", note="dissipated in the feed line = P_PA - P_t")
        o.val("p_antenna_loss_w", float(bud.P_loss), "W", note="dissipated in the antenna = (1 - eta) P_t (tx_chain.PowerBudget.P_loss)")
        o.val("p_dissipated_total_w", (p_pa - float(bud.P_t)) + float(bud.P_loss), "W", note="P_line + P_antenna = P_PA - P_rad")
    o.val("amplitude_gain", float(chain.transmitter.cfg.amplitude_gain), "1")
    o.val("insertion_phase_rad", float(chain.transmitter.cfg.phase_rad), "rad")
    t = generator_law_grid(w)
    o.arr("law_t_s", t, "s", "coordinate")
    o.arr("law_frequency_hz", chain.inst_frequency(t), "Hz")
    o.call("tx_chain.TransmitChain.inst_frequency")
    # the TX window is the generator VIEW window (generator.spectrum_*: lab_core declares that B2 reads it): ext_chain.GeneratorSpec through the Stage 2 transmit chain
    try:
        gspec = _generator_spec(state, w)
        gstage = _ec._generator_stage(scene, gspec)
        o.call("ext_chain._generator_stage (E1 spectrum + Stage 2 TX signal window on the generator view window)")
        o.objects["generator_stage"] = gstage
        kw = _ec._tx_phase_kwargs(scene)
        before_tx = _tx.Transmitter(w, _tx.TxConfig(0.0, 0.0, chain.transmitter.cfg.R_load), A_in=state.tx.a_in_v)
        rf = gspec.representation == "rf"
        before = before_tx.signal(gstage.t_s, fs=gspec.fs_hz, strict=True, **kw) if rf else before_tx.complex_envelope(gstage.t_s, gstage.f_c_hz, fs=gspec.fs_hz, strict=True, **kw)
        o.call("transmitter.Transmitter(0 dB, 0 rad) signal / complex_envelope (amplifier INPUT, A_in)")
        o.arr("tx_window_t_s", gstage.t_s, "s", "coordinate")
        o.arr("tx_before_signal_v", before, "V (real RF)" if rf else "V (complex envelope)", "deterministic_value")
        o.arr("tx_after_signal_v", gstage.tx_signal_v if rf else gstage.tx_envelope_v, "V (real RF)" if rf else "V (complex envelope)", "deterministic_value")
        o.arr("tx_spectrum_freq_hz", gstage.spectrum.freq_hz, "Hz", "coordinate")
        o.arr("tx_spectrum_amplitude_v", gstage.spectrum.amplitude_spectrum_v, "V")
        o.arr("tx_spectrum_psd_v2_per_hz", gstage.spectrum.psd_v2_per_hz, "V^2/Hz")
        o.val("tx_window_representation", gspec.representation, "1", "EVALUATED", "parameter")
        o.val("tx_window_reference_carrier_hz", float(gstage.f_c_hz) if gstage.f_c_hz is not None else float("nan"), "Hz")
        o.val("tx_window_fs_hz", float(gspec.fs_hz), "Hz")
        o.val("tx_window_t_obs_s", float(gstage.spectrum.t_obs_s), "s")
        o.val("tx_window_resolution_hz", float(gstage.spectrum.bin_spacing_hz), "Hz")
        o.val("line_spectrum_status", gstage.line_status, "1", "EVALUATED" if gstage.line_status == "EVALUATED" else "NOT_EVALUATED", "indicator")
        if gstage.line_spectrum is not None:
            o.arr("tx_line_freq_hz", gstage.line_spectrum.freq_hz, "Hz", "coordinate")
            o.arr("tx_line_amplitude_v", gstage.line_spectrum.amplitude_v, "V", "model_prediction")
    except (_ws.WaveSpectrumRefusal, _ec.ExtChainRefusal) as exc:
        o.val("tx_window_status", f"REFUSED: {exc}", "1", "REFUSED", "indicator")
        o.reason("REFUSED", getattr(exc, "parameter", "generator view window"), str(exc), "wave_spectrum / ext_chain (the budget and the frequency law are still evaluated)")
    # antenna: pattern cuts and per-target factors (E2)
    pat = tx_pattern(state)
    o.objects["tx_pattern"] = pat
    alpha = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 361)
    f_az = np.asarray(pat.power_pattern(_ap.direction_from_angles(alpha, 0.0)), dtype=float)
    f_el = np.asarray(pat.power_pattern(_ap.direction_from_angles(0.0 * alpha, alpha)), dtype=float)
    o.call("antenna_pattern.AntennaPattern.power_pattern (azimuth and elevation cuts)")
    kind = "model_prediction" if state.tx.pattern != "none" else "deterministic_value"
    o.arr("pattern_angle_rad", alpha, "rad", "coordinate")
    o.arr("pattern_azimuth_power", f_az, "1 (power, F <= 1)", kind)
    o.arr("pattern_elevation_power", f_el, "1 (power, F <= 1)", kind)
    with np.errstate(divide="ignore"):
        o.arr("pattern_azimuth_gain_dbi", np.where(f_az > 0.0, bud.gain_t_dbi + 10.0 * np.log10(np.where(f_az > 0.0, f_az, 1.0)), np.nan), "dBi", kind)
        o.arr("pattern_elevation_gain_dbi", np.where(f_el > 0.0, bud.gain_t_dbi + 10.0 * np.log10(np.where(f_el > 0.0, f_el, 1.0)), np.nan), "dBi", kind)
    ori = L.antenna_orientation(state.tx)                                 # C1: the boresight orientation of the transmit pattern (None = identity, the pre-C1 path)
    if ori is None:
        placed = _ap.PlacedAntenna(pat)
        ft = np.array([float(placed.pattern_factor(_direction(t_))) for t_ in state.targets.enabled])
    else:
        placed = _ap.PlacedAntenna(pat, ori)
        o.call("antenna_pattern.PlacedAntenna(pattern, Orientation(boresight az, el, 0)).pattern_factor (per-target factor in the radar frame; the cuts are in the ANTENNA frame)")
        o.val("boresight_azimuth_deg", float(state.tx.boresight_azimuth_deg), "deg", kind="parameter")
        o.val("boresight_elevation_deg", float(state.tx.boresight_elevation_deg), "deg", kind="parameter")
        try:
            ft = np.array([float(placed.pattern_factor(_direction(t_))) for t_ in state.targets.enabled])
        except _ap.PatternRefusal as exc:
            raise LabRefusal("direction", f"{exc} (a target outside the validity of the ROTATED transmit pattern: tx.boresight_azimuth_deg / boresight_elevation_deg, "
                                          "targets[*].azimuth_deg / elevation_deg)") from exc
    o.arr("target_pattern_factor_tx", ft, "1 (power)", kind)
    o.arr("target_eirp_w", ft * bud.eirp, "W", kind)
    o.val("pattern", state.tx.pattern, "1", "EVALUATED" if state.tx.pattern == "none" else "MODEL", "indicator",
          "idealized far-field aperture pattern without phase (E2)" if state.tx.pattern != "none" else "no pattern: factor 1")
    if state.tx.pattern != "none":
        try:
            d_pat = pat.directivity()
            o.val("pattern_directivity_dbi", 10.0 * math.log10(d_pat) if d_pat else float("nan"), "dBi", "MODEL", "model_prediction",
                  "quadrature of the pattern; the radar scene uses the DECLARED directivity of the antenna block (the pattern gives only the angular factor)")
            bw = pat.beamwidth_3db("azimuth")
            o.val("pattern_beamwidth_azimuth_rad", float(bw) if bw is not None else float("nan"), "rad", "MODEL" if bw is not None else "NOT_EVALUATED", "model_prediction")
            if pat.aperture_size_m is not None:
                lam = pattern_wavelength_m(state)
                o.val("far_field_distance_m", float(_req.far_field_distance(pat.aperture_size_m, lam)), "m", "MODEL", "model_prediction", "2 d^2 / lambda (far-field condition of the pattern)")
        except (ValueError, TypeError, _ap.PatternRefusal) as exc:
            o.reason("NOT_EVALUATED", getattr(exc, "parameter", "pattern"), str(exc), "antenna_pattern")
    o.val("wavelength_pattern_m", pattern_wavelength_m(state), "m", note="c / f0 with f0 the LOWEST generator frequency (not the band centre): the single frequency at which the apertures are evaluated")
    return o


# ====================================================================================================== B3 propagation
@_engine_input
def echo_envelope_window(state: LabState, fs_hz: float, n_samples: int, t0_s=None, f_c_hz=None) -> dict:
    """A short window of the DELAYED copies of the transmitted complex envelope (educational view of scope 3): the unit-amplitude envelope about f_c of the generator evaluated at
    the retarded instants t - tau_i(t) (the E3b delays of the scene at the window instants), per enabled target. Returns {t_s, tx_envelope, echo_envelopes (N, n), delays_s (N, n),
    f_c_hz} (read-only arrays; amplitudes are NOT applied: they are in B3 `amplitudes`). Refusals: the engine's (sampling guard, domain). SIMULATION side."""
    scene, _ = build_scene(state, rx_factors=False)
    w = scene.waveform
    fc = _ws.baseband_carrier(w) if f_c_hz is None else float(f_c_hz)
    n = int(n_samples)
    probe = np.array([float(state.record.t0_s)])
    tau0 = _ms.simulate(scene, probe + 1.0e-9 if probe[0] == 0.0 else probe).stage3.delays_s
    start = (float(t0_s) if t0_s is not None else float(state.record.t0_s) + 2.0 * float(np.nanmax(tau0)))
    t = start + np.arange(n, dtype=float) / float(fs_hz)
    tau = np.asarray(_ms.simulate(scene, t).stage3.delays_s)
    kw = _ec._tx_phase_kwargs(scene)
    tr = _tx.Transmitter(w, _tx.TxConfig(0.0, 0.0, 50.0), A_in=1.0)
    own = np.asarray(tr.complex_envelope(t, fc, fs=fs_hz, strict=True, **kw))
    ech = np.array([np.asarray(tr.complex_envelope(t - tau[i], fc, fs=fs_hz, strict=True, **kw)) for i in range(tau.shape[0])])
    return {"t_s": _ro(t), "tx_envelope": _ro(own), "echo_envelopes": _ro(ech), "delays_s": _ro(tau), "f_c_hz": fc}


N_SWEEP = 121


def _compute_b3(state: LabState, **_) -> _Out:
    o = _Out("B3", state)
    tb = time_base(state)
    t_dense, t_nom = tb.t_dense_s, tb.t_nominal_s
    scene, effs = build_scene(state, rx_factors=False)
    echoes = _ms.simulate(scene, t_dense, exclude_uncertain=True)
    o.call("motion_scene.simulate (E3b echoes at the dense instants; the accepted Stage 3 result in .stage3)")
    s3 = echoes.stage3
    o.objects.update(scene=scene, echoes=echoes, effs=effs, tb=tb, t_dense=t_dense, t_nom=t_nom)
    o.arr("t_dense_s", t_dense, "s", "coordinate")
    o.alias("t_nominal_s", t_nom, "s", "coordinate")
    o.val("oversample", int(tb.oversample), "1", "EVALUATED", "parameter", "dense factor of the analog grid (record.oversample when the ADC is enabled, else 1)")
    o.val("guard_samples", int(tb.guard), "1", "EVALUATED", "parameter", "guard samples on each side of the dense grid (ADC jitter / aperture)")
    o.arr("tx_frequency_hz", s3.tx_frequency_hz, "Hz")
    o.arr("delays_s", s3.delays_s, "s")
    o.arr("reflection_ranges_m", s3.reflection_ranges_m, "m")
    o.arr("frequency_offsets_hz", s3.frequency_offsets_hz, "Hz (f_TX - f_echo: the Stage 3 sign, OPPOSITE of the project beat f_echo - f_TX)")
    o.arr("echo_frequency_hz", s3.tx_frequency_hz[None, :] - s3.frequency_offsets_hz, "Hz", "representation")
    o.arr("echo_minus_tx_frequency_hz", -s3.frequency_offsets_hz, "Hz (f_echo - f_TX = -S tau + f_D, the project sign)", "representation")
    o.arr("amplitudes", s3.amplitudes, "W^0.5/m")
    o.arr("power_densities", s3.power_densities, "W/m^2")
    o.arr("phase_lags_rad", s3.phase_lags_rad, "rad")
    o.arr("target_phasor", s3.amplitudes * np.exp(-1j * s3.phase_lags_rad), "W^0.5/m (complex, relative to phi_TX)", "representation")
    o.arr("phasor", s3.phasor, "W^0.5/m (complex, relative to phi_TX)")
    o.arr("coherent_power_density", s3.coherent_power_density, "W/m^2")
    o.arr("incoherent_power_density", s3.incoherent_power_density, "W/m^2")
    o.arr("interference_term", s3.interference_term, "W/m^2")
    o.arr("error_bound", s3.error_bound, "W^0.5/m", "bound")
    o.arr("delay_error_bound_s", echoes.delay_error_bound_s, "s", "bound")
    o.arr("phase_lag_error_bound_rad", echoes.phase_lag_error_bound_rad, "rad", "bound")
    o.arr("uncertain", s3.uncertain, "bool", "indicator")
    o.val("eirp_w", float(s3.eirp_w), "W")
    o.val("n_uncertain_instants", int(np.count_nonzero(s3.uncertain)), "1", "EVALUATED", "indicator", "instants near a segment boundary: phase-dependent outputs are NaN there (masked, never repaired)")
    o.val("error_bound_status", echoes.error_bound_status, "1", "NOT_EVALUATED" if echoes.oscillating_indices else "EVALUATED", "indicator")
    for i, st in enumerate(echoes.bound_status):
        o.val(f"target{i}.lag_bound_status", st, "1", "DERIVED_CONDITIONAL" if st.startswith("DERIVED") else "NOT_EVALUATED", "indicator")
    # power versus distance (Richards range equation through radar_equation.RadarEquation), one curve per enabled target
    chain = scene.build_chain()
    en = state.targets.enabled
    rm = np.array([t.max_range_m for t in en])
    r_lo, r_hi = max(1.0e-3, 0.25 * float(np.min([max(t.range_m - (t.osc_amplitude_m if t.motion == "oscillating" else 0.0), 1e-3) for t in en]))), 4.0 * float(np.max(rm))
    rng = np.geomspace(r_lo, r_hi, N_SWEEP)
    qt = np.empty((len(en), N_SWEEP))
    qb = np.empty((len(en), N_SWEEP))
    for i, t in enumerate(en):
        gam = effs[i].gamma_eff if effs else t.reflection
        ft_i = float(effs[i].pattern_factor_tx) if effs else 1.0                    # the E2 TX pattern factor toward the target (1 with no TX pattern)
        for k, r in enumerate(rng):
            eq = _req.RadarEquation(chain, _tg.PointTarget(float(r), gam), t.rcs_m2, state.propagation.c_mps)
            # Q_b already carries f_t once (Gamma_eff = Gamma sqrt(f_t) in the effective reflection); Q_t = EIRP / (4 pi R^2) of the engine does not see Gamma, so the target-direction
            # EIRP f_t EIRP is applied explicitly: the curve is then the same quantity as B2 `target_eirp_w` / (4 pi R^2) and the B3 echo power density
            qt[i, k], qb[i, k] = ft_i * eq.power_density_at_target, eq.power_density_at_radar
    o.call("radar_equation.RadarEquation.power_density_at_target / power_density_at_radar (range sweep; Q_t times the E2 TX pattern factor toward the target)")
    o.arr("sweep_range_m", rng, "m", "coordinate")
    o.arr("sweep_power_density_at_target_w_m2", qt, "W/m^2")
    o.arr("sweep_power_density_at_radar_w_m2", qb, "W/m^2")
    o.val("n_targets", len(en), "1")
    return o


# ====================================================================================================== B4 targets
def _compute_b4(state: LabState, up: dict, **_) -> _Out:
    o = _Out("B4", state)
    b3 = up["B3"]
    scene, t_nom = b3.objects["scene"], b3.objects["t_nom"]
    gt = _ms.ground_truth(scene, t_nom)
    o.call("motion_scene.ground_truth (the scene definition on the nominal grid: kinematics, Doppler, delay)")
    o.objects["ground_truth"] = gt
    o.alias("t_nominal_s", t_nom, "s", "coordinate")
    # the ECHO AMPLITUDES of the targets carry the full E2 effective reflection Gamma sqrt(f_t f_r PLF) (lab_core: B4 reads rx.pattern / rx.pol_factor, B3 does not): with no receive
    # factor the E3b result of B3 IS this result (the same arrays); otherwise the scene with the receive factors is evaluated
    scene_f, effs = build_scene(state, rx_factors=True)
    if state.rx.pattern == "none" and effective_plf(state) == 1.0:          # C1: the PLF that reaches the engine (scalar or derived from the polarization states)
        echoes = b3.objects["echoes"]
    else:
        echoes = _ms.simulate(scene_f, b3.objects["t_dense"], exclude_uncertain=True)
        o.call("motion_scene.simulate (E3b echoes of the scene WITH the receive pattern / PLF factors)")
    s3 = echoes.stage3
    o.objects.update(scene=scene_f, echoes=echoes, effs=effs)
    o.alias("t_dense_s", b3.objects["t_dense"], "s", "coordinate")
    o.arr("echo_amplitudes", s3.amplitudes, "W^0.5/m")
    o.arr("echo_power_densities", s3.power_densities, "W/m^2")
    o.arr("echo_phasor", s3.phasor, "W^0.5/m (complex, relative to phi_TX)")
    o.arr("echo_coherent_power_density", s3.coherent_power_density, "W/m^2")
    o.tru("position_m", gt.position_m, "m")
    o.tru("displacement_m", gt.displacement_m, "m")
    o.tru("radial_velocity_mps", gt.radial_velocity_mps, "m/s")
    o.tru("doppler_hz", gt.doppler_hz, "Hz")
    o.tru("delay_s", gt.delay_s, "s")
    lam = pattern_wavelength_m(state)
    for i, t in enumerate(state.targets.enabled):
        pre = f"{t.id}."
        o.val(pre + "motion", t.motion, "1", "EVALUATED", "parameter")
        o.val(pre + "range_mean_m", float(t.range_m), "m", kind="parameter")
        o.val(pre + "peak_speed_mps", float(t.peak_speed_mps), "m/s", note="2 pi f_m x_r for an oscillation, |v| for a constant velocity (display arithmetic)")
        o.val(pre + "peak_doppler_first_order_hz", float(2.0 * t.peak_speed_mps / lam), "Hz", "MODEL", "model_prediction", "2 |v|max / lambda_0, lambda_0 = c / f0 with f0 the LOWEST generator frequency (first order; the engine's Doppler is exact and follows the instantaneous carrier, so it exceeds this value by up to f_max / f0 across a chirp)")
        o.val(pre + "rcs_effective_m2", float(abs(complex(effs[i].gamma_eff if effs else t.reflection)) ** 2 * t.rcs_m2), "m^2", note="|Gamma_eff|^2 sigma_ref (the E2 TX and RX factors included)")
        if t.motion == "oscillating":
            o.val(pre + "mechanical_frequency_hz", float(t.osc_frequency_hz), "Hz", kind="parameter", note="the MECHANICAL frequency, not the Doppler frequency")
            o.val(pre + "excursion_pp_m", float(2.0 * t.osc_amplitude_m), "m", kind="parameter")
    o.val("n_targets", len(state.targets.enabled), "1")
    o.val("c_mps", float(state.propagation.c_mps), "m/s", kind="parameter")
    o.notes.append("B4 arrays are GROUND TRUTH of the scene definition (BlockOut.truth): they are drawn next to estimates and are never handed to an estimator")
    return o


# ====================================================================================================== B5 receiver
def _opt(o: _Out, name, a, unit, kind="deterministic_value"):
    if a is not None:
        o.arr(name, a, unit, kind)


def _compute_b5(state: LabState, up: dict, **_) -> _Out:
    o = _Out("B5", state)
    b3 = up["B3"]
    t_dense = b3.objects["t_dense"]
    scene, effs = build_scene(state, rx_factors=True)
    ant, chain, noise = build_receive_antenna(state), build_receive_chain(state), build_stage4_noise(state)
    r4 = _em.build_stage4(scene, t_dense, ant, chain, noise, exclude_uncertain=True, **_tx_aperture_kw(state))   # G1: the TX pattern's far-field size (none: not passed)
    o.call("ext_mixer.build_stage4 (accepted Stage 4: receiver.port_quantities -> rx_chain.receive_chain -> rx_noise.rf_snr)")
    o.objects.update(stage4=r4, scene=scene, effs=effs, antenna=ant, chain=chain, noise_config=noise)
    cr = r4.chain_result
    o.alias("t_dense_s", t_dense, "s", "coordinate")
    o.arr("echo_frequency_hz", r4.echo_frequency_hz, "Hz")
    o.arr("incident_power_density_w_m2", r4.incident_power_density_w_m2, "W/m^2")
    o.arr("available_power_w", r4.available_power_w, "W")
    o.arr("delivered_power_w", r4.delivered_power_w, "W")
    o.arr("coherent_available_power_w", r4.coherent_available_power_w, "W")
    o.arr("coherent_delivered_power_w", r4.coherent_delivered_power_w, "W")
    o.arr("port_voltage_phasor_v", r4.port_voltage_phasor_v, "V (complex peak, relative to phi_TX)")
    o.arr("target_port_voltage_peak_v", cr.target_port_voltage_peak_v, "V (peak, per target)")
    o.arr("stage_voltage_phasor_v", cr.stage_voltage_phasor_v, "V (complex peak, per stage)")
    o.arr("output_voltage_phasor_v", r4.output_voltage_phasor_v, "V (complex peak, relative to phi_TX)")
    o.arr("target_output_voltage_peak_v", cr.target_output_voltage_peak_v, "V (peak, per target)")
    o.arr("output_power_w", r4.output_power_w, "W")
    o.arr("target_output_power_w", cr.target_output_power_w, "W")
    o.arr("output_voltage_error_bound_v", r4.output_voltage_error_bound_v, "V", "bound")
    o.arr("uncertain", r4.uncertain, "bool", "indicator")
    o.val("total_gain_db", float(r4.total_gain_db), "dB")
    o.val("total_insertion_phase_rad", float(r4.total_insertion_phase_rad), "rad")
    o.val("reference_impedance_ohm", float(r4.reference_impedance_ohm), "ohm")
    o.val("output_impedance_ohm", float(r4.output_impedance_ohm), "ohm")
    o.val("stage_names", tuple(s.name for s in chain.stages), "1", "EVALUATED", "parameter")
    o.val("rx_pattern", state.rx.pattern, "1", "EVALUATED" if state.rx.pattern == "none" else "MODEL", "indicator")
    if effs:
        o.arr("target_pattern_factor_rx", np.array([e.pattern_factor_rx for e in effs]), "1 (power)", "model_prediction")
        o.arr("target_pattern_factor_tx", np.array([e.pattern_factor_tx for e in effs]), "1 (power)", "model_prediction")
        o.val("polarization_loss_factor", float(effs[0].polarization_loss_factor), "1", "MODEL", "model_prediction")
    link = L.polarization_link(state.rx)                                   # C1: the polarization STATES model (None for the scalar model)
    if link is not None:
        o.call("polarization.monostatic_link(tx state, rx state, ScatteringMatrix.identity()) (C1: the derived PLF replaces rx.pol_factor)")
        o.val("polarization_model", "states", "1", "MODEL", "parameter")
        o.val("plf_derived", float(link.plf), "1", "MODEL", "model_prediction", "PLF of the link tx -> odd-bounce target -> rx (polarization.monostatic_link); the value fed to the engine")
        o.val("plf_cross_polar_antenna", float(link.plf_cross_polar_antenna), "1", "MODEL", "model_prediction", "PLF of the receive antenna orthogonal to the chosen one")
        o.val("reflected_power_fraction", float(link.reflected_power_fraction), "1", "MODEL", "model_prediction")
        o.val("energy_balance_residual", float(link.energy_balance_residual), "1", "EVALUATED", "indicator", "|PLF + PLF_cross - reflected fraction|")
        o.val("reflected_state_sense", link.reflected.sense if link.reflected is not None else "none", "1", "MODEL", "representation",
              "sense of the reflected wave (an odd-bounce reflection reverses the circular sense)")
    for side, p in (("rx", state.rx),):
        ori = L.antenna_orientation(p)
        if ori is not None:
            o.val(f"{side}_boresight_azimuth_deg", float(p.boresight_azimuth_deg), "deg", kind="parameter")
            o.val(f"{side}_boresight_elevation_deg", float(p.boresight_elevation_deg), "deg", kind="parameter")
    nb = r4.matched_source_noise_budget
    if r4.noise_bandwidth_hz is not None and nb is not None:
        for nm, v, u in (("noise_bandwidth_hz", r4.noise_bandwidth_hz, "Hz"), ("receiver_noise_temperature_k", r4.receiver_noise_temperature_k, "K"),
                         ("noise_figure_db", r4.noise_figure_db, "dB"), ("system_noise_temperature_k", r4.system_noise_temperature_k, "K"),
                         ("input_noise_power_w", r4.input_noise_power_w, "W"), ("output_noise_power_w", r4.output_noise_power_w, "W"),
                         ("output_noise_voltage_rms_v", nb.output_noise_voltage_rms_v, "V"), ("output_noise_quadrature_variance_v2", r4.output_noise_quadrature_variance_v2, "V^2")):
            o.val(nm, float(v), u, "MODEL", "model_prediction", "Stage 4 matched-source noise budget (a budget, not a realization)")
        o.arr("budget_stage_noise_temperature_k", nb.stage_noise_temperature_k, "K", "model_prediction")
        o.arr("budget_stage_contribution_k", nb.stage_contribution_k, "K", "model_prediction")
        o.arr("budget_stage_output_noise_power_w", nb.stage_output_noise_power_w, "W", "model_prediction")
        _opt(o, "snr_rf_coherent_db", r4.snr_rf_coherent_db, "dB", "model_prediction")
        _opt(o, "snr_rf_target_db", r4.snr_rf_target_db, "dB", "model_prediction")
        o.val("snr_defined", bool(r4.snr_defined), "1", "EVALUATED", "indicator", note=str(r4.snr_undefined_reason or ""))
        o.val("noise_budget_status", "MODEL: matched source; the realization at the IF plane is in B6 (E4 through E5)", "1", "MODEL", "indicator")
        o.val("passive_stage_physical_temperature_k", T_PHYSICAL_PASSIVE_K, "K", "EVALUATED", "parameter", "DECLARED assumption (not a lab field)")
    else:
        o.val("noise_budget_status", "NOT_REQUESTED: the Stage 4 noise budget is not declared (rx.noise_enabled False)", "1", "NOT_EVALUATED", "indicator")
    if r4.port.far_field_min_range_m is not None:
        o.arr("far_field_min_range_m", r4.port.far_field_min_range_m, "m", "model_prediction")
    o.val("out_of_domain_any", bool(np.any(r4.out_of_domain_any)), "1", "EVALUATED", "indicator", "False is not a validity certificate")
    return o


# ====================================================================================================== B6 mixer + I/Q (+ E4 seeded noise through E5)
def _compute_b6(state: LabState, up: dict, **_) -> _Out:
    o = _Out("B6", state)
    b3, b5 = up["B3"], up["B5"]
    t_dense = b3.objects["t_dense"]
    scene = b5.objects["scene"]
    cfg = build_mixer_config(state, scene)
    r5 = _em.simulate(cfg, t_dense, exclude_uncertain=True)
    o.call("ext_mixer.simulate (E5: Stage 4 -> accepted mixer / iq with delays and leakage; E4 seeded noise when requested)")
    o.objects.update(r5=r5, cfg=cfg)
    arch = r5.architecture
    o.alias("t_dense_s", t_dense, "s", "coordinate")
    o.arr("rf_instant_s", r5.rf_instant_s, "s", "coordinate")
    o.arr("target_rf_phasor_v", r5.target_rf_phasor_v, "V (complex peak at the mixer RF input, relative to phi_TX)")
    o.arr("coherent_rf_phasor_v", r5.coherent_rf_phasor_v, "V (complex peak at the mixer RF input, relative to phi_TX)")
    o.arr("echo_frequency_hz", r5.echo_frequency_hz, "Hz")
    o.arr("hardware_phase_rad", r5.hardware_phase_rad, "rad")
    o.arr("differential_delay_s", r5.differential_delay_s, "s")
    if arch == "real":
        o.arr("if_v", r5.if_v, "V")
        o.arr("if_signal_v", r5.if_signal_v, "V")
        o.arr("target_difference_v", r5.target_difference_v, "V")
        _opt(o, "if_noise_v", r5.if_noise_v, "V", "realization")
    else:
        o.arr("i_v", r5.i_v, "V")
        o.arr("q_v", r5.q_v, "V")
        o.arr("z_v", r5.z_v, "V (complex I + jQ)", "representation")
        o.arr("magnitude_v", r5.magnitude_v, "V", "representation")
        o.arr("phase_rad", r5.phase_rad, "rad (WRAPPED to (-pi, pi], never unwrapped here)", "representation")
        o.arr("i_signal_v", r5.i_signal_v, "V")
        o.arr("q_signal_v", r5.q_signal_v, "V")
        o.arr("z_signal_v", r5.z_signal_v, "V (complex I + jQ)", "representation")
        o.arr("target_complex_difference_v", r5.target_complex_difference_v, "V (complex, per target)", "representation")
        for nm, a in (("i_noise_v", r5.i_noise_v), ("q_noise_v", r5.q_noise_v)):
            _opt(o, nm, a, "V", "realization")
    o.arr("targets_difference_v", r5.targets_difference_v, "V (targets only, delays applied, excludes leakage)")
    if state.mixer.leakage_enabled:                                        # C1: the leakage / feedthrough terms of the accepted 5.4 mixing, as E5 returns them
        o.val("leakage_names", tuple(r5.leakage_names), "1", "MODEL", "parameter", "ASSUMED educational leakage (laboratory values UNKNOWN)")
        if r5.leakage_difference_v is not None:
            o.arr("leakage_difference_v", r5.leakage_difference_v, "V (per path, real channel; included in the difference channel)", "deterministic_value")
        if r5.leakage_complex_difference_v is not None:
            o.arr("leakage_complex_difference_v", r5.leakage_complex_difference_v, "V (per path, I + jQ; included in the difference channel)", "representation")
        if r5.feedthrough_names:
            o.val("feedthrough_names", tuple(r5.feedthrough_names), "1", "MODEL", "parameter")
            if r5.feedthrough_v is not None:
                o.arr("feedthrough_v", r5.feedthrough_v, "V (per path, I branch / real; in the 'total' output only, RF-scale term near f0)", "deterministic_value")
    o.arr("uncertain", r5.uncertain, "bool", "indicator")
    o.arr("delay_error_bound_s", r5.delay_error_bound_s, "s", "bound")
    o.arr("phase_lag_error_bound_rad", r5.phase_lag_error_bound_rad, "rad", "bound")
    # the scene's truth-side beat / Doppler (per target), kept apart
    o.tru("beat_frequency_hz", r5.beat_frequency_hz, "Hz")
    o.tru("doppler_frequency_hz", r5.doppler_frequency_hz, "Hz")
    o.tru("lo_frequency_hz", r5.echo_frequency_hz - np.atleast_2d(r5.beat_frequency_hz), "Hz")
    # sum / difference components (needs the sum term resolved: output 'total' on a grid that resolves it)
    m = state.mixer
    if m.output == "total":
        if r5.total_output_evaluated:
            cfg_d = dataclasses.replace(cfg, output="difference")
            rd = _em.simulate(cfg_d, t_dense, exclude_uncertain=True)
            o.call("ext_mixer.simulate(output='difference') (reference for the sum component)")
            if arch == "real":
                o.arr("difference_component_v", rd.if_v, "V")
                o.arr("sum_component_v", r5.if_v - rd.if_v, "V", "representation")
            else:
                o.arr("difference_component_i_v", rd.i_v, "V")
                o.arr("difference_component_q_v", rd.q_v, "V")
                o.arr("sum_component_i_v", r5.i_v - rd.i_v, "V", "representation")
                o.arr("sum_component_q_v", r5.q_v - rd.q_v, "V", "representation")
        o.val("total_output_evaluated", bool(r5.total_output_evaluated), "1", "EVALUATED" if r5.total_output_evaluated else "NOT_EVALUATED", "indicator", r5.total_output_note)
    else:
        o.val("total_output_evaluated", False, "1", "NOT_EVALUATED", "indicator",
              "the sum component is not in the difference-channel formulation; select mixer.output = 'total' on a scene whose grid resolves it (scaled educational scene)")
    for nm, v, u in (("voltage_conversion", r5.voltage_conversion, "1"), ("sum_to_difference_ratio", r5.sum_to_difference_ratio, "1"), ("rx_delay_s", r5.rx_delay_s, "s"),
                     ("lo_delay_s", r5.lo_delay_s, "s")):
        o.val(nm, float(v), u)
    o.val("lo_amplitude_v", float(cfg.mixer.lo_amplitude_v) if cfg.mixer.model == "multiplier" else float("nan"), "V", kind="parameter")
    o.val("architecture", arch, "1", "EVALUATED", "parameter")
    o.val("bound_status", r5.bound_status, "1", "NOT_EVALUATED" if r5.oscillating_indices else "EVALUATED", "indicator")
    o.val("noise_status", r5.noise_status, "1", "EVALUATED", "indicator")
    if r5.noise_contributions:
        o.val("noise_bound_status", "NOT_EVALUATED: a seeded realization has no bound (NOT_CERTIFIED, N-NOISE-BOUND)", "1", "NOT_EVALUATED", "indicator")
        o.val("noise_mode", r5.noise_mode, "1", "EVALUATED", "parameter")
        o.val("noise_seed", int(r5.noise_seed), "1", "EVALUATED", "parameter")
        if r5.noise_expected_difference_variance_v2 is not None:
            o.arr("noise_expected_difference_variance_v2", np.atleast_1d(r5.noise_expected_difference_variance_v2), "V^2 (per branch)", "model_prediction")
        if r5.noise_sample_variance_v2 is not None:
            o.arr("noise_sample_variance_v2", np.atleast_1d(r5.noise_sample_variance_v2), "V^2 (per branch)", "estimate")
        o.val("noise_expected_status", r5.noise_expected_status, "1", "MODEL", "indicator")
        if state.rx.noise_enabled and not state.mixer.noise_stage4_budget:
            o.warn("the Stage 4 noise budget declared in the receiver block is SET ASIDE on purpose (mixer.noise_stage4_budget False): only the additive noise is realized")
    o.val("seam_calls", int(r5.seam_calls), "1", "EVALUATED", "indicator")
    return o


# ====================================================================================================== B7 IF chain
N_RESP = 400
N_TIME = 600


def if_frequency_response(chain, freq_hz) -> dict:
    """The analytic E6 / 6.1 response of an IFChain on `freq_hz` (Hz, >= 0): {freq_hz, h, mag_db, phase_rad, group_delay_s} (ext_if.chain_transfer_on)."""
    h, mag, ph, gd = _ei.chain_transfer_on(chain, np.asarray(freq_hz, dtype=float))
    return {"freq_hz": _ro(freq_hz), "h": _ro(h), "mag_db": _ro(mag), "phase_rad": _ro(ph), "group_delay_s": _ro(gd)}


def if_time_responses(chain, t_s) -> dict:
    """Impulse (strictly proper part + Dirac weight, ext_if.impulse_response) and step (if_iq.chain_step_response) responses of an IFChain on `t_s` (s, >= 0)."""
    t = np.asarray(t_s, dtype=float)
    ir = _ei.impulse_response(chain, t)
    return {"t_s": _ro(t), "h_sp_per_s": _share(ir.h_sp_per_s), "dirac_weight": float(ir.dirac_weight), "dc_gain": float(ir.dc_gain), "centroid_s": float(ir.centroid_s),
            "step": _ro(_iiq.chain_step_response(chain, t))}


def _compute_b7(state: LabState, up: dict, **_) -> _Out:
    o = _Out("B7", state)
    b3, b6 = up["B3"], up["B6"]
    r5 = b6.objects["r5"]
    t_dense = b3.objects["t_dense"]
    arch = r5.architecture
    f = state.if_chain
    o.alias("t_dense_s", t_dense, "s", "coordinate")
    if not f.enabled:
        branches = _ec._analog_branches(r5, None)
        o.objects.update(p=None, branches=branches, chain=None)
        for bk, a in branches.items():
            o.alias(f"analog_{bk.lower()}_v" if bk != "real" else "analog_v", a, "V", "realization" if r5.noise_contributions else "deterministic_value")
        o.status = "NOT_REQUESTED"
        o.notes.append("no IF chain: the mixer channels go to the ADC unchanged (the SAME arrays as B6)")
        return o
    spec = build_if_spec(state)
    s = spec
    try:
        p = _ei.propagate(r5, s.chain, chain_q=s.chain_q, output_tolerance_v=s.output_tolerance_v, initial_state=s.initial_state, period_s=s.period_s,
                          transition_policy=s.transition_policy, input_error_bound_v=s.input_error_bound_v, noise=s.noise, warm_up_epsilon_v=s.warm_up_epsilon_v,
                          settling_ratio=s.settling_ratio, settling_policy=s.settling_policy, oscillating_swept=_ec._osc_swept_mode(s))
    except ValueError as exc:
        _ec._reraise_with_parameter(exc)
        raise
    o.call("ext_if.propagate (E6; PB1 derived declared inputs for an oscillating swept / stepped row with the opt-in)")
    branches = _ec._analog_branches(r5, p)
    o.objects.update(p=p, branches=branches, chain=s.chain, spec=spec)
    sig = p.channels()
    sig_n = p.channels(noise=True) if p.noise_available else None
    if arch == "real":
        o.arr("input_v", sig.input_v, "V")
        o.arr("output_v", sig.output_v, "V")
        o.alias("input_signal_v", o.arrays["input_v"], "V")
        o.alias("output_signal_v", o.arrays["output_v"], "V")
        o.alias("analog_v", branches["real"], "V", "realization" if r5.noise_contributions else "deterministic_value")
        if sig_n is not None:
            o.arr("input_with_noise_v", sig_n.input_v, "V", "realization")
            o.arr("output_with_noise_v", sig_n.output_v, "V", "realization")
    else:
        o.arr("input_i_v", sig.input_i_v, "V")
        o.arr("input_q_v", sig.input_q_v, "V")
        o.arr("output_i_v", sig.output_i_v, "V")
        o.arr("output_q_v", sig.output_q_v, "V")
        o.arr("output_z_v", sig.output_z_v, "V (complex I + jQ)", "representation")
        for nm, sig_nm in (("input_i_v", "input_signal_i_v"), ("input_q_v", "input_signal_q_v"), ("output_i_v", "output_signal_i_v"), ("output_q_v", "output_signal_q_v"),
                           ("output_z_v", "output_signal_z_v")):          # sci-A0c-R2-01: explicit names of the SIGNAL-ONLY arrays (the same objects)
            o.alias(sig_nm, o.arrays[nm], o.units[nm], o.kinds[nm])
        o.alias("analog_i_v", branches["I"], "V", "realization" if r5.noise_contributions else "deterministic_value")
        o.alias("analog_q_v", branches["Q"], "V", "realization" if r5.noise_contributions else "deterministic_value")
        if sig_n is not None:
            o.arr("input_with_noise_i_v", sig_n.input_i_v, "V", "realization")
            o.arr("input_with_noise_q_v", sig_n.input_q_v, "V", "realization")
            o.arr("output_with_noise_i_v", sig_n.output_i_v, "V", "realization")
            o.arr("output_with_noise_q_v", sig_n.output_q_v, "V", "realization")
            o.arr("output_with_noise_z_v", sig_n.output_z_v, "V (complex I + jQ)", "realization")
    if sig_n is not None:
        o.notes.append("a seeded noise realization is active: `input_*` / `output_*` (and their explicit aliases `input_signal_*` / `output_signal_*`) are the SIGNAL-ONLY arrays (deterministic); the arrays that carry "
                       "the realization are `input_with_noise_*` (= the B6 channels) and `output_with_noise_*` (= `analog_*`, what the ADC digitizes)")
    o.arr("masked", sig.masked, "bool", "indicator")
    o.arr("warm_up", sig.warm_up, "bool", "indicator")
    for bk, ob in p.outputs.items():
        o.arr(f"output_error_bound_{bk.lower()}_v", ob.output_error_bound_v, "V", "bound")
    # responses (E6 analytic) on a log grid up to the dense Nyquist frequency, impulse / step on the lowpass time scale
    ch = s.chain
    f_hi = 0.5 * state.record.fs_hz * b3.objects["tb"].oversample
    freq = np.geomspace(max(f_hi * 1.0e-4, 1.0e-3), f_hi, N_RESP)
    resp = if_frequency_response(ch, freq)
    o.call("ext_if.chain_transfer_on (the accepted if_cascade.chain_response)")
    o.arr("response_freq_hz", resp["freq_hz"], "Hz", "coordinate")
    o.arr("response_mag_db", resp["mag_db"], "dB")
    o.arr("response_phase_rad", resp["phase_rad"], "rad")
    o.arr("response_group_delay_s", resp["group_delay_s"], "s")
    # display window of the impulse / step responses: 8 time constants 1 / (2 pi f_c) of ONE low-pass section; C1 fix sci-C1-R07: N further identical sections in series
    # (if_chain.post_sections) convolve N + 1 such responses, whose durations add, so the window is (N + 1) x that horizon (N = 0: the pre-C1 window exactly)
    t_end = (1 + f.post_sections) * 8.0 / (2.0 * math.pi * f.lpf_fc_hz) if f.post_sections else 8.0 / (2.0 * math.pi * f.lpf_fc_hz)
    tt = np.linspace(0.0, t_end, N_TIME)
    tr = if_time_responses(ch, tt)
    o.call("ext_if.impulse_response / if_iq.chain_step_response")
    o.arr("response_t_s", tr["t_s"], "s", "coordinate")
    o.arr("impulse_response_per_s", tr["h_sp_per_s"], "1/s (strictly proper part; Dirac weight in `dirac_weight`)")
    o.arr("step_response", tr["step"], "1 (unit step input)")
    o.val("dirac_weight", tr["dirac_weight"], "1", note="weight of the delta at t = 0 (0 for a low-pass, H_LP(0) G_v for a chain with a high-pass)")
    o.val("dc_gain", tr["dc_gain"], "1", note="H(0): zero for an AC-coupled chain")
    o.val("centroid_s", tr["centroid_s"], "s", note="group delay at DC of a low-pass; NaN when H(0) = 0")
    o.val("dc_blocked", bool(f.hpf_enabled), "1", "EVALUATED", "indicator", "AC coupling removes the static line (R-AC-DISPLACEMENT)")
    o.val("bound_status", p.bound_status, "1", "DERIVED_CONDITIONAL" if p.bound_status == "DERIVED_CONDITIONAL" else "EVALUATED", "indicator")
    for k, v in p.bound_terms.items():
        o.val(f"bound_term.{k}", str(v), "1", "DERIVED_CONDITIONAL", "indicator")
    o.val("noise_status", p.noise_status, "1", "NOT_EVALUATED", "indicator")
    o.val("memory_horizon_s", float(sig.memory_horizon_s), "s")
    o.val("n_masked", int(np.count_nonzero(sig.masked)), "1", "EVALUATED", "indicator")
    o.val("n_warm_up", int(np.count_nonzero(sig.warm_up)), "1", "EVALUATED", "indicator", "start-up transient of a chain started from rest: leave it out with a record window")
    o.val("settling_time_s", float(p.settling_time_s), "s")
    _b7_run_warnings(o, state, b3.objects["echoes"], r5, p)
    # estimated versus theoretical beat (ramp waveforms): the estimator takes the signal-only view; the theory is TRUTH-side
    th = _ei.theoretical_beats(r5)
    o.tru("theory_beat_hz", th.beat_hz, "Hz")
    kind = state.generator.kind
    if kind in ("sawtooth", "triangle"):
        try:
            est = _ei.estimate_beat(sig_n if sig_n is not None else sig)
            o.call("ext_if.estimate_beat (dsp_tone.fit_tone on the filtered samples) / compare_beat (after the estimate)")
            chk = _ei.compare_beat(est, th)
            o.val("beat_estimate_hz", float(est.f_hz), "Hz", "EVALUATED", "estimate", est.conditions)
            o.val("beat_resolution_hz", float(est.resolution_hz), "Hz")
            o.val("beat_theory_window_mean_hz", tuple(float(x) for x in chk.theory_hz), "Hz", "EVALUATED", "ground_truth", "per target, mean over the estimate window (compared AFTER the estimate)")
            o.val("beat_difference_bins", tuple(float(x) for x in chk.difference_bins), "1", "EVALUATED", "indicator", chk.note)
            o.val("beat_nearest_target", int(chk.nearest_target), "1", "EVALUATED", "indicator")
        except (ValueError, TypeError) as exc:
            o.val("beat_estimate_status", f"NOT_EVALUATED: {exc}", "1", "NOT_EVALUATED", "indicator")
            o.reason("NOT_EVALUATED", getattr(exc, "parameter", "beat"), str(exc), "ext_if.estimate_beat")
    else:
        o.val("beat_estimate_status", "NOT_EVALUATED: the single-tone ramp beat estimate is defined for sawtooth / triangle waveforms", "1", "NOT_EVALUATED", "indicator")
    return o


def _scenario_for_notes(state: LabState, upto: str):
    """build_scenario(state, upto) for the PB5 indicators of ext_chain (they read the dense factor of the ADC: 1 without an ADC, as the time base)."""
    return build_scenario(state, upto)


def _b7_run_warnings(o: _Out, state: LabState, echoes, r5, p):
    """The warnings of ext_chain.run that belong to the IF stage (PB5-01 / PB5-03 / PB1 / E6), reproduced with the same engine helpers."""
    sc = _scenario_for_notes(state, "B8" if state.adc.enabled else "B7")
    nb = _ec._nominal_ramp_beat(sc, echoes, r5)
    if nb is not None:
        fw = _ec._foh_gain_note(sc, nb)
        if fw is not None:
            o.warn(fw)
    for bk, ob in p.outputs.items():
        if getattr(ob, "output_error_bound_v", None) is None or getattr(ob, "masked", None) is None:
            continue
        ok = ~np.asarray(ob.masked)
        b = float(np.nanmax(np.asarray(ob.output_error_bound_v)[ok])) if np.any(ok) else math.nan
        y = float(np.nanmax(np.abs(np.asarray(ob.output_v)[ok]))) if np.any(ok) else math.nan
        if math.isfinite(b) and math.isfinite(y) and b >= y:
            o.warn(f"branch {bk!r}: the {p.bound_status} output bound (max {b:.4g} V) is NOT smaller than the peak output ({y:.4g} V): it is not informative at this sampling (it scales "
                   "with the sample spacing; refine the grid for a usable bound)")
    if sc.osc_swept_if():
        o.warn("the oscillating swept / stepped row went through the IF chain with the PB1 DERIVED_CONDITIONAL declared inputs (opt-in OscSweptIFSpec): the "
               "numerical error of the input samples is NOT_EVALUATED (E3b) and excluded from the output bound, which is never certified; the output is the "
               "accepted first-order-hold propagation of the E5 samples: the node sequence of a beat sampled at the record rate is attenuated by about "
               "sinc^2(f_b / f_s) and its group delay moves by the aliased image terms (a property of the accepted propagator, reported by the bound, not corrected; "
               "the phase of a recovered displacement is not changed to first order)")
    if _ec._noise_excluded(sc, p, r5):
        o.warn(_ei.NOISE_NOTE_EXCLUDED)
    if getattr(p, "noise_status", "") and str(p.noise_status).startswith("NOT_CERTIFIED"):
        o.warn(str(p.noise_status))


# ====================================================================================================== B8 ADC
def _adc_channel(o: _Out, prefix: str, ch):
    x = (lambda n: f"{prefix}{n}")
    o.arr(x("x_v"), ch.x_v, "V (ideal analog sample at the nominal instant)")
    o.arr(x("codes"), ch.codes, "1 (integer code)")
    o.arr(x("level_v"), ch.level_v, "V")
    o.arr(x("error_v"), ch.error_v, "V (level - ideal sample: TOTAL deviation)")
    o.arr(x("saturated"), ch.saturated, "bool", "indicator")
    o.arr(x("t_actual_s"), ch.t_actual_s, "s", "coordinate")
    o.arr(x("v_sampler_v"), ch.v_sampler_v, "V (after jitter and aperture)")
    o.arr(x("v_input_v"), ch.v_input_v, "V (quantizer input: after gain / offset and dither)")
    if ch.dither_v is not None:
        o.arr(x("dither_v"), ch.dither_v, "V", "realization")
    if ch.delta_s is not None:
        o.arr(x("jitter_s"), ch.delta_s, "s", "realization")
    cfg = ch.config
    o.val(x("step_v"), float(cfg.step_v), "V", note="1 LSB = FS / 2^N")
    o.val(x("full_scale_v"), float(cfg.full_scale_v), "V")
    o.val(x("no_overload_range_v"), tuple(float(v) for v in cfg.no_overload_range_v), "V")
    o.val(x("n_bits"), int(cfg.n_bits), "1", kind="parameter")
    o.val(x("n_saturated"), int(ch.n_saturated), "1", "EVALUATED", "indicator")
    o.val(x("uniform_noise_power_v2"), float(_adc.uniform_noise_power_v2(cfg)), "V^2", "MODEL", "model_prediction",
          "Delta^2 / 12 (uniform, signal-independent error: fails for constant, very small or commensurate inputs and under saturation)")
    o.val(x("full_scale_sine_sqnr_db"), float(_adc.full_scale_sine_sqnr_db(cfg.n_bits)), "dB", "MODEL", "model_prediction", "6.02 N + 1.76 dB for a full-scale sine")
    peak = float(np.max(np.abs(ch.level_v)))
    o.val(x("level_peak_v"), peak, "V", note="peak of the DIGITALIZED levels (what the estimators see)")
    if peak > 0.0:
        cond = "valid only if the input is a sine-like signal that spans many LSB and is not saturated"
        # VAL2 fix sci-VAL2-05: the model SQNR / ENOB are CONDITIONAL on 'not saturated'; with clipped samples the precondition FAILS (probe: 4 bit, 580 clipped samples, model 25.84 dB against
        # a measured 5.57 dB), so the model rows are NOT_EVALUATED with the reason, never a MODEL number
        saturated = int(ch.n_saturated) > 0
        why_sat = f"NOT_EVALUATED: {int(ch.n_saturated)} sample(s) are saturated, the 'not saturated' precondition of the sine-SQNR model fails (see the measured SQNR)"
        if saturated:
            o.val(x("sqnr_sine_model_db"), why_sat, "dB", "NOT_EVALUATED", "model_prediction", cond)
        else:
            o.val(x("sqnr_sine_model_db"), float(_adc.sine_sqnr_db(peak, cfg)), "dB", "MODEL", "model_prediction", cond)
        try:
            ms = _adc.measured_sqnr_db(ch.adc_output)
            o.val(x("sqnr_measured_db"), float(ms), "dB", "EVALUATED", "estimate", "10 log10(mean x^2 / mean e^2) over the record (ESTIMATE; x is the simulation-side ideal sample; the mean of x^2 counts a DC level as signal, so for a DC-dominated record this block row differs from the scope-8 plot row, which counts the AC power only and is NOT_EVALUATED when the quantizer input has no swing)")
            if math.isfinite(ms):
                if saturated:
                    o.val(x("enob_from_measured_sqnr"), why_sat, "1", "NOT_EVALUATED", "model_prediction", "(SQNR - 1.76) / 6.02 is conditional on an unclipped, sine-like input")
                else:
                    o.val(x("enob_from_measured_sqnr"), float(_an.enob_from_sinad_db(ms)), "1", "MODEL", "model_prediction",
                          "(SQNR - 1.76) / 6.02: CONDITIONAL on a sine-like input and on the error being the quantizer's only (a beat tone through impairments is not an ENOB test)")
        except ValueError as exc:
            o.val(x("sqnr_measured_db"), f"NOT_EVALUATED: {exc}", "dB", "NOT_EVALUATED", "estimate")
    o.val(x("active_impairments"), tuple(ch.active), "1", "EVALUATED", "indicator")
    o.val(x("aperture_status"), str(ch.aperture_status), "1", "EVALUATED", "indicator")
    for w in ch.warnings:
        o.warn(w)


def _compute_b8(state: LabState, up: dict, **_) -> _Out:
    o = _Out("B8", state)
    a = state.adc
    b3, b6, b7 = up["B3"], up["B6"], up["B7"]
    if not a.enabled:
        o.status = "NOT_REQUESTED"
        o.notes.append("no ADC: there is no digitalized record, so no DSP route can run (R-DSP-NO-ADC)")
        o.alias("t_dense_s", b3.objects["t_dense"], "s", "coordinate")
        return o
    sc = build_scenario(state, "B8")
    tb = b3.objects["tb"]                                  # the dense grid of B3 ... B7 already carries the guard samples of jitter / aperture (lab_core: they are part of the time base)
    t_dense, t_nom, guard = tb.t_dense_s, tb.t_nominal_s, tb.guard
    branches = b7.objects["branches"]
    masked = np.zeros(t_dense.shape, dtype=bool)
    for y in branches.values():
        masked |= ~np.isfinite(y)
    masked_idx = np.flatnonzero(masked)
    if masked_idx.size:
        if sc.masked_policy == "refuse":
            raise _ec.ExtChainRefusal("masked_policy", f"{masked_idx.size} of {masked.size} analog samples are masked (non-finite: uncertain / out of domain / chain mask); shift t0 off the "
                                                       "segment boundaries or use masked_policy='placeholder_zero' (explicit 0 V placeholder, never an interpolation)")
        branches = {k: np.where(masked, 0.0, v) for k, v in branches.items()}
        o.warn(f"{masked_idx.size} masked analog sample(s) replaced by the EXPLICIT placeholder 0 V (indices in run.masked_indices); the kept DSP window must not contain them")
    _flag_unmasked_out_of_domain(o, b6.objects["r5"], masked)          # G1 fix pass 1 (G-01): a flag only; no sample, mask or status changes
    out, est = _ec._adc_stage(sc, branches, t_dense, guard, t_nom)
    o.call("ext_chain._adc_stage -> adc_nonideal.convert / convert_iq (E7; every impairment off = adc.quantize bit for bit)")
    rec = _ec._record_of(sc, out, t_nom)
    o.call("ext_chain._record_of -> dsp_record.from_adc_output (the digitalized record: the ONLY estimator input)")
    o.objects.update(adc_out=out, record=rec, scenario=sc, branches=branches, masked_indices=_ro(masked_idx), interp_error_estimate_v=est, tb=tb)
    o.alias("t_dense_s", t_dense, "s", "coordinate")
    o.alias("t_nominal_s", t_nom, "s", "coordinate")
    for bk, y in branches.items():
        o.arr(f"analog_{bk.lower()}_v" if bk != "real" else "analog_v", y, "V", "realization" if b6.objects["r5"].noise_contributions else "deterministic_value")
    o.arr("masked_indices", masked_idx, "1 (index)", "indicator")
    if sc.architecture == "real":
        _adc_channel(o, "", out)
    else:
        _adc_channel(o, "i_", out.i)
        _adc_channel(o, "q_", out.q)
        o.val("clock", out.clock, "1", "EVALUATED", "parameter")
    o.arr("record_t_s", rec.t_s, "s", "coordinate")
    o.arr("record_samples", rec.samples, "V (complex I + jQ levels)" if rec.is_iq else "V (levels)")
    o.arr("record_valid", rec.valid, "bool", "indicator")
    st = rec.input_status
    o.val("input_certified", bool(rec.input_certified), "1", "EVALUATED", "indicator", "always False for an E9-style record: no Stage 7 Nyquist / bound / warm-up flags")
    o.val("nyquist_status", str(st.nyquist_status), "1", "NOT_EVALUATED", "indicator")
    o.val("validity_7_3", str(st.validity_7_3), "1", "NOT_EVALUATED", "indicator", str(st.validity_7_3_reason))
    o.val("n_saturated_record", int(st.n_saturated), "1", "EVALUATED", "indicator")
    o.val("record_fs_hz", float(rec.fs), "Hz")
    o.val("record_bin_spacing_hz", float(rec.bin_spacing), "Hz", note="1 / T_obs")
    o.val("masked_policy", sc.masked_policy, "1", "EVALUATED", "parameter", "'placeholder_zero' for the chirp waveforms (explicit 0 V placeholder, never an interpolation), else 'refuse'")
    if est is not None:
        o.val("interp_error_estimate_v", float(est), "V", "MODEL", "estimate", "ESTIMATE (not a bound) of the spline evaluation of the dense analog record at the jittered instants")
        o.warn(_ec.SPLINE_ORDER_NOTE)
    nb = _ec._nominal_ramp_beat(sc, b3.objects["echoes"], b6.objects["r5"])
    if nb is not None:
        o.val("nominal_beat_max_hz", float(nb), "Hz", "MODEL", "model_prediction", "S tau_max + max|f_D| (nominal slope; simulation-side diagnostic, never an estimator input)")
        aw = _ec._alias_warning(sc, nb)
        if aw is not None:
            o.warn(aw)
            o.reason("NOT_EVALUATED", "N-ADC-ALIAS", aw, "ext_chain._alias_warning (PB5-02)")
    elif _ei._wkind(sc.mixer.scene.waveform) == "cw":                 # VAL fix sci-VAL-04: the CW line is the Doppler; its scene-side maximum is known without any estimator
        fd = np.asarray(b6.objects["r5"].doppler_frequency_hz, dtype=float)
        fd = fd[np.isfinite(fd)]
        fdm = float(np.max(np.abs(fd))) if fd.size else 0.0
        o.val("doppler_max_hz", fdm, "Hz", "MODEL", "model_prediction", "max |f_D| = 2 max|v| / lambda of the enabled targets, from the Doppler of the E5 mixer (scene side; simulation-side diagnostic, never an estimator input)")
        aw = cw_alias_warning(fdm, float(rec.fs), int(sc.adc.oversample) if sc.adc is not None else 1, sc.if_spec is not None)
        if aw is not None:
            o.warn(aw)
            o.reason("NOT_EVALUATED", "N-ADC-ALIAS", aw, "lab_chain.cw_alias_warning (same rule as ext_chain._alias_warning, for the CW Doppler line)")
    for w in rec.warnings:
        o.warn(w)
    return o


OOD_UNMASKED = "out_of_domain_unmasked_n"


def _ood_unmasked_text(n: int, n_total: int, where: str) -> str:
    return (f"OUTSIDE THE ENGINE'S DOMAIN (Stage 4.1 out_of_domain_any: far field R >= max(2 d^2 / lambda, 10 lambda) of the declared RX / TX apertures; V4 / V5-FARFIELD of "
            f"scopes 4 / 5): {n} of {n_total} dense analog instants reach the ADC unmasked, because the no-IF route of the engine (ext_chain) masks only non-finite samples. {where} "
            "is NOT a physically valid far-field result: the values are unchanged and shown for study only (not certified).")


def _flag_unmasked_out_of_domain(o: _Out, r5, masked) -> None:
    """G1 fix pass 1 (finding G-01; condition 5 of the researcher's directive): B8 states, as a derived indicator, a warning and a NOT_EVALUATED reason, the number of dense analog
    instants that the ENGINE flags out of domain (ext_mixer E5 `out_of_domain_any`, the Stage 4.1 far-field indicator of the declared apertures) and that no mask removed (on the IF
    path the Stage 6 masks cover them, so the count is 0 there; on the no-IF route ext_chain masks only non-finite samples). Nothing is computed, masked or refused here: the samples,
    the masks, the block status and the engine route are those of the accepted engine (a refusal / masking policy is a researcher decision, build_lab/G1/DECISIONS_PENDING.md). Only
    when the count is > 0 is anything added, so every far-field state is bit-identical to the pre-fix chain."""
    ood = np.asarray(r5.out_of_domain_any, dtype=bool)
    n = int(np.count_nonzero(ood & ~np.asarray(masked, dtype=bool)))     # both on the dense grid t_dense (ext_mixer.simulate(cfg, t_dense)); a shape mismatch raises
    if n == 0:
        return
    txt = _ood_unmasked_text(n, int(ood.size), "The record and every estimate computed from it")
    o.val(OOD_UNMASKED, n, "1 (dense analog instants)", "EVALUATED", "indicator",
          "engine-flagged out-of-domain instants (B6 out_of_domain_any) left unmasked; 0 is never stated as a validity certificate (the quantity is absent when 0)")
    o.warn(txt)
    o.reason("NOT_EVALUATED", "out_of_domain_any", txt, "lab_chain (engine indicator ext_mixer.simulate .out_of_domain_any; G1 fix pass 1, G-01)")


def cw_alias_warning(f_d_max_hz: float, fs_hz: float, oversample: int = 1, has_if_chain: bool = False):
    """The N-ADC-ALIAS warning (or None) for a CW scene: a Doppler line above the ADC Nyquist frequency f_s / 2 folds to |f_D - round(f_D / f_s) f_s| (the same rule and the same words as
    ext_chain._alias_warning, which covers the swept beats only). `f_d_max_hz` is the largest |f_D| of the scene (it is the scene's own value, never an estimate from the record)."""
    fs = float(fs_hz)
    f = float(f_d_max_hz)
    if not f > 0.5 * fs:
        return None
    f_grid = int(oversample) * fs
    fold = abs(f - round(f / fs) * fs)
    base = f"scene-side max|f_D| = 2 max|v| / lambda = {f:.6g} Hz > f_s / 2 = {0.5 * fs:.6g} Hz"
    if f > 0.5 * f_grid:
        where = (f"the E5 samples are on the grid f_grid = oversample x f_s = {f_grid:.6g} Hz" + (" (oversample = 1: an IF chain, if any, acts AFTER the sampling and cannot anti-alias)" if oversample == 1 else "")
                 + ": the Doppler line is aliased in the samples themselves and no chain can undo it")
    elif has_if_chain:
        where = (f"the IF chain acts on the dense grid (oversample {int(oversample)}); the record is free of the alias only if the chain attenuates the Doppler line enough before the decimation "
                 "(that attenuation is NOT_EVALUATED here)")
    else:
        where = "there is no IF chain: the decimation to the nominal instants folds the line"
    return (f"ALIASING (N-ADC-ALIAS, NOT_EVALUATED indicator): {base}; {where}; an unfiltered line folds to |f| = {fold:.6g} Hz (wrong velocity, no other flag in the record)")


# ====================================================================================================== B9 digital processing
@contextmanager
def _no_truth():
    """Runtime guard of the ESTIMATOR RULE: while an estimator runs, motion_scene.ground_truth refuses (it is never called by a DSP route; a call would be a leak)."""
    orig = _ms.ground_truth

    def _refused(*a, **k):
        raise _ec.ExtChainRefusal("source", "ground truth requested while an estimator is running: estimators consume the digitalized record only (SampledRecord)")

    _ms.ground_truth = _refused
    try:
        yield
    finally:
        _ms.ground_truth = orig


_SKIP_FIELDS = frozenset({"record", "config", "plan", "step_vector", "provenance", "units", "kinds", "conventions", "label", "scope", "validity_note", "role", "input_status", "tone",
                          "window", "weights", "exclusions", "cola", "profiles", "matrix", "rdmap", "selection", "indicators", "conditions", "noise", "unwrap", "crb", "uncertainty",
                          "fit", "spectrum", "dynamic_range", "ambiguity", "separability", "detection", "peaks", "alternatives", "harmonics", "reasons_not_certified", "warnings"})
_MAX_COLLECT = 6_000_000


def _collect(o: _Out, prefix: str, obj, depth: int = 0):
    """Collect the numeric arrays and scalar fields of an engine RESULT object (a dataclass / plain object) as arrays and derived quantities named `prefix.field` (units from the
    fmcwsim name suffix). Nested result objects are collected one level down by `_collect_nested`; configuration / provenance objects are skipped."""
    items = vars(obj) if hasattr(obj, "__dict__") else {}
    for name, v in items.items():
        if name.startswith("_") or name in _SKIP_FIELDS:
            continue
        key = f"{prefix}.{name}"
        if isinstance(v, np.ndarray):
            if v.size == 0 or v.size > _MAX_COLLECT or v.dtype.kind not in "biufc" or any(v is a for a in o.arrays.values()):
                continue
            o.arr(key, v, suffix_unit(name), "indicator" if v.dtype.kind == "b" else "estimate")
        elif isinstance(v, (bool, np.bool_)):
            o.val(key, bool(v), "1", "EVALUATED", "indicator")
        elif isinstance(v, (int, float, np.integer, np.floating)):
            o.val(key, float(v) if isinstance(v, (float, np.floating)) else int(v), suffix_unit(name), "EVALUATED", "estimate")
        elif isinstance(v, complex):
            o.val(key, v, suffix_unit(name), "EVALUATED", "estimate")
        elif isinstance(v, str):
            o.val(key, v, "1", "EVALUATED", "indicator")


def _collect_nested(o: _Out, prefix: str, res: dict):
    """Result dictionary of one DSP step -> arrays / derived (one level of nesting for the objects that carry the estimates)."""
    for k, v in res.items():
        if hasattr(v, "__dict__") and not isinstance(v, (np.ndarray, str)):
            _collect(o, f"{prefix}.{k}", v)
            for sub in ("indicators", "tone", "dynamic_range", "ambiguity", "uncertainty", "fit"):
                sv = getattr(v, sub, None)
                if sv is not None and hasattr(sv, "__dict__"):
                    _collect(o, f"{prefix}.{k}.{sub}", sv)
            for w in getattr(v, "warnings", ()) or ():
                o.warn(str(w))
        elif isinstance(v, (tuple, list)) and v and hasattr(v[0], "__dict__"):
            names = [n for n, x in vars(v[0]).items() if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)]
            for n in names:
                o.arr(f"{prefix}.{k}.{n}", np.array([float(getattr(it, n)) for it in v]), suffix_unit(n), "estimate")


def _extract_step(o: _Out, name: str, dout, state: LabState):
    """Curated arrays of a DSP step on top of the generic collection: the matrices, maps and profiles that the scope plots."""
    res = dict(dout.results)
    st8 = res.get("stage8")
    if st8 is not None:
        mx, pr, rd = st8.matrix, st8.profiles, st8.rdmap
        o.arr(f"{name}.slowtime_matrix", mx.data, "V (fast time x slow time)", "representation")
        o.arr(f"{name}.slowtime_first_sample_s", mx.t_first_sample_s, "s", "coordinate")
        o.arr(f"{name}.profile_range_m", pr.range_m, "m", "coordinate")
        o.arr(f"{name}.profile_freq_hz", pr.freq_hz, "Hz", "coordinate")
        o.arr(f"{name}.profile_magnitude_v", np.abs(pr.values), "V (per-chirp range spectrum)", "estimate")
        o.arr(f"{name}.map_range_m", rd.range_m, "m", "coordinate")
        o.arr(f"{name}.map_velocity_mps", rd.velocity_mps, "m/s", "coordinate")
        o.arr(f"{name}.map_doppler_hz", rd.doppler_hz, "Hz", "coordinate")
        o.arr(f"{name}.map_magnitude_v", np.abs(rd.values), "V", "estimate")
        o.arr(f"{name}.map_valid", rd.valid, "bool", "indicator")
        for k in ("range_resolution_m", "velocity_resolution_mps", "doppler_resolution_hz"):
            o.val(f"{name}.{k}", float(getattr(rd, k)), suffix_unit(k), "EVALUATED", "deterministic_value")
        o.val(f"{name}.n_chirps", int(rd.n_chirps), "1")
        o.val(f"{name}.n_fast", int(rd.n_fast), "1")
        o.val(f"{name}.input_certified", bool(st8.input_certified), "1", "EVALUATED", "indicator")
        if st8.peaks:
            for fld in ("range_m", "velocity_mps", "doppler_hz", "amplitude_v"):
                o.arr(f"{name}.peak_{fld}", np.array([float(getattr(p, fld)) for p in st8.peaks]), suffix_unit(fld), "estimate")
        o.val(f"{name}.dynamic_range_indicator_db", rd.dynamic_range.indicator_db if rd.dynamic_range.indicator_db is not None else float("nan"), "dB", "MODEL", "model_prediction",
              rd.dynamic_range.note)
        o.val(f"{name}.doppler_ambiguity_interval_mps", float(rd.ambiguity.ambiguity_interval_mps), "m/s")
        for w in st8.warnings:
            o.warn(w)
    rt = res.get("range_time_map")
    if rt is not None:
        o.arr(f"{name}.map_magnitude_v", np.abs(rt.values), "V", "estimate")
        o.arr(f"{name}.map_range_m", rt.range_m, "m", "coordinate")
        o.arr(f"{name}.map_time_s", rt.time_s, "s", "coordinate")
        o.arr(f"{name}.map_range_valid", rt.range_valid, "bool", "indicator")
        o.arr(f"{name}.slowtime_matrix", rt.matrix.data, "V (fast time x slow time)", "representation")
        o.arr(f"{name}.profile_magnitude_v", np.abs(rt.profiles.values), "V (per-chirp range spectrum)", "estimate")
        o.arr(f"{name}.profile_freq_hz", rt.profiles.freq_hz, "Hz", "coordinate")
        o.val(f"{name}.range_resolution_m", float(rt.range_resolution_m), "m")
    pk = res.get("range_peak_track")
    if pk is not None:
        o.arr(f"{name}.track_range_m", pk.range_m, "m", "estimate")
        o.arr(f"{name}.track_time_s", pk.time_s, "s", "coordinate")
        o.arr(f"{name}.track_amplitude_v", pk.amplitude_v, "V", "estimate")
    sb = res.get("sidebands")
    if sb is not None:
        o.arr(f"{name}.orders", sb.orders, "1 (harmonic order)", "coordinate")
        o.arr(f"{name}.line_magnitude_v", sb.line_magnitude_v, "V", "estimate")
    sp = res.get("spectrum")
    if sp is not None and hasattr(sp, "freq_hz"):
        o.arr(f"{name}.motion_spectrum_freq_hz", sp.freq_hz, "Hz", "coordinate")
        o.arr(f"{name}.motion_spectrum_amplitude_m", sp.amplitude_m, "m", "estimate")
        o.val(f"{name}.motion_spectrum_peak_hz", float(sp.peak_hz), "Hz", "EVALUATED", "estimate")
        o.val(f"{name}.motion_spectrum_peak_amplitude_m", float(sp.peak_amplitude_m), "m", "EVALUATED", "estimate")
        o.val(f"{name}.motion_spectrum_resolution_hz", float(sp.resolution_hz), "Hz")
    fit = res.get("fit")
    if fit is not None:
        for k in ("f_hz", "amplitude_m", "phase_rad", "periods", "residual_rms_m", "peak_speed_mps"):
            if hasattr(fit, k):
                o.val(f"{name}.fit_{k}", float(getattr(fit, k)), suffix_unit(k) if k != "f_hz" else "Hz", "EVALUATED", "estimate")
        o.val(f"{name}.fit_status", str(fit.status), "1", "EVALUATED", "indicator")
        if getattr(fit, "residual_m", None) is not None:
            o.arr(f"{name}.fit_residual_m", fit.residual_m, "m", "estimate")
    un = res.get("uncertainty")
    if un is not None:
        for k in ("crb_std_f_hz", "crb_std_amplitude_m", "crb_std_phase_rad", "frequency_resolution_hz"):
            if hasattr(un, k):
                o.val(f"{name}.{k}", float(getattr(un, k)), suffix_unit(k), "MODEL", "model_prediction", "CRB-type value of the estimator (MODEL), never a bound")
    rg = res.get("ridge")
    if rg is not None:
        o.arr(f"{name}.ridge_time_s", rg.time_s, "s", "coordinate")
        o.arr(f"{name}.ridge_freq_hz", rg.freq_hz, "Hz", "estimate")
        o.arr(f"{name}.ridge_amplitude_v", rg.amplitude_v, "V", "estimate")
        o.arr(f"{name}.ridge_quasi_stationarity", rg.quasi_stationarity, "1", "indicator")
    pf = res.get("profile")
    if pf is not None:
        o.arr(f"{name}.sfcw_range_m", pf.range_axis_m, "m", "coordinate")
        o.arr(f"{name}.sfcw_profile_magnitude_v", np.abs(pf.profile), "V", "estimate")
        o.val(f"{name}.sfcw_resolution_cell_m", float(pf.resolution_cell_m), "m")
        o.val(f"{name}.sfcw_unambiguous_range_m", float(pf.unambiguous_range_m), "m")
    pks = res.get("peaks")
    if isinstance(pks, (tuple, list)) and pks and hasattr(pks[0], "range_m"):
        o.arr(f"{name}.sfcw_peak_range_m", np.array([float(p.range_m) for p in pks]), "m", "estimate")
        o.arr(f"{name}.sfcw_peak_amplitude_v", np.array([float(p.amplitude_v) for p in pks]), "V", "estimate")
    ident = res.get("identifiability")
    if ident is not None:
        _collect(o, f"{name}.identifiability", ident)
    sd = res.get("sfcw_displacement")
    if sd is not None and hasattr(sd, "displacement_m"):
        o.arr(f"{name}.displacement_t_s", sd.t_s, "s", "coordinate")
        o.arr(f"{name}.displacement_m", sd.displacement_m, "m", "estimate")
    dsp = res.get("displacement")
    if dsp is not None:
        o.arr(f"{name}.displacement_t_s", dsp.t_s, "s", "coordinate")
        o.arr(f"{name}.displacement_m", dsp.displacement_m, "m", "estimate")
        o.arr(f"{name}.phase_unwrapped_rad", dsp.phase_unwrapped_rad, "rad", "estimate")
        o.arr(f"{name}.magnitude_v", dsp.magnitude_v, "V", "estimate")
    osc = res.get("oscillation")
    if osc is not None:
        _collect(o, f"{name}.oscillation", osc)
        for sub in ("fit", "spectrum", "uncertainty"):
            sv = getattr(osc, sub, None)
            if sv is not None and hasattr(sv, "__dict__"):
                _collect(o, f"{name}.oscillation.{sub}", sv)
                if sub == "spectrum" and hasattr(sv, "freq_hz"):
                    o.arr(f"{name}.motion_spectrum_freq_hz", sv.freq_hz, "Hz", "coordinate")
                    o.arr(f"{name}.motion_spectrum_amplitude_m", sv.amplitude_m, "m", "estimate")
                if sub == "fit":
                    for k in ("f_hz", "amplitude_m", "phase_rad"):
                        if hasattr(sv, k):
                            o.val(f"{name}.fit_{k}", float(getattr(sv, k)), "Hz" if k == "f_hz" else suffix_unit(k), "EVALUATED", "estimate")
    _collect_nested(o, name, res)          # generic collection LAST: arrays already stored under a curated name (same object) are skipped
    _review_oscillation_fit(o, name, res, state)
    _review_sidebands(o, name, res, state)


def record_spectrum(rec, window: str = "hann", n_fft=None) -> dict:
    """The amplitude spectrum of the digitalized record (dsp_spectrum.amplitude_spectrum on the record samples; I/Q two-sided, real one-sided): {freq_hz, amplitude_v, resolution_hz,
    grid_spacing_hz, n_fft, window}. `n_fft` None or below the record length = the record length (truncation is refused by the engine). Zero padding never improves the resolution."""
    n = int(rec.samples.size)
    w = _dwin.make_window(window, n)
    nf = None if (n_fft is None or int(n_fft) < n) else int(n_fft)
    sp = _dsp_sp.amplitude_spectrum(rec.samples, rec.fs, w, n_fft=nf, onesided=not rec.is_iq, shifted=True)
    return {"freq_hz": _share(np.asarray(sp.freq_hz)), "amplitude_v": _share(np.abs(np.asarray(sp.complex_values if sp.complex_values is not None else sp.values))),
            "resolution_hz": float(sp.resolution_hz), "grid_spacing_hz": float(sp.grid_spacing_hz), "n_fft": int(sp.n_fft), "window": window}


def stft_view(rec, segment_length: int, hop: int, window: str = "hann", n_fft=None):
    """The short-time spectrum of the digitalized record (dsp_tf.stft): returns the engine's STFTResult (values, freq_hz, time_s, resolution_hz ...). Consumes the record only."""
    return _tf.stft(rec, segment_length=int(segment_length), hop=int(hop), window=window, n_fft=n_fft)


def cfar_view(b9: BlockOut, step: str, n_train, n_guard, pfa: float, edge: str = "not_evaluated", sum_rtol=None):
    """CA-CFAR (dsp_detect.ca_cfar_map, E8 / Stage 8.11) on the range-Doppler map of a B9 result: `step` names the range_doppler step. Returns the engine's MapDetection. The map
    comes from the digitalized record; the declared noise-only region is NOT supplied, so the design P_fa is NOT_EVALUATED (stated by the engine). Clutter stays DEFERRED."""
    dsp = b9.objects.get("dsp", {})
    if step not in dsp or "stage8" not in dsp[step].results:
        raise _refuse("step", f"B9 has no range_doppler step {step!r}; steps: {sorted(dsp)}")
    rd = dsp[step].results["stage8"].rdmap
    kw = {} if sum_rtol is None else {"sum_rtol": sum_rtol}
    try:
        return _dd.ca_cfar_map(rd, n_train=n_train, n_guard=n_guard, pfa=pfa, edge=edge, **kw)
    except (ValueError, TypeError) as exc:
        raise _engine_refusal(exc, "B9", "cfar") from exc


def _compute_b9(state: LabState, up: dict, **_) -> _Out:
    o = _Out("B9", state)
    d = state.dsp
    b4, b6, b7, b8 = up["B4"], up["B6"], up["B7"], up["B8"]
    if not state.adc.enabled:
        o.status = "NOT_REQUESTED"
        o.notes.append("no ADC: nothing is digitalized, so there is no estimator input")
        return o
    rec = b8.objects["record"]
    sc = build_scenario(state, "B9")
    o.objects["scenario"] = sc
    o.alias("record_t_s", b8.arrays["record_t_s"], "s", "coordinate")
    o.alias("record_samples", b8.arrays["record_samples"], "V (complex I + jQ levels)" if rec.is_iq else "V (levels)")
    try:
        spec = record_spectrum(rec, d.window if d.route != "none" else "hann", d.n_fft)
        o.call("dsp_spectrum.amplitude_spectrum (the digitalized record)")
        o.arr("record_spectrum_freq_hz", spec["freq_hz"], "Hz", "coordinate")
        o.arr("record_spectrum_amplitude_v", spec["amplitude_v"], "V", "estimate")
        o.val("record_spectrum_resolution_hz", spec["resolution_hz"], "Hz", note="1 / T_obs; zero padding never improves it")
        o.val("record_spectrum_n_fft", spec["n_fft"], "1")
    except (ValueError, TypeError) as exc:
        o.reason("NOT_EVALUATED", getattr(exc, "parameter", "record_spectrum"), str(exc), "dsp_spectrum.amplitude_spectrum")
    outs = {}
    primary_failed = False
    with _no_truth():
        for k, step in enumerate(sc.dsp):
            try:
                outs[step.name] = _ec.apply_dsp(rec, step)
                o.call(f"ext_chain.apply_dsp(route={step.route!r}, step={step.name!r}) on the SampledRecord")
            except (ValueError, TypeError) as exc:
                par = getattr(exc, "parameter", None) or "dsp"
                o.reason("REFUSED", par, f"step {step.name!r} ({step.route}): {L.clean_message(exc)}", "engine: " + type(exc).__name__)
                if k == 0:
                    primary_failed = True
    o.objects["dsp"] = MappingProxyType(dict(outs))
    for name, dout in outs.items():
        _extract_step(o, name, dout, state)
        for w in dout.warnings:
            o.warn(w)
        o.val(f"{name}.route", dout.route, "1", "EVALUATED", "parameter")
        o.val(f"{name}.input_certified", bool(dout.input_certified), "1", "EVALUATED", "indicator", "never certified")
    if state.if_chain.enabled and state.if_chain.hpf_enabled:
        for s in sc.dsp:
            if s.route in ("cw_displacement", "cw_sidebands"):
                o.warn(f"step {s.name!r} ({s.route}) runs behind an AC-coupled chain (H(0) = 0): the static line is removed and the line amplitudes / phases carry the chain response; "
                       "cw_sidebands is the DC-immune route; a displacement behind the chain (dc='fit') is NOT validated")
    for w in rec.warnings:
        o.warn(w)
    if OOD_UNMASKED in b8.derived:                                           # G1 fix pass 1 (G-01): the estimates inherit the B8 flag (nothing recomputed, nothing refused)
        n_ood = int(b8.derived[OOD_UNMASKED].value)
        txt = _ood_unmasked_text(n_ood, int(np.asarray(b6.objects["r5"].out_of_domain_any).size), "Every estimate of this block (computed from that record)")
        o.val(OOD_UNMASKED, n_ood, "1 (dense analog instants)", "EVALUATED", "indicator", "inherited from B8 (the record the estimators consumed)")
        o.warn(txt)
        o.reason("NOT_EVALUATED", "out_of_domain_any", txt, "lab_chain (B8 indicator; G1 fix pass 1, G-01)")
    # the truth of the scene, attached AFTER the estimates (the objects are the arrays of B4: nothing is recomputed, nothing was visible to an estimator)
    for k, v in b4.truth.items():
        o.truth[k] = v
        o.truth_units[k] = b4.truth_units[k]
    o.val("route", d.route, "1", "EVALUATED", "parameter")
    o.val("n_steps", len(sc.dsp), "1")
    o.val("estimator_input", "dsp_record.SampledRecord from the ADC output (levels): nothing else", "1", "EVALUATED", "indicator")
    if primary_failed:
        o.status = "REFUSED"
    return o


# ====================================================================================================== the runner
_COMPUTE = MappingProxyType({"B1": _compute_b1, "B2": _compute_b2, "B3": _compute_b3, "B4": _compute_b4, "B5": _compute_b5, "B6": _compute_b6, "B7": _compute_b7,
                             "B8": _compute_b8, "B9": _compute_b9})


def formulation_of(state: LabState) -> str:
    """Which formulation a BlockOut holds (stated in every BlockOut)."""
    if state.scale == "scaled_educational":
        return ("EDUCATIONALLY SCALED scene (c = %.6g m/s, kHz carrier): the accepted E5 difference-channel formulation on a slow grid; RF-rate sampling is possible here because the carrier "
                "is in the kHz range (the sum component, an IF chain on a stepped carrier)" % state.propagation.c_mps)
    return ("LAB-CLASS example scene: the accepted repetition-local DIFFERENCE-CHANNEL formulation (E5, Stage 3.3): the 2 GHz-class carrier is never sampled; beats / settled dwell values live "
            "on a slow grid (f_s = %.6g Hz)" % state.record.fs_hz)


def standard_upstream_description(state: LabState) -> dict:
    """The CANONICAL standard upstream blocks used by an ISOLATED study of the scale of `state`: {block: one-line description} of lab_core.default_state(scale)."""
    c = L.default_state(state.scale)
    g, t, rx, m, f, a = c.generator, c.tx, c.rx, c.mixer, c.if_chain, c.adc
    return {"B1": f"{g.kind}, f0 = {g.f0_hz:.6g} Hz, B = {g.bandwidth_hz:.6g} Hz, Tc = {g.chirp_s:.6g} s, phase model {g.phase_model!r}",
            "B2": f"TX gain {t.gain_db:.6g} dB, phase {t.phase_rad:.6g} rad, A_in {t.a_in_v:.6g} V, antenna {t.antenna_directivity_dbi:.6g} dBi x eta {t.antenna_efficiency:.6g}, pattern {t.pattern!r}",
            "B3": f"free space, c = {c.propagation.c_mps:.6g} m/s, exact retarded-time delay, no clutter",
            "B4": "the USER's target list (shared scene)",
            "B5": f"RX antenna {rx.gain_dbi:.6g} dBi, LNA {rx.lna_gain_db:.6g} dB, cable {rx.cable_loss_db:.6g} dB, phase stage {rx.phase_stage_rad:.6g} rad, noise budget {'on' if rx.noise_enabled else 'off'}",
            "B6": f"{m.architecture} mixer ({m.model}), difference output, no seeded noise",
            "B7": "no IF chain" if not f.enabled else f"IF chain {f.lpf_family} order {f.lpf_order}, fc {f.lpf_fc_hz:.6g} Hz",
            "B8": f"{a.n_bits}-bit ADC, V_ref {a.v_ref_v:.6g} V {a.input_range}, no impairments" if a.enabled else "no ADC",
            "B9": f"route {c.dsp.route!r}",
            "time base": f"f_s = {c.record.fs_hz:.6g} Hz (the user's time base is kept)"}


@_engine_input
def truth_of(state: LabState) -> TruthOut:
    """The GROUND TRUTH of the shared scene on the nominal grid (a separate object; E3b ground_truth of the scene definition). EVALUATION ONLY."""
    scene, _ = build_scene(state, rx_factors=False)
    t_nom = time_base(state).t_nominal_s
    gt = _ms.ground_truth(scene, t_nom)
    return TruthOut(_share(t_nom), gt.position_m, gt.displacement_m, gt.radial_velocity_mps, gt.doppler_hz, gt.delay_s, tuple(t.id for t in state.targets.enabled))


def _refused_out(state: LabState, block: str, status: str, reasons, cost_cls: str, formulation: str, elapsed: float = 0.0, warnings=()) -> BlockOut:
    o = _Out(block, state)
    o.status = status
    o.reasons = list(reasons)
    o.warnings = list(warnings)
    return o.freeze(L.BLOCK_TITLES[block], formulation, elapsed, cost_cls)


def _finding_reasons(report, block: str) -> list:
    out = []
    for f in report.blocks[block].findings:
        if f.status == "SUPPORTED" and f.informational:
            continue
        out.append(Reason(f.status, f.parameter or f.id, f"{f.id}: {f.summary}" + (f" -- {f.reason}" if f.reason else ""), f"lab_core.validate ({f.source})"))
    return out


_MIXER_GROUP_END = BLOCKS.index("B6")                      # B3 ... B6 each re-evaluate the E3b echoes (the cumulative model charges them once, at the group level)


def dsp_window_samples(state: LabState) -> int:
    """Number of samples the DSP step receives: the nominal instants t0 + k / fs of the record that fall in the declared estimator window [record_start_s, record_stop_s)
    (ext_chain `record_window_s`, applied by `build_dsp_steps` to every step), or the whole record when no window is declared."""
    d, rec = state.dsp, state.record
    n = int(rec.n_samples)
    if d.record_start_s is None or d.record_stop_s is None:
        return n
    fs, t0 = float(rec.fs_hz), float(rec.t0_s)
    tol = 1.0e-9                                                     # the engine's tolerance 1e-9 / fs seconds, in sample units
    i0 = max(0, math.ceil((float(d.record_start_s) - t0) * fs - tol))
    i1 = min(n, math.ceil((float(d.record_stop_s) - t0) * fs - tol))
    return max(1, i1 - i0)


def gate_cost(block: str, state: LabState, base: str | None = None) -> tuple:
    """(class, seconds): the cost of the recomputation THE RUN BUTTON GATES, not the from-scratch cost of the block (sci-A0c-R2-02, -03). `base` is the last block of the contiguous
    CACHED prefix of the chain for this state (None: nothing from B3 on is cached: the from-scratch estimate). The estimate is the lab_core model (EMPIRICAL, this machine) with two
    corrections that add no constant: (i) the DSP part of B9 is the lab_core DSP model evaluated at the number of samples the estimator really receives (`dsp_window_samples`: the
    declared estimator window), not at the whole record; (ii) with the upstream cached up to `base` = B6 or later only the blocks after it are recomputed, so the cumulative estimate
    of `block` minus that of `base` is charged; with `base` before B6 the blocks B3 ... B6 re-evaluate the E3b echoes and the whole cumulative estimate applies (conservative: never
    discounted). An RF-rate noise realization (B6 ... B9) is class 'run' whenever B6 itself has to be recomputed (the lab_core rule, declared and not measured)."""
    if block not in BLOCKS:
        raise _refuse("block", f"unknown block {block!r}")
    if base is not None and base not in BLOCKS:
        raise _refuse("base", f"unknown block {base!r}")
    ib = BLOCKS.index(block)
    ibase = -1 if base is None else BLOCKS.index(base)
    if ibase >= ib:
        return "auto", 0.0                                           # nothing to recompute for this block (it is cached)
    cs = L.canonical_state(state, block)
    est = float(L.cost_estimate_s(block, state))
    if block == "B9" and cs.dsp.route != "none":
        n_eff = dsp_window_samples(cs)
        if n_eff != cs.record.n_samples:                              # same lab_core DSP model, at the samples the estimator receives
            win = dataclasses.replace(cs, record=dataclasses.replace(cs.record, n_samples=n_eff))
            est = max(0.0, est - float(L.dsp_cost_estimate_s(cs)) + float(L.dsp_cost_estimate_s(win)))
    if ibase < _MIXER_GROUP_END:                                     # B6 (and the echoes under it) is recomputed: the from-scratch rule, including the RF-rate noise rule
        rf = ib >= _MIXER_GROUP_END and cs.mixer.noise_mode == "rf"
        return ("run" if rf or est > L.AUTO_BUDGET_S else "auto"), est
    est = max(0.0, est - float(L.cost_estimate_s(base, state)))     # B6 (or later) is cached: the RF-rate realization, if any, already exists
    return ("auto" if est <= L.AUTO_BUDGET_S else "run"), est


class ChainRunner:
    """Computes ONLY the stale blocks of a LabState through the fmcwsim functions that `ext_chain.run` calls and caches them in a `lab_core.ResultCache` (shared with a LabStore when
    one is passed). `run(state, upto, explicit, blocks, cache)` -> ChainRun. integrated: B1 ... upto with every upstream block the user's; isolated: each requested block on the
    canonical standard upstream (documented in `BlockOut.standard_upstream`). A block of cost class 'run' needs `explicit=True` (the Run button); otherwise it is reported as
    'NEEDS_RUN' and nothing obsolete is shown as current. Every engine refusal is a REFUSED BlockOut with the engine's named parameter (raise_on_refusal=True raises it as a
    LabRefusal instead); a block downstream of a refused / not-computed one is NOT_EVALUATED. Deterministic; no clock except the measured `elapsed_s`."""

    def __init__(self, cache=None):
        self.cache = cache if cache is not None else L.ResultCache()
        self._iso = L.ResultCache(max_per_block=2)
        self._truth = {}
        self.last_computed = ()

    # ---- the integrated pipeline on one state (used by both modes)
    def _chain(self, state: LabState, last: str, cache, explicit: bool, report, raise_on_refusal: bool):
        outs, computed, reused, needs = {}, [], [], []
        form = formulation_of(state)
        ev = L.engine_view(state)                         # B1a (RV-AUD-01): the block computations see the ACTIVE fields only (the fields the cache key, the block hash, describes)
        blocked = None                                   # (block, status) of the first upstream block that cannot feed the next
        base, prefix = None, True                        # base: last block of the contiguous cached prefix (the gate charges only what is stale: sci-A0c-R2-02)
        for B in BLOCKS[:BLOCKS.index(last) + 1]:
            cc = L.cost_class(B, state)                  # the declared from-scratch class of the block (BlockOut.cost_class)
            e = cache.get(B, state)
            if e is not None:
                outs[B] = e.result
                reused.append(B)
                if prefix:
                    base = B
                if e.result.status in ("REFUSED", "NEEDS_RUN"):
                    blocked = blocked or (B, e.result.status)
                continue
            prefix = False
            bs = report.blocks[B]
            if blocked is not None:
                st = "NEEDS_RUN" if blocked[1] == "NEEDS_RUN" else "NOT_EVALUATED"
                why = (f"upstream block {blocked[0]} " + ("has not been run (cost class 'run': press Run)" if st == "NEEDS_RUN" else f"is {blocked[1]}"))
                out = _refused_out(state, B, st, [Reason(st, None, why, "lab_chain")] + _finding_reasons(report, B)[:0], cc, form)
                outs[B] = out
                if st == "NEEDS_RUN":
                    needs.append(B)
                else:
                    cache.put(B, state, out, cost_class=cc)
                continue
            if not bs.runnable:
                rs = [Reason("REFUSED", f.parameter, f"{f.id}: {f.summary} -- {f.reason}", f"lab_core.validate ({f.source})") for f in bs.findings if f.status == "REFUSED"]
                out = _refused_out(state, B, "REFUSED", rs, cc, form)
                outs[B] = out
                cache.put(B, state, out, cost_class=cc)
                blocked = (B, "REFUSED")
                if raise_on_refusal:
                    raise _refuse(str(rs[0].parameter) if rs else "block", f"{B}: {rs[0].text if rs else 'REFUSED'}")
                continue
            gate, need_s = gate_cost(B, state, base)
            if gate == "run" and not explicit:
                scope = "from scratch" if base is None or BLOCKS.index(base) < _MIXER_GROUP_END else f"recomputation after the cached {base}"
                out = _refused_out(state, B, "NEEDS_RUN", [Reason("NOT_EVALUATED", None, f"cost class 'run' (model estimate {need_s:.2f} s, {scope}, > {L.AUTO_BUDGET_S} s; EMPIRICAL model of lab_core, "
                                                                  "this machine, may over-estimate): press Run", "lab_core.cost_class")], cc, form)
                outs[B] = out
                needs.append(B)
                blocked = (B, "NEEDS_RUN")
                continue
            t0 = time.perf_counter()
            try:
                o = _COMPUTE[B](ev, up=outs)
            except (ValueError, TypeError, ArithmeticError) as exc:
                if raise_on_refusal:
                    raise (exc if isinstance(exc, LabRefusal) else _engine_refusal(exc, B, lab_field_of(B, exc))) from exc
                par = lab_field_of(B, exc)                # B1a: a refusal names the lab field (never the exception class: the class stays in the reason's source)
                out = _refused_out(state, B, "REFUSED", [Reason("REFUSED", par, L.clean_message(exc, par), "engine: " + type(exc).__name__)], cc, form, time.perf_counter() - t0)
                outs[B] = out
                cache.put(B, state, out, cost_class=cc)
                blocked = (B, "REFUSED")
                computed.append(B)
                continue
            for f in _finding_reasons(report, B):
                o.reasons.append(f)
                if f.status in ("NOT_EVALUATED",):
                    pass
            for f in bs.findings:
                if f.expected_run:
                    o.warn(f"{f.id}: a run is EXPECTED to be REFUSED by {f.expected_run} ({f.summary})")
            elapsed = time.perf_counter() - t0
            out = o.freeze(L.BLOCK_TITLES[B], form, elapsed, cc)
            outs[B] = out
            cache.put(B, state, out, cost_class=cc, meta={"elapsed_s": elapsed})
            computed.append(B)
            if out.status == "REFUSED":
                blocked = (B, "REFUSED")
        return outs, tuple(computed), tuple(reused), tuple(needs)

    def run(self, state: LabState, upto: str = "B9", *, explicit: bool = False, blocks=None, cache=None, raise_on_refusal: bool = False, with_truth: bool = True) -> ChainRun:
        """See the class docstring. `blocks`: the blocks to return (default B1 ... upto); `cache`: a lab_core.ResultCache (default the runner's own, e.g. LabStore.cache)."""
        if not isinstance(state, LabState):
            raise _refuse("state", "must be a LabState")
        if upto not in BLOCKS:
            raise _refuse("upto", f"must be one of {BLOCKS}, got {upto!r}")
        want = tuple(BLOCKS[:BLOCKS.index(upto) + 1]) if blocks is None else tuple(blocks)
        for b in want:
            if b not in BLOCKS:
                raise _refuse("blocks", f"unknown block {b!r}")
        cache = self.cache if cache is None else cache
        report = L.validate(state)
        computed, reused, needs = [], [], []
        result = {}
        if state.mode == "integrated":
            last = max(want, key=BLOCKS.index)
            outs, computed, reused, needs = self._chain(state, last, cache, explicit, report, raise_on_refusal)
            result = {b: outs[b] for b in want}
            computed, reused, needs = list(computed), list(reused), list(needs)
        else:
            up = standard_upstream_description(state)
            for b in want:
                e = cache.get(b, state)
                if e is not None:
                    result[b] = e.result
                    reused.append(b)
                    continue
                cs = L.canonical_state(state, b).with_mode("integrated")
                outs, comp, _, nd = self._chain(cs, b, self._iso, explicit, L.validate(cs), raise_on_refusal)
                o_int = outs[b]
                cc = L.cost_class(b, state)
                out = dataclasses.replace(o_int, mode="isolated", state_hash=L.block_hash(state, b), cost_class=cc,
                                          standard_upstream=ISOLATED_UPSTREAM_NOTE + " | " + "; ".join(f"{k}: {v}" for k, v in up.items() if k != b))
                result[b] = out
                if out.status == "NEEDS_RUN":
                    needs.append(b)
                else:
                    cache.put(b, state, out, cost_class=cc, meta={"elapsed_s": out.elapsed_s})
                    if comp:
                        computed.append(b)
        self.last_computed = tuple(computed)
        truth = None
        if with_truth:
            # the truth is that of the scene the BLOCKS ran on: in isolated mode the canonical upstream of B4 (the same scene as the isolated B4 `BlockOut.truth`: its generator /
            # c / delay model are the canonical ones, the target list and the time base the user's); in integrated mode the state itself
            tstate = L.canonical_state(state, "B4")
            key = L.block_hash(tstate, "B4")
            if key not in self._truth:
                try:
                    self._truth = {key: truth_of(tstate)}
                except (ValueError, TypeError):                      # a scene the engine refuses (a target reaching the radar ...): the blocks say so, the run does not raise
                    self._truth = {key: None}
            truth = self._truth[key]
        return ChainRun(state, state.mode, upto, MappingProxyType(result), report, tuple(computed), tuple(reused), tuple(needs), truth)

    def block(self, state: LabState, block: str, *, explicit: bool = False, cache=None) -> BlockOut:
        """One block (its upstream is computed / reused as the mode requires)."""
        return self.run(state, block, explicit=explicit, blocks=(block,), cache=cache, with_truth=False).blocks[block]

    def gate(self, state: LabState, block: str, cache=None) -> tuple:
        """(class, estimated seconds) of the recomputation that `run(state, block)` would have to do NOW with the current cache (see `gate_cost`): 'auto' computes without the Run
        button, 'run' needs it. In isolated mode the internal cache of the canonical upstream is consulted. (`BlockOut.cost_class` stays the from-scratch class of lab_core.)"""
        if block not in BLOCKS:
            raise _refuse("block", f"unknown block {block!r}")
        if state.mode == "integrated":
            st, ch = state, (self.cache if cache is None else cache)
        else:
            st, ch = L.canonical_state(state, block).with_mode("integrated"), self._iso
        base = None
        for B in BLOCKS[:BLOCKS.index(block)]:
            if ch.get(B, st) is None:
                break
            base = B
        if ch.get(block, st) is not None:
            return "auto", 0.0
        return gate_cost(block, st, base)

    def stale(self, state: LabState, cache=None) -> tuple:
        """The blocks whose cached result is obsolete for `state` (lab_core.ResultCache.stale_blocks)."""
        return (self.cache if cache is None else cache).stale_blocks(state)


def run_chain(state: LabState, upto: str = "B9", **kw) -> ChainRun:
    """A one-shot ChainRunner().run(state, upto, **kw)."""
    return ChainRunner().run(state, upto, **kw)


__all__ = ["LabRefusal", "BlockOut", "Derived", "Reason", "TruthOut", "ChainRun", "ChainRunner", "run_chain", "build_scenario", "build_scene", "build_waveform", "build_mixer_config",
           "build_if_spec", "build_adc_spec", "build_dsp_steps", "build_receive_chain", "build_receive_antenna", "build_stage4_noise", "build_noise_insertion", "build_target_specs",
           "dense_grid", "truth_of", "formulation_of", "standard_upstream_description", "echo_envelope_window", "if_frequency_response", "if_time_responses", "record_spectrum",
           "stft_view", "cfar_view", "generator_law_grid", "pattern_wavelength_m", "tx_pattern", "rx_pattern", "sfcw_plan_of", "masked_policy_of", "suffix_unit", "BLOCK_STATUSES", "design_if_chain", "cw_alias_warning", "gate_cost", "fit_consistency", "FIT_EDGE_FRACTION", "sideband_review", "SIDEBAND_MIN_LSB",
           "tx_antenna", "rx_antenna", "effective_plf", "build_leakage", "placed_antenna", "target_antenna_geometry"]
