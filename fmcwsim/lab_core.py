"""Phase A / A0a - the pure-Python core of the FMCW EduSim interactive laboratory (fmcwsim/lab_core.py). SYNTHETIC.

NO widgets, NO plotting, NO estimator, NO physics of its own. This module holds (1) the frozen PARAMETER dataclasses of the nine radar blocks
(B1 generator / VCO, B2 transmitter, B3 propagation, B4 targets, B5 receiver, B6 mixer + I/Q, B7 IF chain, B8 ADC, B9 digital processing) plus the
shared analysis time base `RecordParams`; (2) `LabState` (nine blocks + mode + scene scale) with strict JSON (de)serialization and presets read from
`ext_reference` (the 0.2 Hz reference scenarios) and `edusim`; (3) the BLOCK DEPENDENCY GRAPH with deterministic per-block content hashes (mode aware),
the static `invalidated_blocks`, the exact `changed_blocks` and the `ResultCache` / `LabStore` that never present an obsolete result as current;
(4) `validate(state)`: REFUSED / NOT_EVALUATED / MODEL / DERIVED_CONDITIONAL / SUPPORTED per block and per combination, read from the LIVE
`ext_chain.SUPPORT_MATRIX`; (5) the cost model `cost_class(block, state)` in {'auto', 'run'} (thresholds measured on this machine); (6) experiments:
`snapshot`, `compare`, `export_experiment` (npz / csv / json with provenance metadata).

Everything numerical (waveforms, echoes, mixing, filtering, quantization, estimators) is computed by `fmcwsim` elsewhere (fmcwsim/lab_chain.py and the
compute layers); here the engine is only CONSULTED for domain checks (the engine constructors are called to validate a value, never to produce a signal),
for the support matrix, for the reference scenarios (presets) and for provenance.

SIGNED CONVENTIONS (project): R(t) radar-target range, v = dR/dt > 0 RECEDING; Doppler f_D = -2 v / lambda; complex beat f_b = f_echo - f_TX = -S tau + f_D;
I/Q line at +f_b; echo phase = -4 pi R / lambda. Oscillation R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m): the mechanical frequency f_m is NOT the
Doppler frequency. Estimators consume only the digitalized record; the simulated truth is a separate object (it never enters a parameter of this module).

STATE OF THE VALUES. Every default is an EXAMPLE; laboratory values are UNKNOWN (only the 0.2 Hz oscillation frequency is the researcher's case). The ADC
examples are synthetic educational examples, not laboratory measurements. Clutter is DEFERRED: a clutter request is REFUSED by name. Nothing here is
certified (`ValidationReport.certified` is always False). Notes: build_lab/A0a/IMPLEMENTATION_NOTES.md.

C1 (campaign C, 2026-11-30; build_lab/C1/IMPLEMENTATION_NOTES.md): authoritative fields for capabilities the engine already computes: tx.line_loss_db (equivalent amplifier gain),
tx / rx.boresight_* (antenna_pattern.PlacedAntenna), rx.polarization_model + rx.pol_* (polarization.monostatic_link; the derived PLF REPLACES rx.pol_factor), mixer.leakage_* /
leak_* / feed_* (mixer_leakage through E5), if_chain.post_sections (if_cascade.IFChain.post), and the scope-9 acquisition editors `acquisition_view` / `set_acquisition` (functions
that WRITE record.fs_hz / record.n_samples, not fields). At their NEUTRAL values the C1 fields leave every hash and every engine result bit-identical (HASH_VERSION and
LAB_STATE_VERSION unchanged; a document written before C1 loads by the LEGACY_ABSENT_RULE of `_Block.from_dict`).
"""
from __future__ import annotations

import csv
import dataclasses
import functools
import hashlib
import json
import math
import platform
import re
import sys
import threading
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np

from . import adc as _adc
from . import adc_nonideal as _ani
from . import antenna as _an
from . import antenna_pattern as _ap
from . import dsp_radar as _dr
from . import dsp_record as _rcd
from . import dsp_sfcw as _sf
from . import dsp_slowtime as _st
from . import ext_chain as _ec
from . import ext_mixer as _em
from . import ext_reference as _er
from . import if_filter as _flt
from . import iq as _iq
from . import mixer as _mx
from . import mixer_delay as _md
from . import mixer_leakage as _ml
from . import polarization as _pol
from . import provenance as _pv
from . import radar_equation as _rq
from . import receiver as _rx
from . import transmitter as _tx
from . import waveform as _wf

LABEL = "SYNTHETIC"
LAB_STATE_VERSION = "lab-state/2"
HASH_VERSION = "lab-hash/4"      # /3 (VAL fix ui-VAL-F03): the B2 hash carries the ids of the enabled targets; /4 (VAL2 fixes sci-VAL2-01 / 02): B3 carries the target angles when tx.pattern is on, B2 carries c
CANONICAL_VERSION = "canonical/1"
MODES = ("isolated", "integrated")
SCALES = ("lab_class_example", "scaled_educational")
BLOCKS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9")
BLOCK_ATTR = MappingProxyType({"B1": "generator", "B2": "tx", "B3": "propagation", "B4": "targets", "B5": "rx", "B6": "mixer",
                               "B7": "if_chain", "B8": "adc", "B9": "dsp"})
ATTR_BLOCK = MappingProxyType({v: k for k, v in BLOCK_ATTR.items()})
BLOCK_TITLES = MappingProxyType({"B1": "Generator / VCO", "B2": "Transmitter + antenna", "B3": "Propagation", "B4": "Targets", "B5": "Receiver",
                                 "B6": "Mixer + I/Q", "B7": "IF filters", "B8": "ADC", "B9": "Digital processing"})
SHARED_FIRST = 2                      # index of B3: B3 ... B9 depend on the shared scene (target list) and the shared time base (record)
STATUSES = ("REFUSED", "NOT_EVALUATED", "MODEL", "DERIVED_CONDITIONAL", "SUPPORTED")
_SEVERITY = MappingProxyType({"SUPPORTED": 0, "MODEL": 1, "DERIVED_CONDITIONAL": 2, "NOT_EVALUATED": 3, "REFUSED": 4})
COST_CLASSES = ("auto", "run")
MAX_TARGETS = 8
WAVEFORM_KINDS = ("cw", "sawtooth", "triangle", "sfcw")
DSP_ROUTES = ("none",) + _ec.ROUTES
C0 = 299792458.0
C_SCALED = 1000.0
UNITS = MappingProxyType({"t_s": "s", "x": "see x_unit", "y": "see y_unit", "hash": "1 (SHA-256 hex)", "cost_estimate_s": "s (this machine, EMPIRICAL)"})
KINDS = MappingProxyType({"state": "parameter", "hash": "indicator", "validation": "indicator", "cost": "indicator (EMPIRICAL, machine dependent)",
                          "experiment": "realization / deterministic_value of the engine, copied", "export": "representation"})
CONVENTIONS = MappingProxyType({
    "signs": "R(t) radar-target range, v = dR/dt > 0 receding, f_D = -2 v / lambda, f_b = -S tau + f_D, I/Q line at +f_b, echo phase -4 pi R / lambda",
    "oscillation": "R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m); f_m is the MECHANICAL frequency, not the Doppler frequency",
    "units": "SI base units in every field (Hz, s, m, V, rad, ohm); engineering prefixes belong to the display layer only; angles of targets in degrees",
    "mode": "isolated: a block is studied with the CANONICAL upstream blocks (the reference preset of the scale) and the user's shared scene (targets, time base); "
            "integrated: every upstream block is the user's",
    "hash": "SHA-256 of the canonical JSON of the ACTIVE fields of the block (floats as float.hex), the shared scene (B3 ... B9), the mode, the scale and the upstream "
            "chain; display-only fields (target id / name) and inactive fields do not enter",
    "status": "REFUSED (named parameter) > NOT_EVALUATED (reason) > DERIVED_CONDITIONAL > MODEL > SUPPORTED; nothing is certified",
})
SCOPE = ("state, validation, dependency / stale logic, cost model and experiments of the nine-scope FMCW laboratory; pure Python, deterministic, no widgets; "
         "the numerical engine is fmcwsim only (consulted here for domain checks, the support matrix, the reference presets and provenance)")
VALIDITY_NOTE = ("SYNTHETIC. Every default is an EXAMPLE; laboratory values are UNKNOWN (only the 0.2 Hz oscillation frequency is the researcher's case); "
                 "the ADC examples are synthetic educational examples; clutter is DEFERRED (REFUSED by name); nothing is certified; the cost classes are EMPIRICAL "
                 "(this machine); the exported experiments are copies of engine results, not measurements")

_BLOCK_NOTE = ("Numeric bounds of the parameter fields are the lab's domain bounds (a value outside is a LabRefusal at construction); combinations that the engine "
               "refuses are constructible and are reported by validate() with the named engine parameter")


# ====================================================================================================== refusals
class LabRefusal(ValueError):
    """A value or combination the laboratory refuses. `parameter` names the offending parameter (a lab field path such as 'generator.f0_hz' or
    'targets[t1].osc_amplitude_m', or, in a validation finding, the named parameter of the engine refusal)."""

    def __init__(self, parameter: str, message: str):
        pre = f"{parameter}: "
        super().__init__(message if str(message).startswith(pre) else f"{pre}{message}")       # a message that already names its parameter is not prefixed twice (VAL fix ui-VAL-F04)
        self.parameter = parameter


# ====================================================================================================== field metadata
_NO_NEUTRAL = object()


def _fld(default, *, kind=None, unit="1", lo=None, hi=None, lo_open=False, hi_open=False, choices=None, optional=False, fmcw="", doc="", when=(), display=False,
         local=False, neutral=_NO_NEUTRAL, added=None):
    """A dataclass field with its registry metadata. kind: 'float' | 'int' | 'bool' | 'str' (inferred from the default); unit: SI unit of the value; lo / hi: bounds
    (open when *_open); choices: allowed strings; optional: None allowed; fmcw: the fmcwsim parameter this field maps to; doc: the tooltip; when: tuple of
    (attribute, allowed values) pairs that ALL must hold for the field to be ACTIVE (an inactive field is ignored by the engine and by the hash);
    display: a label that never reaches the engine; local: the field changes only its own block (a view setting of the block, not an input of downstream blocks).
    neutral (C1): the value at which the engine path is BIT-IDENTICAL to the lab before the field existed (no TX line loss, identity orientation, scalar PLF, no leakage,
    no post section); an active field holding its neutral value is left out of the hash payload, so every configuration written before the field existed keeps its hashes
    (HASH_VERSION unchanged; tested in tests/test_lab_c1_core.py). added: the build that introduced the field ('C1'); a serialized block written before that build may lack
    ALL of its fields of that build (LEGACY_ABSENT_RULE)."""
    k = kind or ("bool" if isinstance(default, bool) else "int" if isinstance(default, int) else "float" if isinstance(default, float) else "str")
    meta = dict(kind=k, unit=unit, lo=lo, hi=hi, lo_open=lo_open, hi_open=hi_open, choices=tuple(choices) if choices else None, optional=optional,
                fmcw=fmcw, doc=doc, when=tuple((a, tuple(v)) for a, v in when), display=display, local=local,
                neutral_set=neutral is not _NO_NEUTRAL, neutral=None if neutral is _NO_NEUTRAL else neutral, added=added)
    return field(default=default, metadata=meta)


def _is_neutral(meta, value) -> bool:
    """True when `value` is the declared neutral value of the field (same type: a bool never equals an int here)."""
    if not meta.get("neutral_set"):
        return False
    n = meta["neutral"]
    return type(value) is type(n) and value == n


def _coerce(path: str, meta, value):
    """Validate and normalise one value (strict types; -0.0 -> 0.0)."""
    if value is None:
        if meta["optional"]:
            return None
        raise LabRefusal(path, "must not be None")
    k = meta["kind"]
    if k == "bool":
        if not isinstance(value, (bool, np.bool_)):
            raise LabRefusal(path, f"must be a bool, got {value!r}")
        return bool(value)
    if k == "str":
        if not isinstance(value, str):
            raise LabRefusal(path, f"must be a string, got {value!r}")
        if meta["choices"] is not None and value not in meta["choices"]:
            raise LabRefusal(path, f"must be one of {meta['choices']}, got {value!r}")
        return value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise LabRefusal(path, f"must be a number, got {value!r}")
    if k == "int":
        if isinstance(value, (float, np.floating)):
            raise LabRefusal(path, f"must be an integer, got {value!r}")
        v = int(value)
    else:
        try:
            v = float(value)
        except OverflowError:
            raise LabRefusal(path, "must be a finite float64 (the integer is too large)") from None
        if not math.isfinite(v):
            raise LabRefusal(path, f"must be finite, got {value!r}")
        if v == 0.0:
            v = 0.0
    lo, hi = meta["lo"], meta["hi"]
    if lo is not None and (v <= lo if meta["lo_open"] else v < lo):
        raise LabRefusal(path, f"must be {'>' if meta['lo_open'] else '>='} {lo}, got {value!r}")
    if hi is not None and (v >= hi if meta["hi_open"] else v > hi):
        raise LabRefusal(path, f"must be {'<' if meta['hi_open'] else '<='} {hi}, got {value!r}")
    return v


def _guess_parameter(prefix: str, exc, names, alias=None) -> str:
    """The lab field a domain refusal of an engine constructor refers to: the engine's own `.parameter` when it names a lab field, else the first lab field name
    that occurs in the message, else (`alias`: {engine word: lab field}) the lab field of the first engine word in the message, else the block."""
    p = getattr(exc, "parameter", None)
    msg = str(exc)
    for n in names:
        if p is not None and (p == n or str(p).endswith(n)):
            return f"{prefix}.{n}"
    for n in sorted(names, key=len, reverse=True):
        if n in msg:
            return f"{prefix}.{n}"
    for word, n in (alias or {}).items():
        if n in names and word in msg:
            return f"{prefix}.{n}"
    return prefix


class _Block:
    """Mixin of a parameter dataclass: coercion, active-field logic, plain-data export, engine domain check hook."""
    PREFIX = ""

    @classmethod
    def specs(cls):
        return {f.name: f.metadata for f in dataclasses.fields(cls)}

    def __post_init__(self):
        pre = self._path_prefix()
        for f in dataclasses.fields(self):
            object.__setattr__(self, f.name, _coerce(f"{pre}.{f.name}", f.metadata, getattr(self, f.name)))
        self._domain(pre)

    def _path_prefix(self) -> str:
        return self.PREFIX

    def _domain(self, pre: str):                                     # pragma: no cover - overridden
        return None

    def _engine(self, pre, fn, alias=None):
        """Call an engine constructor as a DOMAIN check; its refusal is re-raised as a LabRefusal on the lab field it names."""
        try:
            return fn()
        except LabRefusal:
            raise
        except (ValueError, TypeError, ArithmeticError) as exc:
            names = [f.name for f in dataclasses.fields(self)]
            raise LabRefusal(_guess_parameter(pre, exc, names, alias), str(exc).split(": ", 1)[-1]) from exc

    def is_active(self, name: str) -> bool:
        return all(getattr(self, a) in v for a, v in self.specs()[name]["when"])

    def active_names(self, *, with_display=False, with_local=True) -> tuple:
        out = []
        for f in dataclasses.fields(self):
            m = f.metadata
            if m["display"] and not with_display:
                continue
            if m["local"] and not with_local:
                continue
            if self.is_active(f.name):
                out.append(f.name)
        return tuple(out)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def payload(self, *, with_local=True) -> dict:
        """The ACTIVE fields that reach the engine (the hash input); a C1 field at its neutral value is left out (see `_fld`: bit-identical engine path)."""
        sp = self.specs()
        return {n: getattr(self, n) for n in self.active_names(with_local=with_local) if not _is_neutral(sp[n], getattr(self, n))}

    @classmethod
    def added_fields(cls, build: str) -> tuple:
        """The fields introduced by `build` (metadata 'added')."""
        return tuple(f.name for f in dataclasses.fields(cls) if f.metadata.get("added") == build)

    @classmethod
    def from_dict(cls, d, path=None):
        pre = path or cls.PREFIX
        if not isinstance(d, dict):
            raise LabRefusal(pre, f"must be an object, got {type(d).__name__}")
        known = {f.name for f in dataclasses.fields(cls)}
        for k in d:
            if k not in known:
                raise LabRefusal(f"{pre}.{k}", f"unknown field (known: {sorted(known)})")
        missing = sorted(known - set(d))
        legacy = set(cls.added_fields("C1"))
        if missing and set(missing) == legacy:
            # LEGACY_ABSENT_RULE: a block written before C1 lacks ALL of its C1 fields; they take their defaults, which are the engine-NEUTRAL values (no line loss, identity
            # orientation, scalar PLF, no leakage, no post section, or a field that is inactive at those values): the loaded state is the one the document described
            d = dict(d, **{f.name: f.default for f in dataclasses.fields(cls) if f.name in legacy})
            missing = []
        if missing:                                                    # strict: a partial document is never completed silently with defaults
            raise LabRefusal(f"{pre}.{missing[0]}", f"missing field(s) {missing}: a serialized block holds every field")
        return cls(**d)


# ====================================================================================================== B1 generator
_CHIRP = ("sawtooth", "triangle")


@dataclass(frozen=True)
class GeneratorParams(_Block):
    """B1 - signal generation / VCO. Maps to waveform.ChirpConfig / CWWaveform / SteppedFrequencyWaveform and MotionSceneConfig.phase_model / phi0. SYNTHETIC EXAMPLES
    (default: waveform.example_lab_like()). The spectrum_* fields are the E1 window of the generator view (ext_chain.GeneratorSpec)."""
    PREFIX = "generator"
    kind: str = _fld("sawtooth", choices=WAVEFORM_KINDS, fmcw="waveform.make_waveform / CWWaveform / SteppedFrequencyWaveform", doc="Waveform family of the radar")
    f0_hz: float = _fld(2.1475e9, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, fmcw="ChirpConfig.f0 | CWWaveform.f0 | SteppedFrequencyWaveform.f0",
                        doc="Start (lowest) frequency of the sweep, or the CW / first step frequency")
    bandwidth_hz: float = _fld(505.0e6, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, when=(("kind", _CHIRP),), fmcw="ChirpConfig.B",
                               doc="Swept bandwidth B")
    chirp_s: float = _fld(20.0e-3, unit="s", lo=0.0, lo_open=True, hi=1.0e3, when=(("kind", _CHIRP),), fmcw="ChirpConfig.Tc",
                          doc="Duration of one ramp Tc (of EACH ramp for the triangle)")
    idle_s: float = _fld(0.0, unit="s", lo=0.0, hi=1.0e3, when=(("kind", ("sawtooth",)),), fmcw="ChirpConfig.T_idle", doc="Time held at f0 after each sawtooth ramp")
    k_v_hz_per_v: float = _fld(101.0e6, unit="Hz/V", lo=0.0, lo_open=True, hi=1.0e12, when=(("kind", _CHIRP),), fmcw="ChirpConfig.K_v",
                               doc="VCO tuning sensitivity K_v (control voltage swing = B / K_v)")
    v0_v: float = _fld(0.0, unit="V", lo=-1.0e3, hi=1.0e3, when=(("kind", _CHIRP),), fmcw="ChirpConfig.V0", doc="Control voltage that produces f0")
    sfcw_step_hz: float = _fld(5.05e6, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, when=(("kind", ("sfcw",)),), fmcw="SteppedFrequencyWaveform.df",
                               doc="Frequency step df of the stepped-frequency waveform")
    sfcw_n_steps: int = _fld(100, unit="1", lo=1, hi=65536, when=(("kind", ("sfcw",)),), fmcw="SteppedFrequencyWaveform.N", doc="Number of steps N per sweep")
    sfcw_t_step_s: float = _fld(0.5e-3, unit="s", lo=0.0, lo_open=True, hi=1.0e3, when=(("kind", ("sfcw",)),), fmcw="SteppedFrequencyWaveform.T_step",
                                doc="Dwell time T_step of each step")
    phase_model: str = _fld("vco", choices=("vco", "reset", "continuous", "coherent"), fmcw="MotionSceneConfig.phase_model",
                            doc="Phase model: 'vco' continuous phase; 'reset' restarts each repetition; SFCW also 'continuous' / 'coherent'")
    phi0_rad: float = _fld(0.0, unit="rad", lo=-1.0e6, hi=1.0e6, fmcw="MotionSceneConfig.phi0", doc="Generator phase offset")
    spectrum_representation: str = _fld("envelope", choices=("envelope", "rf", "baseband"), local=True, fmcw="ext_chain.GeneratorSpec.representation",
                                        doc="Representation of the generator window shown in scope 1")
    spectrum_fs_hz: float = _fld(2.0e9, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, local=True, fmcw="ext_chain.GeneratorSpec.fs_hz",
                                 doc="Sampling rate of the generator window (independent of the IF-rate record)")
    spectrum_n_samples: int = _fld(4096, unit="1", lo=8, hi=1 << 22, local=True, fmcw="ext_chain.GeneratorSpec.n_samples", doc="Samples of the generator window")
    spectrum_window: str = _fld("hann", choices=("rectangular", "hann", "hamming", "blackman"), local=True, fmcw="ext_chain.GeneratorSpec.window",
                                doc="Spectral window of the generator view")
    spectrum_f_c_hz: float = _fld(None, kind="float", optional=True, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, local=True, fmcw="ext_chain.GeneratorSpec.f_c_hz",
                                  doc="Reference carrier of the 'envelope' representation; None = band centre chosen by the compute layer")

    def _domain(self, pre):
        # the kind / phase_model pairing is a COMBINATION: constructible, reported by validate() (L-PHASE-MODEL, parameter 'phase_model'), so that a single edit of one
        # of the two widgets never raises
        if self.kind == "cw":
            self._engine(pre, lambda: _wf.CWWaveform(self.f0_hz))
        elif self.kind == "sfcw":
            self._engine(pre, lambda: _wf.SteppedFrequencyWaveform(self.f0_hz, self.sfcw_step_hz, self.sfcw_n_steps, self.sfcw_t_step_s))
        else:
            self._engine(pre, lambda: _wf.make_waveform(_wf.ChirpConfig(self.f0_hz, self.bandwidth_hz, self.chirp_s, self.idle_s if self.kind == "sawtooth" else 0.0,
                                                                        self.kind, self.k_v_hz_per_v, self.v0_v)))

    # ---- derived DISPLAY quantities (documented waveform relations; the engine objects are built by the compute layer)
    @property
    def f_max_hz(self) -> float:
        if self.kind == "cw":
            return self.f0_hz
        if self.kind == "sfcw":
            return self.f0_hz + (self.sfcw_n_steps - 1) * self.sfcw_step_hz
        return self.f0_hz + self.bandwidth_hz

    @property
    def t_rep_s(self) -> float:
        if self.kind == "cw":
            return math.inf
        if self.kind == "sfcw":
            return self.sfcw_n_steps * self.sfcw_t_step_s
        return 2.0 * self.chirp_s if self.kind == "triangle" else self.chirp_s + self.idle_s

    @property
    def slope_hz_per_s(self) -> float:
        return self.bandwidth_hz / self.chirp_s if self.kind in _CHIRP else 0.0


# phase models the engine accepts per waveform kind (MotionSceneConfig.phase_model; probed against the engine in tests/test_lab_core_validation.py)
PHASE_MODELS_BY_KIND = MappingProxyType({"cw": ("vco",), "sawtooth": ("vco", "reset"), "triangle": ("vco", "reset"), "sfcw": ("vco", "continuous", "coherent", "reset")})


# ====================================================================================================== B2 transmitter
_PATTERNS = ("none", "rectangular_aperture", "circular_aperture")
POLARIZATION_MODELS = ("scalar", "states")                     # C1: rx.pol_factor, or the PLF derived by polarization.monostatic_link
POLARIZATION_STATES = ("linear",) + tuple(_pol.SENSES)          # C1: the states the lab exposes (polarization.PolarizationState.linear / circular)


@dataclass(frozen=True)
class TxParams(_Block):
    """B2 - transmitter amplifier and antenna. Maps to transmitter.TxConfig, antenna.AntennaConfig, MotionSceneConfig.A_in and (E2) antenna_pattern."""
    PREFIX = "tx"
    chain_declared: bool = _fld(True, fmcw="MotionSceneConfig.tx_config / antenna_config is not None",
                                doc="Declare the transmit amplifier and antenna (TxConfig, AntennaConfig). False = NO transmit chain: the engine default (tx_config = antenna_config = None, "
                                    "as in the CW laboratory reference, where only A_in acts: EIRP = A_in^2 / (2 R_load) with the engine default load)")
    gain_db: float = _fld(13.0, unit="dB", lo=-100.0, hi=100.0, when=(("chain_declared", (True,)),), fmcw="TxConfig.gain_db", doc="Power gain of the transmit amplifier")
    phase_rad: float = _fld(0.7, unit="rad", lo=-6.283185307179586, hi=6.283185307179586, when=(("chain_declared", (True,)),), fmcw="TxConfig.phase_rad",
                            doc="Insertion phase of the amplifier")
    r_load_ohm: float = _fld(50.0, unit="ohm", lo=0.0, lo_open=True, hi=1.0e6, when=(("chain_declared", (True,)),), fmcw="TxConfig.R_load",
                             doc="Load impedance used for the power-voltage relation")
    a_in_v: float = _fld(0.3, unit="V", lo=0.0, lo_open=True, hi=1.0e3, fmcw="MotionSceneConfig.A_in", doc="Amplitude of the generator signal at the amplifier input")
    antenna_directivity_dbi: float = _fld(20.0, unit="dBi", lo=-20.0, hi=60.0, when=(("chain_declared", (True,)),), fmcw="AntennaConfig.directivity_dbi",
                                          doc="Directivity of the transmit antenna")
    antenna_efficiency: float = _fld(0.8, unit="1", lo=0.0, lo_open=True, hi=1.0, when=(("chain_declared", (True,)),), fmcw="AntennaConfig.efficiency",
                                     doc="Radiation efficiency of the transmit antenna")
    pattern: str = _fld("none", choices=_PATTERNS, fmcw="antenna_pattern (E2): RectangularAperturePattern / CircularAperturePattern",
                        doc="Transmit pattern for the angular factor of the targets ('none': factor 1; the pattern has no phase)")
    pattern_width_m: float = _fld(0.22, unit="m", lo=0.0, lo_open=True, hi=100.0, when=(("pattern", ("rectangular_aperture",)),),
                                  fmcw="RectangularAperturePattern.width_m", doc="Aperture width")
    pattern_height_m: float = _fld(0.22, unit="m", lo=0.0, lo_open=True, hi=100.0, when=(("pattern", ("rectangular_aperture",)),),
                                   fmcw="RectangularAperturePattern.height_m", doc="Aperture height")
    pattern_diameter_m: float = _fld(0.22, unit="m", lo=0.0, lo_open=True, hi=100.0, when=(("pattern", ("circular_aperture",)),),
                                     fmcw="CircularAperturePattern.diameter_m", doc="Aperture diameter")
    # ---- C1 (campaign C, 2026-11-30): TX feed-line loss and the boresight orientation of the transmit pattern (build_lab/C1/IMPLEMENTATION_NOTES.md)
    line_loss_db: float = _fld(0.0, unit="dB", lo=0.0, hi=100.0, when=(("chain_declared", (True,)),), neutral=0.0, added="C1",
                               fmcw="TxConfig.gain_db of the EQUIVALENT amplifier = gain_db - line_loss_db (tx_chain.PowerBudget of that configuration; no accepted module changed)",
                               doc="Loss of the feed line between the power amplifier and the antenna terminals (matched line, dissipative; its insertion phase is part of the "
                                   "amplifier phase). The power reaching the antenna is P_t = G_PA P_in / L_line; P_rad = eta P_t, EIRP = G_t P_t")
    boresight_azimuth_deg: float = _fld(0.0, unit="deg", lo=-180.0, hi=180.0, when=(("pattern", _PATTERNS[1:]),), neutral=0.0, added="C1",
                                        fmcw="antenna_pattern.PlacedAntenna(pattern, Orientation(azimuth_rad=radians(.), elevation_rad, roll_rad=0))",
                                        doc="Azimuth of the boresight of the transmit pattern in the radar frame (0: along +x, the frame of the target angles) (roll fixed at 0; every target direction is judged and weighted in the ANTENNA frame of the rotated pattern: L-PATTERN-DIRECTION, PlacedAntenna.pattern_factor)")
    boresight_elevation_deg: float = _fld(0.0, unit="deg", lo=-90.0, hi=90.0, when=(("pattern", _PATTERNS[1:]),), neutral=0.0, added="C1",
                                          fmcw="antenna_pattern.PlacedAntenna(pattern, Orientation(azimuth_rad, elevation_rad=radians(.), roll_rad=0))",
                                          doc="Elevation of the boresight of the transmit pattern in the radar frame (roll fixed at 0; every target direction is judged and weighted in the ANTENNA frame of the rotated pattern: L-PATTERN-DIRECTION, PlacedAntenna.pattern_factor)")

    def _domain(self, pre):
        if self.chain_declared:
            self._engine(pre, lambda: _tx.TxConfig(gain_db=self.gain_db, phase_rad=self.phase_rad, R_load=self.r_load_ohm))
            self._engine(pre, lambda: _an.AntennaConfig(self.antenna_directivity_dbi, self.antenna_efficiency))
            # C1 fix sci-C1-R08: no separate engine check of the equivalent gain: transmitter.TxConfig accepts any finite gain, and gain_db - line_loss_db is finite by the field
            # bounds (gain_db in its domain, line_loss_db in [0, 100] dB), so such a check could never fail

    @property
    def effective_gain_db(self) -> float:
        """Power gain [dB] of the equivalent amplifier that feeds the antenna terminals: gain_db - line_loss_db (gain_db itself, bit for bit, without a line loss)."""
        return self.gain_db if self.line_loss_db == 0.0 else self.gain_db - self.line_loss_db


# ====================================================================================================== B3 propagation
@dataclass(frozen=True)
class PropagationParams(_Block):
    """B3 - propagation (free-space delay of the retarded-time model). Maps to MotionSceneConfig.c / delay_model. The clutter request exists only to be REFUSED."""
    PREFIX = "propagation"
    c_mps: float = _fld(C0, unit="m/s", lo=0.0, lo_open=True, hi=1.0e12, fmcw="MotionSceneConfig.c", doc="Propagation speed (EDUCATIONALLY SCALED scenes use 1000 m/s)")
    delay_model: str = _fld("exact", choices=("exact", "first_order", "stop_and_hop"), fmcw="MotionSceneConfig.delay_model",
                            doc="Delay model; only 'exact' (retarded time) is supported by the motion scene, the others are REFUSED by name")
    clutter: str = _fld("none", choices=("none", "requested"), fmcw="ext_chain run: clutter (REFUSED)", doc="Clutter is DEFERRED: 'requested' is REFUSED by name")

    def _domain(self, pre):
        return None


# ====================================================================================================== B4 targets
_MOTIONS = ("static", "constant_velocity", "oscillating")


@dataclass(frozen=True)
class TargetSpec(_Block):
    """One target of the shared scene. motion: 'static' (range_m), 'constant_velocity' (range_m at t_ref = 0 and velocity_mps, > 0 receding) or
    'oscillating' (R(t) = range_m + osc_amplitude_m sin(2 pi osc_frequency_hz t + osc_phase_rad), the mechanical frequency, NOT the Doppler frequency).
    Maps to motion_target.MotionTargetSpec(trajectory, reflection, rcs_ref_m2). azimuth_deg / elevation_deg are used ONLY for the antenna factor (E2)."""
    id: str = _fld("t1", display=True, fmcw="(label)", doc="Identifier of the target (display; the order of the list is what the engine uses)")
    name: str = _fld("target", display=True, fmcw="(label)", doc="Name shown in the plots")
    enabled: bool = _fld(True, fmcw="(scene membership)", doc="A disabled target is not part of the scene")
    motion: str = _fld("oscillating", choices=_MOTIONS, fmcw="StaticTrajectory | ConstantVelocityTrajectory | SinusoidalTrajectory", doc="Kind of motion")
    range_m: float = _fld(1.5, unit="m", lo=0.0, hi=1.0e7, fmcw="StaticTrajectory.range_m | ConstantVelocityTrajectory.range_ref_m | SinusoidalTrajectory.range_mean_m",
                          doc="Range (static), range at t = 0 (constant velocity) or mean range (oscillating)")
    velocity_mps: float = _fld(0.0, unit="m/s", lo=-1.0e6, hi=1.0e6, when=(("motion", ("constant_velocity",)),), fmcw="ConstantVelocityTrajectory.velocity_mps",
                               doc="Radial velocity v = dR/dt; > 0 RECEDING")
    osc_amplitude_m: float = _fld(3.0e-3, unit="m", lo=0.0, hi=1.0e6, when=(("motion", ("oscillating",)),), fmcw="SinusoidalTrajectory.amplitude_m", doc="Amplitude x_r")
    osc_frequency_hz: float = _fld(0.2, unit="Hz", lo=0.0, hi=1.0e6, when=(("motion", ("oscillating",)),), fmcw="SinusoidalTrajectory.frequency_hz",
                                   doc="Mechanical frequency f_m (NOT the Doppler frequency)")
    osc_phase_rad: float = _fld(0.8, unit="rad", lo=-1.0e6, hi=1.0e6, when=(("motion", ("oscillating",)),), fmcw="SinusoidalTrajectory.phase_rad",
                                doc="Initial mechanical phase phi_m")
    reflection_mag: float = _fld(0.7, unit="1", lo=0.0, hi=1.0, fmcw="MotionTargetSpec.reflection (|Gamma|)", doc="Magnitude of the reflection factor")
    reflection_phase_rad: float = _fld(0.9, unit="rad", lo=-6.283185307179586, hi=6.283185307179586, fmcw="MotionTargetSpec.reflection (arg Gamma)",
                                       doc="Phase of the reflection factor")
    rcs_m2: float = _fld(1.0, unit="m^2", lo=0.0, hi=1.0e9, fmcw="MotionTargetSpec.rcs_ref_m2", doc="Reference radar cross-section")
    azimuth_deg: float = _fld(0.0, unit="deg", lo=-180.0, hi=180.0, fmcw="antenna_pattern.direction_from_angles (E2 factor only)",
                              doc="Azimuth of the target in the radar frame (used only for the antenna factor)")
    elevation_deg: float = _fld(0.0, unit="deg", lo=-90.0, hi=90.0, fmcw="antenna_pattern.direction_from_angles (E2 factor only)",
                                doc="Elevation of the target in the radar frame (used only for the antenna factor)")

    def _path_prefix(self) -> str:
        i = getattr(self, "id", None)
        return f"targets[{i}]" if isinstance(i, str) and i else "targets"

    def __post_init__(self):
        i = self.id
        if not isinstance(i, str) or not (1 <= len(i) <= 24) or not all(ch.isalnum() or ch in "_-" for ch in i):
            raise LabRefusal("targets.id", f"must be 1-24 characters of letters, digits, '_' or '-', got {i!r}")
        _Block.__post_init__(self)
        if len(self.name) > 64:
            raise LabRefusal(f"targets[{self.id}].name", "at most 64 characters")

    def _domain(self, pre):
        if self.motion == "oscillating":
            if self.osc_amplitude_m > self.range_m:
                raise LabRefusal(f"{pre}.osc_amplitude_m", f"R(t) >= 0 for all t requires range_m >= osc_amplitude_m (got {self.range_m} < {self.osc_amplitude_m})")
            if self.osc_amplitude_m > 0.0 and not self.osc_frequency_hz > 0.0:
                raise LabRefusal(f"{pre}.osc_frequency_hz", "must be > 0 for an oscillation with amplitude > 0")

    @property
    def reflection(self) -> complex:
        return complex(self.reflection_mag * math.cos(self.reflection_phase_rad), self.reflection_mag * math.sin(self.reflection_phase_rad))

    @property
    def peak_speed_mps(self) -> float:
        if self.motion == "constant_velocity":
            return abs(self.velocity_mps)
        if self.motion == "oscillating":
            return 2.0 * math.pi * self.osc_frequency_hz * self.osc_amplitude_m
        return 0.0

    @property
    def max_range_m(self) -> float:
        return self.range_m + (self.osc_amplitude_m if self.motion == "oscillating" else 0.0)


@dataclass(frozen=True)
class TargetsParams(_Block):
    """B4 - the target list (1 ... MAX_TARGETS TargetSpec; the order is the engine's order). Maps to MotionSceneConfig.targets."""
    PREFIX = "targets"
    targets: tuple = (TargetSpec(),)

    @classmethod
    def specs(cls):
        return {}

    def __post_init__(self):
        t = self.targets
        if isinstance(t, (list, tuple)):
            t = tuple(TargetSpec.from_dict(x, "targets") if isinstance(x, dict) else x for x in t)
        else:
            raise LabRefusal("targets", "must be a tuple of TargetSpec")
        if not all(isinstance(x, TargetSpec) for x in t):
            raise LabRefusal("targets", "must contain TargetSpec items")
        if not 1 <= len(t) <= MAX_TARGETS:
            raise LabRefusal("targets", f"between 1 and {MAX_TARGETS} targets, got {len(t)}")
        ids = [x.id for x in t]
        if len(set(ids)) != len(ids):
            raise LabRefusal("targets.id", f"target ids must be unique, got {ids}")
        object.__setattr__(self, "targets", t)

    def active_names(self, **kw):
        return ()

    def payload(self, *, with_local=True) -> dict:
        return {"targets": [target_payload(x) for x in self.targets if x.enabled]}

    def to_dict(self):
        return [t.to_dict() for t in self.targets]

    @classmethod
    def from_dict(cls, d, path=None):
        if not isinstance(d, (list, tuple)):
            raise LabRefusal("targets", "must be a list of target objects")
        return cls(tuple(TargetSpec.from_dict(x, "targets") for x in d))

    @property
    def enabled(self) -> tuple:
        return tuple(t for t in self.targets if t.enabled)

    def by_id(self, tid: str) -> TargetSpec:
        for t in self.targets:
            if t.id == tid:
                return t
        raise LabRefusal(f"targets[{tid}]", "no such target")


TARGET_ANGLE_FIELDS = ("azimuth_deg", "elevation_deg")


def target_payload(t: TargetSpec) -> dict:
    """The fields of a target that reach the engine (ACTIVE and not display-only) EXCEPT the two angles: they enter the engine only through the E2 antenna factor, so they
    are hashed separately and only where a pattern is in use (`_echo_factor_payload`, B2 readout)."""
    return {k: v for k, v in t.payload().items() if k not in TARGET_ANGLE_FIELDS}


# ====================================================================================================== B5 receiver
@dataclass(frozen=True)
class RxParams(_Block):
    """B5 - receive antenna, receive chain and (optionally) the Stage 4 noise budget. Maps to receiver.ReceiveAntennaConfig, rx_chain.ReceiverChainConfig / RxStage,
    rx_noise.NoiseConfig and (E2) antenna_pattern / polarization."""
    PREFIX = "rx"
    gain_dbi: float = _fld(10.0, unit="dBi", lo=-20.0, hi=60.0, fmcw="ReceiveAntennaConfig.gain = 10^(dBi/10)", doc="Gain of the receive antenna")
    f_ref_hz: float = _fld(2.4e9, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, fmcw="ReceiveAntennaConfig.f_ref_hz", doc="Frequency at which the antenna gain is stated")
    law: str = _fld("constant_gain", choices=("constant_gain", "constant_aperture"), fmcw="ReceiveAntennaConfig.law",
                    doc="Frequency law of the antenna: constant gain or constant aperture")
    aperture_size_m: float = _fld(0.22, unit="m", lo=0.0, lo_open=True, hi=100.0, optional=True, fmcw="ReceiveAntennaConfig.aperture_size_m",
                                  doc="Physical aperture size used for the far-field indicator (None: not declared)")
    lna_gain_db: float = _fld(20.0, unit="dB", lo=-100.0, hi=100.0, fmcw="RxStage.from_db('LNA', gain_db)", doc="Gain of the low-noise amplifier")
    cable_loss_db: float = _fld(3.0, unit="dB", lo=0.0, hi=100.0, fmcw="RxStage.from_db('cable', -loss_db)", doc="Loss of the cable")
    phase_stage_rad: float = _fld(1.0471975511965976, unit="rad", lo=-6.283185307179586, hi=6.283185307179586, fmcw="RxStage('phase stage').insertion_phase_rad",
                                  doc="Insertion phase of the receive chain")
    matching_r_out_ohm: float = _fld(None, kind="float", optional=True, unit="ohm", lo=0.0, lo_open=True, hi=1.0e6, fmcw="RxStage('1:4 transformer').r_out_ohm",
                                     doc="Output impedance of an impedance-changing stage (None: no such stage)")
    reference_impedance_ohm: float = _fld(50.0, unit="ohm", lo=0.0, lo_open=True, hi=1.0e6, fmcw="ReceiverChainConfig.reference_impedance_ohm",
                                          doc="Reference impedance of the receiver chain")
    noise_enabled: bool = _fld(False, fmcw="rx_noise.NoiseConfig (Stage 4 budget)", doc="Declare the receiver noise budget (a seeded realization is chosen in the mixer block)")
    noise_bandwidth_hz: float = _fld(1.0e3, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, when=(("noise_enabled", (True,)),), fmcw="NoiseConfig.noise_bandwidth_hz",
                                     doc="Noise bandwidth of the receiver")
    antenna_temperature_k: float = _fld(290.0, unit="K", lo=0.0, hi=1.0e5, when=(("noise_enabled", (True,)),), fmcw="NoiseConfig.antenna_temperature_k",
                                        doc="Antenna noise temperature")
    lna_noise_figure_db: float = _fld(3.0, unit="dB", lo=0.0, hi=60.0, when=(("noise_enabled", (True,)),), fmcw="StageNoise.noise_figure_db",
                                      doc="Noise figure of the low-noise amplifier")
    pattern: str = _fld("none", choices=_PATTERNS, fmcw="antenna_pattern (E2) receive pattern", doc="Receive pattern for the angular factor of the targets")
    pattern_width_m: float = _fld(0.22, unit="m", lo=0.0, lo_open=True, hi=100.0, when=(("pattern", ("rectangular_aperture",)),),
                                  fmcw="RectangularAperturePattern.width_m", doc="Aperture width")
    pattern_height_m: float = _fld(0.22, unit="m", lo=0.0, lo_open=True, hi=100.0, when=(("pattern", ("rectangular_aperture",)),),
                                   fmcw="RectangularAperturePattern.height_m", doc="Aperture height")
    pattern_diameter_m: float = _fld(0.22, unit="m", lo=0.0, lo_open=True, hi=100.0, when=(("pattern", ("circular_aperture",)),),
                                     fmcw="CircularAperturePattern.diameter_m", doc="Aperture diameter")
    pol_factor: float = _fld(1.0, unit="1", lo=0.0, hi=1.0, when=(("polarization_model", ("scalar",)),),
                             fmcw="antenna_pattern.effective_target_reflection(pol_factor) (PLF of E2)",
                             doc="Polarization loss factor between the wave and the receive antenna (the SCALAR model; with polarization_model 'states' the PLF is derived instead)")
    # ---- C1 (campaign C, 2026-11-30): boresight of the receive pattern and the polarization STATES of the link (build_lab/C1/IMPLEMENTATION_NOTES.md)
    boresight_azimuth_deg: float = _fld(0.0, unit="deg", lo=-180.0, hi=180.0, when=(("pattern", _PATTERNS[1:]),), neutral=0.0, added="C1",
                                        fmcw="antenna_pattern.PlacedAntenna(pattern, Orientation(azimuth_rad=radians(.), elevation_rad, roll_rad=0))",
                                        doc="Azimuth of the boresight of the receive pattern in the radar frame (0: along +x, the frame of the target angles) (roll fixed at 0; every target direction is judged and weighted in the ANTENNA frame of the rotated pattern: L-PATTERN-DIRECTION, PlacedAntenna.pattern_factor)")
    boresight_elevation_deg: float = _fld(0.0, unit="deg", lo=-90.0, hi=90.0, when=(("pattern", _PATTERNS[1:]),), neutral=0.0, added="C1",
                                          fmcw="antenna_pattern.PlacedAntenna(pattern, Orientation(azimuth_rad, elevation_rad=radians(.), roll_rad=0))",
                                          doc="Elevation of the boresight of the receive pattern in the radar frame (roll fixed at 0; every target direction is judged and weighted in the ANTENNA frame of the rotated pattern: L-PATTERN-DIRECTION, PlacedAntenna.pattern_factor)")
    polarization_model: str = _fld("scalar", choices=POLARIZATION_MODELS, neutral="scalar", added="C1",
                                   fmcw="'scalar': rx.pol_factor | 'states': polarization.monostatic_link(tx, rx, ScatteringMatrix.identity()).plf -> effective_target_reflection(pol_factor)",
                                   doc="Where the polarization loss factor comes from: the scalar pol_factor, or DERIVED from the transmit / receive polarization states and an "
                                       "odd-bounce (identity) target; the derived PLF REPLACES pol_factor (never both: double counting)")
    pol_tx_state: str = _fld("linear", choices=POLARIZATION_STATES, when=(("polarization_model", ("states",)),), added="C1",
                             fmcw="polarization.PolarizationState.linear(angle) | .circular('RHC' | 'LHC') (transmit antenna, own-propagation naming)",
                             doc="Polarization state radiated by the transmit antenna (RHC / LHC: IEEE sense; linear: see the angle)")
    pol_tx_angle_deg: float = _fld(0.0, unit="deg", lo=-180.0, hi=180.0, when=(("polarization_model", ("states",)), ("pol_tx_state", ("linear",))), added="C1",
                                   fmcw="polarization.PolarizationState.linear(angle_rad=radians(.))", doc="Angle of the linear transmit polarization from x_t toward y_t")
    pol_rx_state: str = _fld("linear", choices=POLARIZATION_STATES, when=(("polarization_model", ("states",)),), added="C1",
                             fmcw="polarization.PolarizationState.linear(angle) | .circular('RHC' | 'LHC') (receive antenna, the state it would radiate in transmit mode)",
                             doc="Polarization state of the receive antenna (the state it would radiate when transmitting: same name = matched to a wave of that name)")
    pol_rx_angle_deg: float = _fld(0.0, unit="deg", lo=-180.0, hi=180.0, when=(("polarization_model", ("states",)), ("pol_rx_state", ("linear",))), added="C1",
                                   fmcw="polarization.PolarizationState.linear(angle_rad=radians(.))", doc="Angle of the linear receive polarization from x_t toward y_t")

    def _domain(self, pre):
        self._engine(pre, lambda: _rx.ReceiveAntennaConfig(10.0 ** (self.gain_dbi / 10.0), self.f_ref_hz, self.law, aperture_size_m=self.aperture_size_m))


# ====================================================================================================== B6 mixer + I/Q
@dataclass(frozen=True)
class MixerParams(_Block):
    """B6 - mixer, I/Q demodulator, path delays and the seeded noise realization. Maps to mixer.MixerConfig, iq.IQConfig, mixer_delay.DelayConfig,
    ext_mixer.ExtendedMixerConfig.output / NoiseInsertion."""
    PREFIX = "mixer"
    architecture: str = _fld("iq", choices=("iq", "real"), fmcw="ExtendedMixerConfig.iq (IQConfig() or None)", doc="Complex I/Q baseband or a single real channel")
    model: str = _fld("multiplier", choices=_mx.MODELS, fmcw="MixerConfig.model", doc="Mixer model")
    k_m_per_v: float = _fld(2.0, unit="1/V", lo=0.0, lo_open=True, hi=1.0e6, when=(("model", ("multiplier",)),), fmcw="MixerConfig.k_m_per_v", doc="Multiplier constant k_m")
    lo_amplitude_v: float = _fld(0.5, unit="V", lo=0.0, lo_open=True, hi=1.0e3, when=(("model", ("multiplier",)),), fmcw="MixerConfig.lo_amplitude_v", doc="LO amplitude")
    conversion_gain_db: float = _fld(-7.0, unit="dB", lo=-300.0, hi=300.0, when=(("model", ("conversion_gain",)),), fmcw="MixerConfig.conversion_gain_db",
                                     doc="Conversion gain")
    sum_to_difference_ratio: float = _fld(None, kind="float", optional=True, unit="1", lo=0.0, hi=1000.0, when=(("model", ("conversion_gain",)),),
                                          fmcw="MixerConfig.sum_to_difference_ratio", doc="Phenomenological sum/difference ratio (None: 1)")
    if_impedance_ohm: float = _fld(50.0, unit="ohm", lo=1.0e-9, hi=1.0e12, fmcw="MixerConfig.if_impedance_ohm", doc="IF port impedance")
    lo_phase_rad: float = _fld(0.3, unit="rad", lo=-6.283185307179586, hi=6.283185307179586, fmcw="MixerConfig.lo_phase_rad", doc="LO phase")
    iq_gain_error: float = _fld(0.0, unit="1", lo=-0.99, hi=100.0, when=(("architecture", ("iq",)),), fmcw="IQConfig.gain_error", doc="Relative gain error of the Q channel")
    iq_phase_error_rad: float = _fld(0.0, unit="rad", lo=-1.5, hi=1.5, when=(("architecture", ("iq",)),), fmcw="IQConfig.phase_error_rad",
                                     doc="Quadrature phase error")
    iq_dc_offset_i_v: float = _fld(0.0, unit="V", lo=-1.0e3, hi=1.0e3, when=(("architecture", ("iq",)),), fmcw="IQConfig.dc_offset_i_v", doc="DC offset of I")
    iq_dc_offset_q_v: float = _fld(0.0, unit="V", lo=-1.0e3, hi=1.0e3, when=(("architecture", ("iq",)),), fmcw="IQConfig.dc_offset_q_v", doc="DC offset of Q")
    output: str = _fld("difference", choices=("difference", "total"), fmcw="ExtendedMixerConfig.output",
                       doc="Mixer output: the difference (IF) component or the total (sum + difference; REFUSED behind an IF chain)")
    rx_delay_s: float = _fld(0.0, unit="s", lo=0.0, hi=1.0, fmcw="DelayConfig.rx_delay_s", doc="Receiver-path delay")
    lo_delay_s: float = _fld(0.0, unit="s", lo=0.0, hi=1.0, fmcw="DelayConfig.lo_delay_s", doc="LO-path delay")
    noise_mode: str = _fld("off", choices=("off", "envelope", "rf"), fmcw="NoiseInsertion.mode", doc="Seeded noise realization at the mixer output: off, envelope (CW LO) or RF rate")
    noise_seed: int = _fld(12345, unit="1", lo=0, hi=2 ** 128 - 1, when=(("noise_mode", ("envelope", "rf")),), fmcw="NoiseInsertion.seed", doc="Seed of the realization")
    noise_additive_density_v2_hz: float = _fld(1.0e-12, unit="V^2/Hz", lo=0.0, hi=1.0e6, when=(("noise_mode", ("envelope", "rf")),),
                                               fmcw="NoiseInsertion.additive_density_v2_hz", doc="One-sided additive noise density per IF branch")
    noise_additive_band_hz: float = _fld(None, kind="float", optional=True, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, when=(("noise_mode", ("envelope", "rf")),),
                                         fmcw="NoiseInsertion.additive_band_hz", doc="Declared band [0, B] of the additive noise (required when the density is > 0)")
    noise_stage4_budget: bool = _fld(False, when=(("noise_mode", ("envelope", "rf")),), fmcw="NoiseInsertion.stage4_budget",
                                     doc="Realize the receiver (Stage 4) noise budget declared in the receiver block")
    # ---- C1 (campaign C, 2026-11-30): ONE coherent leakage path and optionally ONE post-mixer feedthrough path (accepted Stage 5.4 mixer_leakage through E5)
    leakage_enabled: bool = _fld(False, neutral=False, added="C1", fmcw="ExtendedMixerConfig.leakage = mixer_leakage.LeakageConfig(paths=(LeakagePath,), feedthrough=(FeedthroughPath,) or ())",
                                 doc="Add one coherent leakage path (TX-RX coupling or LO self-mixing) at the mixer RF input; ASSUMED educational values (laboratory leakage UNKNOWN)")
    leak_mechanism: str = _fld("tx_rx_coupling", choices=_ml.MECHANISMS, when=(("leakage_enabled", (True,)),), added="C1", fmcw="LeakagePath.mechanism",
                               doc="'tx_rx_coupling': a copy of the TX wave delayed by delay_s; 'lo_self_mixing': a copy of the LO port wave delayed by delay_s more than the LO")
    leak_amplitude_v: float = _fld(1.0e-3, unit="V", lo=0.0, hi=1.0e3, when=(("leakage_enabled", (True,)),), added="C1", fmcw="LeakagePath.amplitude_v",
                                   doc="Peak voltage of the leaked wave at the mixer RF input (ASSUMED EXAMPLE)")
    leak_phase_rad: float = _fld(0.0, unit="rad", lo=-6.283185307179586, hi=6.283185307179586, when=(("leakage_enabled", (True,)),), added="C1", fmcw="LeakagePath.phase_rad",
                                 doc="Phase of the leaked wave (alpha for TX-RX coupling, chi relative to the LO port wave for self-mixing)")
    leak_delay_s: float = _fld(0.0, unit="s", lo=0.0, hi=_md.DELAY_MAX_S, when=(("leakage_enabled", (True,)),), added="C1", fmcw="LeakagePath.delay_s",
                               doc="Delay of the leaked wave: TOTAL TX -> mixer delay (coupling) or the extra delay after the LO (self-mixing); the beat of the leak is S x delay")
    leak_lo_port: str = _fld("i", choices=_ml.LO_PORTS, when=(("leakage_enabled", (True,)), ("leak_mechanism", ("lo_self_mixing",))), added="C1", fmcw="LeakagePath.lo_port",
                             doc="LO port wave that leaks ('q' needs the I/Q architecture)")
    feedthrough_enabled: bool = _fld(False, when=(("leakage_enabled", (True,)),), added="C1", fmcw="LeakageConfig.feedthrough = (FeedthroughPath,)",
                                     doc="Add one post-mixer feedthrough path at the IF port (an RF-scale term near f0: it is part of the 'total' output only; the difference channel excludes it)")
    feed_source: str = _fld("lo", choices=_ml.FEED_SOURCES, when=(("leakage_enabled", (True,)), ("feedthrough_enabled", (True,))), added="C1", fmcw="FeedthroughPath.source",
                            doc="'lo': LO feedthrough (multiplier model only); 'rf': RF feedthrough (refused with an RF-rate noise source)")
    feed_voltage_ratio: float = _fld(1.0e-3, unit="1", lo=0.0, hi=_ml.FEED_RATIO_MAX, when=(("leakage_enabled", (True,)), ("feedthrough_enabled", (True,))), added="C1",
                                     fmcw="FeedthroughPath.voltage_ratio", doc="Voltage ratio a_F of the feedthrough (ASSUMED EXAMPLE)")
    feed_phase_rad: float = _fld(0.0, unit="rad", lo=-6.283185307179586, hi=6.283185307179586, when=(("leakage_enabled", (True,)), ("feedthrough_enabled", (True,))),
                                 added="C1", fmcw="FeedthroughPath.phase_rad", doc="Phase chi of the feedthrough")

    def leakage_paths(self):
        """(LeakagePath tuple, FeedthroughPath tuple) of the ACTIVE leakage fields (both empty when leakage_enabled is False); engine refusals propagate (ValueError / TypeError)."""
        if not self.leakage_enabled:
            return (), ()
        p = _ml.LeakagePath(self.leak_mechanism, self.leak_amplitude_v, self.leak_phase_rad, self.leak_delay_s, name="leak",
                            lo_port=self.leak_lo_port if self.leak_mechanism == "lo_self_mixing" else "i")
        f = (_ml.FeedthroughPath(self.feed_source, self.feed_voltage_ratio, self.feed_phase_rad, name="feed"),) if self.feedthrough_enabled else ()
        return (p,), f

    def _domain(self, pre):
        if self.leakage_enabled:
            self._engine(pre, lambda: _ml.LeakageConfig(*self.leakage_paths()),
                         alias={"amplitude_v": "leak_amplitude_v", "delay_s": "leak_delay_s", "voltage_ratio": "feed_voltage_ratio", "lo_port": "leak_lo_port"})
        if self.model == "multiplier":
            self._engine(pre, lambda: _mx.MixerConfig("multiplier", k_m_per_v=self.k_m_per_v, lo_amplitude_v=self.lo_amplitude_v, if_impedance_ohm=self.if_impedance_ohm,
                                                      lo_phase_rad=self.lo_phase_rad))
        else:
            self._engine(pre, lambda: _mx.MixerConfig("conversion_gain", conversion_gain_db=self.conversion_gain_db, if_impedance_ohm=self.if_impedance_ohm,
                                                      lo_phase_rad=self.lo_phase_rad, sum_to_difference_ratio=self.sum_to_difference_ratio))
        if self.architecture == "iq":
            self._engine(pre, lambda: _iq.IQConfig(self.iq_gain_error, self.iq_phase_error_rad, self.iq_dc_offset_i_v, self.iq_dc_offset_q_v))
        self._engine(pre, lambda: _md.DelayConfig(self.rx_delay_s, self.lo_delay_s))


# ====================================================================================================== B7 IF chain
_FAMILIES = _flt.FAMILIES
IF_MAX_POST_SECTIONS = 3        # C1: lab domain bound of if_chain.post_sections (the chain-norm bound of if_iq.chain_norms enumerates 2^sections subsets: kept small)


@dataclass(frozen=True)
class IFParams(_Block):
    """B7 - IF filter chain (E6). Maps to if_cascade.IFChain (lpf / hpf designed by if_filter.design) and ext_chain.IFSpec / OscSweptIFSpec."""
    PREFIX = "if_chain"
    enabled: bool = _fld(False, fmcw="Scenario.if_spec is not None", doc="Insert the IF chain between the mixer and the ADC")
    lpf_family: str = _fld("butterworth", choices=_FAMILIES, when=(("enabled", (True,)),), fmcw="if_filter.design(family)", doc="Low-pass filter family")
    lpf_order: int = _fld(2, unit="1", lo=1, hi=_flt.MAX_ORDER, when=(("enabled", (True,)),), fmcw="if_filter.design(order)", doc="Low-pass filter order (1 ... MAX_ORDER of the engine)")
    lpf_fc_hz: float = _fld(800.0, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, when=(("enabled", (True,)),), fmcw="if_filter.design(fc_hz)", doc="Low-pass corner frequency")
    lpf_ripple_db: float = _fld(1.0, unit="dB", lo=0.0, lo_open=True, hi=20.0, when=(("enabled", (True,)), ("lpf_family", ("chebyshev1",))),
                                fmcw="if_filter.design(ripple_db)", doc="Pass-band ripple of a Chebyshev I filter")
    hpf_enabled: bool = _fld(False, when=(("enabled", (True,)),), fmcw="IFChain.hpf is not None", doc="AC coupling (a high-pass section: the chain removes the static line)")
    hpf_family: str = _fld("butterworth", choices=("rc", "butterworth", "bessel"), when=(("enabled", (True,)), ("hpf_enabled", (True,))), fmcw="if_filter.design(family, kind='highpass')",
                           doc="High-pass filter family")
    hpf_order: int = _fld(1, unit="1", lo=1, hi=_flt.MAX_ORDER, when=(("enabled", (True,)), ("hpf_enabled", (True,))), fmcw="if_filter.design(order, kind='highpass')",
                          doc="High-pass filter order (1 ... MAX_ORDER of the engine)")
    hpf_fc_hz: float = _fld(10.0, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, when=(("enabled", (True,)), ("hpf_enabled", (True,))),
                            fmcw="if_filter.design(fc_hz, kind='highpass')", doc="High-pass corner frequency")
    gain_v: float = _fld(1.0, unit="1", lo=0.0, lo_open=True, hi=1.0e6, when=(("enabled", (True,)),), fmcw="IFChain.gain_v", doc="Voltage gain of the IF amplifier")
    e_n_v_per_sqrt_hz: float = _fld(0.0, unit="V/sqrt(Hz)", lo=0.0, hi=1.0, when=(("enabled", (True,)),), fmcw="IFChain.e_n_v_per_sqrt_hz",
                                    doc="Input-referred voltage noise density of the amplifier")
    output_tolerance_v: float = _fld(0.5, unit="V", lo=0.0, lo_open=True, hi=1.0e9, when=(("enabled", (True,)),), fmcw="IFSpec.output_tolerance_v",
                                     doc="Refusal threshold of the DERIVED output bound of the chain (a vacuous bound is reported, never certified)")
    initial_state: str = _fld("rest", choices=("rest", "periodic"), when=(("enabled", (True,)),), fmcw="IFSpec.initial_state", doc="Initial state of the filters")
    period_s: float = _fld(None, kind="float", optional=True, unit="s", lo=0.0, lo_open=True, hi=1.0e9, when=(("enabled", (True,)), ("initial_state", ("periodic",))),
                           fmcw="IFSpec.period_s", doc="Period of the input when the initial state is periodic")
    noise: str = _fld("filter", choices=("filter", "exclude"), when=(("enabled", (True,)),), fmcw="IFSpec.noise", doc="Noise through the chain or excluded (noise-free, OPTIMISTIC)")
    oscillating_swept: str = _fld("derived", choices=_ec.OSC_SWEPT_MODES, when=(("enabled", (True,)),), fmcw="OscSweptIFSpec.oscillating_swept",
                                  doc="Opt-in of PB1 for an oscillating target on a swept / stepped waveform through the chain ('refuse' = the E6 default refusal)")
    settling_policy: str = _fld("flag", choices=("refuse", "flag"), when=(("enabled", (True,)),), fmcw="IFSpec.settling_policy", doc="SFCW dwell settling: refuse or flag")
    settling_ratio: float = _fld(0.1, unit="1", lo=0.0, lo_open=True, hi=1.0, when=(("enabled", (True,)),), fmcw="IFSpec.settling_ratio", doc="SFCW settling ratio")
    input_error_bound_v: float = _fld(None, kind="float", optional=True, unit="V", lo=0.0, lo_open=True, hi=1.0e9, when=(("enabled", (True,)),),
                                      fmcw="IFSpec.input_error_bound_v", doc="ASSUMED input-sample error of the E5 record (reported, never certified)")
    # ---- C1 (campaign C, 2026-11-30): the chain topology beyond the HPF switch: N further low-pass sections identical to the LPF (if_cascade.IFChain.post)
    post_sections: int = _fld(0, unit="1", lo=0, hi=IF_MAX_POST_SECTIONS, when=(("enabled", (True,)),), neutral=0, added="C1",
                              fmcw="IFChain.post = N x if_filter.design(lpf_family, lpf_order, lpf_fc_hz) (further low-pass sections after the LPF, e.g. an anti-alias filter)",
                              doc="Number of further low-pass sections identical to the LPF after it (0: mixer -> [HPF] -> amplifier -> LPF). Each section is one more 6.1 design in "
                                  "series: the propagation, the output bound and the analytic response use every section")

    def _domain(self, pre):
        # per-field bounds only (see _Block fields). The COMBINATIONS (family / order / ripple of the filter design, initial_state='periodic' without a period) are
        # constructible and reported by validate() (L-IF-FILTER-DESIGN, L-IF-PERIOD): a single edit of one widget never raises.
        return None

    def design_filters(self) -> tuple:
        """The engine filter designs (lowpass, highpass or None) of this block: `if_filter.design` refusals propagate as ValueError (validate() reports them)."""
        lp = _flt.design(self.lpf_family, self.lpf_order, self.lpf_fc_hz, kind="lowpass", ripple_db=self.lpf_ripple_db if self.lpf_family == "chebyshev1" else None)
        hp = None
        if self.hpf_enabled:
            hp = _flt.design(self.hpf_family, self.hpf_order, self.hpf_fc_hz, kind="highpass", ripple_db=self.lpf_ripple_db if self.hpf_family == "chebyshev1" else None)
        return lp, hp

    def design_post(self) -> tuple:
        """The `post_sections` further low-pass designs (each `if_filter.design` of the LPF parameters; () for 0)."""
        rip = self.lpf_ripple_db if self.lpf_family == "chebyshev1" else None
        return tuple(_flt.design(self.lpf_family, self.lpf_order, self.lpf_fc_hz, kind="lowpass", ripple_db=rip) for _ in range(self.post_sections))

    @property
    def topology(self) -> str:
        """Display description of the chain topology (derived from enabled / hpf_enabled / post_sections; not a field)."""
        if not self.enabled:
            return "no IF chain"
        s = ("HPF -> " if self.hpf_enabled else "") + "amplifier -> LPF"
        return s + (f" -> {self.post_sections} x post LPF" if self.post_sections else "")

    @property
    def dc_blocked(self) -> bool:
        """True when the chain has H(0) = 0 (a high-pass section): the AC-coupled chain of R-AC-DISPLACEMENT."""
        return bool(self.enabled and self.hpf_enabled)


# ====================================================================================================== B8 ADC
@dataclass(frozen=True)
class ADCParams(_Block):
    """B8 - ADC (E7). SYNTHETIC EDUCATIONAL EXAMPLES (not laboratory measurements). Maps to adc.ADCConfig, ext_chain.ADCSpec and adc_nonideal.Impairments."""
    PREFIX = "adc"
    enabled: bool = _fld(True, fmcw="Scenario.adc is not None", doc="Digitize the IF output (needed by every DSP route)")
    n_bits: int = _fld(12, unit="1", lo=1, hi=30, when=(("enabled", (True,)),), fmcw="ADCConfig.n_bits", doc="Resolution of the converter")
    v_ref_v: float = _fld(0.5, unit="V", lo=0.0, lo_open=True, hi=1.0e3, when=(("enabled", (True,)),), fmcw="ADCConfig.v_ref_v",
                          doc="Reference voltage (bipolar full scale 2 V_ref; the 5 V and 1.1 V references of the examples are synthetic)")
    input_range: str = _fld("bipolar", choices=("bipolar", "unipolar"), when=(("enabled", (True,)),), fmcw="ADCConfig.input_range", doc="Input range")
    clock: str = _fld("common", choices=("common", "independent"), when=(("enabled", (True,)),), fmcw="ADCSpec.clock", doc="I and Q sampling clocks")
    analog_noise_sigma_v: float = _fld(None, kind="float", optional=True, unit="V", lo=0.0, lo_open=True, hi=1.0e3, when=(("enabled", (True,)),),
                                       fmcw="ADCSpec.analog_noise_sigma_v", doc="DECLARED rms of the analog noise at the quantizer input")
    jitter_sigma_s: float = _fld(0.0, unit="s", lo=0.0, hi=1.0, when=(("enabled", (True,)),), fmcw="Impairments.jitter (gaussian sigma_s)", doc="rms sampling-instant jitter (0: off)")
    aperture_t_a_s: float = _fld(0.0, unit="s", lo=0.0, hi=1.0, when=(("enabled", (True,)),), fmcw="Impairments.aperture.t_a_s", doc="Aperture time (0: off)")
    gain_error: float = _fld(0.0, unit="1", lo=-0.99, hi=100.0, when=(("enabled", (True,)),), fmcw="Impairments.gain_offset.gain_error", doc="Relative gain error")
    offset_v: float = _fld(0.0, unit="V", lo=-1.0e3, hi=1.0e3, when=(("enabled", (True,)),), fmcw="Impairments.gain_offset.offset_v", doc="Input offset")
    dither_amplitude_lsb: float = _fld(0.0, unit="LSB", lo=0.0, hi=1.0e6, when=(("enabled", (True,)),), fmcw="Impairments.dither.amplitude_lsb", doc="Dither amplitude (0: off)")
    dither_subtractive: bool = _fld(False, when=(("enabled", (True,)),), fmcw="Impairments.dither.subtractive", doc="Subtractive dither")
    impairment_seed: int = _fld(1, unit="1", lo=0, hi=2 ** 63 - 1, when=(("enabled", (True,)),), fmcw="JitterSpec.seed / DitherSpec.seed", doc="Seed of the random impairments")

    def _domain(self, pre):
        if self.enabled:
            self._engine(pre, lambda: _adc.ADCConfig(self.n_bits, self.v_ref_v, self.input_range))

    @property
    def impairments_active(self) -> bool:
        return bool(self.enabled and (self.jitter_sigma_s > 0.0 or self.aperture_t_a_s > 0.0 or self.gain_error != 0.0 or self.offset_v != 0.0
                                      or self.dither_amplitude_lsb > 0.0))

    @property
    def sampling_impairments_active(self) -> bool:
        return bool(self.enabled and (self.jitter_sigma_s > 0.0 or self.aperture_t_a_s > 0.0))


# ====================================================================================================== B9 DSP
_ACTIVE_ROUTE = ("cw_displacement", "cw_sidebands", "fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "sfcw_profile", "iq_identifiability",
                 "sfcw_displacement")
_DISPLACEMENT_ROUTES = ("cw_displacement", "fmcw_displacement", "sfcw_displacement")
assert set(_ACTIVE_ROUTE) == set(_ec.ROUTES), "the lab DSP routes must be the engine routes"


def _routes_accepting(*alternatives) -> tuple:
    """The engine routes whose `ext_chain.ROUTE_PARAMETERS` contain ALL the names of at least one alternative: the routes in which a lab DSP field reaches the engine
    (the `when` condition of the field is DERIVED from the live engine table, not copied)."""
    return tuple(r for r in _ACTIVE_ROUTE if any(set(a) <= _ec.ROUTE_PARAMETERS[r] for a in alternatives))


# lab DSP field -> the engine DSPStep parameter name(s) it maps to (alternatives: the name differs per route)
DSP_FIELD_ENGINE = MappingProxyType({
    "window": (("window",), ("spectrum_window",), ("window_range", "window_doppler")),
    "n_fft": (("n_fft",), ("spectrum_n_fft",), ("n_fft_range", "n_fft_doppler")),
    "dc": (("dc",),),
    "taper_correction": (("taper_correction",),),
    "beat_sign": (("beat_sign",),),
    "declared_range_m": (("range_m",),),
    "keep_start_s": (("t_keep_start_s", "t_keep_stop_s"),),
    "keep_stop_s": (("t_keep_start_s", "t_keep_stop_s"),),
    "f_bracket_lo_hz": (("fit_bracket_hz",), ("f_bracket_hz",)),
    "f_bracket_hi_hz": (("fit_bracket_hz",), ("f_bracket_hz",)),
    "iq_imbalance_correction": (("iq_imbalance_correction",),),
    "stft_segment_length": (("segment_length", "hop"),),
    "stft_hop": (("segment_length", "hop"),),
    "sfcw_settle_s": (("plan",),),
    "sfcw_max_range_m": (("plan",),),
})
DSP_FIELD_ROUTES = MappingProxyType({k: _routes_accepting(*v) for k, v in DSP_FIELD_ENGINE.items()})
# routes in which the engine REQUIRES a declared hypothesis that the lab holds as an optional field (None = not declared): probed in build_lab/A0a/fix/scripts/probe_dsp_required.py
DSP_KEEP_ROUTES = ("fmcw_displacement", "range_time", "range_doppler")
DSP_SFCW_PLAN_ROUTES = ("sfcw_profile", "sfcw_displacement")
DSP_BRACKET_REQUIRED = ("cw_sidebands",)


def _when(field_name):
    return (("route", DSP_FIELD_ROUTES[field_name]),)


@dataclass(frozen=True)
class DSPParams(_Block):
    """B9 - digital processing on the DIGITALIZED record only (E8 / PB3 / Stage 8). `route` selects the estimator; the optional fields are the declared
    hypotheses of the route (None: not declared; where the engine REQUIRES one, validate() says so). A field is ACTIVE only in the routes whose engine parameter list
    (ext_chain.ROUTE_PARAMETERS) contains it. Maps to ext_chain.DSPStep(route, params). What the compute layer derives from the other blocks (never a field here):
    wavelength / carrier of the route (c / f0 of the generator), t_rep_s and slope (generator), the SFCW plan's phase convention and delays (generator / mixer), c."""
    PREFIX = "dsp"
    route: str = _fld("none", choices=DSP_ROUTES, fmcw="ext_chain.DSPStep.route", doc="Estimator route; 'none' = record only")
    window: str = _fld("hann", choices=("rectangular", "hann", "hamming", "blackman"), when=_when("window"),
                       fmcw="DSPStep.params['window'] | ['spectrum_window'] (cw_displacement) | ['window_range'] and ['window_doppler'] (range_doppler)",
                       doc="Spectral window (resolution 1/T_obs is not improved by zero padding)")
    n_fft: int = _fld(None, kind="int", optional=True, unit="1", lo=8, hi=1 << 22, when=_when("n_fft"),
                      fmcw="DSPStep.params['n_fft'] | ['spectrum_n_fft'] (cw_displacement) | ['n_fft_range'] and ['n_fft_doppler'] (range_doppler)",
                      doc="FFT length (None: the route's default); an explicit value below the length the route transforms is REFUSED (named n_fft / n_fft_range / n_fft_doppler): "
                          "zero padding needs n_fft >= that length, truncation is refused (see dsp_n_fft_floors)")
    dc: str = _fld("none", choices=("none", "fit"), when=_when("dc"), fmcw="DSPStep.params['dc']",
                   doc="Static-component treatment of a displacement route: 'none' is the HYPOTHESIS of no static line")
    taper_correction: bool = _fld(False, when=_when("taper_correction"), fmcw="DSPStep.params['taper_correction']", doc="PB3 correction of the amplitude-taper defect (I/Q only)")
    beat_sign: str = _fld("none", choices=("none", "project_convention", "reversed"), when=_when("beat_sign"),
                          fmcw="DSPStep.params['beat_sign']", doc="Declared beat sign of a REAL record: project convention = -sign(S); 'reversed' is a contrary declaration (a hypothesis; "
                          "the engine refuses it in fmcw_displacement, and it only flips the Doppler axis in range_doppler)")
    declared_range_m: float = _fld(None, kind="float", optional=True, unit="m", lo=0.0, hi=1.0e7, when=_when("declared_range_m"),
                                   fmcw="DSPStep.params['range_m']", doc="Declared range of the bin that is followed (instrument knowledge, not the simulated truth): keep it in step with the scene; the range-profile plot of scope 9 compares it with the strongest line of the record")
    keep_start_s: float = _fld(None, kind="float", optional=True, unit="s", lo=0.0, hi=1.0e3, when=_when("keep_start_s"),
                               fmcw="DSPStep.params['t_keep_start_s']", doc="Start of the kept window inside each repetition (REQUIRED by the repeated-chirp routes)")
    keep_stop_s: float = _fld(None, kind="float", optional=True, unit="s", lo=0.0, hi=1.0e3, when=_when("keep_stop_s"),
                              fmcw="DSPStep.params['t_keep_stop_s']", doc="End of the kept window inside each repetition (REQUIRED by the repeated-chirp routes)")
    record_start_s: float = _fld(None, kind="float", optional=True, unit="s", lo=0.0, hi=1.0e9, when=(("route", _ACTIVE_ROUTE),),
                                 fmcw="DSPStep.params['record_window_s'][0]", doc="Start of the analysed sub-record (the chain start-up transient is left out, never interpolated)")
    record_stop_s: float = _fld(None, kind="float", optional=True, unit="s", lo=0.0, hi=1.0e9, when=(("route", _ACTIVE_ROUTE),),
                                fmcw="DSPStep.params['record_window_s'][1]", doc="End of the analysed sub-record")
    f_bracket_lo_hz: float = _fld(None, kind="float", optional=True, unit="Hz", lo=0.0, hi=1.0e9, when=_when("f_bracket_lo_hz"),
                                  fmcw="DSPStep.params['fit_bracket_hz'][0] | ['f_bracket_hz'][0]", doc="Lower end of the frequency bracket of the oscillation fit (REQUIRED by cw_sidebands). The fit searches ONLY inside the bracket: when you change the oscillation frequency f_m of the target, move the bracket with it (a bracket that misses f_m gives a wrong fit, flagged DERIVED_CONDITIONAL)")
    f_bracket_hi_hz: float = _fld(None, kind="float", optional=True, unit="Hz", lo=0.0, hi=1.0e9, when=_when("f_bracket_hi_hz"),
                                  fmcw="DSPStep.params['fit_bracket_hz'][1] | ['f_bracket_hz'][1]", doc="Upper end of the frequency bracket of the oscillation fit (REQUIRED by cw_sidebands). The fit searches ONLY inside the bracket: when you change the oscillation frequency f_m of the target, move the bracket with it (a bracket that misses f_m gives a wrong fit, flagged DERIVED_CONDITIONAL)")
    iq_imbalance_correction: str = _fld("none", choices=("none", "requested"), when=_when("iq_imbalance_correction"),
                                        fmcw="DSPStep.params['iq_imbalance_correction'] (range_doppler)", doc="I/Q imbalance correction inside the range-Doppler step (REFUSED)")
    stft_segment_length: int = _fld(None, kind="int", optional=True, unit="1", lo=4, hi=1 << 22, when=_when("stft_segment_length"), fmcw="DSPStep.params['segment_length']",
                                    doc="Samples per segment of the spectrogram ridge tracker (REQUIRED by stft_ridge)")
    stft_hop: int = _fld(None, kind="int", optional=True, unit="1", lo=1, hi=1 << 22, when=_when("stft_hop"), fmcw="DSPStep.params['hop']",
                         doc="Hop between segments of the spectrogram ridge tracker (REQUIRED by stft_ridge)")
    sfcw_settle_s: float = _fld(None, kind="float", optional=True, unit="s", lo=0.0, hi=1.0e3, when=_when("sfcw_settle_s"), fmcw="SfcwPlan.settle_s (DSPStep.params['plan'])",
                                doc="DECLARED start of the settled window of each SFCW dwell (any IF-filter settling included by the caller; REQUIRED by the SFCW routes)")
    sfcw_max_range_m: float = _fld(None, kind="float", optional=True, unit="m", lo=0.0, lo_open=True, hi=1.0e7, when=_when("sfcw_max_range_m"),
                                   fmcw="SfcwPlan.max_range_m (DSPStep.params['plan'])", doc="DECLARED largest range of interest of the SFCW profile (REQUIRED by the SFCW routes)")

    def _domain(self, pre):
        # pair orderings (lo < hi), the required hypotheses and the route requirements are COMBINATIONS: constructible, reported by validate() (L-DSP-*)
        return None


# ====================================================================================================== shared time base
@dataclass(frozen=True)
class RecordParams(_Block):
    """Shared analysis time base of the nominal (ADC) grid t_k = t0 + k / f_s, k = 0 ... n - 1, and the factor of the dense analog grid. It feeds B3 ... B9 like the
    target list. Maps to ext_chain.Scenario.fs_hz / n_samples / t0_s and ADCSpec.oversample. (Lab-class sawtooth: f_s = 2 kHz, 5 periods of 0.2 Hz = 50 000 samples.)"""
    PREFIX = "record"
    fs_hz: float = _fld(2000.0, unit="Hz", lo=0.0, lo_open=True, hi=1.0e12, fmcw="Scenario.fs_hz", doc="Sampling rate of the nominal grid")
    n_samples: int = _fld(50000, unit="1", lo=16, hi=1 << 25, fmcw="Scenario.n_samples", doc="Number of samples of the record")
    t0_s: float = _fld(0.0, unit="s", lo=-1.0e6, hi=1.0e6, fmcw="Scenario.t0_s", doc="Time of the first sample")
    oversample: int = _fld(1, unit="1", lo=1, hi=1024, fmcw="ADCSpec.oversample", doc="Factor of the dense analog grid (1 = the E5 samples are the ADC samples)")

    @property
    def t_obs_s(self) -> float:
        return self.n_samples / self.fs_hz


BLOCK_CLASSES = MappingProxyType({"generator": GeneratorParams, "tx": TxParams, "propagation": PropagationParams, "targets": TargetsParams, "rx": RxParams,
                                  "mixer": MixerParams, "if_chain": IFParams, "adc": ADCParams, "dsp": DSPParams})


# ====================================================================================================== LabState
@dataclass(frozen=True)
class LabState:
    """The complete state of the laboratory: nine blocks, the shared time base `record`, the operating `mode` ('isolated' | 'integrated') and the scene `scale`
    ('lab_class_example' | 'scaled_educational'). `name` is a display label. SYNTHETIC; immutable (change a value with `set_field`).

    `active_block` (None | 'B1' ... 'B9'; meaningful ONLY in isolated mode, ignored in integrated mode): the block that the learner is STUDYING. None (the default, and the only
    value that older code sets): every block is its own study, judged on the canonical blocks upstream of IT, so an edit moves only its own block. A block B_a: B_a and everything
    downstream of it are the learner's, every block upstream of B_a is canonical, so an edit of a block at or after B_a moves that block AND what is downstream of it (the
    task's isolated semantics: 'changing the block changes only it and what is downstream of it'); the blocks upstream of B_a keep judging on their own canonical upstream."""
    generator: GeneratorParams = field(default_factory=GeneratorParams)
    tx: TxParams = field(default_factory=TxParams)
    propagation: PropagationParams = field(default_factory=PropagationParams)
    targets: TargetsParams = field(default_factory=TargetsParams)
    rx: RxParams = field(default_factory=RxParams)
    mixer: MixerParams = field(default_factory=MixerParams)
    if_chain: IFParams = field(default_factory=IFParams)
    adc: ADCParams = field(default_factory=ADCParams)
    dsp: DSPParams = field(default_factory=DSPParams)
    record: RecordParams = field(default_factory=RecordParams)
    mode: str = "integrated"
    scale: str = "lab_class_example"
    name: str = "lab"
    active_block: str | None = None

    def __post_init__(self):
        for attr, cls in list(BLOCK_CLASSES.items()) + [("record", RecordParams)]:
            v = getattr(self, attr)
            if not isinstance(v, cls):
                raise LabRefusal(attr, f"must be a {cls.__name__}, got {type(v).__name__}")
        if self.mode not in MODES:
            raise LabRefusal("mode", f"must be one of {MODES}, got {self.mode!r}")
        if self.active_block is not None and self.active_block not in BLOCKS:
            raise LabRefusal("active_block", f"must be None or one of {BLOCKS}, got {self.active_block!r}")
        if self.scale not in SCALES:
            raise LabRefusal("scale", f"must be one of {SCALES}, got {self.scale!r}")
        if not isinstance(self.name, str) or len(self.name) > 120:
            raise LabRefusal("name", "must be a string of at most 120 characters")

    # ---- plain data
    def to_dict(self) -> dict:
        d = {"version": LAB_STATE_VERSION, "label": LABEL, "name": self.name, "mode": self.mode, "scale": self.scale,
             "blocks": {a: getattr(self, a).to_dict() for a in BLOCK_CLASSES}, "record": self.record.to_dict()}
        if self.active_block is not None:                       # written only when set: a state without an active block serializes exactly as before
            d["active_block"] = self.active_block
        return d

    @classmethod
    def from_dict(cls, d) -> "LabState":
        if not isinstance(d, dict):
            raise LabRefusal("state", "must be an object")
        for k in d:
            if k not in ("version", "label", "name", "mode", "scale", "blocks", "record", "active_block"):
                raise LabRefusal(f"state.{k}", "unknown field")
        if d.get("version") != LAB_STATE_VERSION:
            raise LabRefusal("version", f"unsupported state version {d.get('version')!r} (this build reads {LAB_STATE_VERSION!r})")
        for k in ("label", "name", "mode", "scale", "blocks", "record"):          # strict: a partial document is never completed silently with defaults
            if k not in d:
                raise LabRefusal(f"state.{k}", "missing: a serialized state holds version, label, name, mode, scale, blocks and record")
        if d["label"] != LABEL:
            raise LabRefusal("label", f"must be {LABEL!r}")
        blocks = d["blocks"]
        if not isinstance(blocks, dict):
            raise LabRefusal("blocks", "must be an object")
        for k in blocks:
            if k not in BLOCK_CLASSES:
                raise LabRefusal(f"blocks.{k}", f"unknown block (known: {sorted(BLOCK_CLASSES)})")
        for k in BLOCK_CLASSES:
            if k not in blocks:
                raise LabRefusal(f"blocks.{k}", "missing block")
        kw = {a: BLOCK_CLASSES[a].from_dict(blocks[a], a) for a in BLOCK_CLASSES}
        kw["record"] = RecordParams.from_dict(d["record"], "record")
        for k in ("mode", "scale", "name"):
            kw[k] = d[k]
        if "active_block" in d:                                 # optional (absent = None); a wrong value is refused by __post_init__
            kw["active_block"] = d["active_block"]
        return cls(**kw)

    def to_json(self, indent=None) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "LabState":
        def _no_duplicates(pairs):
            keys = [k for k, _ in pairs]
            dup = sorted({k for k in keys if keys.count(k) > 1})
            if dup:
                raise LabRefusal("json", f"duplicate key(s) {dup}: last-wins is not accepted")
            return dict(pairs)
        try:
            d = json.loads(text, object_pairs_hook=_no_duplicates)
        except ValueError as exc:
            if isinstance(exc, LabRefusal):
                raise
            raise LabRefusal("json", f"not valid JSON: {exc}") from exc
        return cls.from_dict(d)

    @classmethod
    def default(cls, scale: str = "lab_class_example", mode: str = "integrated") -> "LabState":
        """The default scene of the scale: the sawtooth I/Q single-target 0.2 Hz reference preset of ext_reference without the IF chain."""
        return dataclasses.replace(default_state(scale), mode=mode)

    def block(self, block_id: str):
        if block_id not in BLOCK_ATTR:
            raise LabRefusal("block", f"unknown block {block_id!r}")
        return getattr(self, BLOCK_ATTR[block_id])

    def with_mode(self, mode: str) -> "LabState":
        return dataclasses.replace(self, mode=mode)

    def with_active_block(self, block: str | None) -> "LabState":
        """The same state with the studied block set (None clears it); see the class docstring."""
        return dataclasses.replace(self, active_block=block)


# ====================================================================================================== paths, set / get
def _parse_path(path: str):
    """('meta'|'all'|'shared'|'targets'|'block', block_id or None, attr, field name or None, target id or None)."""
    if not isinstance(path, str) or not path:
        raise LabRefusal("changed_field", f"must be a non-empty path, got {path!r}")
    if path in ("name",):
        return ("meta", None, "name", None, None)
    if path in ("mode", "scale"):
        return ("all", None, path, None, None)
    if path == "active_block":
        return ("active", None, path, None, None)
    if path == "targets":
        return ("targets", "B4", "targets", None, None)
    if path.startswith("targets["):
        end = path.find("]")
        if end < 0 or path[end + 1:end + 2] != ".":
            raise LabRefusal(path, "expected targets[<id>].<field>")
        tid, fname = path[8:end], path[end + 2:]
        if fname not in TargetSpec.specs():
            raise LabRefusal(path, f"unknown target field {fname!r}")
        return ("targets", "B4", "targets", fname, tid)
    head, _, fname = path.partition(".")
    if head == "record":
        if fname not in RecordParams.specs():
            raise LabRefusal(path, f"unknown record field {fname!r}")
        return ("shared", None, "record", fname, None)
    if head in BLOCK_CLASSES and head != "targets":
        if fname not in BLOCK_CLASSES[head].specs():
            raise LabRefusal(path, f"unknown field {fname!r} of {head}")
        return ("block", ATTR_BLOCK[head], head, fname, None)
    raise LabRefusal(path, "unknown field path")


def get_field(state: LabState, path: str):
    kind, _, attr, fname, tid = _parse_path(path)
    if kind in ("meta", "all", "active"):
        return getattr(state, attr)
    if kind == "targets":
        return state.targets.by_id(tid).__getattribute__(fname) if tid is not None else state.targets.targets
    return getattr(getattr(state, attr), fname)


def set_field(state: LabState, path: str, value) -> LabState:
    """A new LabState with `path` set to `value` (domain-validated; the old state is untouched). Targets: 'targets[<id>].<field>' or 'targets' (a tuple of TargetSpec)."""
    return set_fields(state, {path: value})


def set_fields(state: LabState, items) -> LabState:
    """A new LabState with every `path: value` of `items` applied ATOMICALLY: the changes are grouped per block (per target) and each block is rebuilt ONCE, so the
    order of the items never matters and a pair of dependent fields (a target's range and amplitude, a high-pass corner and its order, ...) changes together; the
    domain of every rebuilt block is validated on the final values only. Nothing is applied when any item is refused (LabRefusal naming the offending field)."""
    if isinstance(items, dict):
        pairs = list(items.items())
    else:
        pairs = [(p, v) for p, v in items]
    meta, whole_targets = {}, None
    per_target, per_block = {}, {}
    for path, value in pairs:
        kind, _, attr, fname, tid = _parse_path(path)
        if kind in ("meta", "all", "active"):
            meta[attr] = value
        elif kind == "targets":
            if tid is None:
                if not isinstance(value, (list, tuple)):
                    raise LabRefusal(path, "must be a tuple of TargetSpec")
                whole_targets = tuple(value)
            else:
                per_target.setdefault(tid, {})[fname] = value
        else:
            per_block.setdefault(attr, {})[fname] = value
    st = dataclasses.replace(state, **meta) if meta else state
    if whole_targets is not None:
        st = dataclasses.replace(st, targets=TargetsParams(whole_targets))
    if per_target:
        known = {t.id for t in st.targets.targets}
        for tid in per_target:
            if tid not in known:
                raise LabRefusal(f"targets[{tid}]", f"no target with id {tid!r}")
        out = tuple(dataclasses.replace(t, **per_target[t.id]) if t.id in per_target else t for t in st.targets.targets)
        st = dataclasses.replace(st, targets=TargetsParams(out))
    if per_block:
        st = dataclasses.replace(st, **{attr: dataclasses.replace(getattr(st, attr), **kw) for attr, kw in per_block.items()})
    return st


def add_target(state: LabState, spec: TargetSpec) -> LabState:
    return dataclasses.replace(state, targets=TargetsParams(state.targets.targets + (spec,)))


def remove_target(state: LabState, tid: str) -> LabState:
    state.targets.by_id(tid)
    return dataclasses.replace(state, targets=TargetsParams(tuple(t for t in state.targets.targets if t.id != tid)))


# ====================================================================================================== C1: acquisition editors (scope 9)
# CONVENIENCE EDITORS, NOT FIELDS: the authoritative time base is record.fs_hz / record.n_samples (one value per physical parameter). `acquisition_view` derives the acquisition
# quantities from them and the generator; `set_acquisition` WRITES record.fs_hz / record.n_samples. THE EXACTNESS RULE: a requested quantity is met EXACTLY or refused by name, never
# rounded: a derived sample count must be an integer to within _ACQ_INTEGER_RTOL relative, and only then is it written as that integer.
# C1 fix sci-C1-R03, DERIVED (no longer the 1e-9 borrowed from L-WHOLE-REPETITIONS, which accepted genuinely non-integer requests such as 1000000.0005 samples): the count is a
# product of at most three decimal inputs (T_c, T_idle or T_step, f_s or the duration; each rounded to float64: relative error <= u = eps / 2) through at most four correctly
# rounded operations (T_c + T_idle or N T_step, M / T_c, two products): first-order relative error <= 3 u + 4 u <= 7 u < 4 eps; doubled for the second-order terms: 8 eps.
_ACQ_INTEGER_RTOL = 8.0 * float(np.finfo(float).eps)


def _acq_integer(what: str, x: float, rule: str) -> int:
    k = round(x)
    if not math.isfinite(x) or abs(x - k) > _ACQ_INTEGER_RTOL * max(1.0, abs(x)):
        raise LabRefusal(what, f"{rule} = {x!r} is not an integer: refused (the lab never rounds an acquisition request; choose values whose product is a whole number of samples)")
    return int(k)


def _acq_ramp_s(g: GeneratorParams):
    """(T_ramp, label): the duration that 'samples per chirp' refers to: the ramp Tc (sawtooth / triangle: EACH ramp), one SFCW sweep N T_step; None for CW (no chirp)."""
    if g.kind in _CHIRP:
        return g.chirp_s, "ramp Tc"
    if g.kind == "sfcw":
        return g.t_rep_s, "SFCW sweep N T_step"
    return None, "CW (no chirp)"


def _acq_chirps_per_repetition(g: GeneratorParams):
    """C1 fix sci-C1-R06: the number of CHIRPS in one repetition T_rep (what 'n_chirps' counts): 2 for the triangle (an up and a down ramp), 1 for the sawtooth (one ramp; its idle
    time belongs to its chirp period) and for SFCW (one sweep); None for CW."""
    if g.kind == "cw":
        return None
    return 2 if g.kind == "triangle" else 1


ACQUISITION_LABELS = MappingProxyType({
    "samples_per_chirp": "samples in ONE chirp: f_s x T_ramp (T_ramp = the ramp Tc of a sawtooth / triangle ramp, one SFCW sweep N T_step); idle time excluded",
    "t_chirp_period_s": "chirp period T_rep / (chirps per repetition): Tc + idle for a sawtooth, Tc for a triangle (each ramp), N T_step for SFCW",
    "samples_per_chirp_period": "samples per chirp period f_s x T_chirp_period (what one more chirp adds to the record)",
    "chirps_per_repetition": "chirps in one repetition T_rep (triangle 2: up and down ramp; sawtooth and SFCW 1)",
    "chirps_in_record": "CHIRPS in the record n / (f_s T_chirp_period): what set_acquisition(n_chirps=K) sets to K",
    "chirp_repetitions": "REPETITIONS of the waveform period T_rep in the record n / (f_s T_rep) (a triangle repetition holds 2 chirps)",
    "whole_repetitions": "whole repetitions in the record",
    "samples_per_repetition": "samples per repetition f_s x T_rep",
})


def acquisition_view(state: LabState) -> dict:
    """The acquisition quantities of the record (DERIVED, display only; the fields are record.fs_hz / record.n_samples): f_s, n, duration T_obs = n / f_s, the repetition T_rep,
    samples per chirp f_s T_ramp (T_ramp: the ramp Tc of a chirp waveform, one sweep of SFCW; None for CW), samples per repetition f_s T_rep, chirp repetitions in the record
    n / (f_s T_rep) and the whole ones floor(.), the record resolution 1 / T_obs (zero padding never improves it). C1 fix sci-C1-R06: also the CHIRPS (a triangle repetition is 2
    chirps): chirps per repetition, the chirp period, the chirps in the record (what n_chirps sets), and `labels` (ACQUISITION_LABELS) that name each quantity. SYNTHETIC."""
    g, rec = state.generator, state.record
    t_ramp, ramp_label = _acq_ramp_s(g)
    t_rep = g.t_rep_s
    spr = rec.fs_hz * t_rep if math.isfinite(t_rep) else None
    reps = rec.n_samples / spr if spr else None
    cpr = _acq_chirps_per_repetition(g)
    t_cp = t_rep / cpr if cpr else None
    return {"fs_hz": rec.fs_hz, "n_samples": rec.n_samples, "duration_s": rec.n_samples / rec.fs_hz, "t_rep_s": t_rep, "t_ramp_s": t_ramp, "ramp": ramp_label,
            "samples_per_chirp": rec.fs_hz * t_ramp if t_ramp is not None else None, "samples_per_repetition": spr,
            "chirp_repetitions": reps, "whole_repetitions": int(math.floor(reps + 1e-9)) if reps is not None else None,
            "chirps_per_repetition": cpr, "t_chirp_period_s": t_cp, "samples_per_chirp_period": rec.fs_hz * t_cp if t_cp is not None else None,
            "chirps_in_record": rec.n_samples / (rec.fs_hz * t_cp) if t_cp is not None else None,
            "resolution_hz": rec.fs_hz / rec.n_samples,
            "authoritative": ("record.fs_hz", "record.n_samples"), "labels": ACQUISITION_LABELS,
            "note": "derived from record.fs_hz / record.n_samples and the generator (not fields); 1 / T_obs is the resolution of the record: zero padding never improves it"}


def set_acquisition(state: LabState, *, samples_per_chirp=None, n_chirps=None, duration_s=None) -> LabState:
    """A new LabState whose record.fs_hz / record.n_samples realize the request EXACTLY (atomic, one set_fields): samples_per_chirp M -> f_s = M / T_ramp; then n_chirps K CHIRPS ->
    n = K f_s T_chirp_period (T_chirp_period = T_rep / chirps per repetition: Tc + idle for a sawtooth, Tc for EACH triangle ramp, one SFCW sweep; C1 fix sci-C1-R06: a triangle
    repetition is 2 chirps), or duration_s D -> n = D f_s (give at most one of the two). Refused by name (LabRefusal): a CW generator for samples_per_chirp / n_chirps ('generator.kind'),
    n_chirps together with duration_s, a non-positive or non-integer M / K, a count that is not an integer (THE EXACTNESS RULE above), and every domain bound of the record."""
    g = state.generator
    if n_chirps is not None and duration_s is not None:
        raise LabRefusal("n_chirps", "give n_chirps OR duration_s: both fix record.n_samples")
    items = {}
    fs = state.record.fs_hz
    if samples_per_chirp is not None:
        if isinstance(samples_per_chirp, bool) or not isinstance(samples_per_chirp, (int, np.integer)) or samples_per_chirp < 1:
            raise LabRefusal("samples_per_chirp", f"must be a positive integer, got {samples_per_chirp!r}")
        t_ramp, label = _acq_ramp_s(g)
        if t_ramp is None:
            raise LabRefusal("generator.kind", "samples per chirp needs a chirp: the CW waveform has none")
        fs = float(samples_per_chirp) / t_ramp
        items["record.fs_hz"] = fs
    if n_chirps is not None:
        if isinstance(n_chirps, bool) or not isinstance(n_chirps, (int, np.integer)) or n_chirps < 1:
            raise LabRefusal("n_chirps", f"must be a positive integer, got {n_chirps!r}")
        cpr = _acq_chirps_per_repetition(g)
        if cpr is None:
            raise LabRefusal("generator.kind", "a number of chirps needs a repetition: the CW waveform has none")
        t_cp = g.t_rep_s / cpr                                           # exact: a division by 1 or 2
        items["record.n_samples"] = _acq_integer("n_chirps", int(n_chirps) * fs * t_cp, f"n_chirps x f_s x T_chirp_period = {int(n_chirps)} x {fs!r} x {t_cp!r}")
    if duration_s is not None:
        if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float, np.integer, np.floating)) or not (math.isfinite(float(duration_s)) and duration_s > 0):
            raise LabRefusal("duration_s", f"must be a finite number > 0, got {duration_s!r}")
        items["record.n_samples"] = _acq_integer("duration_s", float(duration_s) * fs, f"duration_s x f_s = {float(duration_s)!r} x {fs!r}")
    # samples_per_chirp alone: f_s changes and the sample count stays, so the record DURATION changes with it (stated in the docstring and the notes, not hidden)
    return set_fields(state, items) if items else state


@dataclass(frozen=True)
class FieldInfo:
    """Registry entry of one field (what a ControlSpec of the UI is built from): the lab path, the owning block, the unit, the bounds, the engine parameter and the blocks
    that a change invalidates in each mode."""
    path: str
    block: str
    name: str
    kind: str
    unit: str
    lo: object
    hi: object
    choices: object
    optional: bool
    fmcw: str
    doc: str
    when: tuple
    display_only: bool
    local: bool
    invalidates_integrated: tuple
    invalidates_isolated: tuple


_IF_BOUND_TEXT = re.compile(r"output_error_bound_v = ([-+0-9.eE]+) V exceeds output_tolerance_v = ([-+0-9.eE]+) V at t_s\[(\d+)\].*?(?:\[accepted propagator refusal: \{[^}]*\}\]|$)", re.S)
_NP_REPR = re.compile(r"np\.(?:float64|float32|int64|int32)\(\s*([^()]*?)\s*\)")


def clean_message(text, parameter=None) -> str:
    """A user-readable refusal text (VAL fix ui-VAL-F04): numpy scalar reprs of the engine text (`np.float64(0.9668...)`) become plain numbers (6 significant digits) and a
    REPEATED leading parameter prefix ('p: p: ...') is collapsed to one. Nothing else is touched (the named parameter and the engine's words stay)."""
    s = str(text)
    s = _NP_REPR.sub(lambda m: f"{float(m.group(1)):.6g}" if re.fullmatch(r"[-+0-9.eE]+|nan|inf|-inf", m.group(1)) else m.group(1), s)
    s = _IF_BOUND_TEXT.sub(lambda m: (f"the numerical error bound of the IF output, {float(m.group(1)):.3g} V, exceeds the output tolerance {float(m.group(2)):.3g} V (first at sample {m.group(3)}): "
                                      "raise the IF output tolerance, lower the gain or raise the low-pass corner"), s)
    if parameter:
        pre = f"{parameter}: "
        while s.startswith(pre + pre):
            s = s[len(pre):]
    return s


def reason_text(parameter, text) -> str:
    """'parameter: text' for display, once: the parameter is not repeated when the text already starts with it (LabRefusal and the engine's exceptions name their parameter)."""
    t = clean_message(text, parameter)
    p = None if parameter is None else str(parameter)
    return t if (not p or t.startswith(p)) else f"{p}: {t}"


def field_registry(state: LabState | None = None) -> dict:
    """{path: FieldInfo} of every lab field. Target fields are listed per target of `state` (default state when None) as 'targets[<id>].<field>'."""
    st = state or LabState()
    out = {}
    for attr, cls in BLOCK_CLASSES.items():
        if attr == "targets":
            continue
        for n, m in cls.specs().items():
            p = f"{attr}.{n}"
            out[p] = _info(p, ATTR_BLOCK[attr], n, m)
    for n, m in RecordParams.specs().items():
        p = f"record.{n}"
        out[p] = _info(p, "record", n, m)
    for t in st.targets.targets:
        for n, m in TargetSpec.specs().items():
            p = f"targets[{t.id}].{n}"
            out[p] = _info(p, "B4", n, m)
    return out


def _info(path, block, name, m) -> FieldInfo:
    return FieldInfo(path, block, name, m["kind"], m["unit"], m["lo"], m["hi"], m["choices"], m["optional"], m["fmcw"], m["doc"], m["when"], m["display"], m["local"],
                     invalidated_blocks(path, "integrated"), invalidated_blocks(path, "isolated"))


def field_paths(state: LabState | None = None) -> tuple:
    return tuple(field_registry(state))


def to_flat(state: LabState) -> dict:
    """{path: value} of every field of the state (targets as targets[<id>].<field>), for diffs."""
    out = {"mode": state.mode, "scale": state.scale, "name": state.name}
    if state.active_block is not None:
        out["active_block"] = state.active_block
    for attr in BLOCK_CLASSES:
        if attr == "targets":
            out["targets.order"] = tuple(t.id for t in state.targets.targets)
            for t in state.targets.targets:
                for k, v in t.to_dict().items():
                    out[f"targets[{t.id}].{k}"] = v
        else:
            for k, v in getattr(state, attr).to_dict().items():
                out[f"{attr}.{k}"] = v
    for k, v in state.record.to_dict().items():
        out[f"record.{k}"] = v
    return out


# ====================================================================================================== dependency graph, hashing, staleness
DEPENDS_ON = MappingProxyType({"B1": (), "B2": ("B1",), "B3": ("B2", "targets", "record"), "B4": ("B3", "targets", "record"), "B5": ("B4", "targets", "record"),
                               "B6": ("B5", "targets", "record"), "B7": ("B6", "targets", "record"), "B8": ("B7", "targets", "record"),
                               "B9": ("B8", "targets", "record")})
ISOLATED_DEPENDS_ON = MappingProxyType({b: ((("targets", "record") if i >= SHARED_FIRST else ()) + ("canonical",) * (1 if i > 0 else 0)) for i, b in enumerate(BLOCKS)})
# Couplings that do NOT follow the block order (each is verified against the engine in tests/test_lab_core_graph.py):
#  * B2 reads the generator view window (generator.spectrum_*, 'local' to B1): the Stage-2 TX window of ext_chain.GeneratorStage is computed on it;
#  * B2 reads the target angles when tx.pattern is in use (per-target pattern readout) and propagation.c_mps (its pattern wavelength is c / f0: VAL2 fix sci-VAL2-02);
#  * B3 (the propagation: delay, range, Doppler, amplitudes) reads the target angles when tx.pattern is in use in the view of the block: the engine scene is built from
#    patterned targets (E2 TX factor) as soon as a TX pattern is on (VAL2 fix sci-VAL2-01; lab_chain.antenna_factors_active);
#  * B4 (the echo amplitudes: E3b amplitudes carry the E2 effective reflection Gamma sqrt(f_tx f_rx PLF)) reads rx.pattern (+ its aperture), rx.pol_factor and, when a pattern
#    is in use in the view of the block, the target angles;
#  * B3 ... B9 read the dense analog grid: record.oversample only when the ADC is enabled, plus the jitter / aperture guard samples.
COUPLING_DEPENDS_ON = MappingProxyType({
    "B2": ("generator.spectrum_*", "targets.enabled (which targets: per-target pattern factor and EIRP)", "targets.azimuth_deg / elevation_deg (only when tx.pattern is in use)",
           "propagation.c_mps (the pattern wavelength c / f0)",
           "K1: targets.range_m / motion / velocity_mps / osc_amplitude_m / osc_frequency_hz and record.t0_s / T_obs (scaled TX far-field verdict L-PATTERN-FARFIELD; only on the "
           "scaled scene with a TX aperture pattern the engine accepts)"),
    "B4": ("rx.pattern, rx.pattern_*_m, rx.pol_factor", "targets.azimuth_deg / elevation_deg (only when a pattern is in use in the view of the block)",
           "C1: rx.boresight_* (orientation of the receive pattern), rx.polarization_model and the polarization states rx.pol_* (the derived PLF replaces rx.pol_factor)"),
    "B3": ("record time base: adc.enabled, jitter / aperture guard samples", "targets.azimuth_deg / elevation_deg (only when tx.pattern is in use in the view of the block)"),
})
RX_ECHO_FIELDS = ("pattern", "pattern_width_m", "pattern_height_m", "pattern_diameter_m", "pol_factor",
                  # C1: the receive orientation and the polarization link enter the E2 effective reflection of the echo amplitudes (B4) like the pattern and the scalar PLF
                  "boresight_azimuth_deg", "boresight_elevation_deg", "polarization_model", "pol_tx_state", "pol_tx_angle_deg", "pol_rx_state", "pol_rx_angle_deg")
ECHO_BLOCKS = ("B4", "B5", "B6", "B7", "B8", "B9")
TIMEBASE_ADC_FIELDS = ("enabled", "jitter_sigma_s", "aperture_t_a_s")


def downstream_of(block: str) -> tuple:
    """B_k ... B9 (integrated chain)."""
    if block not in BLOCKS:
        raise LabRefusal("block", f"unknown block {block!r}")
    return BLOCKS[BLOCKS.index(block):]


def isolated_pivot(block: str, active_block: str | None = None) -> int:
    """ISOLATED mode: the index into BLOCKS of the first block that the view of `block` takes from the USER (every block of the chain before it, B4 excepted, is the canonical block
    of the scale). active_block None: the block itself (its own study). A studied block B_a: min(index of B_a, index of `block`): B_a and the blocks after it are the user's."""
    if block not in BLOCKS:
        raise LabRefusal("block", f"unknown block {block!r}")
    if active_block is not None and active_block not in BLOCKS:
        raise LabRefusal("active_block", f"must be None or one of {BLOCKS}, got {active_block!r}")
    ib = BLOCKS.index(block)
    return ib if active_block is None else min(BLOCKS.index(active_block), ib)


def invalidated_blocks(changed_field: str, mode: str = "integrated", active_block: str | None = None) -> tuple:
    """The blocks whose result is OBSOLETE after a change of `changed_field` (a path such as 'generator.f0_hz', 'targets[t1].range_m', 'record.fs_hz', 'mode'): a
    CONSERVATIVE superset of what `changed_blocks` finds on a concrete pair of states (an inactive or disabled-target field is listed here but does not move a hash).
    integrated: B_k ... B9; isolated: B_k only; isolated with a studied block B_a (`active_block`, LabState.active_block): B_k ... B9 when k >= a (the studied block and what follows
    it are the user's), B_k only when k < a; the shared scene (targets, record) B3 ... B9 in both modes; display-only fields nothing; scale and mode everything. `active_block` is
    ignored in integrated mode."""
    if mode not in MODES:
        raise LabRefusal("mode", f"must be one of {MODES}, got {mode!r}")
    if active_block is not None and active_block not in BLOCKS:
        raise LabRefusal("active_block", f"must be None or one of {BLOCKS}, got {active_block!r}")
    ia = BLOCKS.index(active_block) if (mode == "isolated" and active_block is not None) else None     # None: every block is its own study (or integrated)
    kind, blk, attr, fname, tid = _parse_path(changed_field)
    if kind == "meta":
        return ()
    if kind == "all":
        return BLOCKS
    if kind == "active":                                       # the studied block redefines the view of every block (a conservative superset: the exact set is changed_blocks)
        return BLOCKS if mode == "isolated" else ()

    def follows(k: str) -> tuple:                              # the blocks that a user's edit of block `k` reaches in isolated mode
        return downstream_of(k) if (ia is not None and ia <= BLOCKS.index(k)) else (k,)

    if kind == "shared":
        return BLOCKS[SHARED_FIRST:]
    if kind == "targets":
        if fname is not None and TargetSpec.specs()[fname]["display"]:
            return ()
        if fname in TARGET_ANGLE_FIELDS:                       # tx pattern readout (B2), the TX factor of the B3 scene (VAL2 fix sci-VAL2-01) and the echo factor (B4 ...): a conservative superset, exact in changed_blocks
            if mode == "integrated":
                return ("B2",) + BLOCKS[2:]
            b3 = ("B3",) if (ia is not None and ia <= BLOCKS.index("B2")) else ()       # B3 sees the user's TX (and its pattern) only when B1 / B2 is the studied block
            return ("B2",) + b3 + (BLOCKS[3:] if (ia is not None and ia <= BLOCKS.index("B5")) else ("B4", "B5"))     # B6 ... see the user's rx (and its pattern) when B5 is not canonical there
        if fname == "enabled":                                 # B2's per-target readouts (pattern factor, EIRP toward each target) follow WHICH targets are enabled (VAL fix ui-VAL-F03)
            return ("B2",) + BLOCKS[SHARED_FIRST:]
        return BLOCKS[SHARED_FIRST:]
    m = BLOCK_CLASSES[attr].specs()[fname]
    if m["display"]:
        return ()
    if m["local"]:                                             # a view setting: its block only; the generator window is also the window of the Stage-2 TX view of B2
        return ("B1", "B2") if attr == "generator" else (blk,)
    if attr == "rx" and fname in RX_ECHO_FIELDS:               # the echo amplitudes (B4) carry the receive pattern and the PLF
        if mode == "integrated" or (ia is not None and ia <= BLOCKS.index("B5")):
            return downstream_of("B4")
        return ("B4", "B5")
    if attr == "adc" and fname in TIMEBASE_ADC_FIELDS:         # the dense analog grid of B3 ... B7 depends on the ADC being present and on the jitter / aperture guard
        if mode == "integrated" or (ia is not None and ia <= BLOCKS.index("B8")):
            return BLOCKS[SHARED_FIRST:]
        return BLOCKS[SHARED_FIRST:BLOCKS.index("B8") + 1]
    if attr == "propagation" and fname == "c_mps":             # B2's pattern wavelength is c / f0 (VAL2 fix sci-VAL2-02 / ui-VALF-04): B2 follows c in both modes
        return ("B2",) + (downstream_of(blk) if mode == "integrated" else follows(blk))
    if mode == "isolated":
        return follows(blk)
    return downstream_of(blk)


def _canon(v):
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return "f:" + (f + 0.0).hex()
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in v.items()}
    raise TypeError(f"not hashable plain data: {type(v).__name__}")


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(_canon(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _own_payloads(state: LabState, full: bool) -> dict:
    return {b: state.block(b).payload(with_local=full) for b in BLOCKS}


# ====================================================================================================== the engine view (B1a, campaign C: RV-AUD-01 fixed at the cause)
@functools.lru_cache(maxsize=None)
def _gated_fields(cls) -> tuple:
    """(name, declared default, when) of every field of a block class that carries a `when` condition (the only fields that can be INACTIVE)."""
    return tuple((f.name, f.default, f.metadata["when"]) for f in dataclasses.fields(cls) if f.metadata.get("when"))


def _same_value(a, b) -> bool:
    """Strict equality of two field values (a bool never equals an int; None equals only None)."""
    return a is b or (type(a) is type(b) and a == b)


def _inactive_resets(b) -> dict:
    """{field: declared default} of the INACTIVE fields of block `b` whose value differs from the default. Activity is `_Block.is_active` evaluated on `b` itself (the very
    predicate of `payload`, i.e. of the hash), never on the reset values."""
    out = {}
    for name, default, when in _gated_fields(type(b)):
        if all(getattr(b, a) in v for a, v in when):
            continue
        if not _same_value(getattr(b, name), default):
            out[name] = default
    return out


def engine_view(state: LabState) -> LabState:
    """The state as the ENGINE may see it: every INACTIVE field (registry `when` not satisfied, i.e. a field the block hash leaves out) at its declared default; every active
    field, the mode, the scale, the name and the studied block unchanged. Returns `state` ITSELF (the same object) when no inactive field holds a leftover value, so the engine
    path of such a state is bit-identical by construction.

    Why (RV-AUD-01, campaign C): an inactive field is not hashed, so a value it keeps after the learner switched it off (e.g. if_chain.period_s after initial_state 'periodic' ->
    'rest') must not reach an engine object either, otherwise a cached result is shown CURRENT for a configuration the engine treats differently. lab_chain hands the engine
    `engine_view(state)` only (every builder and every block computation), so 'what the hash describes' and 'what the engine receives' are the same set of fields. The leftover
    itself stays in the user's LabState (and in its JSON): the widget keeps showing it and it becomes active again when its condition holds.
    Invariants (tested, tests/test_lab_b1a_inactive.py): block_hashes(engine_view(s)) == block_hashes(s); the active field set of every block is unchanged; engine_view is
    idempotent; a state without leftovers is returned as the same object."""
    if not isinstance(state, LabState):
        raise LabRefusal("state", f"must be a LabState, got {type(state).__name__}")
    ch = {}
    for attr in tuple(a for a in BLOCK_CLASSES if a != "targets") + ("record",):
        blk = getattr(state, attr)
        r = _inactive_resets(blk)
        if r:
            ch[attr] = dataclasses.replace(blk, **r)
    tgts, moved = [], False
    for t in state.targets.targets:
        r = _inactive_resets(t)
        if r:
            t, moved = dataclasses.replace(t, **r), True
        tgts.append(t)
    if moved:
        ch["targets"] = TargetsParams(tuple(tgts))
    return state if not ch else dataclasses.replace(state, **ch)


def inactive_leftovers(state: LabState) -> tuple:
    """The lab field paths of the INACTIVE fields of `state` that hold a value other than their declared default (what `engine_view` resets), in registry order."""
    out = []
    for attr in tuple(a for a in BLOCK_CLASSES if a != "targets") + ("record",):
        out += [f"{attr}.{n}" for n in _inactive_resets(getattr(state, attr))]
    for t in state.targets.targets:
        out += [f"targets[{t.id}].{n}" for n in _inactive_resets(t)]
    return tuple(out)


def dense_factor(state: LabState) -> int:
    """The factor of the dense analog grid actually used: record.oversample when the ADC is enabled (ADCSpec.oversample), else 1 (no ADC: the E5 samples ARE the grid)."""
    return state.record.oversample if state.adc.enabled else 1


def dense_guard_samples(state: LabState) -> int:
    """Guard samples that the engine adds on BOTH sides of the dense analog grid for gaussian jitter / aperture (0 without sampling impairments): the engine's own rule
    `ext_chain._guard_samples` evaluated on the same ADC description (ceil(max(8 sigma_jitter, t_a) / dt_dense) + 2, dt_dense = 1 / (oversample f_s))."""
    ad = state.adc
    if not ad.sampling_impairments_active:
        return 0
    jit = _ani.JitterSpec("gaussian", ad.jitter_sigma_s, None, ad.impairment_seed) if ad.jitter_sigma_s > 0.0 else _ani.JitterSpec()
    imp = _ani.Impairments(jitter=jit, aperture=_ani.ApertureSpec(ad.aperture_t_a_s))
    spec = _ec.ADCSpec(_adc.ADCConfig(ad.n_bits, ad.v_ref_v, ad.input_range), impairments_i=imp, oversample=state.record.oversample)
    return int(_ec._guard_samples(spec, 1.0 / (state.record.oversample * state.record.fs_hz)))


def min_t0_for_guard_s(state: LabState) -> float:
    """Smallest t0 [s] for which the dense analog grid (which starts `guard` samples before t0) does not start before t = 0 (the engine refuses otherwise, parameter t0_s)."""
    return dense_guard_samples(state) / (state.record.oversample * state.record.fs_hz)


def _timebase_payload(cs: LabState) -> dict:
    """The analysis time base as the dense analog grid sees it: record.fs / n / t0, the EFFECTIVE dense factor (record.oversample only when the ADC is enabled) and the
    guard samples of jitter / aperture."""
    d = cs.record.payload()
    d.pop("oversample", None)
    d["dense_factor"] = dense_factor(cs)
    d["guard_samples"] = dense_guard_samples(cs)
    return d


def _scene_payload(cs: LabState) -> dict:
    return {"targets": cs.targets.payload(), "record": _timebase_payload(cs)}


def _pattern_in_use(cs: LabState) -> bool:
    return cs.tx.pattern != "none" or cs.rx.pattern != "none"


def _echo_factor_payload(cs: LabState) -> dict:
    """What the E3b echo amplitudes (B4) carry beyond the block order: the receive pattern (+ aperture) and the PLF, and the target angles when a pattern is in use."""
    rx = cs.rx
    p = rx.payload()                                                    # active fields, C1 neutral values left out (the pre-C1 payload of every pre-C1 state)
    d = {n: p[n] for n in RX_ECHO_FIELDS if n in p}
    if _pattern_in_use(cs):
        d["angles"] = [[t.azimuth_deg, t.elevation_deg] for t in cs.targets.enabled]
    return d


def _b2_extra_payload(state: LabState) -> dict:
    """B2 own extras (NOT passed on to B3 ...): the generator view window (E1 / Stage-2 TX window) and, when tx.pattern is in use, the target angles."""
    g = state.generator
    d = {"gen_window": {n: getattr(g, n) for n in g.active_names(with_local=True) if g.specs()[n]["local"]},
         # VAL fix ui-VAL-F03: the per-target readouts of B2 (pattern factor toward each target, EIRP per target) follow WHICH targets are enabled (hash version lab-hash/3)
         "enabled_flags": [bool(t.enabled) for t in state.targets.targets]}       # positions only: a target id / name is display-only
    if state.tx.pattern != "none":
        d["target_angles"] = [[t.azimuth_deg, t.elevation_deg] for t in state.targets.enabled]
    # VAL2 fix sci-VAL2-02 (hash version lab-hash/4): the pattern wavelength shown by B2 is c / f0 (lab_chain.pattern_wavelength_m), so the propagation speed is a B2 input
    d["c_mps"] = float(state.propagation.c_mps)
    ff = _b2_farfield_payload(state)
    if ff is not None:
        d["tx_farfield"] = ff
    return d


def _b2_farfield_payload(state: LabState):
    """K1 fix K1-R01: the verdict of the K1 refusal L-PATTERN-FARFIELD (B2) reads the target kinematics (range, motion, velocity, oscillation amplitude / frequency) and the record
    window (t0, T_obs), which are not B2 fields: without them in the B2 hash a ResultCache keyed by that hash reused a B2 result across a scope-4 edit that flips the verdict.
    The payload is the list of the L-PATTERN-FARFIELD summaries evaluated on the state AS SEEN BY B2 (canonical_state(state, 'B2'), exactly what `validate` judges): [] when the
    condition holds, the refusal text (target ids, d, lambda(f_hi), R_ff, nearest R_min) when it fails, so the hash moves exactly when what B2 shows moves. None (no key, the
    pre-K1 hash bit for bit) unless the rule can apply: scaled scene, a TX pattern selected, an aperture the engine accepts (the refused 0.22 m aperture of the historical C1
    record and every pattern-free or laboratory-class state keep their reference hashes)."""
    cs = canonical_state(state, "B2")
    p = cs.tx
    if cs.scale not in PATTERN_FARFIELD_SCALES or p.pattern == "none":
        return None
    try:
        _engine_pattern(p, pattern_wavelength_m(cs))
    except _ap.PatternRefusal:
        return None
    return [f.summary for f in _pattern_farfield_findings(cs, "tx", "B2")]


def _b3_extra_payload(cs: LabState):
    """VAL2 fix sci-VAL2-01 (hash version lab-hash/4): the B3 echo amplitudes carry the E2 TX pattern factor toward each target as soon as tx.pattern is on
    (lab_chain.antenna_factors_active -> patterned_targets), so B3 reads the enabled targets' angles in ITS view of the state `cs` (canonical_state(state, 'B3'): in ISOLATED mode the
    TX is canonical, pattern 'none', unless B1 / B2 is the studied block). None when no TX pattern is in use."""
    if cs.tx.pattern == "none":
        return None
    return {"tx_target_angles": [[t.azimuth_deg, t.elevation_deg] for t in cs.targets.enabled]}


@functools.lru_cache(maxsize=4)
def _canonical_chain(scale: str) -> tuple:
    """Chain digests of the CANONICAL upstream blocks of `scale` (B4 skipped: the target list is the user's shared scene): element k = digest of B1 ... Bk (k = 0: '')."""
    st = default_state(scale)
    out = [""]
    prev = ""
    for b in BLOCKS:
        if b != "B4":
            prev = _digest({"b": b, "own": st.block(b).payload(with_local=False), "up": prev, "v": CANONICAL_VERSION})
        out.append(prev)
    return tuple(out)


# F3 (campaign C): memo of `block_hashes` by state IDENTITY. MEASURED (B2a cProfile, build_lab/B2a/verify/profile_post.txt; F3 re-measure build_lab/F3): one 'Add target' asks
# `block_hashes` ~410-500 times and one integrated edit ~880-940 times, nearly always for the SAME few LabState objects (the store's state, through ResultCache.get / status), and
# every call recomputed nine SHA-256 digests over the full payloads (the largest kernel cost outside the engine). A LabState is a frozen dataclass whose fields are frozen blocks of
# scalars / strings / tuples (nothing in it can change after __post_init__), and the hash is a pure function of its fields and of the module constants HASH_VERSION /
# CANONICAL_VERSION (the canonical chain is already lru-cached on the scale). So the answer for one live object never changes: it is stored once per object and returned as a
# FRESH dict (a caller may mutate its copy). Entry key: id(state), verified by a weak reference to the very object (an id reused by a later object never answers for it: the dead
# reference no longer returns that object) and by the two version constants. The entry is dropped when the state is garbage collected (weakref callback), so the memo holds only
# states that are alive anyway. Thread safety: plain dict get / set / pop (atomic in CPython); two threads hashing the same new state compute the same digests (deterministic) and
# the later store wins with an identical value. A state that cannot be weakly referenced (a foreign duck-typed object) is hashed without the memo. Bit-for-bit identical by
# construction (the stored digests ARE the uncached function's output); tested against hashes written by the pre-F3 code (tests/test_lab_f3_hash_memo.py).
_HASH_MEMO = {}


def _hash_memo_context() -> tuple:
    return (HASH_VERSION, CANONICAL_VERSION)


def _hash_memo_drop(key, ref):
    e = _HASH_MEMO.get(key)
    if e is not None and e[0] is ref:                                   # only the entry of THIS (now dead) object
        _HASH_MEMO.pop(key, None)


def block_hashes(state: LabState) -> dict:
    """{block: SHA-256 hex} - deterministic content hash of every block, mode aware (see CONVENTIONS['hash']). Memoized by state identity (F3, see `_HASH_MEMO`); the value is
    `_block_hashes_uncached(state)` bit for bit."""
    key = id(state)
    ctx = _hash_memo_context()
    e = _HASH_MEMO.get(key)
    if e is not None and e[0]() is state and e[1] == ctx:
        return dict(e[2])
    out = _block_hashes_uncached(state)
    try:
        ref = weakref.ref(state, functools.partial(_hash_memo_drop, key))
    except TypeError:                                                   # not weakly referenceable: no memo for it
        return out
    _HASH_MEMO[key] = (ref, ctx, MappingProxyType(dict(out)))
    return out


def _block_hashes_uncached(state: LabState) -> dict:
    """The block hashes computed from the payloads (the pre-F3 body of `block_hashes`, unchanged)."""
    full = _own_payloads(state, True)
    nl = _own_payloads(state, False)
    full["B2"] = dict(full["B2"], **_b2_extra_payload(state))
    out = {}
    chain = ""
    canon = _canonical_chain(state.scale)
    for i, b in enumerate(BLOCKS):
        cs = canonical_state(state, b)                                  # the state as seen by the block (integrated: the state itself)
        sh = _scene_payload(cs) if i >= SHARED_FIRST else None
        ef = _echo_factor_payload(cs) if b in ECHO_BLOCKS else None
        base = {"v": HASH_VERSION, "mode": state.mode, "scale": state.scale, "block": b, "own": full[b], "shared": sh, "echo": ef}
        bx = _b3_extra_payload(cs) if b == "B3" else None
        if bx is not None:
            base["b3x"] = bx
        if state.mode == "integrated":
            out[b] = _digest(dict(base, up=chain))
            chain = _digest({"b": b, "own": nl[b], "shared": sh, "echo": ef, "up": chain, **({"b3x": bx} if bx is not None else {})})
        else:
            p = isolated_pivot(b, state.active_block)
            if p == i:                                                  # no studied block before this one: its own study (the hash of every state without an active block)
                out[b] = _digest(dict(base, canon=canon[i]))
            else:                                                       # a studied block B_a before this one: the user's B_a ... B_(b-1) are its upstream; canonical before B_a
                out[b] = _digest(dict(base, canon=canon[p], up=[[j, nl[j]] for j in BLOCKS[p:i]]))
    return out


def block_hash(state: LabState, block: str) -> str:
    if block not in BLOCKS:
        raise LabRefusal("block", f"unknown block {block!r}")
    return block_hashes(state)[block]


def changed_blocks(old: LabState, new: LabState) -> tuple:
    """The blocks whose hash differs between two states (EXACT, unlike `invalidated_blocks`)."""
    a, b = block_hashes(old), block_hashes(new)
    return tuple(k for k in BLOCKS if a[k] != b[k])


def canonical_state(state: LabState, block: str) -> LabState:
    """The state in which every block UPSTREAM of `block` is the canonical block of the scale (the target list and the time base stay the user's): what an ISOLATED
    study of `block` runs on. With a studied block (`state.active_block` = B_a, a <= block) only the blocks upstream of B_a are canonical: B_a ... B_(block-1) stay the user's, so
    the blocks after the studied one follow its edits. In integrated mode, `state` itself."""
    if block not in BLOCKS:
        raise LabRefusal("block", f"unknown block {block!r}")
    if state.mode == "integrated":
        return state
    canon = default_state(state.scale)
    kw = {BLOCK_ATTR[b]: getattr(canon, BLOCK_ATTR[b]) for b in BLOCKS[:isolated_pivot(block, state.active_block)] if b != "B4"}
    return dataclasses.replace(state, **kw)


@dataclass(frozen=True, eq=False)
class CacheEntry:
    block: str
    hash: str
    result: object
    cost_class: object = None
    meta: MappingProxyType = MappingProxyType({})


class ResultCache:
    """Results keyed by (block, block hash). A result is CURRENT only when its hash is the hash of the block of the state being shown; the last stored entry of a
    block whose hash is no longer current is STALE (it may be displayed only flagged, never as current). Entries of earlier hashes are kept (up to `max_per_block`) so that
    returning to a former configuration is a cache hit. Results are treated as immutable."""

    def __init__(self, max_per_block: int = 4):
        if not isinstance(max_per_block, int) or max_per_block < 1:
            raise LabRefusal("max_per_block", "must be an integer >= 1")
        self._max = max_per_block
        self._entries = {b: [] for b in BLOCKS}

    def put(self, block: str, state: LabState, result, *, cost_class=None, meta=None) -> CacheEntry:
        if block not in BLOCKS:
            raise LabRefusal("block", f"unknown block {block!r}")
        h = block_hash(state, block)
        e = CacheEntry(block, h, result, cost_class, MappingProxyType(dict(meta or {})))
        lst = [x for x in self._entries[block] if x.hash != h]
        lst.append(e)
        self._entries[block] = lst[-self._max:]
        return e

    def get(self, block: str, state: LabState):
        """The CURRENT entry (or None)."""
        h = block_hash(state, block)
        for e in reversed(self._entries[block]):
            if e.hash == h:
                return e
        return None

    def latest(self, block: str):
        lst = self._entries[block]
        return lst[-1] if lst else None

    def status(self, block: str, state: LabState) -> str:
        """'current' | 'stale' (a result exists, none for this configuration) | 'missing'."""
        if self.get(block, state) is not None:
            return "current"
        return "stale" if self._entries[block] else "missing"

    def is_stale(self, block: str, state: LabState) -> bool:
        return self.status(block, state) == "stale"

    def stale_blocks(self, state: LabState) -> tuple:
        return tuple(b for b in BLOCKS if self.status(b, state) == "stale")

    def clear(self, blocks=None):
        for b in (BLOCKS if blocks is None else blocks):
            self._entries[b] = []


class LabListenerError(RuntimeError):
    """One or more LabStore listeners raised AFTER the new state was committed and after every listener had been notified. `.change`: the committed StateChange;
    `.errors`: the listener exceptions in subscription order. The state is NOT rolled back (it is the user's configuration); the caller shows the error."""

    def __init__(self, change, errors):
        super().__init__(f"{len(errors)} listener(s) failed after the state was committed: " + "; ".join(f"{type(e).__name__}: {e}" for e in errors))
        self.change = change
        self.errors = tuple(errors)


@dataclass(frozen=True)
class StateChange:
    old: LabState
    new: LabState
    changed: tuple                 # blocks whose hash moved (EXACT)
    paths: tuple                   # the paths that were set


_NO_BASE = object()


class _StaleRead(Exception):
    """Internal (F3): the state a change was computed from is no longer the store's state at its commit; the change is recomputed on the current state. Never escapes LabStore."""

    def __init__(self, store):
        super().__init__("stale read")
        self.store = store


class LabStore:
    """The shared mutable holder of the current LabState for the UI callbacks: read widget values -> `set` / `set_many` -> StateChange. A refused value leaves the state
    untouched (LabRefusal). Holds the ResultCache.

    ATOMICITY (F3, campaign C; R02bV-01 / R02c): `set`, `set_many`, `reset` and `update` READ the state, compute the new one from it and COMMIT it as one atomic step: the commit
    swaps the state under the store's re-entrant lock `_lock` ONLY IF the state is still the very object the change was computed from; otherwise (another thread committed in
    between) the change is recomputed from the current state and committed again. So a change computed before a concurrent commit never erases it (the R02bV-01 loss), whatever
    lock the caller holds. `replace(new)` commits a state built by the caller: its swap is atomic, but it cannot know what `new` was computed from; a caller that builds the new
    state FROM the current one uses `update(fn)` instead.
    LOCK ORDER (documented, deadlock-free by construction): `_lock` is the INNERMOST lock. It is held only around the identity check and the swap of `self.state`; no listener,
    no `_commit` wrapper (lab_app's `UI_LOCK` wrapper) and no other lock is ever entered while it is held. Any lock a caller or a wrapper holds (lab_view_a.UI_LOCK in lab_app)
    is therefore always taken BEFORE it, never after: no cycle is possible. Under lab_app, `set` / `set_many` / `reset` are serialised by lab_app's UI_LOCK wrappers (R02c), so
    their recomputation does not trigger there; `update` is NOT wrapped by lab_app (its read and compute run outside UI_LOCK, only its `_commit` is wrapped), so an `update`
    inside a LabApp, like any caller without UI_LOCK (standalone panels, unwrapped calls), IS recomputed on a concurrent commit (F3-RV-01). The compute step (`set_field` / `set_fields` / the preset / `fn`) is pure and may run more than
    once; a LabRefusal of the recomputation (e.g. an edit of a target that a concurrent Remove deleted) leaves the state untouched, as in the serial order.
    Listener order: the listeners of a commit run after its swap, outside `_lock` (as before F3, where nothing was locked); a caller that needs the listeners of concurrent
    commits in commit order holds its own outer lock around the call (lab_app: UI_LOCK)."""

    def __init__(self, state: LabState | None = None, cache: ResultCache | None = None):
        self.state = state if state is not None else LabState()
        self.cache = cache if cache is not None else ResultCache()
        self._listeners = []
        self._lock = threading.RLock()
        self._tls = threading.local()                       # .base: the state the change being committed on THIS thread was computed from (_NO_BASE: unconditional)

    def subscribe(self, fn):
        self._listeners.append(fn)

    def _transact(self, compute, paths, *, conditional: bool = True) -> StateChange:
        """Read -> compute -> commit, atomic (see the class docstring). `compute(base)` -> the new LabState; `paths(base)` or a tuple -> the paths of the StateChange."""
        while True:
            base = self.state
            new = compute(base)
            prev = getattr(self._tls, "base", _NO_BASE)
            self._tls.base = base if conditional else _NO_BASE
            try:
                return self._commit(new, paths(base) if callable(paths) else paths)       # `_commit` may be an instance wrapper (lab_app): it ends in the method below
            except _StaleRead as exc:
                if exc.store is not self:
                    raise
            finally:
                self._tls.base = prev

    def _commit(self, new: LabState, paths) -> StateChange:
        base = getattr(self._tls, "base", _NO_BASE)
        self._tls.base = _NO_BASE                            # consumed: a commit made by a listener of this one carries its own base
        with self._lock:                                     # innermost: the identity check and the swap only
            old = self.state
            if base is not _NO_BASE and old is not base:
                raise _StaleRead(self)
            self.state = new
        ch = StateChange(old, new, changed_blocks(old, new), tuple(paths))
        errors = []
        for fn in list(self._listeners):                     # every listener is notified, whatever an earlier one raised
            try:
                fn(ch)
            except Exception as exc:                         # noqa: BLE001 - re-raised below as one LabListenerError
                errors.append(exc)
        if errors:
            raise LabListenerError(ch, errors)
        return ch

    def set(self, path: str, value) -> StateChange:
        return self._transact(lambda st: set_field(st, path, value), (path,))

    def set_many(self, items) -> StateChange:
        """ATOMIC multi-field change (`set_fields`): every item or none; dependent pairs (waveform kind and phase model, a target's range and amplitude) change together."""
        pairs = list(dict(items).items())
        return self._transact(lambda st: set_fields(st, pairs), [p for p, _ in pairs])

    def replace(self, new: LabState) -> StateChange:
        """Commit a state built by the caller (atomic swap; see the class docstring: a state computed FROM the current one goes through `update`)."""
        return self._transact(lambda st: new, ("state",), conditional=False)

    def update(self, fn, paths=("state",)) -> StateChange:
        """F3: commit `fn(current state)` atomically (read -> compute -> commit, recomputed on the current state when another commit came in between). `fn` must be PURE (it may
        run more than once) and return a LabState; a LabRefusal it raises leaves the state untouched."""
        return self._transact(fn, tuple(paths))

    def reset(self, preset: str | None = None) -> StateChange:
        """Reset to a preset (default: the default scene of the current scale), keeping the mode and the studied block (the learner's scope does not change by a reset)."""
        def compute(st):
            new = preset_state(preset) if preset is not None else default_state(st.scale)
            return dataclasses.replace(new, mode=st.mode, active_block=st.active_block)
        return self._transact(compute, ("state",))

    def status(self, block: str) -> str:
        return self.cache.status(block, self.state)


# ====================================================================================================== presets
def _refl_polar(g):
    g = complex(g)
    return abs(g), math.atan2(g.imag, g.real) if g != 0 else 0.0


def _targets_from_scene(scene) -> TargetsParams:
    from . import motion_target as mt
    out = []
    for i, s in enumerate(scene.targets):
        tr = s.trajectory
        mag, ph = _refl_polar(s.reflection)
        kw = dict(id=f"t{i + 1}", enabled=True, reflection_mag=min(mag, 1.0), reflection_phase_rad=ph, rcs_m2=float(s.rcs_ref_m2))
        if isinstance(tr, mt.StaticTrajectory):
            out.append(TargetSpec(name="static target", motion="static", range_m=tr.range_m, **kw))
        elif isinstance(tr, mt.ConstantVelocityTrajectory):
            out.append(TargetSpec(name="constant-velocity target", motion="constant_velocity", range_m=tr.range_ref_m, velocity_mps=tr.velocity_mps, **kw))
        else:
            out.append(TargetSpec(name="oscillating target", motion="oscillating", range_m=tr.range_mean_m, osc_amplitude_m=tr.amplitude_m, osc_frequency_hz=tr.frequency_hz,
                                  osc_phase_rad=tr.phase_rad, **kw))
    return TargetsParams(tuple(out))


def _generator_from_scene(scene, base: GeneratorParams) -> GeneratorParams:
    w = scene.waveform
    pm = scene.phase_model or "vco"
    if isinstance(w, _wf.CWWaveform):
        return dataclasses.replace(base, kind="cw", f0_hz=float(w.f0), phase_model="vco", phi0_rad=float(scene.phi0))
    if isinstance(w, _wf.SteppedFrequencyWaveform):
        return dataclasses.replace(base, kind="sfcw", f0_hz=float(w.f0), sfcw_step_hz=float(w.df), sfcw_n_steps=int(w.N), sfcw_t_step_s=float(w.T_step),
                                   phase_model=pm, phi0_rad=float(scene.phi0))
    c = w.cfg
    return dataclasses.replace(base, kind=c.waveform, f0_hz=float(c.f0), bandwidth_hz=float(c.B), chirp_s=float(c.Tc), idle_s=float(c.T_idle), k_v_hz_per_v=float(c.K_v),
                               v0_v=float(c.V0), phase_model=pm, phi0_rad=float(scene.phi0))


def _stage_by_name(chain, name):
    for s in chain.stages if chain is not None else ():
        if s.name == name:
            return s
    return None


def _dsp_from_step(step, slope_hz_per_s, base: DSPParams) -> DSPParams:
    p = dict(step.params)
    kw = dict(route=step.route)
    if isinstance(p.get("window"), str):
        kw["window"] = p["window"]
    if isinstance(p.get("n_fft"), (int, np.integer)) and not isinstance(p.get("n_fft"), bool):
        kw["n_fft"] = int(p["n_fft"])
    if p.get("dc") in ("none", "fit"):
        kw["dc"] = p["dc"]
    if "taper_correction" in p:
        kw["taper_correction"] = bool(p["taper_correction"])
    if "beat_sign" in p and p["beat_sign"] is not None:
        want = -1 if slope_hz_per_s > 0 else 1
        kw["beat_sign"] = "project_convention" if int(p["beat_sign"]) == want else "reversed"
    if p.get("range_m") is not None:
        kw["declared_range_m"] = float(p["range_m"])
    if p.get("t_keep_start_s") is not None:
        kw["keep_start_s"], kw["keep_stop_s"] = float(p["t_keep_start_s"]), float(p["t_keep_stop_s"])
    rw = p.get("record_window_s")
    if rw is not None:
        kw["record_start_s"], kw["record_stop_s"] = float(rw[0]), float(rw[1])
    br = p.get("fit_bracket_hz", p.get("f_bracket_hz"))
    if br is not None:
        kw["f_bracket_lo_hz"], kw["f_bracket_hi_hz"] = float(br[0]), float(br[1])
    if p.get("plan") is not None:
        kw["sfcw_settle_s"], kw["sfcw_max_range_m"] = float(p["plan"].settle_s), float(p["plan"].max_range_m)
    if p.get("segment_length") is not None:
        kw["stft_segment_length"], kw["stft_hop"] = int(p["segment_length"]), int(p["hop"])
    return dataclasses.replace(base, **kw)


def _state_from_scenario(sc, scale: str, name: str) -> LabState:
    """The LabState equivalent of an ext_chain.Scenario built by ext_reference (every field read from the engine objects)."""
    m = sc.mixer
    scene = m.scene
    base = LabState()
    gen = _generator_from_scene(scene, base.generator)
    tx = base.tx
    if (scene.tx_config is None) != (scene.antenna_config is None):
        raise LabRefusal("tx.chain_declared", "a scene with only one of tx_config / antenna_config is not representable (the lab declares the transmit chain as a whole)")
    if scene.tx_config is None:                                         # no transmit chain: only A_in acts (the CW laboratory reference)
        tx = dataclasses.replace(tx, chain_declared=False)
    else:
        tx = dataclasses.replace(tx, chain_declared=True, gain_db=float(scene.tx_config.gain_db), phase_rad=float(scene.tx_config.phase_rad),
                                 r_load_ohm=float(scene.tx_config.R_load), antenna_directivity_dbi=float(scene.antenna_config.directivity_dbi),
                                 antenna_efficiency=float(scene.antenna_config.efficiency))
    tx = dataclasses.replace(tx, a_in_v=float(scene.A_in))
    prop = PropagationParams(c_mps=float(scene.c), delay_model=scene.delay_model)
    a = m.antenna
    rx = dataclasses.replace(base.rx, gain_dbi=10.0 * math.log10(a.gain), f_ref_hz=float(a.f_ref_hz), law=a.law, aperture_size_m=a.aperture_size_m)
    ch = m.chain
    if ch is None:
        raise LabRefusal("rx", "a scene without a receiver chain is not representable (the lab always declares the receive chain)")
    if ch is not None:
        lna, cab, ph = _stage_by_name(ch, "LNA"), _stage_by_name(ch, "cable"), _stage_by_name(ch, "phase stage")
        tr = next((s for s in ch.stages if "transformer" in s.name), None)
        rx = dataclasses.replace(rx, reference_impedance_ohm=float(ch.reference_impedance_ohm), lna_gain_db=lna.gain_db if lna else 0.0,
                                 cable_loss_db=-cab.gain_db if cab else 0.0, phase_stage_rad=float(ph.insertion_phase_rad) if ph else 0.0,
                                 matching_r_out_ohm=float(tr.r_out_ohm) if tr is not None and tr.r_out_ohm is not None else None)
    if m.stage4_noise is not None:
        rx = dataclasses.replace(rx, noise_enabled=True, noise_bandwidth_hz=float(m.stage4_noise.noise_bandwidth_hz),
                                 antenna_temperature_k=float(m.stage4_noise.antenna_temperature_k))
    mx = m.mixer
    kw = dict(architecture="iq" if m.iq is not None else "real", model=mx.model, if_impedance_ohm=float(mx.if_impedance_ohm), lo_phase_rad=float(mx.lo_phase_rad),
              output=m.output)
    if mx.model == "multiplier":
        kw.update(k_m_per_v=float(mx.k_m_per_v), lo_amplitude_v=float(mx.lo_amplitude_v))
    else:
        kw.update(conversion_gain_db=float(mx.conversion_gain_db), sum_to_difference_ratio=mx.sum_to_difference_ratio)
    if m.iq is not None:
        kw.update(iq_gain_error=float(m.iq.gain_error), iq_phase_error_rad=float(m.iq.phase_error_rad), iq_dc_offset_i_v=float(m.iq.dc_offset_i_v),
                  iq_dc_offset_q_v=float(m.iq.dc_offset_q_v))
    if m.delays is not None:
        kw.update(rx_delay_s=float(m.delays.rx_delay_s), lo_delay_s=float(m.delays.lo_delay_s))
    if m.noise is not None:
        n = m.noise
        kw.update(noise_mode=n.mode, noise_seed=int(n.seed), noise_additive_density_v2_hz=float(n.additive_density_v2_hz), noise_additive_band_hz=n.additive_band_hz,
                  noise_stage4_budget=bool(n.stage4_budget))
    lk = m.leakage
    if lk is not None and not lk.empty:                                 # C1: one leakage path and at most one feedthrough path are representable; anything else is refused by name
        if len(lk.paths) != 1 or len(lk.feedthrough) > 1:
            raise LabRefusal("mixer.leakage_enabled", f"{len(lk.paths)} leakage path(s) and {len(lk.feedthrough)} feedthrough path(s): the lab state holds exactly one path and at most "
                                                      "one feedthrough")
        p0 = lk.paths[0]
        kw.update(leakage_enabled=True, leak_mechanism=p0.mechanism, leak_amplitude_v=float(p0.amplitude_v), leak_phase_rad=float(p0.phase_rad), leak_delay_s=float(p0.delay_s),
                  leak_lo_port=p0.lo_port)
        if lk.feedthrough:
            f0 = lk.feedthrough[0]
            kw.update(feedthrough_enabled=True, feed_source=f0.source, feed_voltage_ratio=float(f0.voltage_ratio), feed_phase_rad=float(f0.phase_rad))
    mixer = dataclasses.replace(base.mixer, **kw)
    ifp = IFParams()
    if sc.if_spec is not None:
        s = sc.if_spec
        c = s.chain
        post_n = 0
        if c.post:                                                      # C1: N post sections IDENTICAL to the LPF design are representable (if_chain.post_sections)
            same = all((p.family, p.order, p.fc_hz, p.ripple_db) == (c.lpf.family, c.lpf.order, c.lpf.fc_hz, c.lpf.ripple_db) for p in c.post) if c.lpf is not None else False
            if not same or len(c.post) > IF_MAX_POST_SECTIONS:
                raise LabRefusal("if_chain.post", "post-sections of the IF chain are representable only as at most "
                                                  f"{IF_MAX_POST_SECTIONS} sections identical to the low-pass design (if_chain.post_sections)")
            post_n = len(c.post)
        kw = dict(enabled=True, post_sections=post_n, lpf_family=c.lpf.family, lpf_order=int(c.lpf.order), lpf_fc_hz=float(c.lpf.fc_hz), gain_v=float(c.gain_v),
                  e_n_v_per_sqrt_hz=float(c.e_n_v_per_sqrt_hz), output_tolerance_v=float(s.output_tolerance_v), initial_state=s.initial_state, period_s=s.period_s,
                  noise=s.noise, oscillating_swept=getattr(s, "oscillating_swept", "refuse"), settling_policy=s.settling_policy, settling_ratio=float(s.settling_ratio),
                  input_error_bound_v=s.input_error_bound_v)
        if c.lpf.family == "chebyshev1" and c.lpf.ripple_db is not None:
            kw["lpf_ripple_db"] = float(c.lpf.ripple_db)
        if c.hpf is not None:
            kw.update(hpf_enabled=True, hpf_family=c.hpf.family, hpf_order=int(c.hpf.order), hpf_fc_hz=float(c.hpf.fc_hz))
        ifp = IFParams(**kw)
    adc = ADCParams(enabled=False)
    oversample = 1
    if sc.adc is not None:
        a_ = sc.adc
        adc = ADCParams(enabled=True, n_bits=int(a_.config.n_bits), v_ref_v=float(a_.config.v_ref_v), input_range=a_.config.input_range, clock=a_.clock,
                        analog_noise_sigma_v=a_.analog_noise_sigma_v)
        oversample = int(a_.oversample)
    dsp = DSPParams()
    if sc.dsp:
        slope = float(getattr(scene.waveform, "cfg", None).B / scene.waveform.cfg.Tc) if hasattr(scene.waveform, "cfg") else 0.0
        dsp = _dsp_from_step(sc.dsp[0], slope, dsp)
    rec = RecordParams(fs_hz=float(sc.fs_hz), n_samples=int(sc.n_samples), t0_s=float(sc.t0_s), oversample=oversample)
    return LabState(gen, tx, prop, _targets_from_scene(scene), rx, mixer, ifp, adc, dsp, rec, "integrated", scale, name)


def reference_preset_names() -> tuple:
    """Names of the ext_reference scenarios that exist as presets ('ref_<waveform>_<architecture>_<scene>_<scale>_<if|noif>')."""
    return tuple(_er.names())


def edusim_preset_names() -> tuple:
    from . import edusim as _es
    return tuple("edusim_" + n for n in _es.PRESET_NAMES)


def preset_names() -> tuple:
    return reference_preset_names() + edusim_preset_names()


@functools.lru_cache(maxsize=128)
def _preset_cached(name: str) -> LabState:
    """The preset = its source scenario (`_preset_source`) plus, on a scaled preset, the scale-aware aperture rule on its INACTIVE pattern sides (B2p, `_scaled_aperture_rule`)."""
    return _scaled_aperture_rule(_preset_source(name))


def _preset_source(name: str) -> LabState:
    """The preset exactly as its source defines it (ext_reference scenario / edusim wave-1 preset), before the B2p aperture rule."""
    if name.startswith("edusim_"):
        return _edusim_state(name[len("edusim_"):])
    if name in _er.names():
        r = _er.by_name(name)
        return _state_from_scenario(r.scenario, "scaled_educational" if r.scale == "scaled" else "lab_class_example", name)
    raise LabRefusal("preset", f"unknown preset {name!r}; see preset_names()")


def preset_state(name: str) -> LabState:
    """The named preset as a LabState (immutable). 'ref_...': read from the ext_reference scenario of that name (the 0.2 Hz reference scenarios); 'edusim_...': from the
    edusim wave-1 presets (stationary targets, real channel, no ADC)."""
    return _preset_cached(name)


def default_state(scale: str = "lab_class_example") -> LabState:
    """The default scene of a scale = the sawtooth, I/Q, single oscillating target, no IF chain reference preset."""
    if scale not in SCALES:
        raise LabRefusal("scale", f"must be one of {SCALES}, got {scale!r}")
    return _default_cached(scale)


@functools.lru_cache(maxsize=4)
def _default_cached(scale: str) -> LabState:
    """The default scene = `_default_base(scale)` plus, on the scaled scene, the aperture rule (B1a; since B2p the scaled presets carry it too, so on the scaled scene the
    base already holds it and the rule is idempotent)."""
    # B1a (I1-RV-02) / B2p (B1b-OPEN-1, B1a-REV-02): the INACTIVE aperture sizes of the pattern sides in SCALED_APERTURE_SIDES take the scaled rule of
    # `scaled_aperture_defaults_m` (a whole number of scaled wavelengths), so that choosing a pattern is not refused for an aperture below one wavelength. Inactive while the
    # pattern is 'none': no hash, no engine object and no result changes.
    return _scaled_aperture_rule(_default_base(scale))


@functools.lru_cache(maxsize=4)
def _default_base(scale: str) -> LabState:
    """The default scene of a scale before the aperture rule of `_default_cached` (the base of the edusim presets): the reference preset, the scaled IF values of
    ped-VAL-01. Since B2p the scaled reference preset itself carries the aperture rule, so this base holds it on the scaled scene."""
    s = preset_state("ref_sawtooth_iq_single_" + ("lab" if scale == "lab_class_example" else "scaled") + "_noif")
    if scale == "scaled_educational":
        # VAL fix ped-VAL-01: the IF chain is DISABLED by default, but the values it takes when the learner ticks 'enabled' are those of the scaled IF reference (3 kHz corner,
        # 5 V output tolerance) instead of the laboratory-class 800 Hz / 0.5 V, which the scaled beat (720 to 750 Hz) makes the engine refuse. Inactive fields do not enter any hash.
        ref = preset_state("ref_sawtooth_iq_single_scaled_if").if_chain
        s = dataclasses.replace(s, if_chain=dataclasses.replace(s.if_chain, lpf_fc_hz=ref.lpf_fc_hz, output_tolerance_v=ref.output_tolerance_v))
    return dataclasses.replace(s, name="default " + scale)


# B1a (I1-RV-02) / B2p (B1b-OPEN-1, B1a-REV-02): the pattern sides whose INACTIVE aperture follows the scaled rule on every scaled-educational state the lab builds (the default
# scene and every scaled preset). B1a applied it to the TRANSMIT side of the default scene only; B2p extends it to the RECEIVE side and to the 27 scaled presets (24 ref_*_scaled_*,
# 3 edusim_*), so that choosing a TX pattern on any of them is not refused for an aperture below one scaled wavelength (antenna_pattern.MIN_APERTURE_WAVELENGTHS = 1).
# B2p fix pass 2 (B2p-REV-01, MAJOR) had taken the RECEIVE side out of the rule because the far-field indicators of scopes 4 / 5 did not see a receive PATTERN's aperture.
# B2x (2026-11-30): lab_text_b._aperture_sizes now uses max(rx.aperture_size_m, largest dimension of the selected receive pattern), so an RX pattern on a scaled state is ACCEPTED
# (2 m = 2 scaled wavelengths) and V4/V5-FARFIELD are EVALUATED (VIOLATED: every scaled target lies in the near field of a 2 m aperture). B1a-REV-02 closed.
# B2x fix pass 3 (B2x-REV-01, MAJOR, 2026-11-30): the RECEIVE side is taken OUT of the rule again (interim gate). lab_chain.build_receive_antenna gives the B5 engine port only
# rx.aperture_size_m, never the pattern's size, so on a scaled state with an accepted RX pattern the engine neither flags out_of_domain_any nor masks the IF record: scopes 7-9
# showed B7 / B8 / B9 results of a near-field configuration as EVALUATED (the same 2 m declared as rx.aperture_size_m masks 20000/20000 IF samples and refuses B9). With the
# receive side out of the rule the inactive RX aperture keeps 0.22 m (< 1 scaled wavelength), so choosing an RX pattern on a scaled state is REFUSED by name (antenna_pattern
# minimum aperture) instead of being computed outside the model: B1a-REV-02 is RE-OPENED (explicit gap) until the owner of lab_chain.py applies
# build_lab/B2x/proposed_lab_chain_b5.py (B2x DECISIONS); then the receive side may be put back. lab_text_b keeps the B2x indicator (d_rx = max(declared, pattern)) and notes.
# tests/test_lab_b2x_gate.py, tests/test_lab_b2p_apertures.py::test_b2p_rev_01_guard_... and tests/test_lab_b2x_rx_aperture.py pin this contract.
# K1 (researcher decision G-02, 2026-12-01; docs/DECISIONS.md [lab-K1]): the TRANSMIT side is taken OUT of the rule as well, so the rule applies to NO side. Every scaled default /
# preset again holds the historical inactive 0.22 m TX aperture of the pre-B2p lab (the C1 reference build_lab/C1/baseline_pre_c1.json, unchanged). The 2 m rule made a TX pattern
# legal as an aperture (2 >= 1 scaled wavelength) while every scaled target lay deep in its near field (2 d^2 / lambda >= 8 m against ~1 m). The scaled scene now REFUSES a TX
# aperture pattern by name: below one wavelength with the existing L-PATTERN-APERTURE, at or above it, when the far-field condition fails, with L-PATTERN-FARFIELD
# (`_pattern_farfield_findings`); a scaled TX pattern whose far-field condition holds stays accepted. `scaled_aperture_defaults_m` and `_scaled_aperture_rule` are kept as
# documented, UNUSED machinery (compatibility: a side put back into this tuple restores the rule); laboratory-class states were never touched by it (the same objects).
SCALED_APERTURE_SIDES = ()
_APERTURE_FIELDS = ("pattern_width_m", "pattern_height_m", "pattern_diameter_m")
_SCALED_REFERENCE_PRESET = "ref_sawtooth_iq_single_scaled_noif"


def scaled_aperture_defaults_m(side: str = "tx", lam_s_m: float = None) -> dict:
    """{aperture field: default [m]} of a pattern side of the scaled educational scene. RULE (B1a, I1-RV-02): each lab-class default aperture dimension d_lab of that side,
    expressed in wavelengths of the lab-class scene (lambda_lab = c / f0 = pattern_wavelength_m of the lab-class default scene), rounded UP to a whole number of wavelengths,
    times the wavelength of the scaled scene: d_s = ceil(d_lab / lambda_lab) lambda_s, and never below ceil(antenna_pattern.MIN_APERTURE_WAVELENGTHS) lambda_s.
    lambda_s = `lam_s_m` (B2p: the pattern wavelength of the scaled state the rule is applied to) or, when omitted, the pattern wavelength of the scaled reference preset
    (B1a). With the EXAMPLE values: d_lab = 0.22 m (both sides), lambda_lab = 0.1396 m (1.58 wavelengths) -> 2 wavelengths -> d_s = 2 m (lambda_s = 1000 m/s / 1 kHz = 1 m on
    every scaled preset). The scaled pattern is therefore valid (>= 1 wavelength, the engine's PROJECT CONVENTION) and of the same electrical order as the lab-class one
    (2 versus 1.58 wavelengths: an EDUCATIONAL choice, not a measured antenna).
    K1 (G-02, 2026-12-01): UNUSED since SCALED_APERTURE_SIDES = () - no default or preset takes these values any more (the scaled TX default is the historical 0.22 m); kept for
    compatibility and documentation only. A 2 m scaled aperture is legal as an aperture but puts every scaled target in its near field (L-PATTERN-FARFIELD)."""
    if side not in ("tx", "rx"):
        raise LabRefusal("side", f"must be 'tx' or 'rx', got {side!r}")
    lab = default_state("lab_class_example")
    lam_lab = pattern_wavelength_m(lab)
    lam_s = pattern_wavelength_m(_preset_source(_SCALED_REFERENCE_PRESET)) if lam_s_m is None else float(lam_s_m)
    n_min = math.ceil(_ap.MIN_APERTURE_WAVELENGTHS)
    return {n: max(math.ceil(getattr(getattr(lab, side), n) / lam_lab), n_min) * lam_s for n in _APERTURE_FIELDS}


def _scaled_aperture_rule(st: LabState) -> LabState:
    """B2p: `st` with the scaled aperture rule on every side of SCALED_APERTURE_SIDES whose pattern is 'none' (its aperture fields INACTIVE: no hash, no engine object, no
    result changes); lambda_s = pattern_wavelength_m(st). A side whose pattern is ACTIVE keeps the state's own aperture (never changed: it is a physical input of that state).
    A lab-class state is returned unchanged (the same object); so is a state that already holds the rule (idempotent)."""
    if st.scale != "scaled_educational":
        return st
    lam = pattern_wavelength_m(st)
    changes = {}
    for side in SCALED_APERTURE_SIDES:
        blk = getattr(st, side)
        if blk.pattern != "none":
            continue
        dims = scaled_aperture_defaults_m(side, lam)
        if any(getattr(blk, n) != v for n, v in dims.items()):
            changes[side] = dataclasses.replace(blk, **dims)
    return dataclasses.replace(st, **changes) if changes else st


def _edusim_state(pname: str) -> LabState:
    from . import edusim as _es
    p = _es.preset(pname)
    sc = p.scene
    scaled = sc.c_m_per_s != C0
    # built on `_default_base` (B1a); since B2p `_preset_cached` applies the scaled aperture rule to the scaled edusim presets too (their apertures are inactive)
    base = dataclasses.replace(_default_base("scaled_educational" if scaled else "lab_class_example"), name="edusim_" + pname)
    if sc.waveform == "cw":
        gen = dataclasses.replace(base.generator, kind="cw", f0_hz=float(sc.f0_hz), phase_model="vco")
    else:
        gen = dataclasses.replace(base.generator, kind="sawtooth", f0_hz=float(sc.f0_hz), bandwidth_hz=float(sc.bandwidth_hz), chirp_s=float(sc.chirp_s), idle_s=float(sc.idle_s),
                                  k_v_hz_per_v=float(sc.k_v_hz_per_v), phase_model="vco")
    tg = TargetsParams(tuple(TargetSpec(id=f"t{i + 1}", name=f"stationary target {i + 1}", motion="static", range_m=float(r), reflection_mag=abs(complex(g)),
                                        reflection_phase_rad=_refl_polar(g)[1]) for i, (r, g) in enumerate(sc.targets)))
    # the edusim engine objects (edusim.stage5_config): TxConfig(13 dB, 0.7 rad, 50 ohm) + AntennaConfig(20 dBi, 0.8) with A_in = 0.3 V in EVERY scene; ReceiveAntennaConfig(10, f0,
    # law) without an aperture size; the chain LNA 20 dB / cable -3 dB / 1:4 transformer (200 ohm) / phase pi/3; MixerConfig('multiplier', k_m 2, lo 0.5 V, lo phase 0)
    tx = dataclasses.replace(base.tx, chain_declared=True, gain_db=13.0, phase_rad=0.7, r_load_ohm=50.0, antenna_directivity_dbi=20.0, antenna_efficiency=0.8, a_in_v=0.3)
    rx = dataclasses.replace(base.rx, gain_dbi=10.0, f_ref_hz=float(sc.f0_hz), law=sc.antenna_law, aperture_size_m=None, lna_gain_db=20.0, cable_loss_db=3.0,
                             phase_stage_rad=math.pi / 3.0, matching_r_out_ohm=200.0, reference_impedance_ohm=50.0)
    mixer = dataclasses.replace(base.mixer, architecture="real", model="multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=0.0, if_impedance_ohm=50.0,
                                rx_delay_s=float(sc.rx_delay_s), lo_delay_s=float(sc.lo_delay_s))
    f = p.lpf
    ifp = IFParams(enabled=True, lpf_family=f.family, lpf_order=int(f.order), lpf_fc_hz=float(f.fc_hz), output_tolerance_v=float(sc.output_tolerance_v), gain_v=float(p.gain_v),
                   oscillating_swept="refuse", settling_policy="flag")
    if p.hpf is not None:
        ifp = dataclasses.replace(ifp, hpf_enabled=True, hpf_family=p.hpf.family, hpf_order=int(p.hpf.order), hpf_fc_hz=float(p.hpf.fc_hz))
    rec = RecordParams(fs_hz=1.0 / float(sc.t_step_s), n_samples=int(sc.n_samples), t0_s=float(sc.t_start_s), oversample=1)
    return dataclasses.replace(base, generator=gen, tx=tx, propagation=PropagationParams(c_mps=float(sc.c_m_per_s)), targets=tg, rx=rx, mixer=mixer, if_chain=ifp,
                               adc=ADCParams(enabled=False), dsp=DSPParams(), record=rec, mode="integrated")


# ====================================================================================================== validation
@dataclass(frozen=True)
class Finding:
    """One validation finding. `id`: the support-matrix id (SUPPORT_MATRIX) or an 'L-...' lab rule; `status` in STATUSES; `parameter`: the NAMED PARAMETER of the engine refusal
    (None for SUPPORTED / MODEL / DERIVED_CONDITIONAL / NOT_EVALUATED without one); `controls`: the lab field paths to disable / flag in the UI; `reason`: the live text of the
    matrix entry (or the lab rule); `source`: 'ext_chain.SUPPORT_MATRIX' | 'lab' | 'engine constructor'; `informational`: a note that does not move the block status;
    `expected_run`: 'REFUSED_AT_RUN' with the parameter when a run is EXPECTED to be refused although the combination is constructible."""
    id: str
    block: str
    status: str
    parameter: object
    summary: str
    reason: str
    controls: tuple = ()
    source: str = "lab"
    informational: bool = False
    expected_run: object = None


@dataclass(frozen=True)
class BlockStatus:
    block: str
    status: str
    findings: tuple
    runnable: bool
    blocked_by: object = None


@dataclass(frozen=True, eq=False)
class ValidationReport:
    """Status of every block and the findings of every combination. `certified` is ALWAYS False (nothing is certified). SYNTHETIC."""
    mode: str
    blocks: MappingProxyType
    findings: tuple
    certified: bool = False
    label: str = LABEL
    validity_note: str = VALIDITY_NOTE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS

    def status_of(self, block: str) -> str:
        return self.blocks[block].status

    def refused(self) -> tuple:
        return tuple(f for f in self.findings if f.status == "REFUSED")

    def ids(self) -> frozenset:
        return frozenset(f.id for f in self.findings)

    def by_id(self, fid: str):
        return tuple(f for f in self.findings if f.id == fid)

    def disabled_controls(self) -> dict:
        """{lab field path: reason} of the controls a REFUSED finding implicates (the UI disables or flags them with the reason)."""
        out = {}
        for f in self.refused():
            for c in f.controls:
                out.setdefault(c, f"REFUSED ({f.parameter}): {f.summary}")
        return out


_MATRIX = None


def _matrix() -> dict:
    global _MATRIX
    if _MATRIX is None or len(_MATRIX) != len(_ec.SUPPORT_MATRIX):
        _MATRIX = {e.id: e for e in _ec.SUPPORT_MATRIX}
    return _MATRIX


def _mk(rid, block, status, summary, *, matrix=None, parameter=None, controls=(), informational=False, expected_run=None, reason=None):
    src = "lab"
    txt = reason or summary
    if matrix is not None:
        e = _matrix().get(matrix)
        if e is None:
            raise LabRefusal("support_matrix", f"entry {matrix!r} is not in the live ext_chain.SUPPORT_MATRIX")
        txt = e.reason
        if parameter is None and status == "REFUSED":
            parameter = e.parameter
        src = "ext_chain.SUPPORT_MATRIX"
    return Finding(rid, block, status, parameter, summary, txt, tuple(controls), src, informational, expected_run)


def _osc_targets(st):
    return tuple(t for t in st.targets.enabled if t.motion == "oscillating")


def _max_range_in_record_m(t: TargetSpec, rec: RecordParams) -> float:
    """The largest range a target reaches inside the record [t0, t0 + T_obs] (static: its range; constant velocity: R0 + v t at the ends, t0 INCLUDED; oscillating: R_mean + x_r)."""
    if t.motion == "constant_velocity":
        return max(t.range_m + t.velocity_mps * rec.t0_s, t.range_m + t.velocity_mps * (rec.t0_s + rec.t_obs_s), 0.0)
    return t.max_range_m


def _beat_max_hz(st: LabState):
    """Nominal maximum beat of a chirp scene, S tau_max + max |f_D| = |-2 S R_max / c| + |-2 v_max / lambda| with the engine helpers `dsp_radar.beat_frequency` /
    `doppler_from_velocity` (nominal slope B / Tc, lambda = c / f0, R_max the largest range reached inside the record INCLUDING t0, v_max the peak speed); the N-ADC-ALIAS
    indicator, an advisory: the engine reports the same quantity at run time and stays authoritative."""
    g = st.generator
    if g.kind not in _CHIRP or not st.targets.enabled:
        return None
    c = st.propagation.c_mps
    lam = c / g.f0_hz
    r_max = max(_max_range_in_record_m(t, st.record) for t in st.targets.enabled)
    v_max = max(t.peak_speed_mps for t in st.targets.enabled)
    return abs(float(_dr.beat_frequency(r_max, 0.0, g.slope_hz_per_s, lam, c))) + abs(float(_dr.doppler_from_velocity(v_max, lam)))


def pattern_wavelength_m(st: LabState) -> float:
    """The wavelength at which the E2 patterns are built: c / f0, f0 the LOWEST frequency of the generator (CW carrier, sweep start, first SFCW step): the most demanding
    case of the 'aperture >= 1 wavelength' rule of antenna_pattern; the compute layer builds the patterns at this wavelength (a single-wavelength idealization)."""
    return st.propagation.c_mps / st.generator.f0_hz


_PATTERN_LAB_FIELD = MappingProxyType({"width_m": "pattern_width_m", "height_m": "pattern_height_m", "diameter_m": "pattern_diameter_m"})


def _engine_pattern(p, lam):
    """The antenna_pattern object of a tx / rx pattern block (None for 'none'); PatternRefusal propagates."""
    if p.pattern == "rectangular_aperture":
        return _ap.RectangularAperturePattern(p.pattern_width_m, p.pattern_height_m, lam)
    if p.pattern == "circular_aperture":
        return _ap.CircularAperturePattern(p.pattern_diameter_m, lam)
    return None


def _pattern_aperture_findings(st: LabState, side: str, block: str) -> list:
    p = getattr(st, side)
    if p.pattern == "none":
        return []
    try:
        _engine_pattern(p, pattern_wavelength_m(st))
    except _ap.PatternRefusal as exc:
        field_ = _PATTERN_LAB_FIELD.get(exc.parameter)
        return [_mk("L-PATTERN-APERTURE", block, "REFUSED", f"{side} {p.pattern.replace('_', ' ')}: {str(exc).split(': ', 1)[-1]} (lambda = c / f0 = {pattern_wavelength_m(st):.6g} m)",
                    parameter=exc.parameter, controls=((f"{side}.{field_}",) if field_ else ()) + (f"{side}.pattern", "generator.f0_hz", "propagation.c_mps"),
                    reason=f"antenna_pattern: each aperture dimension must be >= {_ap.MIN_APERTURE_WAVELENGTHS:g} wavelength (PROJECT CONVENTION; PatternRefusal '{exc.parameter}')")]
    return []


def _pattern_direction_findings(st: LabState, sides, block: str) -> list:
    """REFUSED 'direction' when an enabled target lies outside the validity half-space of a pattern in use (antenna_pattern.AntennaPattern.is_valid_direction)."""
    out = []
    lam = pattern_wavelength_m(st)
    for side in sides:
        try:
            pat = _engine_pattern(getattr(st, side), lam)
        except _ap.PatternRefusal:
            continue                                                       # the aperture finding reports it
        if pat is None:
            continue
        ori = antenna_orientation(getattr(st, side))                     # C1: the direction is judged in the ANTENNA frame (PlacedAntenna: u_A = R^T u_R); None = identity
        bad = []
        for t in st.targets.enabled:
            u = _ap.direction_from_angles(math.radians(t.azimuth_deg), math.radians(t.elevation_deg))
            if not pat.is_valid_direction(u if ori is None else ori.to_antenna_frame(u)):
                bad.append(t.id)
        if bad:
            out.append(_mk("L-PATTERN-DIRECTION", block, "REFUSED", f"target(s) {bad} lie outside the validity of the {side} pattern ({pat.validity})", parameter="direction",
                           controls=tuple(f"targets[{i}].{f}" for i in bad for f in TARGET_ANGLE_FIELDS) + (f"{side}.pattern",)
                           + ((f"{side}.boresight_azimuth_deg", f"{side}.boresight_elevation_deg") if ori is not None else ()),
                           reason="antenna_pattern.AntennaPattern.power_pattern refuses a direction outside the validity (front half-space of the antenna: within 90 deg of its "
                                  "boresight) (PatternRefusal 'direction')"))
    return out


# K1 (researcher decision G-02, 2026-12-01; build_lab/K1/IMPLEMENTATION_NOTES.md): on the SCALED educational scene a transmit aperture pattern is REFUSED by name when the
# engine's declared far-field condition fails for an enabled target over its motion. The pattern (antenna_pattern, E2) is a Fraunhofer far-field result; on the scaled scene
# (c = 1000 m/s, f0 = 1 kHz: lambda0 = 1 m, so every admissible aperture is >= 1 m) the threshold is >= 10 m while the scaled targets sit near 1 m, so the angular factor would be
# applied in the near field. An aperture below one wavelength keeps the EXISTING refusal L-PATTERN-APERTURE (unchanged, no extra finding). The laboratory-class scene is NOT
# affected (its far-field condition stays the V4-FARFIELD indicator of scope 4, as before). No new model: the closed form is the one of the V4-FARFIELD predicate of lab_text_b
# (and of receiver's Stage 4.1 indicator): R_min >= max(2 d^2 / lambda(f_hi), N_LAMBDA lambda(f_hi)), f_hi = f_max (c + v_pk) / (c - v_pk), v_pk the largest peak speed of the
# enabled targets, R_min the smallest range of a target over its motion (static R; constant velocity the smaller end value of the record; oscillating R - x_r), d the largest
# dimension of the selected transmit pattern, N_LAMBDA = receiver.N_LAMBDA = 10 (PROJECT CONVENTION).
PATTERN_FARFIELD_ID = "L-PATTERN-FARFIELD"
PATTERN_FARFIELD_SCALES = ("scaled_educational",)


def _pattern_largest_dimension_m(p) -> float:
    """The largest dimension [m] of the selected aperture pattern of a tx / rx block (the d of 2 d^2 / lambda); None for 'none'."""
    if p.pattern == "rectangular_aperture":
        return max(p.pattern_width_m, p.pattern_height_m)
    if p.pattern == "circular_aperture":
        return p.pattern_diameter_m
    return None


def _farfield_min_range_m(t: TargetSpec, rec: RecordParams) -> float:
    """The smallest range of a target over its motion, as the V4-FARFIELD predicate of lab_text_b takes it (static: R; constant velocity: the smaller end value of the record;
    oscillating: R - x_r, the trough of the oscillation)."""
    if t.motion == "constant_velocity":
        return min(t.range_m + t.velocity_mps * rec.t0_s, t.range_m + t.velocity_mps * (rec.t0_s + rec.t_obs_s))
    if t.motion == "oscillating":
        return t.range_m - t.osc_amplitude_m
    return t.range_m


def pattern_farfield_distance_m(st: LabState, d: float):
    """K1 (fix K1-R02): (R_ff [m], lambda(f_hi) [m]) of an aperture of largest dimension d on `st`, the ONE closed form shared by the refusal L-PATTERN-FARFIELD and the scope-2 /
    scope-3 far-field conditions of the scaled scene (lab_text_a), term by term the arithmetic of lab_text_b._far_field_rows (V4-FARFIELD): R_ff = max(2 d^2 / lambda(f_hi),
    N_LAMBDA lambda(f_hi)), lambda(f_hi) = c / f_hi, f_hi = f_max (c + v_pk) / (c - v_pk), v_pk the largest peak speed of the enabled targets. None without an enabled target or
    when v_pk >= c (f_hi undefined; the scene is refused by L-VELOCITY). Display / validation arithmetic, no engine call."""
    en = st.targets.enabled
    if not en:
        return None
    c = st.propagation.c_mps
    v_pk = max(t.peak_speed_mps for t in en)
    if not v_pk < c:
        return None
    lam_hi = c / (st.generator.f_max_hz * (c + v_pk) / (c - v_pk))
    return max(2.0 * d * d / lam_hi, _rx.N_LAMBDA * lam_hi), lam_hi


def pattern_farfield_min_range_m(st: LabState):
    """K1 (fix K1-R02): the smallest range [m] of the enabled targets over their motion, as the refusal judges it (`_farfield_min_range_m`); None without an enabled target."""
    en = st.targets.enabled
    return min(_farfield_min_range_m(t, st.record) for t in en) if en else None


def _pattern_farfield_findings(st: LabState, side: str, block: str) -> list:
    """K1 (G-02): REFUSED L-PATTERN-FARFIELD on a scaled state whose `side` pattern is VALID as an aperture (>= 1 wavelength) but some enabled target comes closer than the
    far-field distance of that aperture (closed form above). [] on a laboratory-class state, without a pattern, for an aperture the engine refuses (L-PATTERN-APERTURE reports it,
    and nothing is added), without an enabled target, or when the peak speed is >= c (the scene is refused by L-VELOCITY; f_hi is undefined)."""
    p = getattr(st, side)
    if st.scale not in PATTERN_FARFIELD_SCALES or p.pattern == "none":
        return []
    try:
        _engine_pattern(p, pattern_wavelength_m(st))
    except _ap.PatternRefusal:
        return []                                                         # the aperture finding reports it (the historical record of this state is unchanged)
    d = _pattern_largest_dimension_m(p)
    ff = pattern_farfield_distance_m(st, d)
    if ff is None:                                                        # no enabled target, or v_pk >= c (L-VELOCITY)
        return []
    thr, lam_hi = ff
    en = st.targets.enabled
    near = [(t, _farfield_min_range_m(t, st.record)) for t in en]
    near = [(t, r) for t, r in near if r < thr]
    if not near:
        return []
    t_n, r_n = min(near, key=lambda x: x[1])
    dims = tuple(f"{side}.{n}" for n in (("pattern_width_m", "pattern_height_m") if p.pattern == "rectangular_aperture" else ("pattern_diameter_m",)))
    tctl = []
    for t, _ in near:
        tctl.append(f"targets[{t.id}].range_m")
        if t.motion == "oscillating":
            tctl.append(f"targets[{t.id}].osc_amplitude_m")
        elif t.motion == "constant_velocity":
            tctl.append(f"targets[{t.id}].velocity_mps")
    return [_mk(PATTERN_FARFIELD_ID, block, "REFUSED",
                f"{side} {p.pattern.replace('_', ' ')} on the scaled scene: the target(s) {[t.id for t, _ in near]} come closer than the far-field distance of the aperture "
                f"(d = {d:.6g} m, lambda(f_hi) = {lam_hi:.6g} m: required R >= max(2 d^2 / lambda(f_hi), {_rx.N_LAMBDA:g} lambda(f_hi)) = {thr:.6g} m; nearest target {t_n.id} "
                f"at R_min = {r_n:.6g} m), so the far-field pattern would be applied in the near field. Use the laboratory-class scene with the targets beyond its far-field "
                f"distance, or place every target at R_min >= {thr:.6g} m, or set the pattern to 'none'",
                parameter="far_field", controls=dims + (f"{side}.pattern", "generator.f0_hz", "generator.bandwidth_hz", "propagation.c_mps") + tuple(dict.fromkeys(tctl)),
                reason="antenna_pattern: the aperture patterns are Fraunhofer (far-field) results, valid only for R >= max(2 d^2 / lambda(f_hi), N_LAMBDA lambda(f_hi)) (the engine's "
                       "Stage 4.1 indicator, receiver / antenna_pattern.far_field_indicator; N_LAMBDA = 10 is a PROJECT CONVENTION); on the scaled educational scene every "
                       "admissible aperture (>= 1 wavelength = 1 m) puts the scaled targets in its near field, so the configuration is refused by name (researcher decision "
                       "G-02, 2026-12-01) instead of being shown with a far-field factor outside its validity")]


# C3 (campaign C, 2026-11-30; build_lab/C3/IMPLEMENTATION_NOTES.md): the rotated TX / RX boresight is RELEASED. C1 (round 2) refused a rotated boresight by name
# (L-BORESIGHT-ROTATION-PENDING in B2 / B4 / B5, plus the informational L-BORESIGHT-ROWS-VOID of the B4 / B5 panels) because display consumers outside C1 rebuilt the UNROTATED
# antenna. C2a (lab_compute_a / lab_text_a: _placed_tx, lab_chain.placed_antenna, antenna-frame markers) and C2b (lab_text_b._direction_rows: antenna-frame verdict, boresight fields in
# `reads`, canonical side in isolated mode) made every listed consumer rotation-aware; C3 verified it against a direct antenna_pattern oracle for rotated TX and RX boresights across
# scopes 2-5 (tests/test_lab_c3_release.py: B2 / B3 / B4 / B5 arrays, scope-2 / 3 / 4 derived rows, b2.pattern markers, b3 'Q_t toward', V4 / V5-DIRECTION rows, lab_text_a conditions).
# Removed in that change: the informational L-BORESIGHT-ROWS-VOID (the lab_text_b rows it voided are rotation-aware in every configuration) and the consumer lists / VOID clauses
# of the refusal (they described displays that no longer exist). The engine mapping (lab_chain.tx_antenna / rx_antenna / placed_antenna / target_antenna_geometry) and the
# rotation-aware L-PATTERN-DIRECTION rule are unchanged.
# KEPT, DORMANT: L-BORESIGHT-ROTATION-PENDING is emitted ONLY when BORESIGHT_ROTATION_RELEASED is False, i.e. a deliberate rollback of the release. With the constant True (the product)
# it never appears. It is kept because the constant is still read by lab_compute_b (scope-5 rx boresight controls) and lab_text_a (validity condition 'boresight_release'), and the
# texts of lab_text_a / lab_text_b (owned elsewhere) describe the switch-off behaviour by this id ('while the release switch is off ... REFUSED by name'): a rollback stays coherent
# (widgets hidden AND configuration refused), and the named refusal those texts cite exists (tests/test_lab_text_b_content). Deleting it is a decision for the text owners
# (build_lab/C3/DECISIONS_PENDING.md).
BORESIGHT_ROTATION_RELEASED = True


def _boresight_display_findings(st: LabState, side: str, block: str) -> list:
    """C3: the DORMANT rollback refusal. Nothing while BORESIGHT_ROTATION_RELEASED is True (the released product) or at the identity orientation (no pattern, or 0 / 0: the pre-C1
    path). With the constant set False (a deliberate rollback) a rotated boresight of the `side` pattern is REFUSED by name in the block it enters (tx: B2; rx: B4 and B5)."""
    ori = None if BORESIGHT_ROTATION_RELEASED else antenna_orientation(getattr(st, side))
    if ori is None:
        return []
    return [_mk("L-BORESIGHT-ROTATION-PENDING", block, "REFUSED",
                f"{side} boresight rotated ({getattr(st, side).boresight_azimuth_deg:g} deg az, {getattr(st, side).boresight_elevation_deg:g} deg el): the laboratory release of the "
                "rotated boresight is switched OFF (lab_core.BORESIGHT_ROTATION_RELEASED False, a rollback); set the boresight to 0 / 0 and express the orientation by the target angles.",
                parameter="orientation", controls=(f"{side}.boresight_azimuth_deg", f"{side}.boresight_elevation_deg"),
                reason="laboratory refusal, NOT an engine one: antenna_pattern.PlacedAntenna(pattern, Orientation) supports the rotation (lab_chain maps it) and every display consumer "
                       "is rotation-aware (C2a / C2b, verified by C3); this refusal exists only while the release switch is deliberately off")]


# ---- C1 helpers: the lab fields -> engine objects (pure mapping, no physics of the lab)
def antenna_orientation(p):
    """antenna_pattern.Orientation of the pattern of a tx / rx block (roll 0), or None for the IDENTITY (no pattern, or boresight 0 / 0): the engine's default PlacedAntenna, so
    the bare pattern is passed exactly as before C1."""
    if p.pattern == "none" or (p.boresight_azimuth_deg == 0.0 and p.boresight_elevation_deg == 0.0):
        return None
    return _ap.Orientation(math.radians(p.boresight_azimuth_deg), math.radians(p.boresight_elevation_deg), 0.0)


def polarization_state(kind: str, angle_deg: float):
    """polarization.PolarizationState of a lab state name: 'linear' (angle in degrees from x_t toward y_t) or 'RHC' / 'LHC' (polarization.SENSES)."""
    if kind == "linear":
        return _pol.PolarizationState.linear(math.radians(angle_deg))
    return _pol.PolarizationState.circular(kind)


def polarization_link(rx: "RxParams"):
    """The polarization.PolarizationLinkResult of the 'states' model: monostatic_link(tx state, rx state, ScatteringMatrix.identity()) (odd-bounce target, the only scattering the lab
    exposes); None for the 'scalar' model."""
    if rx.polarization_model != "states":
        return None
    return _pol.monostatic_link(polarization_state(rx.pol_tx_state, rx.pol_tx_angle_deg), polarization_state(rx.pol_rx_state, rx.pol_rx_angle_deg),
                                _pol.ScatteringMatrix.identity())


# C1 fix sci-C1-R05: the zero of the EFFECTIVE polarization loss factor, one rule for both models. DERIVED: the computed coupling |<w, S a>| of unit Jones vectors carries an absolute
# rounding error <= 8 eps (degree -> radian conversion of angles |x| <= pi: 2 pi u; cos / sin: 2 u; the two-term complex inner product: 4 u; normalisation: 2 u; total < 16 u = 8 eps,
# u = eps / 2), so a PLF = |.|^2 <= (8 eps)^2 = 3.2e-30 is indistinguishable from an exact zero. Measured: crossed linear pairs over -180 ... 90 deg and same-sense circular pairs give
# at most 1.1e-31 (|.| = 1.5 eps); a genuine link such as linear 0 -> 89.99999999 deg (PLF 3.05e-20) is far above it.
PLF_ZERO_ABS = (8.0 * float(np.finfo(float).eps)) ** 2


def effective_plf(rx: "RxParams") -> float:
    """The ONE polarization loss factor that reaches the engine (antenna_pattern.effective_target_reflection(pol_factor)): rx.pol_factor ('scalar') or the PLF DERIVED by
    polarization.monostatic_link ('states'); never both."""
    link = polarization_link(rx)
    return rx.pol_factor if link is None else float(link.plf)


# EMPIRICAL (this build of the engine, the REFERENCE parameters of each class): the largest DERIVED output bound [V] of the accepted propagator (max of the output error bound over
# the record) of the IF-chain reference cells, measured by build_lab/A0a/fix/scripts/if_bound_max.py. A run through the chain is REFUSED (parameter if_spec.output_tolerance_v)
# when the bound exceeds the tolerance; it scales with the sample spacing (PB5-03), so a tolerance BELOW this value predicts a refusal ONLY for a record on the grid rate of the
# reference cell (`_IF_BOUND_REFERENCE_FS_HZ`: f_s x dense factor); a tolerance above it does NOT certify a run (the bound moves with the chirp, the chain and the targets: only the
# run decides). Key: (scale, waveform kind, static / constant-velocity rows present).
_IF_BOUND_REFERENCE_V = MappingProxyType({
    ("lab_class_example", "sawtooth", False): 0.15469158827356075,
    ("lab_class_example", "sawtooth", True): 57603.92054670996,
    ("lab_class_example", "triangle", False): 0.15469158827356075,
    ("lab_class_example", "triangle", True): 358.00510616971354,
    ("scaled_educational", "sawtooth", False): 1.2720376073461983,
    ("scaled_educational", "sawtooth", True): 5.248331821036546,
    ("scaled_educational", "triangle", False): 0.18521511114489142,
    ("scaled_educational", "triangle", True): 0.5385747685008905,
    ("scaled_educational", "sfcw", False): 1.0988119293379746,
    ("scaled_educational", "sfcw", True): 1.235976699788545,
})
_IF_BOUND_REFERENCE_FS_HZ = MappingProxyType({"lab_class_example": 2000.0, "scaled_educational": 8000.0})          # grid rate of the reference cells of each scale


# Record LENGTH vs the tabulated bound (same t0, f_s, chain). The IF propagator is causal, so the bound of the first n samples is that of a prefix: for n >= n_ref the record contains the
# reference record and its maximum is >= B_ref (DERIVED; a refusal at tol < B_ref stays certain, test_lab_core_validation_engine). For n < n_ref the maximum can only be smaller: EMPIRICAL
# ratio b(n) / B_ref over the 10 I/Q reference cells at 10, 20 and 40 repetitions and n_ref / 2: smallest 0.9406 (triangle, scaled, two static / constant-velocity rows),
# build_lab/A0a/fix2/if_bound_vs_n.json; the lab predicts a refusal for such a record only for tol < 0.9 B_ref and only from 10 repetitions (shorter records are not characterized).
_IF_BOUND_SHORT_RECORD_FACTOR = 0.9
_IF_BOUND_MIN_REPETITIONS = 10


def _if_bound_record_factor(state: LabState) -> float:
    """Factor on the tabulated bound for the record length of `state`: 1 for n >= the reference length, `_IF_BOUND_SHORT_RECORD_FACTOR` below it."""
    cell = _if_bound_reference_cell((state.scale, state.generator.kind, bool([t for t in state.targets.enabled if t.motion != "oscillating"])), state.mixer.architecture)
    return 1.0 if cell is None or state.record.n_samples >= preset_state(cell).record.n_samples else _IF_BOUND_SHORT_RECORD_FACTOR


def _if_bound_reference_cell(key: tuple, architecture: str = "iq"):
    """Name of the ext_reference cell ('ref_<kind>_<iq|real>_<single|multi>_<lab|scaled>_if') on which `_IF_BOUND_REFERENCE_V[key]` was measured (key = scale, kind, statics present). The
    I/Q and the real cell of a class have the SAME maximum bound (the IF chain filters the I channel; equal to all digits, build_lab/A0a/fix2/if_bound_max_all.json): one value serves both."""
    scale, kind, statics = key
    name = f"ref_{kind}_{architecture}_{'multi' if statics else 'single'}_{'lab' if scale == 'lab_class_example' else 'scaled'}_if"
    return name if name in _er.names() else None


def if_bound_reference_differences(state: LabState) -> tuple:
    """Names of the parts of `state` (as the IF block sees it) that differ from the reference cell on which the tabulated output bound of its class was measured: 'generator', 'tx',
    'propagation', 'rx', 'mixer', 'if_chain' (every field but the tolerance, the quantity being compared), 'record' (f_s, t0, oversampling, or fewer than 10 repetitions; a longer or
    moderately shorter record is allowed, see `_if_bound_record_factor`), 'targets' (the enabled rows, ids and names ignored). The bound of
    the accepted propagator moves with every one of them (measured: IF gain x 0.5 -> bound x 0.5; low-pass order +2 -> x 1.21; build_lab/A0a/verify/f2c_if_bound_off_reference.py), so
    the table predicts a refusal only when this tuple is EMPTY. A class without a reference cell returns ('no reference cell',).
    B1a: both sides are compared as the ENGINE sees them (`engine_view`: inactive fields at their default), because the bound moves only with what reaches the engine; an inactive
    leftover (e.g. the scaled default scene's transmit aperture while the pattern is 'none') is not a difference from the reference cell."""
    state = engine_view(state)
    g, statics = state.generator, [t for t in state.targets.enabled if t.motion != "oscillating"]
    cell = _if_bound_reference_cell((state.scale, g.kind, bool(statics)), state.mixer.architecture)
    if cell is None:
        return ("no reference cell",)
    ref = engine_view(preset_state(cell))
    out = [nm for nm in ("generator", "tx", "propagation", "rx", "mixer") if getattr(state, nm) != getattr(ref, nm)]
    # the record: fs, t0 and the oversampling must be the reference's (the bound scales with the sample spacing); the LENGTH may differ, within the limits of `_if_bound_record_factor`
    rec, rrec = state.record, ref.record
    if dataclasses.replace(rec, n_samples=rrec.n_samples) != rrec or rec.n_samples < _IF_BOUND_MIN_REPETITIONS * max(1, round(g.t_rep_s * rec.fs_hz)):
        out.append("record")
    if dataclasses.replace(state.if_chain, output_tolerance_v=1.0) != dataclasses.replace(ref.if_chain, output_tolerance_v=1.0):
        out.append("if_chain")
    neutral = lambda ts: [tuple(getattr(t, f.name) for f in dataclasses.fields(t) if f.name not in ("id", "name")) for t in ts]       # noqa: E731 - ids / names carry no physics
    if neutral(state.targets.enabled) != neutral(ref.targets.enabled):
        out.append("targets")
    return tuple(out)


def _lo_hi_findings(block, lo, hi, lo_name, hi_name, parameter, controls, what, *, required):
    """Findings of an optional (lo, hi) pair of the DSP block: half-specified, missing when required, or not lo < hi (all REFUSED with the engine's parameter)."""
    out = []
    if lo is None and hi is None:
        if required:
            out.append(_mk(f"L-DSP-REQUIRED-{what}", block, "REFUSED", f"the route REQUIRES the declared {what}", parameter=parameter, controls=controls,
                           reason=f"ext_chain route: '{parameter}' is required (probed in build_lab/A0a/fix/scripts/probe_dsp_required.py)"))
    elif lo is None or hi is None:
        out.append(_mk(f"L-DSP-PAIR-{what}", block, "REFUSED", f"the declared {what} needs both ends ({lo_name}, {hi_name})", parameter=parameter, controls=controls,
                       reason=f"the engine takes '{parameter}' as a pair (lo, hi)"))
    elif not lo < hi:
        out.append(_mk(f"L-DSP-ORDER-{what}", block, "REFUSED", f"the declared {what} must satisfy {lo_name} < {hi_name} (got {lo:g} >= {hi:g})", parameter=parameter, controls=controls,
                       reason=f"the engine refuses '{parameter}' unless lo < hi"))
    return out


# ---- n_fft floors (round 2, ui-F5-residual-nfft): the engine REFUSES an explicit n_fft below the length its FFT transforms (truncation is refused, zero padding needs n_fft >= length);
# the lab computes that length from the declared hypotheses with the engine's own index arithmetic (dsp_slowtime) and states the refusal before the Run.
@dataclass(frozen=True)
class NFftFloor:
    """The smallest explicit `dsp.n_fft` the engine accepts on the selected route: `parameter` = the engine parameter its refusal names ('n_fft', 'n_fft_range' or
    'n_fft_doppler'), `minimum` = the length that FFT transforms, `what` = what that length is, `controls` = the lab fields that move it."""
    parameter: str
    minimum: int
    what: str
    controls: tuple


def _window_samples(rec: RecordParams, dsp: "DSPParams"):
    """(N, t_first_s) of the sub-record the estimator receives, replicating ext_chain._window_record on the nominal grid t_k = t0 + k / f_s (dsp_record.uniform_grid): the whole
    record without a declared record window; None when the window keeps fewer than ext_chain.RECORD_WINDOW_MIN samples (the engine refuses it by name 'record_window_s')."""
    n = int(rec.n_samples)
    lo, hi = dsp.record_start_s, dsp.record_stop_s
    if lo is None or hi is None or not lo < hi:
        return n, float(rec.t0_s)
    t = _rcd.uniform_grid(rec.t0_s, rec.fs_hz, n)
    tol = 1.0e-9 / float(rec.fs_hz)
    i0 = int(np.searchsorted(t, lo - tol, side="left"))
    i1 = int(np.searchsorted(t, hi - tol, side="left"))
    if i1 - i0 < _ec.RECORD_WINDOW_MIN:
        return None
    return i1 - i0, float(t[i0])


def _slowtime_lengths(g: "GeneratorParams", rec: RecordParams, n: int, t0: float, ks: float, ke: float):
    """(K, M) of dsp_slowtime.build_slow_time_matrix for the declared kept window [ks, ke) of every repetition (anchor 0, which is what lab_chain passes): K = samples of the kept
    window, M = complete repetitions of the record (None where the engine refuses the geometry by another name: f_s T_rep not an integer, anchor off the grid, window outside the
    repetition, fewer than MIN_FAST_SAMPLES samples). Same index arithmetic as the engine (`_round_tol`, `_ceil_tol` and its constants)."""
    fs, t_rep = float(rec.fs_hz), float(g.t_rep_s)
    ms, ok = _st._round_tol(fs * t_rep, _st.FS_TREP_TOL_EPS)
    if not ok or ms < 2 or not 0.0 <= ks < ke <= t_rep * (1.0 + 4.0 * _st._EPS):
        return None
    j_lo, j_hi = _st._ceil_tol(ks * fs), min(_st._ceil_tol(ke * fs), ms)
    k_fast = j_hi - j_lo
    if k_fast < _st.MIN_FAST_SAMPLES:
        return None
    a_f = (0.0 - t0) * fs
    a = int(np.rint(a_f))
    if abs(a_f - a) > _st.ANCHOR_TOL_EPS * _st._EPS * (abs(t0) + t_rep) * fs + _st.ANCHOR_TOL_EPS * _st._EPS:
        return k_fast, None
    m_lo = -((a + j_lo) // ms)
    m_hi = (n - a - j_hi) // ms
    return k_fast, (m_hi - m_lo + 1 if m_hi - m_lo + 1 >= 1 else None)


def dsp_n_fft_floors(state: LabState) -> tuple:
    """The `NFftFloor`s the engine applies to an EXPLICIT `dsp.n_fft` on the selected route of `state` (empty: the route does not use n_fft, the length cannot be derived from the
    declared hypotheses, or the combination is refused earlier by another name). Exactly the lengths the engine transforms (probed with the engine as oracle in
    tests/test_lab_core_validation_engine.py): stft_ridge the segment length; cw_displacement the record the estimator receives; fmcw_displacement / range_time the kept window
    K of a repetition (fmcw_displacement on a triangle runs both ramps: the larger K); range_doppler K (parameter n_fft_range) and the complete repetitions M (n_fft_doppler);
    sfcw_profile / sfcw_displacement the number of steps of the plan."""
    g, rec, dsp, mx = state.generator, state.record, state.dsp, state.mixer
    r = dsp.route
    if r == "none" or r not in DSP_FIELD_ROUTES["n_fft"]:
        return ()
    if r == "stft_ridge":
        if dsp.stft_segment_length is None:
            return ()
        return (NFftFloor("n_fft", int(dsp.stft_segment_length), "samples per segment (segment_length)", ("dsp.n_fft", "dsp.stft_segment_length")),)
    if r == "cw_displacement":
        w = _window_samples(rec, dsp)
        if w is None or mx.architecture != "iq" or g.kind != "cw":
            return ()
        return (NFftFloor("n_fft", w[0], "samples of the record the estimator receives", ("dsp.n_fft", "record.n_samples", "dsp.record_start_s", "dsp.record_stop_s")),)
    if r in ("sfcw_profile", "sfcw_displacement"):
        if g.kind != "sfcw" or dsp.sfcw_settle_s is None or dsp.sfcw_max_range_m is None:
            return ()
        return (NFftFloor("n_fft", int(g.sfcw_n_steps), "frequency steps of the SFCW plan", ("dsp.n_fft", "generator.sfcw_n_steps")),)
    if r in ("fmcw_displacement", "range_time", "range_doppler"):
        if g.kind not in _CHIRP or dsp.keep_start_s is None or dsp.keep_stop_s is None:
            return ()
        w = _window_samples(rec, dsp)
        if w is None:
            return ()
        ctl = ("dsp.n_fft", "dsp.keep_start_s", "dsp.keep_stop_s", "record.fs_hz", "generator.chirp_s", "generator.idle_s")
        offsets = (0.0, g.chirp_s) if (g.kind == "triangle" and r == "fmcw_displacement") else (0.0,)
        geo = [_slowtime_lengths(g, rec, w[0], w[1], dsp.keep_start_s + o, dsp.keep_stop_s + o) for o in offsets]
        if geo[0] is None:
            return ()
        k = max(x[0] for x in geo if x is not None)             # a down ramp whose window leaves the repetition is refused by another name before its FFT: only the ramps with a geometry count
        if r != "range_doppler":
            return (NFftFloor("n_fft", k, "samples of the kept window of a repetition (K)", ctl),)
        out = [NFftFloor("n_fft_range", k, "samples of the kept window of a repetition (K)", ctl)]
        if geo[0][1] is not None:
            out.append(NFftFloor("n_fft_doppler", geo[0][1], "complete repetitions of the record (M)", ctl + ("record.n_samples", "dsp.record_start_s", "dsp.record_stop_s")))
        return tuple(out)
    return ()


def _n_fft_findings(st: LabState, block: str) -> list:
    out = []
    if st.dsp.n_fft is None:
        return out
    for fl in dsp_n_fft_floors(st):
        if st.dsp.n_fft < fl.minimum:
            fid = {"n_fft": "L-DSP-NFFT", "n_fft_range": "L-DSP-NFFT-RANGE", "n_fft_doppler": "L-DSP-NFFT-DOPPLER"}[fl.parameter]
            out.append(_mk(fid, block, "REFUSED",
                           f"n_fft = {st.dsp.n_fft} is below the {fl.minimum} {fl.what}: the engine refuses truncation (zero padding needs n_fft >= {fl.minimum}); "
                           f"raise n_fft or clear it (None = the route's default)", parameter=fl.parameter, controls=fl.controls,
                           reason="dsp_spectrum / dsp_slowtime.range_profiles / dsp_rdmap / dsp_sfcw.range_profile: an explicit FFT length below the transformed length is refused, "
                                  f"never truncated (named parameter '{fl.parameter}'; probed against the engine in tests/test_lab_core_validation_engine.py)"))
    return out


def _rule_findings(st: LabState, block: str) -> list:
    """Findings of the rules attached to `block`, evaluated on `st` (the state as seen by that block)."""
    out = []
    g, tx, pr, rx, mx, ifp, ad, dsp, rec = st.generator, st.tx, st.propagation, st.rx, st.mixer, st.if_chain, st.adc, st.dsp, st.record
    en = st.targets.enabled
    osc = _osc_targets(st)
    swept = g.kind != "cw"
    real = mx.architecture == "real"
    if block == "B1":
        if g.phase_model not in PHASE_MODELS_BY_KIND[g.kind]:
            out.append(_mk("L-PHASE-MODEL", "B1", "REFUSED", f"the {g.kind!r} waveform supports the phase models {PHASE_MODELS_BY_KIND[g.kind]}, got {g.phase_model!r}",
                           parameter="phase_model", controls=("generator.phase_model", "generator.kind"),
                           reason="motion_scene.MotionSceneConfig refuses a phase model the waveform does not define (MotionSceneRefusal 'phase_model')"))
        else:
            out.append(_mk("S-GENERATOR", "B1", "SUPPORTED", "accepted Stage 1 waveform (exact analytic relations)", informational=True))
    elif block == "B2":
        if tx.pattern != "none":
            out.append(_mk("L-PATTERN-MODEL", "B2", "MODEL", "idealized far-field pattern without phase (E2); the angular factor is a MODEL", controls=("tx.pattern",)))
            out += _pattern_aperture_findings(st, "tx", "B2")
            out += _pattern_farfield_findings(st, "tx", "B2")              # K1 (G-02): scaled scene only; [] for a refused aperture (record unchanged)
            out += _pattern_direction_findings(st, ("tx",), "B2")
            out += _boresight_display_findings(st, "tx", "B2")             # C3: dormant (nothing while BORESIGHT_ROTATION_RELEASED)
        if not out:
            out.append(_mk("S-TX", "B2", "SUPPORTED", "accepted Stage 2 transmit chain" if tx.chain_declared
                           else "no transmit chain declared (engine default, only A_in acts: EIRP = A_in^2 / (2 R_load))", informational=True))
    elif block == "B3":
        if pr.delay_model != "exact":
            out.append(_mk("L-DELAY-MODEL", "B3", "REFUSED", f"delay_model {pr.delay_model!r}: only 'exact' (retarded time) is supported", parameter="delay_model",
                           controls=("propagation.delay_model",), reason="motion_scene.MotionSceneConfig refuses every delay model but 'exact' (MotionSceneRefusal 'delay_model')"))
        if pr.clutter != "none":
            out.append(_mk("R-CLUTTER", "B3", "REFUSED", "clutter is DEFERRED: no validated clutter model", matrix="R-CLUTTER", controls=("propagation.clutter",)))
        n = rec.n_samples
        dense = n * dense_factor(st) + 2 * dense_guard_samples(st)
        if n > _ec.MAX_DENSE:
            out.append(_mk("L-RECORD-LENGTH", "B3", "REFUSED", f"n_samples {n} exceeds the memory bound {_ec.MAX_DENSE}", parameter="n_samples", controls=("record.n_samples",),
                           reason="ext_chain.Scenario refuses n_samples > MAX_DENSE (modelling / memory bound, not a hardware statement)"))
        elif dense > _ec.MAX_DENSE:
            out.append(_mk("L-RECORD-DENSE", "B3", "REFUSED", f"the dense analog record would hold {dense} > {_ec.MAX_DENSE} samples", parameter="adc.oversample",
                           controls=("record.oversample", "record.n_samples", "adc.enabled", "adc.jitter_sigma_s", "adc.aperture_t_a_s"),
                           reason="ext_chain.run refuses a dense analog record above MAX_DENSE (n x oversample + 2 guard samples)"))
    elif block == "B4":
        if not en:
            out.append(_mk("L-NO-TARGET", "B4", "REFUSED", "the scene has no enabled target", parameter="targets", controls=("targets",),
                           reason="the engine scene needs at least one target"))
        v = max((t.peak_speed_mps for t in en), default=0.0)
        if not v < pr.c_mps:
            out.append(_mk("L-VELOCITY", "B4", "REFUSED", f"peak speed {v:.6g} m/s must be < c = {pr.c_mps:.6g} m/s", parameter="velocity",
                           controls=tuple(f"targets[{t.id}].velocity_mps" for t in en if t.motion == "constant_velocity")
                           + tuple(f"targets[{t.id}].osc_amplitude_m" for t in osc) + tuple(f"targets[{t.id}].osc_frequency_hz" for t in osc) + ("propagation.c_mps",),
                           reason="motion_target.validate: the retarded-time equation has no unique root for |v|max >= c (MotionRefusal 'velocity')"))
        t_end = rec.t0_s + rec.t_obs_s
        for t in en:
            if t.motion == "constant_velocity" and min(t.range_m + t.velocity_mps * rec.t0_s, t.range_m + t.velocity_mps * t_end) < 0.0:
                out.append(_mk("L-RANGE-NEGATIVE", "B4", "REFUSED", f"target {t.id}: R(t) < 0 inside the record (it reaches the radar)", parameter="t_s",
                               controls=(f"targets[{t.id}].velocity_mps", f"targets[{t.id}].range_m", "record.n_samples"),
                               reason="motion_target.validate refuses a negative range at an instant of the record (MotionRefusal 't_s')"))
        # VAL fix ui-VAL-F01: an echo amplitude of EXACTLY zero (|Gamma| = 0 or sigma = 0) is refused by name; the scope-8 sine-regime predicates and the range bin of scope 9 are
        # undefined for it (the sliders reach 0 at their left rail). A tiny value (0.001) is legal.
        for t in en:
            if t.reflection_mag == 0.0:
                out.append(_mk("L-ZERO-ECHO-GAMMA", "B4", "REFUSED", f"target {t.id}: reflection magnitude 0 gives no echo (use a small positive value)", parameter="reflection_mag",
                               controls=(f"targets[{t.id}].reflection_mag",), reason="an echo amplitude of exactly zero has no defined sine regime, no range peak and no SNR (the ADC and DSP predicates need amplitude > 0)"))
            if t.rcs_m2 == 0.0:
                out.append(_mk("L-ZERO-ECHO-RCS", "B4", "REFUSED", f"target {t.id}: reference RCS 0 gives no echo (use a small positive value)", parameter="rcs_m2",
                               controls=(f"targets[{t.id}].rcs_m2",), reason="an echo amplitude of exactly zero has no defined sine regime, no range peak and no SNR (the ADC and DSP predicates need amplitude > 0)"))
        # the E3b echo amplitudes carry the E2 effective reflection: a pattern in use must be valid at every target direction (as seen by this block)
        sides = tuple(s for s in ("tx", "rx") if getattr(st, s).pattern != "none")
        if sides:
            out += _pattern_direction_findings(st, sides, "B4")
        if rx.pattern != "none":
            out += _boresight_display_findings(st, "rx", "B4")             # C3: dormant (nothing while BORESIGHT_ROTATION_RELEASED); the receive factor enters the echoes from B4 on
        if osc:
            out.append(_mk("N-OSC-BOUND", "B4", "DERIVED_CONDITIONAL", "the delay / phase error bounds of an oscillating row are DERIVED_CONDITIONAL (never certified)",
                           matrix="N-OSC-BOUND"))
        if not out:
            out.append(_mk("S-TARGETS", "B4", "SUPPORTED", "accepted exact retarded-time kinematics", informational=True))
    elif block == "B5":
        # VAL fix ui-VAL-F01 + C1 fix sci-C1-R05: ONE zero-echo rule for the EFFECTIVE PLF of both models (effective_plf <= PLF_ZERO_ABS, the float64 resolution floor of a computed
        # coupling); for the scalar model the only change from 'exactly 0' is the interval (0, 3.2e-30] (an echo amplitude <= 1.8e-15 of the matched echo)
        if rx.polarization_model == "scalar" and rx.pol_factor <= PLF_ZERO_ABS:
            out.append(_mk("L-ZERO-ECHO-PLF", "B5", "REFUSED", f"polarization loss factor {rx.pol_factor:.3g} cancels every echo (use a small positive value)", parameter="pol_factor",
                           controls=("rx.pol_factor",), reason="an echo amplitude of zero has no defined sine regime, no range peak and no SNR (the ADC and DSP predicates need amplitude > 0); "
                                                               f"one rule for both polarization models: PLF <= PLF_ZERO_ABS = (8 eps)^2 = {PLF_ZERO_ABS:.3g} is zero in float64"))
        if rx.polarization_model == "states":
            # C1: the PLF is DERIVED from the polarization states (polarization.monostatic_link, identity = odd-bounce target) and REPLACES rx.pol_factor (inactive)
            pol_ctl = ("rx.polarization_model", "rx.pol_tx_state", "rx.pol_rx_state") + (("rx.pol_tx_angle_deg",) if rx.pol_tx_state == "linear" else ()) \
                + (("rx.pol_rx_angle_deg",) if rx.pol_rx_state == "linear" else ())
            link = polarization_link(rx)
            out.append(_mk("L-POLARIZATION-STATES", "B5", "MODEL", f"PLF = {link.plf:.6g} DERIVED from the polarization states ({rx.pol_tx_state} -> odd-bounce target -> {rx.pol_rx_state}); "
                           "one Jones vector per antenna, no depolarization (MODEL)", controls=pol_ctl,
                           reason="polarization.monostatic_link with ScatteringMatrix.identity(): a reflection reverses the circular sense; the scattering matrix of a real target is UNKNOWN"))
            if link.plf <= PLF_ZERO_ABS:
                # the SAME zero-echo rule as the scalar model above (C1 fix sci-C1-R05: one threshold, derived, not the engine-private polarization._TOL = 1e-12, which refused
                # genuinely nonzero links such as linear 0 -> 89.99999999 deg, PLF 3.05e-20): the same circular sense on transmit and receive with an odd-bounce target, or crossed
                # linear states, give a computed PLF at the rounding floor (<= 1.1e-31 measured, build_lab/C1/IMPLEMENTATION_NOTES.md)
                out.append(_mk("L-ZERO-ECHO-PLF", "B5", "REFUSED", f"the derived polarization loss factor {link.plf:.3g} cancels every echo (cross-polarized link: e.g. the same circular "
                               "sense on transmit and receive with an odd-bounce target)", parameter="pol_factor", controls=pol_ctl,
                               reason="an echo amplitude of zero has no defined sine regime, no range peak and no SNR (the ADC and DSP predicates need amplitude > 0); one rule for both "
                                      f"polarization models: PLF <= PLF_ZERO_ABS = (8 eps)^2 = {PLF_ZERO_ABS:.3g} is zero in float64"))
        if rx.pattern != "none":
            out.append(_mk("L-PATTERN-MODEL", "B5", "MODEL", "idealized far-field pattern without phase (E2); the angular factor is a MODEL", controls=("rx.pattern",)))
            out += _pattern_aperture_findings(st, "rx", "B5")
            out += _pattern_direction_findings(st, ("rx",), "B5")
            out += _boresight_display_findings(st, "rx", "B5")             # C3: dormant (nothing while BORESIGHT_ROTATION_RELEASED)
        if rx.noise_enabled:
            out.append(_mk("N-NOISE-BOUND", "B5", "NOT_EVALUATED", "a noise realization has no bound (NOT_CERTIFIED)", matrix="N-NOISE-BOUND", informational=True))
        if not out:
            out.append(_mk("S-RX", "B5", "SUPPORTED", "accepted Stage 4 receive chain", informational=True))
    elif block == "B6":
        if mx.output == "total" and ifp.enabled:
            out.append(_mk("R-IF-TOTAL", "B6", "REFUSED", "the IF chain filters the difference channel only", matrix="R-IF-TOTAL", controls=("mixer.output", "if_chain.enabled")))
        if mx.output == "total":
            # mixer.mix_*: the sum term near f_TX + f_echo (f_max + f_hi, f_hi = f_max (c + v) / (c - v) at the peak speed) must be resolved by the instants of the dense grid:
            # the largest gap 1 / (f_s x dense factor) < 1 / (2 f_sum) (waveform.sampling_guard); otherwise ExtMixerRefusal 'output'
            v_pk = max((t.peak_speed_mps for t in en), default=0.0)
            if v_pk < pr.c_mps:
                f_hi = g.f_max_hz * max(1.0, (pr.c_mps + v_pk) / (pr.c_mps - v_pk))
                f_sum = g.f_max_hz + f_hi
                grid = rec.fs_hz * dense_factor(st)
                if not grid > 2.0 * f_sum:
                    out.append(_mk("L-MIXER-TOTAL-UNRESOLVED", "B6", "REFUSED",
                                   f"the dense grid f_s x {dense_factor(st)} = {grid:.6g} Hz does not resolve the sum term (needs > 2 x {f_sum:.6g} Hz = {2.0 * f_sum:.6g} Hz)",
                                   parameter="output", controls=("mixer.output", "record.fs_hz", "record.oversample"),
                                   reason="ext_mixer: the complete unfiltered output is refused unless the instants resolve every sum term (waveform.sampling_guard, largest-gap rule; "
                                          "ExtMixerRefusal 'output')"))
        if mx.noise_mode != "off":
            if mx.noise_mode == "envelope" and swept:
                out.append(_mk("R-NOISE-ENV-SWEPT", "B6", "REFUSED", "envelope-rate noise needs a CW LO", matrix="R-NOISE-ENV-SWEPT", controls=("mixer.noise_mode", "generator.kind")))
            if mx.noise_mode == "rf" and mx.noise_stage4_budget and rec.fs_hz <= 2.0 * g.f_max_hz:
                out.append(_mk("R-NOISE-RF-GHZ", "B6", "REFUSED", f"RF-rate noise needs f_s > 2 f_max = {2.0 * g.f_max_hz:.6g} Hz", matrix="R-NOISE-RF-GHZ",
                               controls=("mixer.noise_mode", "record.fs_hz")))
            if mx.noise_additive_density_v2_hz > 0.0 and mx.noise_additive_band_hz is None:
                out.append(_mk("L-NOISE-BAND", "B6", "REFUSED", "an additive noise density > 0 needs a declared band", parameter="additive",
                               controls=("mixer.noise_additive_band_hz",), reason="mixer_noise.MixerNoiseConfig: a nonzero additive density needs a declared band (ExtMixerRefusal 'additive')"))
            elif mx.noise_additive_density_v2_hz > 0.0 and mx.noise_additive_band_hz >= rec.fs_hz / 2.0:
                out.append(_mk("L-NOISE-NYQUIST", "B6", "REFUSED", f"the noise band {mx.noise_additive_band_hz:.6g} Hz must be below f_s / 2 = {rec.fs_hz / 2.0:.6g} Hz", parameter="fs_hz",
                               controls=("mixer.noise_additive_band_hz", "record.fs_hz"), reason="rx_noise_time: fs must exceed 2 f_high (NoiseTimeRefusal 'fs_hz')"))
            if not (mx.noise_stage4_budget or mx.noise_additive_density_v2_hz > 0.0):
                out.append(_mk("L-NOISE-SOURCE", "B6", "REFUSED", "noise requested without a source (budget or additive density)", parameter="noise",
                               controls=("mixer.noise_mode", "mixer.noise_additive_density_v2_hz", "mixer.noise_stage4_budget"),
                               reason="ext_mixer.NoiseInsertion: no noise source (ExtMixerRefusal 'noise')"))
            if mx.noise_stage4_budget and not rx.noise_enabled:
                out.append(_mk("L-NOISE-BUDGET", "B6", "REFUSED", "the Stage 4 budget is not declared in the receiver block", parameter="stage4_noise",
                               controls=("mixer.noise_stage4_budget", "rx.noise_enabled"), reason="ExtendedMixerConfig.stage4_noise is needed to realize the Stage 4 budget"))
            out.append(_mk("N-NOISE-BOUND", "B6", "NOT_EVALUATED", "a seeded realization has no bound (NOT_CERTIFIED)", matrix="N-NOISE-BOUND", informational=True))
        if mx.leakage_enabled:
            out += _leakage_findings(st)
        if osc and swept and not ifp.enabled:
            out.append(_mk("S-OSC-SWEPT-NOIF", "B6", "SUPPORTED", "oscillating target on a swept / stepped waveform without an IF chain", matrix="S-OSC-SWEPT-NOIF"))
        if not [f for f in out if not f.informational]:
            out.append(_mk("S-MIXER", "B6", "SUPPORTED", "accepted Stage 5 mixer / I/Q (E5)", informational=True))
    elif block == "B7":
        if ifp.enabled:
            try:
                _flt.design(ifp.lpf_family, ifp.lpf_order, ifp.lpf_fc_hz, kind="lowpass", ripple_db=ifp.lpf_ripple_db if ifp.lpf_family == "chebyshev1" else None)
            except ValueError as exc:
                out.append(_filter_design_finding(exc, "lpf", ifp))
            if ifp.hpf_enabled:
                try:
                    _flt.design(ifp.hpf_family, ifp.hpf_order, ifp.hpf_fc_hz, kind="highpass")
                except ValueError as exc:
                    out.append(_filter_design_finding(exc, "hpf", ifp))
            if ifp.initial_state == "periodic" and ifp.period_s is None:
                out.append(_mk("L-IF-PERIOD", "B7", "REFUSED", "initial_state='periodic' needs the period of the input", parameter="period_s",
                               controls=("if_chain.period_s", "if_chain.initial_state"), reason="ext_if.propagate: period_s must be a real number for a periodic initial state (ValueError 'period_s')"))
            if osc and swept:
                if ifp.oscillating_swept == "refuse":
                    out.append(_mk("R-OSC-SWEPT-IF", "B7", "REFUSED", "oscillating target on a swept / stepped waveform through an IF chain without the PB1 opt-in", matrix="R-OSC-SWEPT-IF",
                                   controls=("if_chain.oscillating_swept",)))
                else:
                    out.append(_mk("S-OSC-SWEPT-IF", "B7", "DERIVED_CONDITIONAL", "PB1 derived declared inputs: the output bound is DERIVED_CONDITIONAL, never certified",
                                   matrix="S-OSC-SWEPT-IF", controls=("if_chain.oscillating_swept",)))
                    if ifp.initial_state == "periodic":
                        out.append(_mk("R-OSC-SWEPT-IF-PERIODIC", "B7", "REFUSED", "initial_state='periodic' is not verified for an oscillating swept scene", matrix="R-OSC-SWEPT-IF-PERIODIC",
                                       controls=("if_chain.initial_state",)))
                    if g.kind == "sfcw" and g.f0_hz >= 1.0e9 and g.phase_model in ("vco", "coherent", "continuous") and ifp.input_error_bound_v is None and rec.fs_hz * g.sfcw_t_step_s > 1.0 + 1e-9:
                        out.append(_mk("R-OSC-SFCW-COHERENT-INPUT-ERROR", "B7", "NOT_EVALUATED", "several samples per dwell without an assumed input-sample error: a run may be REFUSED",
                                       matrix="R-OSC-SFCW-COHERENT-INPUT-ERROR", expected_run="if_spec.input_error_bound_v", controls=("if_chain.input_error_bound_v",)))
            elif osc:
                out.append(_mk("S-CW-OSC-IF", "B7", "DERIVED_CONDITIONAL", "CW oscillating row through the chain: the output bound is DERIVED_CONDITIONAL", matrix="N-OSC-BOUND"))
            statics = [t for t in en if t.motion != "oscillating"]
            if swept and not (osc and ifp.oscillating_swept == "refuse"):
                if statics:
                    out.append(_mk("S-CV-IF", "B7", "SUPPORTED", "static / constant-velocity rows through the chain (6.2a / 6.3 rows)", matrix="S-CV-IF", informational=True))
                key = (st.scale, g.kind, bool(statics))
                ref = _IF_BOUND_REFERENCE_V.get(key)
                on_ref_grid = abs(rec.fs_hz * dense_factor(st) - _IF_BOUND_REFERENCE_FS_HZ[st.scale]) <= 1.0e-9 * _IF_BOUND_REFERENCE_FS_HZ[st.scale]
                differs = if_bound_reference_differences(st) if ref is not None else ()          # the blocks that differ from the reference cell the bound was measured on
                expected = ref is not None and on_ref_grid and not differs and ifp.output_tolerance_v < ref * _if_bound_record_factor(st)
                cls = f"{g.kind} / {'with static or constant-velocity rows' if statics else 'oscillating row only'} / {st.scale}"
                if expected:
                    txt = (f"the DERIVED output bound of the accepted propagator is evaluated at RUN; this configuration is the reference cell of its class ({cls}) (record length aside) and there the bound is "
                           f"{ref * _if_bound_record_factor(st):.6g} V or more (EMPIRICAL, reference parameters) > the tolerance {ifp.output_tolerance_v:g} V: a run is EXPECTED to be REFUSED (if_spec.output_tolerance_v)")
                else:
                    why = ("; no prediction: this configuration differs from that reference cell in " + ", ".join(differs) + " (the bound moves with them)") if differs else \
                          ("" if on_ref_grid or ref is None else f"; no prediction: this record is on the grid rate {rec.fs_hz * dense_factor(st):g} Hz, not on the reference {_IF_BOUND_REFERENCE_FS_HZ[st.scale]:g} Hz")
                    txt = (f"the DERIVED output bound of the accepted propagator is known only at RUN (it moves with f_s, the chirp, the chain and the rows) and a run is REFUSED "
                           f"(if_spec.output_tolerance_v) when it exceeds the tolerance {ifp.output_tolerance_v:g} V; reference cell of this class ({cls}): "
                           + (f"{ref:.6g} V (EMPIRICAL, valid only on that cell, grid rate {_IF_BOUND_REFERENCE_FS_HZ[st.scale]:g} Hz)" if ref is not None else "no reference cell") + why)
                out.append(_mk("R-IF-BOUND-TOLERANCE", "B7", "NOT_EVALUATED", txt, matrix="R-IF-BOUND-TOLERANCE", expected_run="if_spec.output_tolerance_v" if expected else None,
                               controls=("if_chain.output_tolerance_v",), informational=not (statics or expected)))
            if g.kind == "sfcw":
                out.append(_mk("R-SFCW-SETTLING", "B7", "NOT_EVALUATED", "the dwell settling is checked at run (settling_policy 'refuse' refuses a chain that does not settle)",
                               matrix="R-SFCW-SETTLING", informational=ifp.settling_policy == "flag", controls=("if_chain.settling_policy",)))
            if ifp.noise == "exclude" and mx.noise_mode != "off":
                out.append(_mk("N-NOISE-EXCLUDED", "B7", "NOT_EVALUATED", "the noise realization is not in the record (noise-free, OPTIMISTIC)", matrix="N-NOISE-EXCLUDED"))
            if mx.noise_mode != "off" and ifp.noise == "filter":
                out.append(_mk("N-NOISE-BOUND", "B7", "NOT_EVALUATED", "the filtered noise has no bound", matrix="N-NOISE-BOUND", informational=True))
        if not out:
            out.append(_mk("S-IF", "B7", "SUPPORTED", "accepted IF chain (6.1 / E6)" if ifp.enabled else "no IF chain", informational=True))
        # C3 (2026-11-30): the informational L-IF-POST-DESCRIPTION (C1 fix sci-C1-R07, rounds 2-4) was removed: C2c made the scope-7 'chain_description' (value and note) and the
        # 'chain total' note of s7_response list the post sections of the EVALUATED engine chain (ch.post), so the text gap it stated no longer exists (tests/test_lab_c3_release.py,
        # and the C1 gate tests/test_lab_c1_chain.py reads the actual texts).
    elif block == "B8":
        if ad.enabled:
            if ad.sampling_impairments_active and rec.oversample < 4:
                out.append(_mk("R-JITTER-ARRAY", "B8", "REFUSED", "jitter / aperture need a dense analog record (oversample >= 4)", matrix="R-JITTER-ARRAY",
                               controls=("record.oversample", "adc.jitter_sigma_s", "adc.aperture_t_a_s")))
            elif ad.sampling_impairments_active:
                guard = dense_guard_samples(st)
                t_min = min_t0_for_guard_s(st)
                if rec.t0_s - guard / (rec.oversample * rec.fs_hz) < 0.0:
                    out.append(_mk("L-JITTER-GUARD", "B8", "REFUSED",
                                   f"jitter / aperture need {guard} guard samples before t0: t0 must be >= {t_min:.9g} s (got {rec.t0_s:.9g} s)", parameter="t0_s",
                                   controls=("record.t0_s", "adc.jitter_sigma_s", "adc.aperture_t_a_s", "record.oversample"),
                                   reason="ext_chain.run: the dense analog grid starts guard = ceil(max(8 sigma_jitter, t_a) / dt_dense) + 2 samples before t0 and the generator / scene "
                                          "are defined for t >= 0 (ExtChainRefusal 't0_s')"))
            if ad.impairments_active:
                out.append(_mk("L-ADC-IMPAIRMENT-MODEL", "B8", "MODEL", "E7 impairments are MODELS (jitter, aperture, gain / offset, dither)", controls=("adc.jitter_sigma_s",)))
        fb = _beat_max_hz(st)
        if fb is not None and fb > rec.fs_hz / 2.0:
            grid = rec.fs_hz * dense_factor(st)
            out.append(_mk("N-ADC-ALIAS", "B8", "NOT_EVALUATED",
                           f"nominal f_b,max = {fb:.6g} Hz > f_s / 2 = {rec.fs_hz / 2.0:.6g} Hz" + (" (also above the dense grid Nyquist: aliased in the E5 samples)" if fb > grid / 2.0 else ""),
                           matrix="N-ADC-ALIAS", controls=("record.fs_hz", "record.oversample")))
        if not out:
            out.append(_mk("S-ADC", "B8", "SUPPORTED", "accepted Stage 7 converter" if ad.enabled else "no ADC", informational=True))
        out += _far_field_noif_findings(st, "B8")              # H1 (G-01 display part): after S-ADC, so a far-field state keeps exactly its previous findings
    elif block == "B9":
        r = dsp.route
        if r != "none":
            if not ad.enabled:
                out.append(_mk("R-DSP-NO-ADC", "B9", "REFUSED", "DSP consumes the DIGITALIZED record: enable the ADC", matrix="R-DSP-NO-ADC", controls=("dsp.route", "adc.enabled")))
            compat = {"cw": ("cw_displacement", "cw_sidebands", "stft_ridge", "iq_identifiability"),
                      "sawtooth": ("fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "iq_identifiability"),
                      "triangle": ("fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "iq_identifiability"),
                      "sfcw": ("sfcw_profile", "sfcw_displacement", "stft_ridge", "iq_identifiability")}[g.kind]
            if r not in compat:
                out.append(_mk("L-ROUTE-WAVEFORM", "B9", "REFUSED", f"route {r!r} is not defined for the {g.kind!r} waveform (it needs "
                               + ("a CW wavelength" if r.startswith("cw") else "a sweep slope" if r in ("fmcw_displacement", "range_time", "range_doppler") else "an SFCW plan") + ")",
                               parameter="dsp.route", controls=("dsp.route",), reason="route / waveform pairing of the PB4 reference scenarios (planned steps): routes " + ", ".join(compat)))
            if real and r == "cw_displacement":
                out.append(_mk("R-REAL-SIGNED", "B9", "REFUSED", "a REAL CW record has no unique phase: cos(b) = cos(-b)", matrix="R-REAL-SIGNED", controls=("dsp.route", "mixer.architecture")))
            if real and r == "sfcw_displacement":
                out.append(_mk("R-SFCW-DISPLACEMENT-REAL", "B9", "REFUSED", "signed SFCW displacement from a real record: not implemented / not verified", matrix="R-SFCW-DISPLACEMENT-REAL",
                               controls=("dsp.route", "mixer.architecture")))
            if real and r == "sfcw_profile":
                out.append(_mk("R-SFCW-REAL", "B9", "REFUSED", "conjugate-symmetric SFCW profile from a real record (mirror target)", matrix="R-SFCW-REAL", controls=("dsp.route", "mixer.architecture")))
            if r == "cw_displacement" and dsp.dc == "none" and ifp.dc_blocked:
                out.append(_mk("R-AC-DISPLACEMENT", "B9", "REFUSED", "dc='none' behind an AC-coupled chain (H(0) = 0): the static line is removed", matrix="R-AC-DISPLACEMENT",
                               controls=("dsp.dc", "if_chain.hpf_enabled", "dsp.route")))
            if r == "cw_displacement" and dsp.dc == "fit" and ifp.dc_blocked:
                out.append(_mk("L-AC-DC-FIT", "B9", "NOT_EVALUATED", "dc='fit' behind an AC-coupled chain (H(0) = 0) is NOT validated: the chain distorts the circle (measured 6 % to 36 % amplitude error); "
                               "use cw_sidebands (DC-immune)", matrix="R-AC-DISPLACEMENT", controls=("dsp.dc", "if_chain.hpf_enabled", "dsp.route")))
            if r in ("cw_displacement", "cw_sidebands") and ifp.dc_blocked:
                out.append(_mk("N-CHAIN-REFERENCE", "B9", "NOT_EVALUATED", "the small-signal 'through the chain' reference needs H(0) != 0: NOT_EVALUATED behind an AC-coupled chain",
                               matrix="N-CHAIN-REFERENCE", informational=True))
            if real and r in ("fmcw_displacement", "range_doppler") and dsp.beat_sign == "none":
                out.append(_mk("L-BEAT-SIGN-DECLARE", "B9", "REFUSED", "a REAL record needs a DECLARED beat sign (project convention -sign(S))", parameter="beat_sign",
                               controls=("dsp.beat_sign",), reason="dsp_motion.displacement_from_fmcw / stage8.process: a real record is signed only through a declared beat_sign (E8c); "
                                                                   "without it the signed result is refused by name"))
            if real and r == "fmcw_displacement" and dsp.beat_sign == "reversed":
                out.append(_mk("L-BEAT-SIGN-WRONG", "B9", "REFUSED", "a reversed beat sign contradicts the slope: the engine refuses the wrong declaration by name",
                               parameter="beat_sign", controls=("dsp.beat_sign",), reason="E8c / dsp_motion: a declared beat_sign that contradicts the slope S is refused (MotionRefusal 'beat_sign'; probed in build_lab/A0a/scripts/probe_refusals.py)"))
            if real and r == "range_doppler" and dsp.beat_sign == "reversed":
                out.append(_mk("L-BEAT-SIGN-HYPOTHESIS", "B9", "NOT_EVALUATED", "a reversed beat sign is a contrary HYPOTHESIS for the range-Doppler step: the engine does not refuse it, the Doppler axis "
                               "comes out with the opposite sign", controls=("dsp.beat_sign",), informational=True))
            # VAL fix sci-VAL-01: the field is INACTIVE (its hash is ignored and the runner never passes it) on every route but range_doppler; a leftover value must not make B9 REFUSED there
            if dsp.iq_imbalance_correction == "requested" and r in DSP_FIELD_ROUTES["iq_imbalance_correction"]:
                out.append(_mk("R-IQ-CORRECTION-RD", "B9", "REFUSED", "I/Q imbalance correction inside the range-Doppler step is not done by Stage 8", matrix="R-IQ-CORRECTION-RD",
                               controls=("dsp.iq_imbalance_correction",)))
            # declared hypotheses the lab holds as optional fields (probed against the engine in tests/test_lab_core_validation.py)
            brk = DSP_FIELD_ROUTES["f_bracket_lo_hz"]
            if r in brk:
                out += _lo_hi_findings("B9", dsp.f_bracket_lo_hz, dsp.f_bracket_hi_hz, "f_bracket_lo_hz", "f_bracket_hi_hz", "f_bracket_hz",
                                       ("dsp.f_bracket_lo_hz", "dsp.f_bracket_hi_hz"), "bracket", required=r in DSP_BRACKET_REQUIRED)
            if r in DSP_KEEP_ROUTES:
                kp = _lo_hi_findings("B9", dsp.keep_start_s, dsp.keep_stop_s, "keep_start_s", "keep_stop_s", "t_keep_start_s" if dsp.keep_start_s is None else "t_keep_stop_s",
                                     ("dsp.keep_start_s", "dsp.keep_stop_s"), "keep", required=True)
                out += kp
                if not kp and g.kind in _CHIRP and dsp.keep_stop_s > g.t_rep_s * (1.0 + 1e-12):
                    out.append(_mk("L-DSP-KEEP-REPETITION", "B9", "REFUSED", f"the kept window ends at {dsp.keep_stop_s:g} s, after the repetition T_rep = {g.t_rep_s:g} s",
                                   parameter="t_keep_stop_s", controls=("dsp.keep_stop_s", "generator.chirp_s"),
                                   reason="dsp_slowtime: need 0 <= t_keep_start_s < t_keep_stop_s <= T_rep (refused by name)"))
            out += _lo_hi_findings("B9", dsp.record_start_s, dsp.record_stop_s, "record_start_s", "record_stop_s", "record_window_s", ("dsp.record_start_s", "dsp.record_stop_s"),
                                   "record-window", required=False)
            if r == "stft_ridge":
                for nm, field_, par in (("segment length", dsp.stft_segment_length, "segment_length"), ("hop", dsp.stft_hop, "hop")):
                    if field_ is None:
                        out.append(_mk(f"L-DSP-REQUIRED-{par}", "B9", "REFUSED", f"the route REQUIRES the declared {nm}", parameter=par,
                                       controls=("dsp.stft_segment_length", "dsp.stft_hop"), reason=f"ext_chain stft_ridge: '{par}' is required (ExtChainRefusal)"))
                if dsp.stft_segment_length is not None:
                    # N = samples the estimator receives: the whole record, or (sound upper bound) those of the declared record window [lo, hi): at most floor((hi - lo) f_s) + 1
                    n_rec = rec.n_samples
                    if dsp.record_start_s is not None and dsp.record_stop_s is not None and dsp.record_start_s < dsp.record_stop_s:
                        n_rec = min(n_rec, int(math.floor((dsp.record_stop_s - dsp.record_start_s) * rec.fs_hz)) + 1)
                    if dsp.stft_segment_length > n_rec:
                        out.append(_mk("L-DSP-STFT-SEGMENT", "B9", "REFUSED", f"the segment length {dsp.stft_segment_length} exceeds the {n_rec} samples the estimator receives: no complete segment",
                                       parameter="segment_length", controls=("dsp.stft_segment_length", "record.n_samples", "dsp.record_start_s", "dsp.record_stop_s"),
                                       reason="dsp_tf._segment_grid: L > N leaves no complete segment (TimeFrequencyRefusal 'segment_length'; probed in build_lab/A0a/verify/fc_f5.py)"))
                    if dsp.stft_hop is not None and dsp.stft_hop > dsp.stft_segment_length:
                        out.append(_mk("L-DSP-STFT-HOP", "B9", "REFUSED", f"the hop {dsp.stft_hop} exceeds the segment length {dsp.stft_segment_length}: samples between segments would be skipped",
                                       parameter="hop", controls=("dsp.stft_hop", "dsp.stft_segment_length"),
                                       reason="dsp_tf._segment_grid: hop > L would skip samples between segments (TimeFrequencyRefusal 'hop', refused never silent)"))
            if r in DSP_SFCW_PLAN_ROUTES:
                if dsp.sfcw_settle_s is None or dsp.sfcw_max_range_m is None:
                    out.append(_mk("L-DSP-REQUIRED-plan", "B9", "REFUSED", "the SFCW routes REQUIRE the declared plan: settle_s and max_range_m", parameter="plan",
                                   controls=("dsp.sfcw_settle_s", "dsp.sfcw_max_range_m"), reason="ext_chain: 'plan' is required by the SFCW routes (the SfcwPlan is the caller's DECLARATION)"))
                elif g.kind == "sfcw":
                    try:
                        _sf.SfcwPlan.from_waveform(_wf.SteppedFrequencyWaveform(g.f0_hz, g.sfcw_step_hz, g.sfcw_n_steps, g.sfcw_t_step_s), phase_convention=g.phase_model,
                                                   settle_s=dsp.sfcw_settle_s, max_range_m=dsp.sfcw_max_range_m, c_mps=pr.c_mps, min_samples_per_dwell=1,
                                                   rx_delay_s=mx.rx_delay_s, lo_delay_s=mx.lo_delay_s)
                    except ValueError as exc:
                        par = getattr(exc, "parameter", None) or "plan"
                        out.append(_mk("L-SFCW-PLAN", "B9", "REFUSED", str(exc).split(": ", 1)[-1][:240], parameter=par,
                                       controls=("dsp.sfcw_settle_s", "dsp.sfcw_max_range_m", "generator.sfcw_step_hz", "generator.sfcw_t_step_s"),
                                       reason="dsp_sfcw.SfcwPlan: the plan's derived rules are refused by name (settle_s >= the round-trip / LO delay, R_max < c / (2 df), a settled window left)"))
            if r in ("fmcw_displacement", "range_time", "range_doppler") and g.kind in _CHIRP:
                spb = rec.fs_hz * g.t_rep_s
                if abs(spb - round(spb)) > 1e-9:
                    out.append(_mk("L-WHOLE-REPETITIONS", "B9", "NOT_EVALUATED", f"T_rep f_s = {spb:.6g} is not an integer: the reference scenarios use whole repetitions",
                                   controls=("record.fs_hz",), reason="PB4 reference rule (ext_reference): the record holds whole repetitions; the DSP routes are verified on those"))
            if r in compat and not (real and r == "cw_displacement"):
                out += _n_fft_findings(st, "B9")
            out.append(_mk("L-ESTIMATOR-MODEL", "B9", "MODEL", "estimator uncertainties (CRB-type) are MODEL values, never bounds", controls=("dsp.route",)))
            out.append(_mk("N-RECORD-CERTIFIED", "B9", "NOT_EVALUATED", "the record is built from ADC output: no Stage 7 certification flags", matrix="N-RECORD-CERTIFIED", informational=True))
            if (r == "cw_sidebands" or (r == "cw_displacement" and not ifp.dc_blocked)) and mx.architecture == "iq" and ad.enabled and osc and g.kind == "cw" \
                    and not [f for f in out if f.status == "REFUSED"]:
                out.append(_mk("S-CW-OSC-IQ-IF-ADC-DSP", "B9", "SUPPORTED", "CW oscillating target, I/Q, E7 ADC, E8c recovery (the laboratory class)", matrix="S-CW-OSC-IQ-IF-ADC-DSP"))
            if r == "sfcw_displacement" and mx.architecture == "iq" and ad.enabled and not [f for f in out if f.status == "REFUSED"]:
                out.append(_mk("S-SFCW-DISPLACEMENT", "B9", "SUPPORTED", "signed SFCW displacement of an I/Q record (PB3)", matrix="S-SFCW-DISPLACEMENT"))
        else:
            out.append(_mk("S-DSP", "B9", "SUPPORTED", "no estimator route selected (record only)", informational=True))
        out += _far_field_noif_findings(st, "B9")              # H1 (G-01 display part): lab_chain B9 inherits the B8 flag on every route, 'none' included
    return out


# H1 (campaign C, G-01 display part). On the no-IF route the engine (ext_chain) masks only NON-FINITE analog samples, so the instants its Stage 4.1 indicator flags
# out_of_domain_any (the far-field condition of the declared apertures) reach the ADC and every estimate unmasked; lab_chain B8 / B9 carry that count after a run
# (lab_chain.OOD_UNMASKED, reason parameter 'out_of_domain_any'; G1 fix pass 1). validate() is a function of the STATE (it runs before the chain), so it states the SAME far-field
# condition in closed form, with the sizes lab_chain gives the engine, as the finding below; the exact instant count belongs to the run (plots of scopes 8 / 9, lab_compute_c).
FARFIELD_NOIF_ID = "L-FARFIELD-NOIF"


def _engine_aperture_sizes(st: LabState) -> tuple:
    """((side, d) ...) of the aperture sizes the ENGINE receives for its far-field indicator (G1, lab_chain.build_receive_antenna / _tx_aperture_kw): receive d = the larger of
    rx.aperture_size_m and the selected RX pattern's antenna_pattern `aperture_size_m`; transmit d = the selected TX pattern's `aperture_size_m`. A side with none is not evaluated
    by the engine. A pattern the engine refuses yields () (its own block is REFUSED by name upstream: B8 / B9 are then not evaluated at all)."""
    lam = pattern_wavelength_m(st)
    try:
        d_rx = st.rx.aperture_size_m
        if st.rx.pattern != "none":
            d_p = _engine_pattern(st.rx, lam).aperture_size_m
            if d_p is not None:
                d_rx = d_p if d_rx is None else max(d_rx, d_p)
        d_tx = _engine_pattern(st.tx, lam).aperture_size_m if st.tx.pattern != "none" else None
    except (ValueError, TypeError):
        return ()
    return tuple((side, float(d)) for side, d in (("rx", d_rx), ("tx", d_tx)) if d is not None)


def _min_range_in_record_m(t: "TargetSpec", rec: "RecordParams") -> float:
    """The smallest range a target reaches inside the record [t0, t0 + T_obs] (closed form of the declared kinematics): static: R; constant velocity: the smaller end value;
    oscillating R(t) = R + x_r sin(2 pi f_m t + phi_m): R - x_r when a trough instant lies in the window, else the smaller end value."""
    t0, t1 = rec.t0_s, rec.t0_s + rec.t_obs_s
    if t.motion == "constant_velocity":
        return min(t.range_m + t.velocity_mps * t0, t.range_m + t.velocity_mps * t1)
    if t.motion == "oscillating" and t.osc_amplitude_m > 0.0:
        w = 2.0 * math.pi * t.osc_frequency_hz
        k = math.ceil((w * t0 + t.osc_phase_rad + 0.5 * math.pi) / (2.0 * math.pi))     # first trough (w t + phi = -pi/2 + 2 pi k) at or after t0
        if (2.0 * math.pi * k - 0.5 * math.pi - t.osc_phase_rad) / w <= t1:
            return t.range_m - t.osc_amplitude_m
        return min(t.range_m + t.osc_amplitude_m * math.sin(w * x + t.osc_phase_rad) for x in (t0, t1))
    return t.range_m


def _far_field_noif_findings(st: LabState, block: str) -> list:
    """The L-FARFIELD-NOIF finding of B8 / B9 (NOT_EVALUATED; parameter None, as the Finding contract asks for a NOT_EVALUATED finding without an engine refusal: the engine
    indicator `out_of_domain_any` is named in the summary, and lab_chain's own B8 / B9 reason keeps the parameter 'out_of_domain_any' to itself): ADC enabled, IF chain
    disabled (the no-IF route) and at least one enabled target closer, somewhere in the record, than the far-field distance of a declared aperture
    R_ff = max(2 d^2 / lambda(f_hi), N_LAMBDA lambda(f_hi)), f_hi = f_max (c + v) / (c - v), v = |v| or the peak speed 2 pi f_m x_r (receiver.simulate's own rule; the closed form of
    the V4 / V5-FARFIELD predicates of lab_text_b, with the sizes the engine receives). Nothing is masked or refused (a masking / refusal policy is a researcher decision): the block
    stays runnable, only its validation status says that its results rest on an out-of-domain model. Empty for every state with no declared size (every pattern-'none' preset).
    On the IF path the engine masks those instants (explicit 0 V placeholder in the ADC record for a chirp, refusal for CW / SFCW; lab_chain unmasked count 0), so the
    finding is not raised there."""
    if not st.adc.enabled or st.if_chain.enabled:
        return []
    sizes = _engine_aperture_sizes(st)
    if not sizes:
        return []
    c, f_max = st.propagation.c_mps, st.generator.f_max_hz
    hits = []
    for t in st.targets.enabled:
        v = t.peak_speed_mps
        if not v < c:
            return []                                    # the scene itself is refused (V4-SPEED / MotionRefusal): no far-field statement
        lam = c / (f_max * ((c + v) / (c - v)) if v else f_max)
        r_min = _min_range_in_record_m(t, st.record)
        for side, d in sizes:
            thr = max(_rq.far_field_distance(d, lam), _rx.N_LAMBDA * lam)
            if r_min < thr:
                hits.append(f"{t.id}/{side}: R_min = {r_min:.4g} m < {thr:.4g} m (d = {d:.4g} m)")
    if not hits:
        return []
    what = "the ADC record and its codes" if block == "B8" else "every estimate of the digital processing"
    return [_mk(FARFIELD_NOIF_ID, block, "NOT_EVALUATED",
                f"near field on the no-IF route ({'; '.join(hits)}): the engine flags these instants out of its far-field domain (out_of_domain_any) but the no-IF route does not mask them, "
                f"so {what} rest on an out-of-domain model (computed, shown for study only, not certified); the run gives the number of affected instants",
                reason="closed form of the engine's Stage 4.1 indicator (receiver: R >= max(2 d^2 / lambda(f_hi), 10 lambda(f_hi)) with the sizes lab_chain gives the engine; "
                       "the V4 / V5-FARFIELD rule of scopes 4 / 5); lab_chain B8 / B9 carry the exact count (out_of_domain_unmasked_n). Nothing is masked or refused; "
                       "with the IF chain enabled the engine masks these instants: for a chirp an explicit 0 V placeholder in the ADC record (never interpolated; the "
                       "kept DSP window must not contain them), for CW / SFCW a refusal")]


def _leakage_findings(st: LabState) -> list:
    """C1: the combinations of the leakage fields that the engine REFUSES (ext_mixer.ExtendedMixerConfig._validate, ExtMixerRefusal 'leakage'; mixer_leakage: the effective
    self-mixing delay above mixer_delay.DELAY_MAX_S, ValueError) reported by name before a run, plus the MODEL statement of the ASSUMED values. Each rule is replayed against
    the engine in tests/test_lab_c1_chain.py."""
    mx, rx = st.mixer, st.rx
    out = [_mk("L-LEAKAGE-ASSUMED", "B6", "MODEL", "mixer leakage / feedthrough: ASSUMED educational values (the laboratory coupling, isolation and feedthrough are UNKNOWN)",
               controls=("mixer.leakage_enabled",))]
    if mx.feedthrough_enabled and mx.feed_source == "lo" and mx.model != "multiplier":
        out.append(_mk("L-LEAKAGE-LO-FEED-MODEL", "B6", "REFUSED", "LO feedthrough needs the LO amplitude A_LO: multiplier model only", parameter="leakage",
                       controls=("mixer.feed_source", "mixer.model"), reason="ext_mixer.ExtendedMixerConfig refuses an LO feedthrough path with the conversion-gain model (ExtMixerRefusal 'leakage')"))
    if mx.leak_mechanism == "lo_self_mixing" and mx.leak_lo_port == "q" and mx.architecture != "iq":
        out.append(_mk("L-LEAKAGE-Q-PORT-REAL", "B6", "REFUSED", "lo_port 'q' needs the quadrature (I/Q) mixer", parameter="leakage",
                       controls=("mixer.leak_lo_port", "mixer.architecture"), reason="ext_mixer.ExtendedMixerConfig refuses lo_port='q' without iq (ExtMixerRefusal 'leakage')"))
    if mx.feedthrough_enabled and mx.feed_source == "rf" and mx.noise_mode != "off" and mx.noise_stage4_budget:
        out.append(_mk("L-LEAKAGE-RF-FEED-NOISE", "B6", "REFUSED", "an RF -> IF feedthrough path would feed the RF noise through as well (not modelled)", parameter="leakage",
                       controls=("mixer.feed_source", "mixer.noise_stage4_budget", "mixer.noise_mode"),
                       reason="ext_mixer.ExtendedMixerConfig: RF-rate noise source (Stage 4 budget) with an RF feedthrough path (5.5 rule C2, ExtMixerRefusal 'leakage')"))
    if mx.leak_mechanism == "lo_self_mixing" and mx.lo_delay_s + mx.leak_delay_s > _md.DELAY_MAX_S:
        out.append(_mk("L-LEAKAGE-DELAY", "B6", "REFUSED", f"the effective self-mixing delay lo_delay_s + delay_s = {mx.lo_delay_s + mx.leak_delay_s:.6g} s exceeds {_md.DELAY_MAX_S:g} s",
                       parameter="delay_s", controls=("mixer.leak_delay_s", "mixer.lo_delay_s"),
                       reason="mixer_leakage: the effective leakage delay tau_lo + d must not exceed mixer_delay.DELAY_MAX_S (ValueError at the mixing)"))
    if mx.feedthrough_enabled and mx.output == "difference":
        out.append(_mk("L-LEAKAGE-FEED-DIFFERENCE", "B6", "SUPPORTED", "the feedthrough is an RF-scale term near f0: the difference channel excludes it (its waveform is reported in B6; "
                       "it reaches the channel only with mixer.output 'total')", controls=("mixer.feedthrough_enabled", "mixer.output"), informational=True))
    return out


def _filter_design_finding(exc, which: str, ifp) -> Finding:
    """REFUSED L-IF-FILTER-DESIGN: an `if_filter.design` refusal of the low-pass / high-pass section, named by the engine word of its message (order / family / ripple_db / fc_hz)."""
    msg = str(exc)
    word = next((w for w in ("ripple_db", "order", "family", "fc_hz") if w in msg), "design")
    if "RC filter" in msg:
        word = "order"
    field_ = {"order": f"if_chain.{which}_order", "family": f"if_chain.{which}_family", "ripple_db": "if_chain.lpf_ripple_db", "fc_hz": f"if_chain.{which}_fc_hz"}.get(word)
    ctr = tuple(c for c in (field_, f"if_chain.{which}_family", f"if_chain.{which}_order") if c)
    return _mk("L-IF-FILTER-DESIGN", "B7", "REFUSED", f"{'low' if which == 'lpf' else 'high'}-pass section: {msg}", parameter=word, controls=tuple(dict.fromkeys(ctr)),
               reason="if_filter.design refuses this family / order / ripple combination (ValueError; the offending word of the message names the parameter)")


ISOLATED_MODE_STATEMENT = ("ISOLATED mode studies one block on the canonical upstream blocks (the reference preset of the scale: sawtooth generator, I/Q, ...) plus your shared scene "
                           "(targets, time base): an edit invalidates only its own block, and the other scopes keep showing THEIR canonical upstream. Consequences: a study that depends "
                           "on an upstream choice of yours (for example envelope-rate mixer noise, which needs a CW generator) is judged on the canonical upstream; switch to "
                           "INTEGRATED mode so that every upstream block is yours and a change reaches every block downstream of it")


ISOLATED_ACTIVE_STATEMENT = ("ISOLATED mode with a STUDIED block: the studied block and every block after it are yours (an edit of the studied block, or of a later one, reaches every block downstream of it); "
                             "every block before the studied one is the canonical block of the scale (the reference preset: sawtooth generator, I/Q, ...) plus your shared scene (targets, time base). "
                             "A study that depends on a choice of yours upstream of the studied block (for example envelope-rate mixer noise, which needs a CW generator) is judged on the canonical "
                             "upstream; study an earlier block, or switch to INTEGRATED mode so that every upstream block is yours")


def isolated_mode_statement(state: LabState) -> str:
    """The sentence that states the isolated-mode rule that applies to `state` (ISOLATED_MODE_STATEMENT, or ISOLATED_ACTIVE_STATEMENT when a studied block is set)."""
    return ISOLATED_MODE_STATEMENT if state.active_block is None else ISOLATED_ACTIVE_STATEMENT


def isolated_unseen_blocks(state: LabState, block: str) -> tuple:
    """In ISOLATED mode, the blocks upstream of `block` whose user's parameters differ from the canonical block that `block` is judged on (B4 is the shared scene, never replaced):
    what the user edited but this block does not see. () in integrated mode, for B1, or when the user's upstream blocks equal the canonical ones."""
    if block not in BLOCKS:
        raise LabRefusal("block", f"unknown block {block!r}")
    if state.mode != "isolated":
        return ()
    canon = default_state(state.scale)
    return tuple(b for b in BLOCKS[:isolated_pivot(block, state.active_block)] if b != "B4" and state.block(b).payload(with_local=False) != canon.block(b).payload(with_local=False))


def validate(state: LabState) -> ValidationReport:
    """Per-block status and per-combination findings of `state` (see Finding). Isolated mode: each block is judged on its own canonical-upstream view; integrated mode: a
    REFUSED block makes every later block NOT_EVALUATED ('upstream B_k REFUSED', not runnable). Isolated mode with a studied block B_a (`state.active_block`): the blocks from B_a on
    chain like the integrated mode (a REFUSED block makes the later ones NOT_EVALUATED), the blocks before B_a are each judged on their own canonical view."""
    if not isinstance(state, LabState):
        raise LabRefusal("state", "must be a LabState")
    blocks = {}
    blocked = None
    allf = []
    chain_from = 0 if state.mode == "integrated" else (BLOCKS.index(state.active_block) if state.active_block is not None else len(BLOCKS))     # first block of the chained run
    for b in BLOCKS:
        chained = BLOCKS.index(b) >= chain_from
        fs = tuple(_rule_findings(canonical_state(state, b), b))
        unseen = isolated_unseen_blocks(state, b)
        if unseen:
            fs = fs + (Finding("I-ISOLATED-UPSTREAM", b, "SUPPORTED", None,
                               f"isolated mode: this block is judged on the CANONICAL {', '.join(unseen)} (your edits of {'that block' if len(unseen) == 1 else 'those blocks'} are not seen here)",
                               isolated_mode_statement(state), (), "lab", True),)
        own =max((x.status for x in fs if not x.informational), key=lambda s: _SEVERITY[s], default="SUPPORTED")
        if chained and blocked is not None:
            fs = fs + (Finding("L-UPSTREAM-REFUSED", b, "NOT_EVALUATED", None, f"upstream block {blocked} is REFUSED",
                               f"the chain stops at {blocked}: no later block can be evaluated", (), "lab"),)
            status, runnable, by = ("REFUSED" if own == "REFUSED" else "NOT_EVALUATED"), False, blocked
        else:
            status, runnable, by = own, own != "REFUSED", None
            if chained and own == "REFUSED":
                blocked = b
        blocks[b] = BlockStatus(b, status, fs, runnable, by)
        allf.extend(fs)
    return ValidationReport(state.mode, MappingProxyType(blocks), tuple(allf))


def option_status(state: LabState, path: str, value) -> tuple:
    """(status, reason) of setting `path` to `value` on `state` (what the UI shows next to / instead of an option): a domain error is ('REFUSED', message); otherwise the
    worst status of the findings that involve `path` after the change ('SUPPORTED' when none)."""
    try:
        new = set_field(state, path, value)
    except LabRefusal as exc:
        return "REFUSED", str(exc)
    rep = validate(new)
    hits = [f for f in rep.findings if path in f.controls and not f.informational]
    if not hits:
        return "SUPPORTED", ""
    w = max(hits, key=lambda f: _SEVERITY[f.status])
    return w.status, f"{w.parameter or w.id}: {w.summary}"


def refusal_table() -> tuple:
    """The lab's refusal rules vs the live matrix: rows {id, matrix_id, matrix_status, matrix_parameter} of the matrix-linked rules, for the tests and the notes."""
    ids = ["R-CLUTTER", "R-IF-TOTAL", "R-NOISE-ENV-SWEPT", "R-NOISE-RF-GHZ", "R-OSC-SWEPT-IF", "R-OSC-SWEPT-IF-PERIODIC", "R-JITTER-ARRAY", "R-DSP-NO-ADC", "R-REAL-SIGNED",
           "R-SFCW-DISPLACEMENT-REAL", "R-SFCW-REAL", "R-AC-DISPLACEMENT", "R-IQ-CORRECTION-RD", "R-IF-BOUND-TOLERANCE", "R-OSC-SFCW-COHERENT-INPUT-ERROR", "R-SFCW-SETTLING",
           "N-ADC-ALIAS", "N-OSC-BOUND", "N-NOISE-BOUND", "N-NOISE-EXCLUDED", "N-RECORD-CERTIFIED", "N-CHAIN-REFERENCE", "S-OSC-SWEPT-IF", "S-OSC-SWEPT-NOIF", "S-CV-IF", "S-CW-OSC-IQ-IF-ADC-DSP",
           "S-SFCW-DISPLACEMENT"]
    m = _matrix()
    return tuple({"id": i, "matrix_status": m[i].status, "matrix_parameter": m[i].parameter} for i in ids)


# ====================================================================================================== cost model
AUTO_BUDGET_S = 0.75
COST_MEASUREMENTS = "build_lab/A0a/cost_measurements.json"
# EMPIRICAL, this machine (Windows 11 laptop, single process, numpy 2.x): wall-clock seconds of ext_chain.run on the scaled sawtooth I/Q single-target reference (build_lab/A0a/scripts/measure_cost.py)
_COST_MIXER = ((2000, 0.174), (5000, 0.211), (10000, 0.360), (20090, 0.505), (40180, 0.700))            # E3b echoes + E5 mixer (no IF, no ADC, no DSP)
_COST_IF_EXTRA = ((2000, 0.070), (5000, 0.165), (10000, 0.400), (20090, 1.380), (40180, 4.800))           # the E6 chain with the PB1 opt-in, on top of the mixer
_COST_ADC_EXTRA = 0.03                                                                                    # E7 quantizer
# E8 / Stage 8 estimators on top of the chain, wall-clock of ext_chain.apply_dsp on a pre-built record per ROUTE (build_lab/A0a/fix/scripts/measure_dsp_cost.py,
# measure_sidebands_cost.py; EMPIRICAL, this machine). cw_sidebands is SUPERLINEAR (profile least squares over the harmonic model, about n^1.5 at 1 000 samples, n^2 above 4 000): a linear term would
# class a long CW record 'auto' while it takes tens of seconds.
_COST_DSP_ROUTE = MappingProxyType({
    "cw_displacement": ((1000, 0.032), (2000, 0.064), (4000, 0.133), (8000, 0.259)),
    "cw_sidebands": ((1000, 0.195), (2000, 0.55), (4000, 2.2), (8000, 8.6), (12000, 19.7), (16000, 33.4), (24000, 73.4)),
    "fmcw_displacement": ((5880, 0.023), (9800, 0.028), (20090, 0.076), (40180, 0.114), (80360, 0.264)),
    "range_time": ((5880, 0.017), (9800, 0.025), (20090, 0.048), (40180, 0.103), (80360, 0.275)),
    "range_doppler": ((5880, 0.024), (9800, 0.035), (20090, 0.047), (40180, 0.066), (80360, 0.155)),
    "iq_identifiability": ((1000, 0.006), (2000, 0.012), (4000, 0.022), (8000, 0.063)),
    "sfcw_displacement": ((12032, 0.134), (20224, 0.21), (40192, 0.468), (80128, 0.847)),
    "sfcw_profile": ((12032, 0.01), (20224, 0.025), (40192, 0.068), (80128, 0.179)),
})
_COST_STFT_PER_FFT_UNIT = 4.5e-8                                                                          # stft_ridge: s per (segment count x n_fft log2 n_fft), 4 x segment FFT (measured 1000 ... 80360 samples)
_COST_DSP_OVERHEAD = 0.01                                                                                 # building the digital record / dispatch
_COST_TARGET_FACTOR = 0.29                                                                                # + this fraction of the single-target chain per extra enabled target
_COST_NOISE_FACTOR = 1.3                                                                                  # seeded envelope noise (CW lab-class: 1.2 ... 1.35 measured)
# C1, EMPIRICAL (this machine, build_lab/C1/measure_post_cost.py): B7 time with N post sections / without = 1 + k N, k = 0.21 (n = 5000), 0.43 (10000), 0.68 (20090) on the scaled
# sawtooth I/Q IF reference: the LARGEST measured k, rounded up, is used (conservative: a block is sent to the Run button earlier, never later)
_COST_IF_POST_SECTION_FACTOR = 0.7
_COST_GEN_BASE, _COST_GEN_PER_SAMPLE = 0.03, 6.5e-7                                                      # E1 generator window, measured by build_lab/A0a/scripts/measure_generator_cost.py (4096 ... 2^20 samples, scaled and lab)


def _interp_loglog(table, n: float) -> float:
    xs = np.log([a for a, _ in table])
    ys = np.log([b for _, b in table])
    x = math.log(max(float(n), 1.0))
    if x <= xs[0]:
        return float(table[0][1])
    if x >= xs[-1]:
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return float(math.exp(ys[-1] + slope * (x - xs[-1])))
    return float(math.exp(np.interp(x, xs, ys)))


def dsp_cost_routes(state: LabState) -> tuple:
    """The engine routes the run of B9 executes for the selected lab route, one entry per ext_chain.DSPStep (the COMPANION steps of lab_chain.build_dsp_steps included): an I/Q
    'cw_displacement' with a declared bracket also runs the superlinear 'cw_sidebands' step (reference-scenario companion, decision 6 of A0a), a triangle 'fmcw_displacement' runs its
    up and down ramps. Measured cause of the ui-F6-residual defect: the bracketed displacement alone is linear, the companion step costs n^2 (build_lab/A0a/fix2)."""
    d = state.dsp
    if d.route == "none":
        return ()
    if d.route == "cw_displacement" and state.mixer.architecture == "iq" and d.f_bracket_lo_hz is not None and d.f_bracket_hi_hz is not None:
        return ("cw_displacement", "cw_sidebands")
    if d.route == "fmcw_displacement" and state.generator.kind == "triangle":
        return ("fmcw_displacement", "fmcw_displacement")
    return (d.route,)


def dsp_cost_estimate_s(state: LabState) -> float:
    """Estimated wall-clock seconds of the DSP steps of the selected route on the record (0 for route 'none'); per-route tables, summed over `dsp_cost_routes` (superlinear for
    cw_sidebands, also as the companion step of a bracketed I/Q cw_displacement). EMPIRICAL."""
    d, n = state.dsp, state.record.n_samples
    routes = dsp_cost_routes(state)
    if not routes:
        return 0.0
    t = _COST_DSP_OVERHEAD
    for r in routes:
        if r == "stft_ridge":
            seg = d.stft_segment_length or 128
            hop = d.stft_hop or max(1, seg // 4)
            nfft = 4 * seg
            t += _COST_STFT_PER_FFT_UNIT * (n / hop) * nfft * math.log2(nfft)
        else:
            t += _interp_loglog(_COST_DSP_ROUTE[r], n)
    return t


def cost_estimate_s(block: str, state: LabState) -> float:
    """Estimated wall-clock seconds to (re)compute `block` (cumulative along the chain: B6 includes the echoes and the mixer, B7 the chain, ...). EMPIRICAL, this machine."""
    if block not in BLOCKS:
        raise LabRefusal("block", f"unknown block {block!r}")
    st = canonical_state(state, block)
    g, rec = st.generator, st.record
    if block in ("B1", "B2"):
        return _COST_GEN_BASE + _COST_GEN_PER_SAMPLE * g.spectrum_n_samples
    nd = rec.n_samples * (rec.oversample if st.adc.enabled else 1)
    nt = max(1, len(st.targets.enabled))
    t = _interp_loglog(_COST_MIXER, nd) * (1.0 + _COST_TARGET_FACTOR * (nt - 1))
    if st.mixer.noise_mode != "off" and block in ("B6", "B7", "B8", "B9"):
        t *= _COST_NOISE_FACTOR
    if block in ("B7", "B8", "B9") and st.if_chain.enabled:
        t_if = _interp_loglog(_COST_IF_EXTRA, nd) * (1.0 + _COST_TARGET_FACTOR * (nt - 1))
        if st.if_chain.post_sections:                                     # C1: each further low-pass section (0: the pre-C1 estimate exactly)
            t_if *= 1.0 + _COST_IF_POST_SECTION_FACTOR * st.if_chain.post_sections
        t += t_if
    if block in ("B8", "B9") and st.adc.enabled:
        t += _COST_ADC_EXTRA
    if block == "B9":
        t += dsp_cost_estimate_s(st)
    return float(t)


def cost_class(block: str, state: LabState) -> str:
    """'auto' (debounced automatic update) or 'run' (explicit Run button): 'run' when the estimated time exceeds AUTO_BUDGET_S, and ALWAYS for an RF-rate noise realization
    (declared, not measured: RF-rate synthesis of a long record)."""
    if block not in BLOCKS:
        raise LabRefusal("block", f"unknown block {block!r}")
    st = canonical_state(state, block)
    if block in ("B6", "B7", "B8", "B9") and st.mixer.noise_mode == "rf":
        return "run"
    return "auto" if cost_estimate_s(block, state) <= AUTO_BUDGET_S else "run"


def cost_table(state: LabState) -> dict:
    """{block: {'class', 'estimate_s'}} - the declared cost class of every recomputation for this state."""
    return {b: {"class": cost_class(b, state), "estimate_s": cost_estimate_s(b, state)} for b in BLOCKS}


# ====================================================================================================== experiments
_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-. ()[]+")


def _check_result_name(what: str, name) -> None:
    """Names of traces / scalars end up in npz keys (`<trace>__x`, `scalar__<name>`), csv rows and json keys: 1 ... 80 characters of letters, digits and `_-. ()[]+`, no
    double underscore (the npz key separator) and not the reserved word 'scalar'."""
    if not isinstance(name, str) or not name:
        raise LabRefusal(f"{what}.name", "must be a non-empty string")
    if len(name) > 80 or not set(name) <= _NAME_CHARS:
        raise LabRefusal(f"{what}[{name[:40]}].name", "at most 80 characters of letters, digits and _ - . ( ) [ ] + and spaces")
    if "__" in name or name == "scalar":
        raise LabRefusal(f"{what}[{name[:40]}].name", "must not contain a double underscore (npz key separator) and must not be 'scalar'")


@dataclass(frozen=True, eq=False)
class Trace:
    """One named signal of an experiment: x (axis, SI base unit), y (real or complex values, NaN = masked / not defined, +-inf kept distinct), their units, the block it belongs to
    and the kind ('deterministic_value', 'realization', 'estimate', 'ground_truth' ...). Arrays are copied read-only."""
    name: str
    x: np.ndarray
    y: np.ndarray
    x_unit: str
    y_unit: str
    block: str = ""
    kind: str = "deterministic_value"

    def __post_init__(self):
        _check_result_name("trace", self.name)
        try:
            x = np.array(self.x, dtype=float, copy=True)
            y = np.array(self.y, copy=True)
            if y.dtype.kind not in "fc":
                y = y.astype(float)
        except (TypeError, ValueError) as exc:
            raise LabRefusal(f"trace[{self.name}]", f"x and y must be numeric arrays: {exc}") from exc
        if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
            raise LabRefusal(f"trace[{self.name}]", f"x and y must be 1-D arrays of the same length, got {x.shape} and {y.shape}")
        if not np.all(np.isfinite(x)):
            raise LabRefusal(f"trace[{self.name}].x", "the axis must be finite")
        x.setflags(write=False)
        y.setflags(write=False)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        if self.block and self.block not in BLOCKS:
            raise LabRefusal(f"trace[{self.name}].block", f"unknown block {self.block!r}")


@dataclass(frozen=True)
class Scalar:
    """One named number of an experiment. The value must be a finite real number (a NaN / inf scalar is a LabRefusal, never exported as a silent null)."""
    name: str
    value: float
    unit: str
    block: str = ""
    kind: str = "deterministic_value"

    def __post_init__(self):
        _check_result_name("scalar", self.name)
        v = self.value
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise LabRefusal(f"scalar[{self.name}]", "value must be a number")
        try:
            ok = math.isfinite(float(v))
        except OverflowError:
            ok = False
        if not ok:
            raise LabRefusal(f"scalar[{self.name}]", f"value must be finite, got {v!r}")
        if self.block and self.block not in BLOCKS:
            raise LabRefusal(f"scalar[{self.name}].block", f"unknown block {self.block!r}")


@dataclass(frozen=True, eq=False)
class Experiment:
    """A snapshot of a configuration and selected results (copies). `created` is only set when the caller passes it (the core reads no clock)."""
    name: str
    state: LabState
    hashes: MappingProxyType
    traces: MappingProxyType
    scalars: MappingProxyType
    notes: str = ""
    created: object = None
    label: str = LABEL
    validity_note: str = VALIDITY_NOTE


def snapshot(name: str, state: LabState, results, *, notes: str = "", created=None) -> Experiment:
    """Snapshot `state` and the selected `results` (an iterable or mapping of Trace / Scalar objects; a mapping's keys must equal the item names)."""
    if not isinstance(name, str) or not name:
        raise LabRefusal("name", "must be a non-empty string")
    if not isinstance(state, LabState):
        raise LabRefusal("state", "must be a LabState")
    if not isinstance(results, (dict, list, tuple)):
        raise LabRefusal("results", "must be a mapping or a list of Trace / Scalar items")
    items = list(results.values()) if isinstance(results, dict) else list(results)
    traces, scalars = {}, {}
    for it in items:
        if isinstance(it, Trace):
            if it.name in traces or it.name in scalars:
                raise LabRefusal("results", f"duplicate result name {it.name!r}")
            traces[it.name] = it
        elif isinstance(it, Scalar):
            if it.name in traces or it.name in scalars:
                raise LabRefusal("results", f"duplicate result name {it.name!r}")
            if not isinstance(it.value, (int, float, np.integer, np.floating)) or isinstance(it.value, bool):
                raise LabRefusal(f"scalar[{it.name}]", "value must be a number")
            scalars[it.name] = it
        else:
            raise LabRefusal("results", f"items must be Trace or Scalar, got {type(it).__name__}")
    if isinstance(results, dict):
        for k, v in results.items():
            if k != v.name:
                raise LabRefusal("results", f"key {k!r} does not match the item name {v.name!r}")
    return Experiment(name, state, MappingProxyType(block_hashes(state)), MappingProxyType(traces), MappingProxyType(scalars), notes, created)


@dataclass(frozen=True)
class ParamDiff:
    path: str
    a: object
    b: object


@dataclass(frozen=True, eq=False)
class TraceComparison:
    name: str
    status: str                  # 'identical_grid' | 'interpolated_linear' | 'NOT_ALIGNED'
    x: object
    y_a: object
    y_b: object
    diff: object                 # y_b - y_a (NaN where either is NaN)
    note: str


@dataclass(frozen=True, eq=False)
class Comparison:
    a: str
    b: str
    param_diff: tuple
    blocks_changed: tuple
    traces: MappingProxyType
    scalar_diff: MappingProxyType
    only_in_a: tuple
    only_in_b: tuple


def compare(a: Experiment, b: Experiment, *, allow_interpolation: bool = False) -> Comparison:
    """Parameter diff and aligned traces of two experiments. Traces with an IDENTICAL axis are subtracted directly; with different axes they are NOT_ALIGNED unless
    allow_interpolation=True, in which case b is interpolated linearly onto a's axis over the overlap and the result is labelled 'interpolated_linear' (never silent).
    A unit mismatch is a LabRefusal ('unit'); a trace present in one experiment only is listed."""
    if not isinstance(a, Experiment) or not isinstance(b, Experiment):
        raise LabRefusal("experiment", "compare needs two Experiment objects")
    fa, fb = to_flat(a.state), to_flat(b.state)
    diffs = tuple(ParamDiff(k, fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k))
    common = [n for n in a.traces if n in b.traces]
    out = {}
    for n in common:
        ta, tb = a.traces[n], b.traces[n]
        if ta.x_unit != tb.x_unit or ta.y_unit != tb.y_unit:
            raise LabRefusal("unit", f"trace {n!r}: units differ ({ta.x_unit!r}/{ta.y_unit!r} vs {tb.x_unit!r}/{tb.y_unit!r})")
        if ta.x.shape == tb.x.shape and np.array_equal(ta.x, tb.x):
            out[n] = TraceComparison(n, "identical_grid", ta.x, ta.y, tb.y, tb.y - ta.y, "same axis")
        elif allow_interpolation:
            lo, hi = max(ta.x[0], tb.x[0]), min(ta.x[-1], tb.x[-1])
            if not lo < hi or not (np.all(np.diff(ta.x) > 0) and np.all(np.diff(tb.x) > 0)):
                out[n] = TraceComparison(n, "NOT_ALIGNED", None, None, None, None, "no overlap or non-increasing axes: cannot interpolate")
                continue
            sel = (ta.x >= lo) & (ta.x <= hi)
            x = ta.x[sel]
            if np.iscomplexobj(tb.y):
                yb = np.interp(x, tb.x, tb.y.real) + 1j * np.interp(x, tb.x, tb.y.imag)
            else:
                yb = np.interp(x, tb.x, tb.y)
            ya = ta.y[sel]
            out[n] = TraceComparison(n, "interpolated_linear", x, ya, yb, yb - ya, f"b interpolated linearly onto a's axis over [{lo:.9g}, {hi:.9g}] {ta.x_unit}")
        else:
            out[n] = TraceComparison(n, "NOT_ALIGNED", None, None, None, None, "different axes; pass allow_interpolation=True to interpolate explicitly")
    sd = {}
    for n in a.scalars:
        if n in b.scalars:
            if a.scalars[n].unit != b.scalars[n].unit:
                raise LabRefusal("unit", f"scalar {n!r}: units differ")
            sd[n] = (a.scalars[n].value, b.scalars[n].value, b.scalars[n].value - a.scalars[n].value, a.scalars[n].unit)
    names_a, names_b = set(a.traces) | set(a.scalars), set(b.traces) | set(b.scalars)
    return Comparison(a.name, b.name, diffs, changed_blocks(a.state, b.state), MappingProxyType(out), MappingProxyType(sd), tuple(sorted(names_a - names_b)),
                      tuple(sorted(names_b - names_a)))


def _versions() -> dict:
    v = {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.system()}
    try:
        import scipy
        v["scipy"] = scipy.__version__
    except Exception:                                              # pragma: no cover
        pass
    return v


def experiment_metadata(exp: Experiment) -> dict:
    """The metadata block of an export: SYNTHETIC label, package provenance (version, source fingerprint, git revision; no filesystem path), versions, the seeds of the state,
    the block hashes, the state, the validity note, `certified: False`."""
    d = dict(_pv.describe())
    d.pop("path", None)
    s = exp.state
    return {"label": LABEL, "tool": "fmcwsim.lab_core", "lab_state_version": LAB_STATE_VERSION, "hash_version": HASH_VERSION, "name": exp.name, "notes": exp.notes, "created": exp.created,
            "package": d, "versions": _versions(),
            "seed": {"mixer_noise_seed": s.mixer.noise_seed if s.mixer.noise_mode != "off" else None,
                     "adc_impairment_seed": s.adc.impairment_seed if s.adc.impairments_active else None},
            "block_hashes": dict(exp.hashes), "state": s.to_dict(), "certified": False, "validity_note": VALIDITY_NOTE, "conventions": dict(CONVENTIONS),
            "traces": {n: {"x_unit": t.x_unit, "y_unit": t.y_unit, "block": t.block, "kind": t.kind, "n": int(t.x.size), "complex": bool(np.iscomplexobj(t.y))}
                       for n, t in exp.traces.items()},
            "scalars": {n: {"value": float(c.value), "unit": c.unit, "block": c.block, "kind": c.kind} for n, c in exp.scalars.items()}}


def _jsonable(a):
    a = np.asarray(a)
    if np.iscomplexobj(a):
        return {"real": _jsonable(a.real), "imag": _jsonable(a.imag)}
    out = []
    for v in a:
        f = float(v)
        out.append(f if math.isfinite(f) else (None if math.isnan(f) else ("+inf" if f > 0 else "-inf")))            # NaN (masked) -> null; +-inf stay distinct strings
    return out


def export_experiment(exp: Experiment, directory, stem: str | None = None, formats=("npz", "csv", "json")) -> dict:
    """Write the experiment as `<stem>.npz` (arrays `<trace>__x`, `<trace>__y`, scalar values and `meta_json`), `<stem>.csv` ('#' metadata header, then
    trace,index,x,y_real,y_imag) and `<stem>.json` (metadata + data). Returns {format: Path}. Deterministic (no clock) unless `created` was given to snapshot."""
    if not isinstance(exp, Experiment):
        raise LabRefusal("experiment", "must be an Experiment")
    bad = [f for f in formats if f not in ("npz", "csv", "json")]
    if bad:
        raise LabRefusal("formats", f"unknown format(s) {bad}")
    directory = Path(directory)
    if stem is not None:
        if not isinstance(stem, str) or not stem or not all(c.isalnum() or c in "-_." for c in stem) or stem.startswith(".") or ".." in stem:
            raise LabRefusal("stem", "must be 1 or more characters of letters, digits, '-', '_' or '.' (no path separators, no leading dot, no '..')")
    directory.mkdir(parents=True, exist_ok=True)
    stem = stem or "".join(c if c.isalnum() or c in "-_" else "_" for c in exp.name)
    meta = experiment_metadata(exp)
    out = {}
    if "json" in formats:
        p = directory / f"{stem}.json"
        data = {n: {"x": _jsonable(t.x), "y": _jsonable(t.y)} for n, t in exp.traces.items()}
        p.write_text(json.dumps({"metadata": meta, "data": data}, sort_keys=True, indent=1, allow_nan=False), encoding="utf-8")
        out["json"] = p
    if "npz" in formats:
        p = directory / f"{stem}.npz"
        arrays = {}
        for n, t in exp.traces.items():
            arrays[f"{n}__x"] = t.x
            arrays[f"{n}__y"] = t.y
        for n, c in exp.scalars.items():
            arrays[f"scalar__{n}"] = np.array(float(c.value))
        arrays["meta_json"] = np.array(json.dumps(meta, sort_keys=True, allow_nan=False))
        np.savez(p, **arrays)
        out["npz"] = p
    if "csv" in formats:
        p = directory / f"{stem}.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            fh.write(f"# label={LABEL} name={exp.name} certified=False\n")
            fh.write(f"# package_version={meta['package'].get('version')} fingerprint={meta['package'].get('fingerprint')}\n")
            fh.write(f"# state_json={json.dumps(exp.state.to_dict(), sort_keys=True)}\n")
            for n, c in exp.scalars.items():
                fh.write(f"# scalar {n}={float(c.value)!r} unit={c.unit}\n")
            for n, t in exp.traces.items():
                fh.write(f"# trace {n} x_unit={t.x_unit} y_unit={t.y_unit} block={t.block} kind={t.kind}\n")
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["trace", "index", "x", "y_real", "y_imag"])
            for n, t in exp.traces.items():
                for i in range(t.x.size):
                    yv = t.y[i]
                    w.writerow([n, i, repr(float(t.x[i])), repr(float(np.real(yv))), repr(float(np.imag(yv))) if np.iscomplexobj(t.y) else ""])
        out["csv"] = p
    return out


def load_npz(path) -> tuple:
    """(metadata dict, {trace name: (x, y)}, {scalar name: value}) of an npz written by export_experiment."""
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        tr, sc = {}, {}
        for k in z.files:
            if k.startswith("scalar__"):                                   # first: a scalar named 'x' or 'y' also ends in '__x' / '__y'
                sc[k[8:]] = float(z[k])
            elif k.endswith("__x"):
                n = k[:-3]
                tr[n] = (np.array(z[k]), np.array(z[n + "__y"]))
    return meta, tr, sc


__all__ = ["LabRefusal", "LabState", "GeneratorParams", "TxParams", "PropagationParams", "TargetSpec", "TargetsParams", "RxParams", "MixerParams", "IFParams", "ADCParams",
           "DSPParams", "RecordParams", "BLOCKS", "BLOCK_ATTR", "BLOCK_TITLES", "MODES", "SCALES", "STATUSES", "COST_CLASSES", "MAX_TARGETS", "LAB_STATE_VERSION",
           "FieldInfo", "field_registry", "field_paths", "get_field", "set_field", "add_target", "remove_target", "to_flat", "invalidated_blocks", "changed_blocks",
           "block_hashes", "block_hash", "downstream_of", "canonical_state", "isolated_pivot", "isolated_unseen_blocks", "isolated_mode_statement", "ISOLATED_MODE_STATEMENT",
           "ISOLATED_ACTIVE_STATEMENT", "ResultCache", "CacheEntry", "LabStore", "StateChange", "preset_names", "preset_state",
           "default_state", "reference_preset_names", "edusim_preset_names", "Finding", "BlockStatus", "ValidationReport", "validate", "option_status", "refusal_table",
           "AUTO_BUDGET_S", "cost_class", "cost_estimate_s", "cost_table", "Trace", "Scalar", "Experiment", "snapshot", "compare", "Comparison", "TraceComparison", "ParamDiff",
           "export_experiment", "experiment_metadata", "load_npz", "DEPENDS_ON", "ISOLATED_DEPENDS_ON", "UNITS", "KINDS", "CONVENTIONS", "SCOPE", "VALIDITY_NOTE", "LABEL",
           "set_fields", "LabListenerError", "COUPLING_DEPENDS_ON", "TARGET_ANGLE_FIELDS", "PHASE_MODELS_BY_KIND", "DSP_FIELD_ENGINE", "DSP_FIELD_ROUTES", "dense_factor",
           "dense_guard_samples", "min_t0_for_guard_s", "pattern_wavelength_m", "dsp_cost_estimate_s", "clean_message", "reason_text", "engine_view", "inactive_leftovers",
           "scaled_aperture_defaults_m", "SCALED_APERTURE_SIDES", "PATTERN_FARFIELD_ID", "PATTERN_FARFIELD_SCALES",
           "pattern_farfield_distance_m", "pattern_farfield_min_range_m"]





