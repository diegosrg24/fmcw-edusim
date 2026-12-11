"""A1b - COMPUTE LAYER of scopes 4 (targets), 5 (reception RX) and 6 (mixer and I/Q) of the FMCW EduSim laboratory (fmcwsim/lab_compute_b.py). SYNTHETIC.

Notes: build_lab/A1b_compute/IMPLEMENTATION_NOTES.md. PURE PYTHON, no widgets, deterministic. For every plot of the three scopes (the ids of `lab_text_b.PLOT_IDS`) this module turns the `lab_chain`
results (`ChainRun` / `BlockOut`, the facade of the nine blocks) and, where a plot needs an evaluation that the block does not store (a short envelope window, a Stage 4 evaluation on a noise
window, a seeded E4 realization), DIRECT fmcwsim calls into a typed, read-only `PlotData` object: panels of traces (full-resolution arrays, SI base units, engineering prefixes only in
labels), derived quantities with project statuses, the list of fmcwsim calls, reasons (REFUSED / NOT_EVALUATED with the ENGINE's named parameter), warnings, notes and the validity note. It
holds NO signal, filter, mixer, estimator or noise model of its own: the only arithmetic is display arithmetic (axes, dB, unit scaling, sums and magnitudes of engine arrays, a product of two
engine arrays that the engine documents as its definition, e.g. Stage 3: w(t) = Re{z e^{j phi_TX}}).

Public API (stable once tested):
  containers      TraceData, PanelData, PlotData, OptionSpec, SpectrumOut
  per plot        s4_geometry, s4_signals, s4_inst_freq, s4_spectra, s4_position, s4_velocity_doppler,
                  s5_echoes_sum, s5_before_after, s5_spectra,
                  s6_rf_lo, s6_mixer_out, s6_spectra, s6_iq_traces, s6_iq_overlay, s6_iq_plane       each (state, results, options=None) -> PlotData
  dispatch        plot_data(plot_id, state, results, options=None), all_plot_data(block, state, results, options=None), PLOT_IDS, OPTION_SPECS, option_specs(plot_id),
                  default_options(plot_id), check_options(plot_id, options)
  per scope       derived_quantities_s4 / _s5 / _s6 (state, results) -> {name: lab_chain.Derived}, derived_quantities(block, state, results),
                  controls_s4 / _s5 / _s6 (state=None) -> tuple of lab_ui.ControlSpec, controls(block, state=None), control_paths(block, state=None)
  targets editor  new_target_id, add_target, remove_target, set_target_enabled, edit_target, reference_targets, load_reference_scene, scene_summary, TargetChange
  views           decimate_minmax, decimate_plot, window_plot, cursor_readout, nearest_index, to_figure_specs, spectrum_of, physical_vs_equivalent(state, results)
  statuses        PLOT_STATUSES

SIGNED CONVENTIONS (project): R(t) radar-target range, v = dR/dt > 0 RECEDING; Doppler f_D = -2 v / lambda; complex beat f_b = f_echo - f_TX = -S tau + f_D; the I/Q line is at +f_b; echo phase
= -4 pi R / lambda. Oscillation R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m): f_m is the MECHANICAL frequency, NOT the Doppler frequency (f_D(t) = -2 v(t) / lambda varies at f_m).

ESTIMATOR RULE. The traces of scope 4 are the SIMULATED TRUTH of the scene (kind 'ground_truth', drawn dashed by the UI); no estimator exists in scopes 4-6 and no number computed here
is ever handed back to an estimator.

ONE BLOCK PER PLOT. Every plot is built from the engine objects of ONE block result (B4 for scope 4, B5 for scope 5, B6 for scope 6), so that in ISOLATED mode (each block evaluated on the
canonical upstream) the plot stays internally consistent. A result whose `state_hash` is not the hash of the displayed state is never shown as current: the PlotData says STALE.
"""
from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import antenna_pattern as _ap
from . import dsp_spectrum as _sp
from . import dsp_window as _dw
from . import ext_chain as _ec
from . import ext_mixer as _em
from . import iq as _iq
from . import lab_chain as C
from . import lab_compute_a as _CA                      # B1b: the ONE presentation table of the fields scopes 2 and 5 share (lab_compute_a imports this module only inside a function)
from . import lab_core as L
from . import lab_text_b as TB
from . import lab_ui as U
from . import motion_scene as _ms
from . import radar_equation as _req
from . import rx_noise_time as _rtn
from . import target as _tg
from . import transmitter as _tx
from . import wave_spectrum as _ws
from .lab_chain import Derived, Reason
from .lab_core import LabRefusal, LabState

LABEL = "SYNTHETIC"
BLOCKS_B = ("B4", "B5", "B6")
PLOT_IDS = MappingProxyType({"B4": ("s4.geometry", "s4.signals", "s4.inst_freq", "s4.spectra", "s4.position", "s4.velocity_doppler"),
                             "B5": ("s5.echoes_sum", "s5.before_after", "s5.spectra"),
                             "B6": ("s6.rf_lo", "s6.mixer_out", "s6.spectra", "s6.iq_traces", "s6.iq_overlay", "s6.iq_plane")})
PLOT_BLOCK = MappingProxyType({p: b for b, ps in PLOT_IDS.items() for p in ps})
PLOT_STATUSES = ("EVALUATED", "STALE", "NEEDS_RUN", "NOT_COMPUTED", "NOT_EVALUATED", "NOT_REQUESTED", "REFUSED")
TRACE_KINDS = tuple(C.KINDS) + ("physical_real",)
UNITS_NOTE = C.UNITS_NOTE
CONVENTIONS = MappingProxyType({
    **dict(C.CONVENTIONS),
    "traces": "TraceData holds FULL-RESOLUTION read-only arrays in SI base units (s, Hz, V, m, rad, W); labels carry the engineering prefix; decimate_minmax is a DISPLAY helper that keeps the extrema",
    "cursor": "cursor_readout reports the NEAREST SAMPLE of each visible trace (no interpolation) with its own x value, as lab_ui.readout",
    "status": "PlotData.status: EVALUATED | STALE (the result belongs to an obsolete configuration: never shown as current) | NEEDS_RUN | NOT_COMPUTED | NOT_EVALUATED | NOT_REQUESTED | REFUSED",
    "truth": "scope 4 traces are the simulated TRUTH of the scene (kind ground_truth); they are drawn next to, never fed to, an estimator",
    "equal_axes": "a 'plane' panel (geometry, I/Q plane) has equal x / y scales (PanelData.equal_axis True)",
})
VALIDITY_NOTE = ("SYNTHETIC. Every number is an EXAMPLE or UNKNOWN (laboratory values UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case). Nothing is certified; every bound is a "
                 "DERIVED / DERIVED_CONDITIONAL numerical bound of the accepted blocks, never a model error; clutter is DEFERRED (REFUSED by name). A plot shows the simulated scene, not a measurement; "
                 "no hardware claim.")
DISPLAY_FLOOR_DB = 160.0          # display floor (dB below the reference peak) of a dB spectrum: a DISPLAY clip, stated in the note of every dB trace
MAX_INCIDENT_POINTS = 2000        # RadarEquation evaluations per target (the incident amplitude is evaluated on at most this many evenly spaced samples)
MAX_WINDOW_SAMPLES = 1 << 16


# ====================================================================================================== refusals / helpers
class _Fail(Exception):
    """Internal: a plot cannot be evaluated. status REFUSED (an engine / lab refusal with a named parameter) or NOT_EVALUATED (not applicable / not supported, with a reason)."""

    def __init__(self, status: str, parameter, text: str, source: str = "lab_compute_b"):
        super().__init__(text)
        self.status, self.parameter, self.text, self.source = status, parameter, text, source


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _share(a):
    if isinstance(a, np.ndarray) and not a.flags.writeable:
        return a
    return _ro(a)


def _engine_fail(exc, parameter_default: str, source: str = "engine") -> _Fail:
    """An engine ValueError / refusal becomes REFUSED with the engine's NAMED parameter (exc.parameter) or the stated default."""
    p = getattr(exc, "parameter", None)
    msg = str(exc)
    if p:                                                      # a refusal's str() already starts with its parameter, and the message often repeats it: name it once
        pre = f"{p}: "
        while msg.startswith(pre + pre):
            msg = msg[len(pre):]
    return _Fail("REFUSED", str(p) if p else parameter_default, f"{type(exc).__name__}: {msg}", f"{source}: {type(exc).__name__}")


def _label(t) -> str:
    return t.id if t.name in ("", "target") else f"{t.id} ({t.name})"


def _labels(state: LabState) -> tuple:
    return tuple(_label(t) for t in state.targets.enabled)


def _blocks_of(results) -> Mapping:
    if results is None:
        return {}
    b = getattr(results, "blocks", None)
    if isinstance(b, Mapping):
        return b
    if isinstance(results, Mapping):
        return results
    raise LabRefusal("results", f"must be a lab_chain.ChainRun or a mapping {{block: BlockOut}}, got {type(results).__name__}")


def _spectral_axis_label(unit: str) -> str:
    return "frequency"


# ====================================================================================================== containers
@dataclass(frozen=True, eq=False)
class TraceData:
    """One curve: full-resolution read-only arrays (x SI, y real or complex), units, kind (lab_chain.KINDS + 'physical_real'), the group it belongs to (a target id, 'coherent', ...),
    the transform of complex data ('real' | 'imag' | 'abs' | 'db20' | 'db10' | 'phase_rad' | 'phase_deg'; lab_ui.TRANSFORMS), style hints and a note. `plane=True`: y = horizontal + j vertical
    of an equal-scale plane and x the parameter along the curve (time or an index)."""
    name: str
    x: np.ndarray
    y: np.ndarray
    x_unit: str
    y_unit: str
    kind: str = "deterministic_value"
    group: str = ""
    transform: str = "real"
    marker: str = ""
    linestyle: str = ""
    visible: bool = True
    plane: bool = False
    note: str = ""

    def __post_init__(self):
        x, y = np.asarray(self.x), np.asarray(self.y)
        if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
            raise LabRefusal(f"trace[{self.name}]", f"x and y must be 1-D arrays of the same length, got {x.shape} and {y.shape}")
        if x.dtype.kind not in "fiu" or y.dtype.kind not in "fiuc":
            raise LabRefusal(f"trace[{self.name}]", "x and y must be numeric (x real)")
        if self.kind not in TRACE_KINDS:
            raise LabRefusal(f"trace[{self.name}].kind", f"must be one of {TRACE_KINDS}, got {self.kind!r}")
        if self.transform not in U.TRANSFORMS:
            raise LabRefusal(f"trace[{self.name}].transform", f"must be one of {tuple(U.TRANSFORMS)}, got {self.transform!r}")
        if self.plane and y.dtype.kind != "c":
            raise LabRefusal(f"trace[{self.name}].plane", "a plane trace needs a complex y (horizontal + j vertical)")
        if y.dtype.kind == "c":                       # a masked instant is undefined for the whole complex sample: NaN + 0j (the engine's mask) becomes NaN + NaN j, never a point at 0 in one part
            half = np.isnan(y.real) != np.isnan(y.imag)
            if half.any():
                y = np.where(np.isnan(y.real) | np.isnan(y.imag), complex(np.nan, np.nan), y)
        object.__setattr__(self, "x", _share(x.astype(float, copy=False)))
        object.__setattr__(self, "y", _share(y.astype(complex if y.dtype.kind == "c" else float, copy=False)))

    def values(self) -> np.ndarray:
        """The displayed (transformed) y: display arithmetic only (lab_ui.LineSpec.values)."""
        if self.plane:
            return np.real(self.y)
        return U.LineSpec(self._lab_trace(), transform=self.transform).values()

    def y_display_unit(self) -> str:
        return {"db20": "dB", "db10": "dB", "phase_rad": "rad", "phase_deg": "deg"}.get(self.transform, self.y_unit)

    def _lab_trace(self):
        return L.Trace(_safe_name(self.name), self.x, self.y, self.x_unit, self.y_unit, "", self.kind if self.kind in C.KINDS else "deterministic_value")

    def to_line(self):
        return U.LineSpec(self._lab_trace(), label=self.name, transform=self.transform, marker=self.marker, linestyle=self.linestyle, plane=self.plane)


_SAFE = re.compile(r"[^A-Za-z0-9_\-\. ()\[\]+]")


def _safe_name(name: str) -> str:
    s = _SAFE.sub(" ", name)
    while "__" in s:
        s = s.replace("__", "_ ")
    s = re.sub(r" {2,}", " ", s).strip() or "trace"
    return s[:80] if s != "scalar" else "scalar trace"


@dataclass(frozen=True, eq=False)
class PanelData:
    """One axes: traces sharing an x quantity and unit. `figure`: panels with the same figure number are drawn one above the other on ONE x axis; a different figure is a different domain
    (time / frequency / plane). kind 'xy' | 'plane' (equal scales). `ylabel` / `title` / `xlabel` are labels (engineering prefixes there only)."""
    title: str
    ylabel: str
    traces: tuple
    xlabel: str = ""
    kind: str = "xy"
    figure: int = 0
    y_log: bool = False
    equal_axis: bool = False

    def __post_init__(self):
        tr = tuple(self.traces)
        if not tr or not all(isinstance(t, TraceData) for t in tr):
            raise LabRefusal("panel.traces", "must be a non-empty tuple of TraceData")
        if self.kind not in ("xy", "plane"):
            raise LabRefusal("panel.kind", f"must be 'xy' or 'plane', got {self.kind!r}")
        if self.kind == "plane" and not (self.equal_axis and all(t.plane for t in tr)):
            raise LabRefusal("panel.equal_axis", "a plane panel has equal axes and plane traces")
        if self.kind == "xy" and any(t.plane for t in tr):
            raise LabRefusal("panel.kind", "plane traces need a plane panel")
        if len({t.x_unit for t in tr}) > 1:
            raise LabRefusal("panel.x_unit", f"every trace of a panel must share the x unit, got {sorted({t.x_unit for t in tr})}")
        object.__setattr__(self, "traces", tr)

    @property
    def x_unit(self) -> str:
        return self.traces[0].x_unit


@dataclass(frozen=True, eq=False)
class PlotData:
    """The data of ONE plot of scopes 4-6. status in PLOT_STATUSES; panels (empty when the plot has no data: REFUSED, NEEDS_RUN, ...); derived {name: lab_chain.Derived}; reasons
    (lab_chain.Reason: status, the ENGINE's named parameter, text, source); warnings; notes; engine_calls (the fmcwsim calls behind the arrays); `view` the representation shown;
    `options` the validated options; `state_hash` the hash of the block result used (None when none was used); `stale` True when that hash is not the displayed state's. Read-only.
    `default_window` {figure number: (x0, x1)} (SI base unit of the x axis of that figure): the x window a time plot of a REPEATED-RAMP scene opens with (two ramp repetitions, where a
    whole record of thousands of beat cycles is a solid block); the arrays are always the FULL record, the window is only where the view starts (the Reset button of the figure shows the whole record)."""
    plot_id: str
    title: str
    block: str
    status: str
    mode: str
    scale: str
    state_hash: object
    view: str
    options: MappingProxyType
    panels: tuple
    derived: MappingProxyType
    reasons: tuple
    warnings: tuple
    notes: tuple
    engine_calls: tuple
    formulation: str
    standard_upstream: object = None
    stale: bool = False
    cost_class: str = "auto"
    validity_note: str = VALIDITY_NOTE
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    default_window: MappingProxyType = MappingProxyType({})

    @property
    def evaluated(self) -> bool:
        return self.status == "EVALUATED"

    @property
    def has_data(self) -> bool:
        return bool(self.panels)

    def traces(self) -> tuple:
        return tuple(t for p in self.panels for t in p.traces)

    def trace(self, name: str) -> TraceData:
        for t in self.traces():
            if t.name == name:
                return t
        raise LabRefusal("trace", f"{self.plot_id} has no trace {name!r}; traces: {[t.name for t in self.traces()]}")

    def trace_names(self) -> tuple:
        return tuple(t.name for t in self.traces())

    def figures(self) -> tuple:
        return tuple(sorted({p.figure for p in self.panels}))

    def value(self, name: str):
        try:
            return self.derived[name].value
        except KeyError:
            raise LabRefusal("derived", f"{self.plot_id} has no derived quantity {name!r}; derived: {sorted(self.derived)}") from None

    def summary(self) -> str:
        lines = [f"{self.plot_id} {self.title}: {self.status} [{self.mode}, {self.scale}] view={self.view!r}; {len(self.panels)} panel(s), {len(self.traces())} trace(s), {len(self.derived)} derived"]
        lines += [f"  REASON {r.status} ({r.parameter}): {r.text}" for r in self.reasons]
        lines += [f"  WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass(frozen=True)
class OptionSpec:
    """A DISPLAY option of one plot (it never reaches the engine except as a view parameter of THIS plot): kind 'choice' | 'float' | 'int' | 'bool' | 'target'; default None = automatic."""
    name: str
    kind: str
    default: object
    doc: str
    choices: tuple = ()
    lo: object = None
    hi: object = None
    unit: str = ""
    optional: bool = False
    lo_open: bool = False


def _opt(name, kind, default, doc, choices=(), lo=None, hi=None, unit="", optional=False, lo_open=False) -> OptionSpec:
    return OptionSpec(name, kind, default, doc, tuple(choices), lo, hi, unit, optional, lo_open)


_WINDOWS = tuple(_dw.WINDOW_NAMES)
_MASKED = ("auto", "segment", "placeholder_zero", "refuse")
_O_WIN = (_opt("window", "choice", "hann", "spectral window applied before the transform", _WINDOWS),
          _opt("n_fft", "int", None, "transform length (None = the record length; zero padding only interpolates and never improves the resolution; a value below the record length is REFUSED)", lo=1, hi=_sp.MAX_N_FFT, optional=True),
          _opt("masked", "choice", "auto", "masked (NaN) instants: auto = the declared policy of the scene (placeholder_zero for chirps, refuse otherwise), segment = the longest unmasked run, "
                                            "placeholder_zero = 0 V placeholders, refuse", _MASKED),
          _opt("scale", "choice", "linear", "linear amplitude or dB relative to the largest peak shown", ("linear", "db")))
_O_ENV = (_opt("signal_view", "choice", "auto", "auto = envelope window for a ramp, phasor record otherwise; envelope_window: complex envelope about the band centre on a short window; phasor_record: "
                                                "the Stage 3 phasors relative to the transmitted phase over the whole record; rf_waveform: real RF-rate waveforms (educationally scaled scene only)",
               ("auto", "envelope_window", "phasor_record", "rf_waveform")),
          _opt("window_fs_hz", "float", None, "sampling rate of the short window (None: 4 x the envelope bandwidth; the engine refuses fs <= 2 f_max)", lo=0.0, lo_open=True, unit="Hz", optional=True),
          _opt("window_n_samples", "int", 1024, "samples of the short window", lo=16, hi=MAX_WINDOW_SAMPLES),
          _opt("window_t0_s", "float", None, "start of the short window (None: the record start plus twice the largest delay)", lo=0.0, unit="s", optional=True))
OPTION_SPECS = MappingProxyType({
    "s4.geometry": (_opt("excursion_magnification", "float", 1.0, "display-only magnification of the excursion segment about the nominal position (1 = true size)", lo=1.0, hi=1.0e6),
                    _opt("range_rings", "bool", True, "draw the range circle of each target (display)")),
    "s4.signals": _O_ENV + (_opt("part", "choice", "real", "part of the complex envelope / phasor drawn", ("real", "imag", "abs")),),
    "s4.inst_freq": (_opt("view", "choice", "offset", "offset: f_echo - f_TX (project sign); absolute: f_TX and f_echo in Hz", ("offset", "absolute")),),
    "s4.spectra": _O_ENV + _O_WIN,
    "s4.position": (_opt("quantity", "choice", "both", "range R(t), displacement R(t) - R_ref, or both panels", ("both", "position", "displacement")),),
    "s4.velocity_doppler": (_opt("first_order", "bool", True, "overlay the first-order Doppler -2 v / lambda (MODEL) next to the exact one"),),
    "s5.echoes_sum": (_opt("mode", "choice", "separate", "single: ONE target; separate: every enabled target; coherent: the combined received signal only (the physical scene is the same in the three)",
                           ("single", "separate", "coherent")),
                      _opt("target", "target", None, "the target shown in the 'single' mode (None: the first enabled)", optional=True),
                      _opt("quantity", "choice", "voltage", "peak voltage [V], power [W] or power [dBm]", ("voltage", "power", "power_dbm")),
                      _opt("plane", "choice", "output", "receive-chain output plane or antenna port", ("output", "port")),
                      _opt("show_coherent", "bool", True, "draw the coherent sum in the single / separate modes"),
                      _opt("show_incoherent", "bool", False, "draw the incoherent (power) sum")),
    "s5.before_after": (_opt("noise", "choice", "off", "off: clean signals and the budget; realization: ONE seeded E4 draw (the lab's mixer.noise_seed) on a short noise window (CW only)", ("off", "realization")),
                        _opt("noise_fs_hz", "float", None, "sampling rate of the noise window (None: 2 x the noise bandwidth; the envelope needs fs >= B_n)", lo=0.0, lo_open=True, unit="Hz", optional=True),
                        _opt("noise_n_samples", "int", 1024, "even number of samples of the noise window (E4: >= 16)", lo=16, hi=1 << 20),
                        _opt("noise_seed", "int", None, "seed of the realization (None: the lab field mixer.noise_seed; scope 5 may draw without the mixer noise being on)", lo=0, hi=2 ** 128 - 1, optional=True)),
    "s5.spectra": (_opt("noise", "choice", "off", "off | realization (CW only, see s5.before_after)", ("off", "realization")),
                   _opt("noise_fs_hz", "float", None, "sampling rate of the noise window (None: 2 x the noise bandwidth)", lo=0.0, lo_open=True, unit="Hz", optional=True),
                   _opt("noise_n_samples", "int", 1024, "even number of samples of the noise window", lo=16, hi=1 << 20),
                   _opt("noise_seed", "int", None, "seed of the realization (None: the lab field mixer.noise_seed)", lo=0, hi=2 ** 128 - 1, optional=True)) + _O_WIN,
    "s6.rf_lo": (_opt("signal_view", "choice", "phasor", "phasor: baseband-equivalent phasors relative to the transmitted phase (every scene); rf_waveform: real RF-rate waveforms (scaled scene only)",
                      ("phasor", "rf_waveform")),
                 _opt("part", "choice", "abs", "part of the complex RF phasor drawn", ("real", "imag", "abs")),
                 _opt("window_fs_hz", "float", None, "RF-rate view: sampling rate (None: 16 x the highest RF frequency)", lo=0.0, lo_open=True, unit="Hz", optional=True),
                 _opt("window_n_samples", "int", 1024, "RF-rate view: samples", lo=16, hi=MAX_WINDOW_SAMPLES),
                 _opt("window_t0_s", "float", None, "RF-rate view: start (None: the record start)", lo=0.0, unit="s", optional=True)),
    "s6.mixer_out": (_opt("show_targets", "bool", False, "draw the per-target difference components"),
                     _opt("show_signal_only", "bool", True, "draw the noise-free signal next to the noisy channel when a noise realization exists"),
                     _opt("show_components", "bool", True, "draw the sum / difference components when the total output is evaluated")),
    "s6.spectra": _O_WIN + (_opt("inputs", "bool", True, "also draw the equivalent-baseband spectra of the mixer inputs (RF and LO) on a short envelope window"),
                            _opt("window_fs_hz", "float", None, "input spectra: sampling rate (None: 4 x the envelope bandwidth)", lo=0.0, lo_open=True, unit="Hz", optional=True),
                            _opt("window_n_samples", "int", 1024, "input spectra: samples of the short window", lo=16, hi=MAX_WINDOW_SAMPLES)),
    "s6.iq_traces": (_opt("show_signal_only", "bool", True, "draw the noise-free channels next to the noisy ones when a noise realization exists"),),
    "s6.iq_overlay": (),
    "s6.iq_plane": (_opt("show_signal_only", "bool", False, "draw the noise-free trajectory next to the noisy one"),),
})


def option_specs(plot_id: str) -> tuple:
    if plot_id not in OPTION_SPECS:
        raise LabRefusal("plot_id", f"unknown plot id {plot_id!r} (known: {sorted(OPTION_SPECS)})")
    return OPTION_SPECS[plot_id]


def default_options(plot_id: str) -> dict:
    return {o.name: o.default for o in option_specs(plot_id)}


def check_options(plot_id: str, options=None) -> dict:
    """The validated option dict of a plot (defaults filled in). An unknown key, a wrong type, a value outside the bounds or a choice that does not exist is a LabRefusal naming
    'options.<name>': nothing is clamped or ignored silently."""
    specs = {o.name: o for o in option_specs(plot_id)}
    opts = default_options(plot_id)
    if options is None:
        return opts
    if not isinstance(options, Mapping):
        raise LabRefusal("options", f"must be a mapping, got {type(options).__name__}")
    for k, v in options.items():
        o = specs.get(k)
        if o is None:
            raise LabRefusal(f"options.{k}", f"unknown option of {plot_id} (known: {sorted(specs)})")
        if v is None:
            if not o.optional and o.kind != "target":
                raise LabRefusal(f"options.{k}", "must not be None")
            opts[k] = None
            continue
        if o.kind == "choice":
            if v not in o.choices:
                raise LabRefusal(f"options.{k}", f"must be one of {o.choices}, got {v!r}")
        elif o.kind == "bool":
            if not isinstance(v, (bool, np.bool_)):
                raise LabRefusal(f"options.{k}", f"must be a bool, got {v!r}")
            v = bool(v)
        elif o.kind == "target":
            if not isinstance(v, str):
                raise LabRefusal(f"options.{k}", f"must be a target id string, got {v!r}")
        else:
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise LabRefusal(f"options.{k}", f"must be a number, got {v!r}")
            if o.kind == "int":
                if isinstance(v, (float, np.floating)) and not float(v).is_integer():
                    raise LabRefusal(f"options.{k}", f"must be an integer, got {v!r}")
                v = int(v)
            else:
                v = float(v)
                if not math.isfinite(v):
                    raise LabRefusal(f"options.{k}", f"must be finite, got {v!r}")
            if o.lo is not None and (v <= o.lo if o.lo_open else v < o.lo):
                raise LabRefusal(f"options.{k}", f"must be {'>' if o.lo_open else '>='} {o.lo}, got {v!r}")
            if o.hi is not None and v > o.hi:
                raise LabRefusal(f"options.{k}", f"must be <= {o.hi}, got {v!r}")
        opts[k] = v
    return opts


# ====================================================================================================== plot builder
class _Panel:
    def __init__(self, title, ylabel, xlabel, kind, figure, y_log, equal_axis):
        self.args = (title, ylabel, xlabel, kind, figure, y_log, equal_axis)
        self.traces = []


class _Plot:
    """Mutable collector of one plot (frozen into a PlotData)."""

    def __init__(self, plot_id: str, state: LabState, options: dict, title: str = ""):
        self.plot_id, self.state, self.options = plot_id, state, options
        self.block = PLOT_BLOCK[plot_id]
        self.title = title or _TITLES[plot_id]
        self.panels, self.derived, self.reasons, self.warnings, self.notes, self.calls = [], {}, [], [], [], []
        self.view = ""
        self.state_hash = None
        self.cost_class = "auto" if plot_id == "s4.geometry" else L.cost_class(self.block, state)           # the geometry reads the lab state only: always light
        self.formulation = C.formulation_of(state)
        self.standard_upstream = None
        self.mode_override = None
        self.windows = {}

    def window(self, figure: int, x0: float, x1: float):
        """Declare the opening x window of figure number `figure` (see PlotData.default_window)."""
        if not (math.isfinite(x0) and math.isfinite(x1) and x1 > x0):
            raise LabRefusal("default_window", f"must be a finite interval x0 < x1, got ({x0}, {x1})")
        self.windows[int(figure)] = (float(x0), float(x1))

    def panel(self, title: str, ylabel: str, *, xlabel: str = "time", kind: str = "xy", figure: int = 0, y_log: bool = False, equal_axis=None) -> _Panel:
        p = _Panel(title, ylabel, xlabel, kind, figure, y_log, (kind == "plane") if equal_axis is None else equal_axis)
        self.panels.append(p)
        return p

    def trace(self, panel: _Panel, name, x, y, x_unit, y_unit, **kw) -> TraceData:
        t = TraceData(name, x, y, x_unit, y_unit, **kw)
        panel.traces.append(t)
        return t

    def val(self, name, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        if status not in C.DERIVED_STATUSES:
            raise LabRefusal("status", f"derived status {status!r} not in {C.DERIVED_STATUSES}")
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self.derived[name] = Derived(name, value, unit, status, kind, note)

    def call(self, text):
        if text not in self.calls:
            self.calls.append(text)

    def warn(self, text):
        if text and text not in self.warnings:
            self.warnings.append(str(text))

    def freeze(self, status="EVALUATED", stale=False) -> PlotData:
        panels = tuple(PanelData(a[0], a[1], tuple(p.traces), a[2], a[3], a[4], a[5], a[6]) for p in self.panels for a in (p.args,) if p.traces)
        st = self.state
        return PlotData(self.plot_id, self.title, self.block, status, self.mode_override or st.mode, st.scale, self.state_hash, self.view, MappingProxyType(dict(self.options)), panels,
                        MappingProxyType(dict(self.derived)), tuple(self.reasons), tuple(dict.fromkeys(self.warnings)), tuple(dict.fromkeys(self.notes)), tuple(self.calls),
                        self.formulation, self.standard_upstream, stale, self.cost_class, default_window=MappingProxyType(dict(self.windows)))


_TITLES = MappingProxyType({
    "s4.geometry": "Radar and target geometry", "s4.signals": "Incident and reflected signals", "s4.inst_freq": "Incident and echo instantaneous frequencies",
    "s4.spectra": "Spectra of the incident and echo signals", "s4.position": "Position and displacement against time", "s4.velocity_doppler": "Radial velocity and instantaneous Doppler shift",
    "s5.echoes_sum": "Individual echoes and their coherent sum", "s5.before_after": "Signals before and after the receive chain", "s5.spectra": "Spectra before and after the receive chain",
    "s6.rf_lo": "RF and LO input signals", "s6.mixer_out": "Mixer output", "s6.spectra": "Input and output spectra of the mixer", "s6.iq_traces": "I and Q traces",
    "s6.iq_overlay": "Magnitude and phase of z = I + jQ", "s6.iq_plane": "I/Q-plane trajectory"})


def _empty(plot_id: str, state: LabState, options: dict, status: str, reasons, *, block_out=None, warnings=()) -> PlotData:
    """A PlotData without data: the plot is not drawn as current (REFUSED / NOT_EVALUATED / NEEDS_RUN / NOT_COMPUTED / NOT_REQUESTED)."""
    p = _Plot(plot_id, state, options)
    p.reasons = [r if isinstance(r, Reason) else Reason(*r) for r in reasons]
    p.warnings = list(warnings)
    if block_out is not None:
        p.state_hash = block_out.state_hash
        p.formulation = block_out.formulation
        p.standard_upstream = block_out.standard_upstream
        p.mode_override = block_out.mode
        p.cost_class = block_out.cost_class
        p.warnings = list(dict.fromkeys(list(block_out.warnings) + p.warnings))
    return p.freeze(status)


def _guard_scene(state: LabState):
    """Conditions every plot of scopes 4-6 needs: at least one ENABLED target (lab_core L-NO-TARGET, parameter 'targets')."""
    if not state.targets.enabled:
        raise _Fail("REFUSED", "targets", "L-NO-TARGET: no target is enabled; the scene needs at least one enabled target", "lab_core.validate")


_HASH_MEMO = (None, None)


def _block_hash(state: LabState, block: str) -> str:
    """lab_core.block_hash(state, block) with ONE memo of the hashes of the last state asked about (a LabState is frozen): the nine block payloads are hashed once per state instead of once per
    plot and per derived table (one edit asks for the same state many times). The memo holds the state itself, so an identity test cannot be fooled by a reused id."""
    global _HASH_MEMO
    memo = _HASH_MEMO
    if memo[0] is not state:
        memo = (state, L.block_hashes(state))
        _HASH_MEMO = memo
    return memo[1][block]


def _fetch(state: LabState, results, block: str, plot_id: str, options: dict):
    """(BlockOut, stale_flag) of an EVALUATED block result for `state`, or a finished PlotData (status NEEDS_RUN / NOT_COMPUTED / REFUSED / NOT_EVALUATED) as the first element's
    replacement: returns (PlotData, None) when the plot cannot have data, (BlockOut, stale) otherwise."""
    try:
        _guard_scene(state)
    except _Fail as f:
        return _empty(plot_id, state, options, f.status, [Reason(f.status, f.parameter, f.text, f.source)]), None
    out = _blocks_of(results).get(block)
    if out is None:
        return _empty(plot_id, state, options, "NOT_COMPUTED", [Reason("NOT_EVALUATED", None, f"block {block} has not been computed for this configuration", "lab_compute_b")]), None
    if out.status in ("NEEDS_RUN", "REFUSED", "NOT_EVALUATED", "NOT_REQUESTED"):
        st = out.status
        rs = list(out.reasons) or [Reason("NOT_EVALUATED", None, f"block {block} is {st}", "lab_chain")]
        if st == "NOT_EVALUATED":                  # name the ROOT CAUSE: the engine refusal (with its named parameter) of the upstream block that blocked this one
            roots = [Reason("REFUSED", r.parameter, f"upstream {b}: {r.text}", r.source) for b in L.BLOCKS for bo in (_blocks_of(results).get(b),)
                     if bo is not None and bo.status == "REFUSED" for r in bo.reasons if r.status == "REFUSED"]
            rs = roots + rs
        return _empty(plot_id, state, options, st, rs, block_out=out), None
    stale = out.state_hash != _block_hash(state, block)
    return out, stale


def _finish(p: _Plot, out, stale: bool) -> PlotData:
    """Freeze a plot built from the BlockOut `out`: carries its hash, formulation, mode, cost class and warnings; STALE when its hash is not the displayed state's."""
    p.state_hash = out.state_hash
    p.formulation = out.formulation
    p.standard_upstream = out.standard_upstream
    p.mode_override = out.mode
    p.cost_class = out.cost_class
    for w in out.warnings:
        p.warn(w)
    for r in out.reasons:
        if r.status in ("NOT_EVALUATED", "REFUSED"):
            p.reasons.append(r)
    if stale:
        p.notes.append("STALE: this result belongs to an OBSOLETE configuration (the block hash is not the hash of the displayed state); it is shown only so that the view can flag it")
    if out.standard_upstream:
        iso = str(out.standard_upstream)
        p.notes.append(iso if iso.startswith("ISOLATED study") else "ISOLATED study: " + iso)       # lab_chain's note already begins with the words (never printed twice)
    return p.freeze("STALE" if stale else "EVALUATED", stale=stale)


def _run(plot_id: str, state: LabState, results, options, fn) -> PlotData:
    """Common driver: validate the options, fetch the block, call `fn(p, out, opts)` and turn a _Fail / engine refusal into a REFUSED / NOT_EVALUATED PlotData (never raises for engine reasons)."""
    opts = check_options(plot_id, options)
    block = PLOT_BLOCK[plot_id]
    out, stale = _fetch(state, results, block, plot_id, opts)
    if isinstance(out, PlotData):
        return out
    p = _Plot(plot_id, state, opts)
    try:
        fn(p, out, opts)
    except _Fail as f:
        return _empty(plot_id, state, opts, f.status, [Reason(f.status, f.parameter, f.text, f.source)], block_out=out, warnings=p.warnings)
    except (ValueError, TypeError, ArithmeticError) as exc:
        if isinstance(exc, LabRefusal) and getattr(exc, "parameter", "").startswith("options"):
            raise
        f = _engine_fail(exc, "scene")
        return _empty(plot_id, state, opts, f.status, [Reason(f.status, f.parameter, f.text, f.source)], block_out=out, warnings=p.warnings)
    return _finish(p, out, stale)


# ====================================================================================================== view helpers (display arithmetic only)
def nearest_index(x: np.ndarray, x0: float) -> int:
    """Index of the sample of `x` nearest to x0 (x need not be sorted; NaN in x ignored); -1 for an empty array."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return -1
    if x.size > 1 and not np.any(np.isnan(x)) and np.all(x[1:] >= x[:-1]):
        j = int(np.searchsorted(x, x0))
        if j <= 0:
            return 0
        if j >= x.size:
            return x.size - 1
        return j if abs(x[j] - x0) < abs(x[j - 1] - x0) else j - 1
    d = np.abs(x - x0)
    if np.all(np.isnan(d)):
        return -1
    return int(np.nanargmin(d))


def decimate_minmax(x, y, max_points: int = 4000):
    """DISPLAY decimation that keeps the extrema: the samples are split into max_points / 2 buckets and the index of the minimum and of the maximum of each bucket (of the displayed real
    values, or of |y| for a complex y; NaN-safe) are kept, in x order. Returns (x, y) views of the full arrays; the data and the cursor readout are never decimated. n <= max_points: unchanged."""
    x, y = np.asarray(x), np.asarray(y)
    if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)) or max_points < 4:
        raise LabRefusal("max_points", f"must be an integer >= 4, got {max_points!r}")
    n = x.size
    if x.shape != y.shape or x.ndim != 1:
        raise LabRefusal("decimate", "x and y must be 1-D arrays of the same length")
    if n <= max_points:
        return x, y
    key = np.abs(y) if y.dtype.kind == "c" else y.astype(float)
    nb = max_points // 2
    edges = np.linspace(0, n, nb + 1).astype(int)
    idx = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = key[a:b]
        if np.all(np.isnan(seg)):
            idx.append(a)
            continue
        idx.extend(sorted({a + int(np.nanargmin(seg)), a + int(np.nanargmax(seg))}))
    idx = np.asarray(sorted(set(idx)), dtype=int)
    return x[idx], y[idx]


def decimate_plot(pd: PlotData, max_points: int = 4000) -> PlotData:
    """A copy of `pd` whose traces are decimated for DISPLAY (min / max per bucket; a uniform stride for the time-ordered curves of a plane; a note says so); the full-resolution PlotData stays
    the source of the cursor readout."""
    new = []
    changed = False
    for pn in pd.panels:
        trs = []
        for t in pn.traces:
            if t.plane:                                          # a time-ordered curve of a plane: a uniform stride (min / max of |z| would join unrelated points), first and last sample kept
                if t.x.size > max_points:
                    idx = np.unique(np.concatenate((np.arange(0, t.x.size, int(math.ceil(t.x.size / (max_points - 1)))), [t.x.size - 1])))
                    xd, yd = t.x[idx], t.y[idx]
                else:
                    xd, yd = t.x, t.y
            else:
                xd, yd = decimate_minmax(t.x, t.y, max_points)
            if xd.size != t.x.size:
                changed = True
                t = dataclasses.replace(t, x=xd, y=yd)
            trs.append(t)
        new.append(dataclasses.replace(pn, traces=tuple(trs)))
    notes = pd.notes + ((f"DISPLAY decimation (min/max per bucket) to at most {max_points} points per trace: the arrays of the full-resolution PlotData are unchanged",) if changed else ())
    return dataclasses.replace(pd, panels=tuple(new), notes=notes)


def window_plot(pd: PlotData, x0: float, x1: float) -> PlotData:
    """A copy of `pd` restricted to x0 <= x <= x1 (zoom): the samples are those of the full-resolution arrays, never resampled."""
    if not x1 > x0:
        raise LabRefusal("xlim", f"x0 < x1 required, got ({x0!r}, {x1!r})")
    new = []
    for pn in pd.panels:
        trs = []
        for t in pn.traces:
            m = (t.x >= x0) & (t.x <= x1)
            trs.append(dataclasses.replace(t, x=t.x[m], y=t.y[m]))
        new.append(dataclasses.replace(pn, traces=tuple(trs)))
    return dataclasses.replace(pd, panels=tuple(new))


@dataclass(frozen=True)
class ReadoutRow:
    name: str
    panel: int
    index: int
    x: float
    x_unit: str
    value: object
    y_unit: str
    raw: object


def cursor_readout(pd: PlotData, x_value: float, hidden=frozenset()) -> list:
    """The NEAREST SAMPLE of every visible trace at `x_value` (SI units, no interpolation): [ReadoutRow(name, panel, index, x, x_unit, displayed value, unit, raw sample)]."""
    rows = []
    for pi, pn in enumerate(pd.panels):
        for t in pn.traces:
            if not t.visible or t.name in hidden:
                continue
            j = nearest_index(t.x, x_value)
            if j < 0:
                continue
            raw = t.y[j]
            val = complex(raw) if t.plane else float(t.values()[j])
            rows.append(ReadoutRow(t.name, pi, j, float(t.x[j]), t.x_unit, val, t.y_unit if t.plane else t.y_display_unit(), raw))
    return rows


def to_figure_specs(pd: PlotData) -> tuple:
    """The lab_ui.FigureSpec(s) of a PlotData (one per figure number): the compute layer's traces as lab_core.Trace / LineSpec / PanelSpec (display wiring only)."""
    out = []
    for fig in pd.figures():
        pans = [p for p in pd.panels if p.figure == fig]
        specs = tuple(U.PanelSpec(tuple(t.to_line() for t in p.traces if t.visible) or (p.traces[0].to_line(),), title=p.title, ylabel=p.ylabel, y_log=p.y_log, equal_axis=p.equal_axis) for p in pans)
        suffix = "" if len(pd.figures()) == 1 else f" [{pans[0].xlabel.split(' [')[0]}]"
        out.append(U.FigureSpec(pd.plot_id + (f"#{fig}" if len(pd.figures()) > 1 else ""), pd.title + suffix, specs, xlabel=pans[0].xlabel, block=pd.block))
    return tuple(out)


# ====================================================================================================== spectrum helper (dsp_spectrum + dsp_window only)
@dataclass(frozen=True, eq=False)
class SpectrumOut:
    """An amplitude spectrum of a record (dsp_spectrum.amplitude_spectrum with a dsp_window window): two-sided, ascending frequency; `amplitude` in the unit of the input (a bin-centred
    complex tone of amplitude A reads A; a real tone of amplitude A reads A / 2 at +-f); resolution = 1 / T_obs of the samples USED; n_masked / policy say what was done with masked samples."""
    freq_hz: np.ndarray
    amplitude: np.ndarray
    resolution_hz: float
    grid_spacing_hz: float
    n_fft: int
    n_used: int
    n_masked: int
    policy: str
    window: str
    enbw_bins: float
    t_start_index: int
    complex_values: object
    note: str


def spectrum_of(x, fs_hz: float, *, window: str = "hann", n_fft=None, masked: str = "refuse") -> SpectrumOut:
    """Amplitude spectrum of the 1-D record `x` (real or complex) sampled at `fs_hz`. NaN samples are MASKED: policy 'refuse' -> _Fail('masked_policy'); 'placeholder_zero' -> 0 placeholders
    (counted, stated); 'segment' -> the longest run of finite samples (the others are not used, stated). An n_fft below the used length is REFUSED (the engine refuses truncation)."""
    x = np.asarray(x)
    if x.ndim != 1 or x.size == 0:
        raise _Fail("NOT_EVALUATED", "x", "the record to transform must be a non-empty 1-D array")
    bad = ~np.isfinite(x)
    nb = int(np.count_nonzero(bad))
    start = 0
    if nb:
        if masked == "refuse":
            raise _Fail("REFUSED", "masked_policy", f"{nb} of {x.size} samples are masked (non-finite: uncertain / out of domain); choose masked = 'segment' or 'placeholder_zero' (the engine never fills them silently)", "ext_chain")
        if masked == "placeholder_zero":
            x = np.where(bad, 0.0, x)
            note = f"{nb} masked instants replaced by 0 placeholders (flagged, never interpolated)"
        else:
            good = ~bad
            d = np.diff(np.concatenate(([0], good.view(np.int8), [0])))
            s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            k = int(np.argmax(e - s))
            start, x = int(s[k]), x[s[k]:e[k]]
            note = f"{nb} masked instants split the record: only the longest run of {x.size} finite samples is transformed"
    else:
        note = ""
    n = int(x.size)
    if n < _dw.MIN_WINDOW_LENGTH:
        raise _Fail("NOT_EVALUATED", "window", f"only {n} unmasked samples: fewer than the minimum window length {_dw.MIN_WINDOW_LENGTH} of the engine")
    try:
        w = _dw.make_window(window, n)
        nf = None if n_fft is None else int(n_fft)                  # an n_fft below the used length is REFUSED by the engine (parameter 'n_fft'): never a silent truncation or clamp
        sp = _sp.amplitude_spectrum(x, float(fs_hz), w, n_fft=nf, onesided=False, shifted=True)
    except (ValueError, TypeError) as exc:
        raise _engine_fail(exc, "spectrum", "dsp_spectrum") from exc
    amp = _share(np.abs(np.asarray(sp.complex_values)))
    return SpectrumOut(_share(np.asarray(sp.freq_hz)), amp, float(sp.resolution_hz), float(sp.grid_spacing_hz), int(sp.n_fft), n, nb, masked if nb else "none", window, float(sp.enbw_bins), start,
                       _share(np.asarray(sp.complex_values)), note)


def _policy_for_scene(scene, opts) -> str:
    """The masked-instant policy of a spectrum: the option, or for 'auto' the declared policy of the scene's waveform (ext_chain masked_policy: 'placeholder_zero' for chirps, else 'refuse';
    lab_chain.masked_policy_of)."""
    m = opts.get("masked", "auto")
    if m != "auto":
        return m
    return "placeholder_zero" if _ws._kind_of(scene.waveform) in ("sawtooth", "triangle") else "refuse"


def _to_db(amp: np.ndarray, ref: float):
    """20 log10(amp / ref) with a DISPLAY floor DISPLAY_FLOOR_DB below the reference (a clip of the display, never of the data)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = amp / ref
    return 20.0 * np.log10(np.maximum(r, 10.0 ** (-DISPLAY_FLOOR_DB / 20.0)))


def _spectrum_traces(p: _Plot, panel: _Panel, items, opts, *, unit: str = "V"):
    """Draw the SpectrumOut items [(name, SpectrumOut, group, kind)] on `panel` in linear or dB (relative to the largest peak of ALL items)."""
    peak = max((float(np.max(s.amplitude)) for _, s, _, _ in items), default=0.0)
    for name, s, group, kind in items:
        if opts.get("scale", "linear") == "db":
            if not peak > 0.0:
                raise _Fail("NOT_EVALUATED", "scale", "every spectrum is identically zero: a dB scale relative to the peak is undefined")
            p.trace(panel, name, s.freq_hz, _to_db(s.amplitude, peak), "Hz", "dB", kind=kind, group=group,
                    note=f"dB re the largest peak shown ({peak:.4g} {unit}); DISPLAY floor {DISPLAY_FLOOR_DB:g} dB below it (a clip of the display, not of the data)")
        else:
            p.trace(panel, name, s.freq_hz, s.amplitude, "Hz", unit, kind=kind, group=group)
    return peak


# ====================================================================================================== shared evaluation helpers
def _scene_state(state: LabState) -> LabState:
    """The state as the scope-4 block B4 SEES it (lab_core.canonical_state): the displayed state itself in integrated mode, and in ISOLATED mode the state whose generator, transmitter and
    propagation are the CANONICAL standard blocks of the scale (the target list and the time base stay the user's). Every quantity that is read from the generator or the propagation
    medium for display (carrier, wavelength, view default, oscillation figures) must come from THIS state, never from the user's upstream fields that the block did not run on."""
    return L.canonical_state(state, "B4")


def _band_centre(state: LabState) -> float:
    return TB.band_centre_hz(_scene_state(state))


def _lambda_c(state: LabState) -> float:
    """lambda = c / f_centre of the generator band OF THE SCENE THE BLOCK RAN ON (the declared carrier of the first-order Doppler; display arithmetic on lab fields)."""
    ss = _scene_state(state)
    return ss.propagation.c_mps / TB.band_centre_hz(ss)


def _tx_unit_envelope(scene, t, f_c, fs):
    """The transmitted complex envelope of UNIT amplitude about f_c, with the transmit insertion phase (so that phi_TX of the Stage 3 / 4 phasors is the one of this envelope):
    chain.complex_envelope(t, f_c, fs, strict) / A_out (Stage 2 / E1). Raises the engine's sampling refusal (fs <= 2 f_max) as _Fail('window_fs_hz')."""
    chain = scene.build_chain()
    try:
        env = np.asarray(chain.complex_envelope(t, f_c, fs=fs, strict=True, **_ec._tx_phase_kwargs(scene)), dtype=complex)
    except (ValueError, TypeError) as exc:
        raise _Fail("REFUSED", "window_fs_hz", f"{type(exc).__name__}: {exc}", "tx_chain.complex_envelope (E1 sampling guard)") from exc
    return env / float(chain.budget().A_out)


def _window_grid(state: LabState, scene, opts: dict, *, factor: float = 4.0, fs_key="window_fs_hz", n_key="window_n_samples", t0_key="window_t0_s"):
    """(t, fs, f_c, n): the short window of the 'envelope_window' views. fs: the option or factor x the envelope bandwidth (the record rate for a constant envelope); n: the option; t0: the
    option or the record start plus twice the largest delay of the scene (the same default as lab_chain.echo_envelope_window)."""
    w = scene.waveform
    f_c = _ws.baseband_carrier(w)
    tr = _tx.Transmitter(w, _tx.TxConfig(0.0, 0.0, 50.0), A_in=1.0)
    fmax = float(tr.envelope_fmax(f_c))
    fs = opts.get(fs_key)
    if fs is None:
        fs = factor * fmax if fmax > 0.0 else float(state.record.fs_hz)
    fs, n = float(fs), int(opts[n_key])
    t0 = opts.get(t0_key)
    if t0 is None:
        probe = np.array([float(state.record.t0_s) + 1.0e-9 if float(state.record.t0_s) == 0.0 else float(state.record.t0_s)])
        tau0 = np.asarray(_ms.simulate(scene, probe).stage3.delays_s)
        t0 = float(state.record.t0_s) + 2.0 * float(np.nanmax(tau0))
    t = float(t0) + np.arange(n, dtype=float) / fs
    return t, fs, f_c, n


def _incident_amplitude(scene, spec_index: int, ranges_m: np.ndarray, idx: np.ndarray):
    """a_t = sqrt(2 Q_t) [W^0.5/m] at the range of reflection of target `spec_index` on the samples `idx` (radar_equation.RadarEquation.wave_amplitude_at_target; E2 effective reflection and
    cross section of the scene). NaN ranges give NaN."""
    chain = scene.build_chain()
    spec = scene.targets[spec_index]
    out = np.full(idx.size, np.nan)
    for k, i in enumerate(idx):
        r = float(ranges_m[i])
        if math.isfinite(r) and r > 0.0:
            out[k] = _req.RadarEquation(chain, _tg.PointTarget(r, spec.reflection), spec.rcs_ref_m2, scene.c).wave_amplitude_at_target
    return out


def _marker_poly(center: complex, radius: float, shape: str):
    """(parameter, points): a closed polyline of DISPLAY size that marks a point on a plane (the plane renderer draws lines only): 'circle', 'square' or 'cross' (a NaN gap separates the
    two strokes). The parameter is the sample index."""
    r = float(radius)
    if shape == "circle":
        pts = center + r * np.exp(1j * np.linspace(0.0, 2.0 * math.pi, 25))
    elif shape == "square":
        pts = center + r * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j, -1 - 1j])
    elif shape == "cross":
        pts = center + r * np.array([-1 - 1j, 1 + 1j, complex(np.nan, np.nan), -1 + 1j, 1 - 1j])
    else:
        raise LabRefusal("shape", f"unknown marker shape {shape!r}")
    return np.arange(pts.size, dtype=float), pts


def _grid_rate(state: LabState, t: np.ndarray) -> float:
    """The sampling rate of a uniform analog grid: 1 / median(dt), snapped to the exact multiple M f_s of the record rate when it agrees to 1e-9 (the dense grid of the lab is M f_s with an integer M), so
    that the frequency axis of a spectrum carries no rounding of the time stamps."""
    est = 1.0 / float(np.median(np.diff(np.asarray(t, dtype=float))))
    fs0 = float(state.record.fs_hz)
    m = round(est / fs0)
    return m * fs0 if m >= 1 and abs(est / fs0 - m) < 1e-9 * m else est


OPEN_REPETITIONS = 2.0            # a time plot of a repeated-ramp scene opens on this many ramp repetitions (about 5 beat cycles per ramp on the default scene)
MIN_OPEN_SAMPLES = 16             # a window with fewer samples is not declared (the whole record stays)


def _open_window(p: _Plot, scene, t, figure: int = 0, n_rep: float = OPEN_REPETITIONS) -> bool:
    """Declare the OPENING x window of a time plot (PlotData.default_window): `n_rep` repetitions of a sawtooth / triangle scene from the first instant of the record. On the default scene a
    whole 25 s record holds thousands of beat cycles, which a plot of a few hundred pixels draws as a solid block (I and Q) and, for the I/Q plane, as chords between stride-sampled points of
    a fast phasor. CW and stepped waveforms (no ramp repetition) keep the whole record. The arrays stay FULL; True when a window was declared."""
    if _ws._kind_of(scene.waveform) not in ("sawtooth", "triangle"):
        return False
    tt = np.asarray(t, dtype=float)
    t0, t1 = float(tt[0]), float(tt[-1])
    x1 = t0 + float(n_rep) * float(scene.waveform.T_rep)
    if not x1 < t1 or int(np.searchsorted(tt, x1)) < MIN_OPEN_SAMPLES:
        return False
    p.window(figure, t0, x1)
    p.val("opening_window_s", (t0, x1), "s", kind="parameter",
          note=f"the x window the plot opens with: {n_rep:g} ramp repetitions of the {t1 - t0:.6g} s record (a whole record holds too many beat cycles to be read); the Reset button of the figure shows the whole record")
    return True


def _eval_idx(n: int) -> np.ndarray:
    if n <= MAX_INCIDENT_POINTS:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, MAX_INCIDENT_POINTS).astype(int))


# ====================================================================================================== SCOPE 4 - TARGETS
def _row_labels(state: LabState, n_rows: int) -> tuple:
    labs = _labels(state)
    return labs if len(labs) == n_rows else tuple(f"target {i + 1}" for i in range(n_rows))


def _ids_of(state: LabState, n_rows: int) -> tuple:
    ids = tuple(t.id for t in state.targets.enabled)
    return ids if len(ids) == n_rows else tuple(f"row{i}" for i in range(n_rows))


def _run_free(plot_id: str, state: LabState, options, fn) -> PlotData:
    """Driver of a plot that needs no block result (geometry): the same refusal handling as `_run`."""
    opts = check_options(plot_id, options)
    p = _Plot(plot_id, state, opts)
    try:
        _guard_scene(state)
        fn(p, opts)
    except _Fail as f:
        return _empty(plot_id, state, opts, f.status, [Reason(f.status, f.parameter, f.text, f.source)])
    except (ValueError, TypeError, ArithmeticError) as exc:
        if isinstance(exc, LabRefusal) and str(getattr(exc, "parameter", "")).startswith("options"):
            raise
        f = _engine_fail(exc, "scene")
        return _empty(plot_id, state, opts, f.status, [Reason(f.status, f.parameter, f.text, f.source)])
    return p.freeze("EVALUATED")


def s4_geometry(state: LabState, results=None, options=None) -> PlotData:
    """s4.geometry. Radar at the origin, every target at R u (u = antenna_pattern.direction_from_angles(azimuth, elevation); R the nominal range of the lab state), the excursion of the
    enabled targets over the record (motion_scene.ground_truth on 257 instants), the range rings, the E2 pattern factors (ext_chain.patterned_targets) and the delays. Independent of any
    block result (a lightweight, live view of the lab state); disabled targets are drawn as crosses. The physics is RADIAL; the angles enter only the pattern factors."""
    return _run_free("s4.geometry", state, options, _geometry)


def _geometry(p: _Plot, opts: dict):
    state = p.state
    rec = state.record
    scene, effs = C.build_scene(state, rx_factors=True)
    p.call("lab_chain.build_scene (E3b scene with the E2 effective reflections)")
    t = np.linspace(float(rec.t0_s), float(rec.t0_s) + (rec.n_samples - 1) / rec.fs_hz, 257)
    gt = _ms.ground_truth(scene, t)
    p.call("motion_scene.ground_truth (kinematics of the scene on 257 instants of the record)")
    p.view = "geometry"
    pan = p.panel("Radar and targets (radial model drawn in two dimensions)", "across boresight", xlabel="along boresight", kind="plane")
    rs = 0.02 * max([float(t_.range_m) for t_ in state.targets.targets] + [1.0e-3])
    p.trace(pan, "radar", *_marker_poly(0j, rs, "square"), "1", "m", kind="parameter", group="radar", plane=True,
            note="the radar at the origin (a square of DISPLAY size, not a physical size)")
    en = state.targets.enabled
    ids = [t_.id for t_ in en]
    mag = float(opts["excursion_magnification"])
    order = []
    for i, tg_ in enumerate(state.targets.targets):
        u = np.asarray(_ap.direction_from_angles(math.radians(tg_.azimuth_deg), math.radians(tg_.elevation_deg)), dtype=float)
        lab = _label(tg_)
        zc = complex(tg_.range_m * u[0], tg_.range_m * u[1])
        if not tg_.enabled:
            p.trace(pan, f"{lab} (disabled)", *_marker_poly(zc, rs, "cross"), "1", "m", kind="parameter", group=tg_.id, plane=True,
                    note="disabled: not part of the scene, contributes to no later plot (a cross of DISPLAY size)")
            continue
        j = ids.index(tg_.id)
        p.trace(pan, lab, *_marker_poly(zc, rs, "circle"), "1", "m", kind="parameter", group=tg_.id, plane=True,
                note="nominal position R u (R: mean range of an oscillation, range at t = 0 of a constant velocity); a circle of DISPLAY size")
        rmin, rmax = float(np.min(gt.position_m[j])), float(np.max(gt.position_m[j]))
        r0 = float(tg_.range_m)
        a, b = r0 + mag * (rmin - r0), r0 + mag * (rmax - r0)
        p.trace(pan, f"{lab} excursion", np.array([0.0, 1.0]), np.array([complex(a * u[0], a * u[1]), complex(b * u[0], b * u[1])]), "1", "m", kind="ground_truth", group=tg_.id,
                linestyle="-", plane=True, note=f"range excursion over the record along the ray, magnified x {mag:g} about the nominal position (display only)" if mag != 1.0 else "range excursion over the record along the ray (true size)")
        if opts["range_rings"] and tg_.range_m > 0.0:
            th = np.linspace(0.0, 2.0 * math.pi, 181)
            p.trace(pan, f"{lab} range", th, tg_.range_m * np.exp(1j * th), "1", "m", kind="parameter", group=tg_.id, linestyle=":", plane=True,
                    note="circle of constant range R (equal delay): the TRUE constant-delay circle; a marker inside it is a target at a non-zero elevation, drawn at R cos(elevation)")
        pre = tg_.id + "."
        p.val(pre + "range_nominal_m", r0, "m", kind="parameter")
        p.val(pre + "drawn_distance_m", float(abs(zc)), "m", kind="parameter",
              note="distance of the marker from the radar in this drawing: R cos(elevation) (the drawing is the HORIZONTAL PROJECTION of R u); it equals R only at zero elevation")
        p.val(pre + "azimuth_deg", float(tg_.azimuth_deg), "deg", kind="parameter", note="used ONLY by the antenna pattern factor")
        p.val(pre + "elevation_deg", float(tg_.elevation_deg), "deg", kind="parameter", note="used ONLY by the antenna pattern factor")
        p.val(pre + "range_min_m", rmin, "m", note="over the record (ground truth of the scene)")
        p.val(pre + "range_max_m", rmax, "m", note="over the record (ground truth of the scene)")
        p.val(pre + "delay_t0_s", float(gt.delay_s[j, 0]), "s", kind="ground_truth", note="exact retarded-time delay at the first record instant (motion_scene.ground_truth)")
        if effs:
            e = effs[j]
            # C2b (C1 residual): the polarization factor that reaches the engine is lab_chain.effective_plf (rx.pol_factor under 'scalar', the PLF DERIVED by polarization.monostatic_link
            # under 'states', where rx.pol_factor is inactive); the 'states' model is itself a MODEL even when its PLF happens to be 1 (opposite circular senses)
            st = "MODEL" if (state.tx.pattern != "none" or state.rx.pattern != "none" or state.rx.polarization_model == "states" or C.effective_plf(state) != 1.0) else "EVALUATED"
            p.val(pre + "pattern_factor_tx", float(e.pattern_factor_tx), "1 (power)", st, "model_prediction", "antenna_pattern (E2) transmit factor f_t(u): a power factor without phase")
            p.val(pre + "pattern_factor_rx", float(e.pattern_factor_rx), "1 (power)", st, "model_prediction", "antenna_pattern (E2) receive factor f_r(u)")
            p.val(pre + "polarization_loss_factor", float(e.polarization_loss_factor), "1", st, "model_prediction")
            p.val(pre + "gamma_eff_abs", float(abs(complex(e.gamma_eff))), "1", st, "model_prediction", "|Gamma_eff| = |Gamma| sqrt(f_t f_r PLF)")
        else:
            p.val(pre + "pattern_factor_tx", 1.0, "1 (power)", "EVALUATED", "parameter", "no pattern selected: f_t = 1")
            p.val(pre + "pattern_factor_rx", 1.0, "1 (power)", "EVALUATED", "parameter", "no pattern selected: f_r = 1")
            # C2b-RV-03: under 'states' the PLF of 1 is itself DERIVED by the polarization MODEL (the B5 row plf_effective is MODEL), so Gamma_eff = Gamma is a model prediction there too
            sts = state.rx.polarization_model == "states"
            p.val(pre + "gamma_eff_abs", float(abs(tg_.reflection)), "1", "MODEL" if sts else "EVALUATED", "model_prediction" if sts else "parameter",
                  "no pattern and an effective PLF of 1 (lab_chain.effective_plf: the scalar factor or the PLF derived from the polarization states): Gamma_eff = Gamma"
                  + (" (the PLF of 1 is DERIVED by the 'states' polarization model: MODEL)" if sts else ""))
        order.append((float(gt.delay_s[j, 0]), tg_.id))
    p.val("n_enabled", len(en), "1", kind="parameter")
    p.val("n_disabled", len(state.targets.targets) - len(en), "1", kind="parameter")
    p.val("delay_order", tuple(i for _, i in sorted(order)), "1", kind="ground_truth", note="enabled targets sorted by their delay at the first record instant")
    p.notes.append("The physics of the laboratory is RADIAL: only R(t) enters delay, Doppler shift and phase; azimuth and elevation are used ONLY to evaluate the antenna pattern factors "
                   "(f_t, f_r of extension E2) when a pattern other than 'none' is selected. A two-dimensional drawing of a one-dimensional model: no bearing, cross-range or lateral velocity.")
    p.notes.append("Both axes have EQUAL scales, and the drawing is the HORIZONTAL PROJECTION of the target positions R u: distances and the azimuth are true only at zero elevation; a target at elevation el "
                   "is drawn at R cos(el) (inside its range circle, which keeps the radius R = the true constant-delay circle) and its delay is that of R, not of the drawn distance. The excursion of a "
                   "millimetre vibration is invisible at this scale unless a display magnification is set.")


def _s4_window_data(p: _Plot, out, opts, view: str) -> dict:
    """Arrays of the 'envelope_window' / 'rf_waveform' / 'phasor_record' views, from the engine objects of B4. Returns a dict with t, z (N, n), coherent (n), incident (N, n) and the unit
    TX envelope (envelope view)."""
    state = p.state
    scene = out.objects["scene"]
    echoes = out.objects["echoes"]
    s3 = echoes.stage3
    N = s3.amplitudes.shape[0]
    if view == "phasor_record":
        t = out.array("t_dense_s")
        z = s3.amplitudes * np.exp(-1j * s3.phase_lags_rad)
        idx = _eval_idx(t.size)
        inc = np.array([_incident_amplitude(scene, i, s3.reflection_ranges_m[i], idx) for i in range(N)])
        p.call("motion_scene.simulate (E3b echoes of B4, receive factors included): amplitudes a e^{-jL} relative to phi_TX")
        p.call("radar_equation.RadarEquation.wave_amplitude_at_target (incident amplitude a_t = sqrt(2 Q_t) at the range of reflection)")
        return dict(t=t, z=z, coherent=np.asarray(s3.phasor), inc=inc, inc_t=t[idx], N=N, env=None)
    if view == "rf_waveform":
        if state.scale != "scaled_educational":
            raise _Fail("NOT_EVALUATED", "signal_view", "real RF-rate waveforms exist only in the educationally scaled scene: the lab-class carrier (GHz) is never sampled (E5 formulation); "
                                                         "use 'envelope_window' or 'phasor_record'", "lab_chain.formulation_of")
        w = scene.waveform
        fs = opts.get("window_fs_hz") or 16.0 * float(w.f_max)
        n = int(opts["window_n_samples"])
        t0 = opts.get("window_t0_s")
        if t0 is None:
            t0 = float(state.record.t0_s) + 2.0 * float(np.nanmax(np.asarray(_ms.simulate(scene, np.array([float(state.record.t0_s) + 1.0e-9])).stage3.delays_s)))
        t = float(t0) + np.arange(n, dtype=float) / float(fs)
        chain = scene.build_chain()
        kw = _ec._tx_phase_kwargs(scene)
        try:
            chain.signal(t, fs=float(fs), strict=True, **kw)                                  # the engine's sampling guard (fs > 2 f_max)
        except (ValueError, TypeError) as exc:
            raise _Fail("REFUSED", "window_fs_hz", f"{type(exc).__name__}: {exc}", "tx_chain.signal (sampling guard)") from exc
        r = _ms.simulate(scene, t)
        ph = np.asarray(chain.transmitter.phase(t, **kw), dtype=float)
        z = r.stage3.amplitudes * np.exp(-1j * r.stage3.phase_lags_rad)
        echo = np.real(z * np.exp(1j * ph[None, :]))
        coh = np.real(np.asarray(r.stage3.phasor) * np.exp(1j * ph))
        inc_amp = np.array([_incident_amplitude(scene, i, r.stage3.reflection_ranges_m[i], np.arange(n)) for i in range(N)])
        inc = np.array([inc_amp[i] * np.cos(np.asarray(chain.transmitter.phase(t - r.stage3.delays_s[i], **kw), dtype=float)) for i in range(N)])
        p.call("motion_scene.simulate at the window instants; tx_chain.TransmitChain.signal (sampling guard); transmitter.Transmitter.phase: w(t) = Re{z e^{j phi_TX}} (Stage 3 definition)")
        return dict(t=t, z=echo, coherent=coh, inc=inc, inc_t=t, N=N, env=None, fs=float(fs))
    # envelope window
    t, fs, f_c, n = _window_grid(state, scene, opts)
    r = _ms.simulate(scene, t)
    s3w = r.stage3
    ue = _tx_unit_envelope(scene, t, f_c, fs)
    tr = _tx.Transmitter(scene.waveform, _tx.TxConfig(0.0, 0.0, 50.0), A_in=1.0)
    kw = _ec._tx_phase_kwargs(scene)
    try:
        delayed = np.array([np.asarray(tr.complex_envelope(t - s3w.delays_s[i], f_c, fs=fs, strict=True, **kw)) for i in range(N)])
    except (ValueError, TypeError) as exc:
        raise _Fail("REFUSED", "window_fs_hz", f"{type(exc).__name__}: {exc}", "transmitter.complex_envelope (E1 sampling guard)") from exc
    a_t = np.array([_incident_amplitude(scene, i, s3w.reflection_ranges_m[i], np.arange(n)) for i in range(N)])
    z = s3w.amplitudes * np.exp(-1j * s3w.phase_lags_rad)
    p.call("motion_scene.simulate at the window instants (E3b); tx_chain.TransmitChain.complex_envelope (E1) of unit amplitude; transmitter.Transmitter.complex_envelope at the retarded instants")
    p.call("radar_equation.RadarEquation.wave_amplitude_at_target")
    return dict(t=t, z=z * ue[None, :], coherent=np.asarray(s3w.phasor) * ue, inc=a_t * delayed, inc_t=t, N=N, env=ue, f_c=f_c, fs=fs, n=n)


def _snapshot_figures(p: _Plot, scene, d: dict, delays_s=None):
    """What the short envelope window covers (display arithmetic on engine values): its duration, the fraction of one ramp repetition it spans and, when the delays are given, how many
    delays it holds. A window of microseconds is an instantaneous SNAPSHOT of a ramp of milliseconds: a swept band shows as ONE narrow line at the instantaneous offset, not as a plateau."""
    dur = float(d["n"]) / float(d["fs"])
    if _ws._kind_of(scene.waveform) in ("sawtooth", "triangle"):
        T = float(scene.waveform.T_rep)
        p.val("window_fraction_of_repetition", dur / T, "1", kind="parameter",
              note=f"the window is {dur:.6g} s of a {T:.6g} s ramp repetition: a snapshot of the ramp, not the whole sweep (a swept band appears as one narrow line at the instantaneous frequency offset, "
                   "not as a flat plateau; the whole-sweep plateau is the spectrum of the generator, scope 1: a whole ramp at this rate needs far more than the maximum window of "
                   f"{MAX_WINDOW_SAMPLES} samples)")
    if delays_s is not None:
        tau = float(np.nanmax(np.asarray(delays_s)))
        if tau > 0.0:
            p.val("window_over_largest_delay", dur / tau, "1", kind="parameter", note="window duration over the largest delay: the delay is visible when this is well above 1")


def _signals_view(state: LabState, opts: dict) -> str:
    v = opts["signal_view"]
    if v == "auto":
        return "envelope_window" if _scene_state(state).generator.kind in ("sawtooth", "triangle") else "phasor_record"
    return v


def s4_signals(state: LabState, results, options=None) -> PlotData:
    """s4.signals. The incident wave at each target and the echoes at the radar aperture (W^0.5/m): 'envelope_window' (default for ramps): complex envelope about the band centre on a
    short window (the echo envelope is the Stage 3 phasor a e^{-jL} times the unit transmit envelope; the incident one the delayed unit envelope times a_t = sqrt(2 Q_t) from the
    range equation); 'phasor_record': the phasors relative to the transmitted phase over the whole record; 'rf_waveform' (scaled scene only): Re{z e^{j phi_TX}}."""
    return _run("s4.signals", state, results, options, _signals)


def _signals(p: _Plot, out, opts):
    state = p.state
    view = _signals_view(state, opts)
    p.view = view
    d = _s4_window_data(p, out, opts, view)
    N = d["N"]
    labs = _row_labels(state, N)
    part = opts["part"]
    rf = view == "rf_waveform"
    tr_ = "real" if rf else part
    kind_note = {"envelope_window": "complex envelope about the band centre f_c = %.6g Hz (unit transmit envelope x phasor); the carrier is never sampled" % d.get("f_c", float("nan")),
                 "phasor_record": "phasor relative to the transmitted phase phi_TX(t) (baseband equivalent, kind representation)",
                 "rf_waveform": "real RF-rate waveform w(t) = Re{z e^{j phi_TX(t)}} (kind physical_real, educationally scaled scene)"}[view]
    unit = "W^0.5/m"
    pa = p.panel("Incident wave at the target (the wave that produces the echo received at t)" if view != "phasor_record" else "Incident wave amplitude a_t = sqrt(2 Q_t) at the range of reflection",
                 "incident wave" if view != "phasor_record" else "a_t")
    pb = p.panel("Echoes at the radar aperture", "echo" + ("" if rf or part == "abs" else f" ({part})"))
    for i in range(N):
        if view == "phasor_record":
            p.trace(pa, f"incident {labs[i]}", d["inc_t"], d["inc"][i], "s", unit, kind="deterministic_value", group=_ids_of(state, N)[i],
                    note=f"a_t evaluated on {d['inc_t'].size} evenly spaced samples of the record (radar_equation.RadarEquation); amplitude only")
        else:
            p.trace(pa, f"incident {labs[i]}", d["inc_t"], d["inc"][i], "s", unit, kind="physical_real" if rf else "representation", group=_ids_of(state, N)[i],
                    transform="real" if rf else part, note=("real RF waveform " if rf else "envelope ") + "a_t x delayed unit transmit waveform at the retarded instant t - tau")
        kind = "physical_real" if rf else "representation"
        p.trace(pb, f"echo {labs[i]}", d["t"], d["z"][i], "s", unit, kind=kind, group=_ids_of(state, N)[i], transform=tr_, note=kind_note)
    if N > 1 or True:
        p.trace(pb, "coherent sum", d["t"], d["coherent"], "s", unit, kind="physical_real" if rf else "representation", group="coherent", transform=tr_, linestyle="--",
                note="Stage 3 coherent phasor (sum of the echo phasors): " + kind_note)
    p.notes.append(kind_note)
    p.notes.append("The incident and the echo waves differ by orders of magnitude (a_t ~ 1/R, a_b ~ 1/R^2): they are on SEPARATE panels and nothing is normalised; the two panels are NOT on the same scale.")
    if view == "envelope_window":
        p.notes.append("Incident wave: drawn against the RECEPTION instant t of the echo it produces (it is the transmitted wave at t - tau, with the amplitude of the range of reflection); the "
                       "carrier phase factor e^{-j 2 pi f_c tau} is not applied to it (the phase lag of the echo is in the echo panel).")
    p.val("view", view, "1", kind="indicator")
    p.val("n_targets", N, "1", kind="parameter")
    for i in range(N):
        ids = _ids_of(state, N)[i]
        amp = np.abs(d["z"][i])
        finite = amp[np.isfinite(amp)]
        if finite.size:
            p.val(f"{ids}.echo_amplitude_max", float(np.max(finite)), unit, note="maximum |echo| of the plotted samples")
        incf = np.abs(d["inc"][i])
        incf = incf[np.isfinite(incf)]
        if incf.size and not rf:
            p.val(f"{ids}.incident_amplitude_max", float(np.max(incf)), unit)
    if view == "envelope_window":
        p.val("window_fs_hz", float(d["fs"]), "Hz", kind="parameter")
        p.val("window_duration_s", float(d["n"] / d["fs"]), "s", kind="parameter")
        _snapshot_figures(p, out.objects["scene"], d, out.objects["echoes"].stage3.delays_s)
    elif view == "rf_waveform":
        p.val("window_fs_hz", float(d["fs"]), "Hz", kind="parameter")
    p.notes.append("The traces are the simulated scene (not a measurement); unsupported: an absolute received voltage (see scope 5), noise, the receiver.")


def s4_inst_freq(state: LabState, results, options=None) -> PlotData:
    """s4.inst_freq. f_echo - f_TX per target (project sign, f_b = -S tau + f_D) from the E3b result of B4 (Stage 3 reports the opposite sign f_TX - f_echo); for a sawtooth the model -S tau
    next to it and the exact Doppler shift of the ground truth; view 'absolute': f_TX and f_echo."""
    return _run("s4.inst_freq", state, results, options, _inst_freq)


def _inst_freq(p: _Plot, out, opts):
    state = p.state
    s3 = out.objects["echoes"].stage3
    scene = out.objects["scene"]
    t = out.array("t_dense_s")
    N = s3.amplitudes.shape[0]
    labs, ids = _row_labels(state, N), _ids_of(state, N)
    p.view = opts["view"]
    p.call("motion_scene.simulate (E3b: tx_frequency_hz, frequency_offsets_hz = f_TX - f_echo of Stage 3)")
    if opts["view"] == "absolute":
        pa = p.panel("Transmitted and echo frequencies (absolute)", "frequency")
        p.trace(pa, "f_TX (incident wave)", t, s3.tx_frequency_hz, "s", "Hz", kind="deterministic_value", group="tx", note="Stage 1 instantaneous frequency of the generator")
        for i in range(N):
            p.trace(pa, f"f_echo {labs[i]}", t, s3.tx_frequency_hz - s3.frequency_offsets_hz[i], "s", "Hz", kind="deterministic_value", group=ids[i],
                    note="f_echo = f_TX - (f_TX - f_echo); the absolute axis hides millihertz differences: use the 'offset' view")
        p.notes.append("The absolute axis shows the GHz-scale frequencies; the delay and Doppler differences (Hz, mHz) are invisible at this scale: the 'offset' view shows them.")
        return
    pa = p.panel("f_echo - f_TX (project sign)", "frequency offset")
    _open_window(p, scene, t, n_rep=3.0)           # VAL2 fix ped-F02: a repeated-ramp record holds ~200 ramps, drawn as a solid block; open on three (as scope 3), Reset shows the whole record
    for i in range(N):
        p.trace(pa, f"f_echo - f_TX {labs[i]}", t, -s3.frequency_offsets_hz[i], "s", "Hz", kind="deterministic_value", group=ids[i],
                note="project sign: f_echo - f_TX = -S tau + f_D (Stage 3 stores f_TX - f_echo, the opposite sign; masked instants are NaN gaps)")
    w = scene.waveform
    kind = _ws._kind_of(w)
    gt = out.truth
    tn = out.array("t_nominal_s")
    pb = p.panel("Doppler part f_D(t) (exact, ground truth of the scene)", "Doppler")
    for i in range(N):
        p.trace(pb, f"f_D {labs[i]}", tn, gt["doppler_hz"][i], "s", "Hz", kind="ground_truth", group=ids[i], note="f_D = f_echo - f_TX(t_tx) = (kappa - 1) f(t_tx), exact retarded-time Doppler (motion_scene.ground_truth)")
    if kind == "sawtooth":
        slope = abs(float(w.cfg.slope))
        for i in range(N):
            p.trace(pa, f"-S tau {labs[i]} (model)", t, -slope * np.asarray(s3.delays_s[i]), "s", "Hz", kind="model_prediction", group=ids[i], linestyle=":",
                    note="MODEL -S tau with S = B / Tc and the E3b delay: the interior of a ramp (the first tau after a restart carries the previous ramp)")
        p.val("slope_hz_per_s", slope, "Hz/s", kind="parameter", note="S = B / Tc of the sawtooth")
        for i in range(N):
            tau_i = np.asarray(s3.delays_s[i], dtype=float)
            if np.any(np.isfinite(tau_i)):
                p.val(f"{ids[i]}.delay_modulation_beat_hz", float(0.5 * slope * (np.nanmax(tau_i) - np.nanmin(tau_i))), "Hz", status="MODEL", kind="model_prediction",
                      note="S (tau_max - tau_min) / 2 = S 2 x_r / c for a vibration: the half peak-to-peak swing of -S tau caused by the DELAY modulation (proportional to x_r, independent of f_m); "
                           "it is NOT a Doppler shift and, for the 0.2 Hz case on a ramp, it exceeds the Doppler swing of the next panel")
        i0 = 0
        p.val("minus_S_tau_first_hz", float(-slope * np.nanmin(np.asarray(s3.delays_s[i0]))), "Hz", status="MODEL", kind="model_prediction",
              note="-S tau of the first target at its smallest delay of the record (model)")
    else:
        p.val("slope_model", f"{kind}: the model -S tau is shown for a sawtooth only (a triangle changes the sign of S every ramp, a CW / stepped waveform has no ramp)", "1", status="NOT_EVALUATED", kind="indicator")
    for i in range(N):
        dp = np.asarray(gt["doppler_hz"][i])
        p.val(f"{ids[i]}.doppler_peak_hz", float(np.max(np.abs(dp))), "Hz", kind="ground_truth", note="peak |f_D| of the record: the Doppler excursion, NOT the mechanical frequency")
    p.notes.append("f_D(t) is an excursion of millihertz for the 0.2 Hz oscillation: invisible on top of a -S tau of hundreds of hertz on a ramp; the mechanical frequency f_m is the rate at which f_D "
                   "moves, not its value.")


def s4_spectra(state: LabState, results, options=None) -> PlotData:
    """s4.spectra. Amplitude spectra (dsp_spectrum.amplitude_spectrum with a dsp_window window, two-sided) of the incident wave and of the echoes of the chosen view (see s4_signals);
    for an oscillating target the first sidebands next to the carrier (measured on the spectrum, with the small-angle model beta / 2 beside it)."""
    return _run("s4.spectra", state, results, options, _spectra4)


def _spectra4(p: _Plot, out, opts):
    state = p.state
    view = _signals_view(state, opts)
    if view == "rf_waveform":
        raise _Fail("NOT_EVALUATED", "signal_view", "the spectra are drawn for the envelope window and the phasor record; the RF-rate waveform of the scaled scene has the same spectra at the RF frequencies "
                                                    "(use the envelope window)", "lab_compute_b")
    p.view = view
    d = _s4_window_data(p, out, opts, view)
    N = d["N"]
    labs, ids = _row_labels(state, N), _ids_of(state, N)
    fs = _grid_rate(state, d["t"]) if view == "phasor_record" else float(d["fs"])
    masked = _policy_for_scene(out.objects["scene"], opts)
    unit = "W^0.5/m"
    ech, inc = [], []
    for i in range(N):
        s = spectrum_of(d["z"][i], fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked)
        ech.append((f"echo {labs[i]}", s, ids[i], "deterministic_value"))
    s = spectrum_of(d["coherent"], fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked)
    ech.append(("coherent sum", s, "coherent", "deterministic_value"))
    if view == "envelope_window":
        for i in range(N):
            si = spectrum_of(d["inc"][i], fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked)
            inc.append((f"incident {labs[i]}", si, ids[i], "deterministic_value"))
        pa = p.panel("Incident wave spectra (envelope about the band centre)", "amplitude" if opts["scale"] == "linear" else "level", xlabel=_spectral_axis_label("Hz") + " (offset from f_c)")
        _spectrum_traces(p, pa, inc, opts, unit=unit)
    pb = p.panel("Echo spectra" + (" (phasor relative to the transmitted phase)" if view == "phasor_record" else " (envelope about the band centre)"),
                 "amplitude" if opts["scale"] == "linear" else "level",
                 xlabel=_spectral_axis_label("Hz") + (" (offset from f_TX(t))" if view == "phasor_record" else " (offset from f_c)"))
    _spectrum_traces(p, pb, ech, opts, unit=unit)
    p.call("dsp_spectrum.amplitude_spectrum (two-sided, shifted) with dsp_window.make_window")
    p.val("resolution_hz", ech[0][1].resolution_hz, "Hz", note="1 / T_obs of the samples used; zero padding never improves it")
    p.val("grid_spacing_hz", ech[0][1].grid_spacing_hz, "Hz", note="f_s / n_fft: the spacing of the displayed samples, NOT a resolution")
    p.val("n_fft", ech[0][1].n_fft, "1", kind="parameter")
    p.val("window", opts["window"], "1", kind="parameter")
    if view == "envelope_window":
        p.val("window_duration_s", float(d["n"] / d["fs"]), "s", kind="parameter", note="duration of the short envelope window the spectra are taken on (1 / resolution_hz)")
        _snapshot_figures(p, out.objects["scene"], d)
    p.val("enbw_bins", ech[0][1].enbw_bins, "bins", note="equivalent noise bandwidth of the window (dsp_spectrum)")
    for nm, s, g, _ in ech:
        if s.note:
            p.notes.append(f"{nm}: {s.note}")
        if s.n_masked:
            p.warn(f"{nm}: {s.n_masked} masked instants ({s.policy})")
    lam = _lambda_c(state)
    scene = out.objects["scene"]
    for i, t_ in enumerate(state.targets.enabled if len(state.targets.enabled) == N else ()):
        s = ech[i][1]
        pk = int(np.argmax(s.amplitude))
        p.val(f"{ids[i]}.line_frequency_hz", float(s.freq_hz[pk]), "Hz", kind="indicator", note="frequency of the largest bin of the plotted spectrum (a readout of the figure, not an estimator)")
        if t_.motion != "oscillating" or not t_.osc_amplitude_m > 0.0 or view != "phasor_record":
            continue
        beta = 4.0 * math.pi * t_.osc_amplitude_m / lam
        model_db = 20.0 * math.log10(beta / 2.0)
        p.val(f"{ids[i]}.sideband_small_angle_model_db", model_db, "dB", status="DERIVED_CONDITIONAL", kind="model_prediction",
              note="20 log10(beta / 2) with beta = 4 pi x_r / lambda: valid only for beta << 1 (the engine's value is J1(beta) / J0(beta))")
        fm = float(t_.osc_frequency_hz)
        if fm < 3.0 * s.resolution_hz:
            p.val(f"{ids[i]}.sideband_measured_db", "f_m < 3 / T_obs: the sidebands are not resolved from the carrier", "1", status="NOT_EVALUATED", kind="indicator")
            continue
        # The CARRIER line is the line at the MEAN frequency offset of the scene (f_echo - f_TX averaged over the record: the mean Doppler shift of a vibration is zero), NOT the largest bin: for a
        # phase excursion beta above 1.435 rad (J0 < J1) a first sideband is the largest line of the spectrum.
        off = np.asarray(out.objects["echoes"].stage3.frequency_offsets_hz)[i]                  # f_TX - f_echo (Stage 3 sign): the simulated truth of the scene, used only to LOCATE the carrier
        fin = off[np.isfinite(off)]
        f_car = -float(np.mean(fin)) if fin.size else float(s.freq_hz[pk])
        f0 = float(s.freq_hz[int(np.argmin(np.abs(s.freq_hz - f_car)))])
        def level(f):
            m = np.abs(s.freq_hz - f) <= 0.5 * s.resolution_hz
            return float(np.max(s.amplitude[m])) if np.any(m) else float("nan")
        sb = 0.5 * (level(f0 + fm) + level(f0 - fm))
        car = level(f0)
        if sb > 0.0 and car > 0.0:
            p.val(f"{ids[i]}.sideband_measured_db", 20.0 * math.log10(sb / car), "dB", kind="indicator",
                  note="mean level of the two bins nearest +-f_m from the CARRIER line (the bin at the mean frequency offset of the simulated scene, not the largest bin: for beta > 1.435 a sideband is "
                       "the largest line), relative to the carrier (a readout of the figure; it can exceed 0 dB)")
            p.val(f"{ids[i]}.carrier_line_hz", f0, "Hz", kind="indicator", note="frequency of the carrier bin used as the reference of the sideband readout")
    p.notes.append("A delay changes the PHASE of the spectrum, not its magnitude; zero padding never improves the resolution 1 / T_obs; leakage and the window shape smear the lines.")


def _truth_rows(out, name):
    gt = out.truth
    if name not in gt:
        raise _Fail("NOT_EVALUATED", name, f"B4 carries no ground-truth array {name!r}")
    return np.asarray(gt[name])


def s4_position(state: LabState, results, options=None) -> PlotData:
    """s4.position. R(t) and the displacement R(t) - R_ref of every enabled target on the nominal grid: the ground truth of the scene (motion_scene.ground_truth, kind ground_truth)."""
    return _run("s4.position", state, results, options, _position)


def _position(p: _Plot, out, opts):
    state = p.state
    tn = out.array("t_nominal_s")
    pos, dis = _truth_rows(out, "position_m"), _truth_rows(out, "displacement_m")
    N = pos.shape[0]
    labs, ids = _row_labels(state, N), _ids_of(state, N)
    q = opts["quantity"]
    p.view = q
    p.call("motion_scene.ground_truth (position, displacement: the simulated truth of the scene, drawn dashed)")
    if q in ("both", "position"):
        pa = p.panel("Range R(t)", "range")
        for i in range(N):
            p.trace(pa, f"R {labs[i]}", tn, pos[i], "s", "m", kind="ground_truth", group=ids[i], note="radar-target range R(t); positive slope = receding")
    if q in ("both", "displacement"):
        pb = p.panel("Displacement R(t) - R_ref", "displacement")
        for i in range(N):
            p.trace(pb, f"d {labs[i]}", tn, dis[i], "s", "m", kind="ground_truth", group=ids[i], note="displacement from the mean range (oscillation) or the range at t = 0 (static, constant velocity)")
    en = state.targets.enabled if len(state.targets.enabled) == N else ()
    for i in range(N):
        d = dis[i][np.isfinite(dis[i])]
        p.val(f"{ids[i]}.displacement_pp_m", float(np.max(d) - np.min(d)), "m", kind="ground_truth", note="peak-to-peak displacement over the record")
        p.val(f"{ids[i]}.range_first_m", float(pos[i][0]), "m", kind="ground_truth", note="R at the first record instant")
        if i < len(en) and en[i].motion == "oscillating":
            t_ = en[i]
            p.val(f"{ids[i]}.period_s", (1.0 / t_.osc_frequency_hz) if t_.osc_frequency_hz > 0.0 else float("inf"), "s", kind="parameter", note="1 / f_m (mechanical period)")
            p.val(f"{ids[i]}.excursion_pp_expected_m", 2.0 * t_.osc_amplitude_m, "m", kind="parameter", note="2 x_r: the expected peak-to-peak excursion of a whole period")
            T = float(tn[-1] - tn[0])
            if t_.osc_frequency_hz > 0.0 and T < 1.0 / t_.osc_frequency_hz:
                p.warn(f"{ids[i]}: the record ({T:.4g} s) is shorter than one mechanical period ({1.0 / t_.osc_frequency_hz:.4g} s): the peak-to-peak excursion shown is not the full 2 x_r")
    p.notes.append("The curves are the SIMULATED TRUTH of the scene; the processing scopes estimate the motion from the digitalized record only and draw this truth next to the estimate afterwards.")


def s4_velocity_doppler(state: LabState, results, options=None) -> PlotData:
    """s4.velocity_doppler. v(t) = dR/dt (> 0 receding) and the exact instantaneous Doppler shift f_D(t) of every enabled target (ground truth), with the first-order -2 v / lambda
    (lambda = c / band centre; MODEL) next to it; the peak figures of an oscillation from motion_target.LaboratoryOscillationCase (f_D,pk = beta f_m: f_m is NOT a Doppler frequency)."""
    return _run("s4.velocity_doppler", state, results, options, _velocity_doppler)


def _velocity_doppler(p: _Plot, out, opts):
    state = p.state
    tn = out.array("t_nominal_s")
    v, fd = _truth_rows(out, "radial_velocity_mps"), _truth_rows(out, "doppler_hz")
    N = v.shape[0]
    labs, ids = _row_labels(state, N), _ids_of(state, N)
    p.view = "velocity_doppler"
    p.call("motion_scene.ground_truth (radial_velocity_mps, doppler_hz: the simulated truth of the scene)")
    pa = p.panel("Radial velocity v(t) = dR/dt (> 0 receding)", "velocity")
    pb = p.panel("Instantaneous Doppler shift f_D(t)", "Doppler")
    lam = _lambda_c(state)
    for i in range(N):
        p.trace(pa, f"v {labs[i]}", tn, v[i], "s", "m/s", kind="ground_truth", group=ids[i], note="analytic derivative of the trajectory; positive = receding")
        p.trace(pb, f"f_D {labs[i]}", tn, fd[i], "s", "Hz", kind="ground_truth", group=ids[i], note="exact retarded-time Doppler (kappa - 1) f(t_tx); negative for a receding target")
        if opts["first_order"]:
            p.trace(pb, f"-2v/lambda {labs[i]} (first order)", tn, -2.0 * v[i] / lam, "s", "Hz", kind="model_prediction", group=ids[i], linestyle=":",
                    note=f"MODEL: -2 v / lambda with lambda = c / f_centre = {lam:.6g} m of the scene the block ran on (the first-order Doppler at the BAND CENTRE; the engine's value is exact and follows the "
                         "instantaneous carrier f(t_tx), so on a ramp the exact trace swings between 2 v / lambda_max and 2 v / lambda_min and the gap to this line is the carrier variation)")
    en = state.targets.enabled if len(state.targets.enabled) == N else ()
    figs = TB.oscillation_figures(_scene_state(state)) if len(en) == N else {}
    for i in range(N):
        vi = v[i][np.isfinite(v[i])]
        p.val(f"{ids[i]}.peak_speed_mps", float(np.max(np.abs(vi))), "m/s", kind="ground_truth", note="peak |v| of the record")
        p.val(f"{ids[i]}.peak_doppler_exact_hz", float(np.max(np.abs(fd[i][np.isfinite(fd[i])]))), "Hz", kind="ground_truth", note="peak |f_D| of the record (exact)")
        if ids[i] in figs:
            f = figs[ids[i]]
            t_ = en[i]
            p.val(f"{ids[i]}.mechanical_frequency_hz", float(t_.osc_frequency_hz), "Hz", kind="parameter", note="the MECHANICAL frequency f_m: NOT the Doppler frequency")
            p.val(f"{ids[i]}.peak_doppler_first_order_band_centre_hz", float(f["peak_doppler_hz"][0]), "Hz", status="MODEL", kind="model_prediction",
                  note="2 v_pk / lambda_c (first order) = beta f_m with lambda_c = c / BAND CENTRE of the scene the block ran on: the Doppler EXCURSION of the vibration. The exact Doppler follows the "
                       "instantaneous carrier of a ramp (it varies from 2 v_pk / lambda_max to 2 v_pk / lambda_min over a ramp), and the derived-quantity table's "
                       "'peak_doppler_first_order_hz' uses the LOWEST frequency: three different bases, named")
            p.val(f"{ids[i]}.phase_excursion_rad", float(f["phase_excursion_rad"][0]), "rad", note="beta = 4 pi x_r / lambda_c (motion_target.LaboratoryOscillationCase), lambda_c = c / BAND CENTRE of the scene the block ran on (same basis as 'peak_doppler_first_order_band_centre_hz'; for a swept carrier "
                       "beta depends on the instantaneous carrier: scope 3 uses the lowest frequency, scope 9 the kept-window centre or f_max, each stated)")
            p.val(f"{ids[i]}.peak_speed_closed_form_mps", float(f["peak_speed_mps"][0]), "m/s", note="2 pi f_m x_r (LaboratoryOscillationCase)")
            p.val(f"{ids[i]}.max_slow_time_period_s", float(f["max_slow_time_period_s"][0]), "s", status="DERIVED_CONDITIONAL",
                  note="lambda / (4 v_pk): the largest slow-time interval that keeps the phase increment below pi (necessary, not sufficient, for unwrapping)")
    p.notes.append("f_D(t) is a mirror image of v(t) scaled by 2/lambda; for the oscillation the vibration frequency f_m is the RATE at which f_D swings, not its value (f_D,pk = beta f_m).")


# ====================================================================================================== SCOPE 5 - RECEPTION (RX)
def _power_trace(P: np.ndarray, quantity: str):
    """(array, unit) of a power array [W] for the chosen quantity: W unchanged, dBm = 10 log10(P / 1 mW) (display arithmetic; NaN where P <= 0)."""
    if quantity == "power_dbm":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(P > 0.0, 10.0 * np.log10(P * 1.0e3), np.nan), "dBm"
    return P, "W"


def s5_echoes_sum(state: LabState, results, options=None) -> PlotData:
    """s5.echoes_sum. The echo of each target and their coherent sum at the receive-chain output (or the antenna port) from B5 (rx_chain.receive_chain through ext_mixer.build_stage4):
    voltage [V peak], power [W] or [dBm]; modes single / separate / coherent show a SUBSET of the SAME scene (the physical targets are never deactivated by the view); the incoherent
    (power) sum is the display arithmetic of the engine's per-target powers."""
    return _run("s5.echoes_sum", state, results, options, _echoes_sum)


def _echoes_sum(p: _Plot, out, opts):
    state = p.state
    t = out.array("t_dense_s")
    out_plane = opts["plane"] == "output"
    q = opts["quantity"]
    if out_plane:
        vt, pt = out.array("target_output_voltage_peak_v"), out.array("target_output_power_w")
        vc, pc = np.abs(out.array("output_voltage_phasor_v")), out.array("output_power_w")
        zname = "R_M = %.6g ohm" % float(out.value("output_impedance_ohm"))
    else:
        vt, pt = out.array("target_port_voltage_peak_v"), out.array("delivered_power_w")
        vc, pc = np.abs(out.array("port_voltage_phasor_v")), out.array("coherent_delivered_power_w")
        zname = "R_ref = %.6g ohm" % float(out.value("reference_impedance_ohm"))
    N = vt.shape[0]
    labs, ids = _row_labels(state, N), _ids_of(state, N)
    p.view = f"{opts['mode']}/{opts['plane']}/{q}"
    p.call("ext_mixer.build_stage4 -> receiver.port_quantities -> rx_chain.receive_chain (B5): per-target peak voltages and powers, coherent phasor")
    if q == "voltage":
        yt, yc, unit = vt, vc, "V"
        yi = np.sqrt(np.sum(vt * vt, axis=0))
    else:
        yt, unit = _power_trace(pt, q)
        yc, _ = _power_trace(pc, q)
        yi, _ = _power_trace(np.sum(pt, axis=0), q)
    plane_name = "receiver output" if out_plane else "antenna port"
    pan = p.panel(f"Echoes at the {plane_name} ({zname})", ("peak voltage" if q == "voltage" else ("power" if q == "power" else "power")))
    mode = opts["mode"]
    if mode == "single":
        sel = opts["target"] or (ids[0] if ids else None)
        if sel not in ids:
            raise LabRefusal("options.target", f"no enabled target {sel!r} (enabled: {list(ids)})")
        rows = [ids.index(sel)]
    elif mode == "separate":
        rows = list(range(N))
    else:
        rows = []
    for i in rows:
        p.trace(pan, f"echo {labs[i]}", t, yt[i], "s", unit, kind="deterministic_value", group=ids[i], note="this target alone at the " + plane_name + " (the other targets stay in the scene)")
    if mode == "coherent" or opts["show_coherent"]:
        p.trace(pan, "coherent sum", t, yc, "s", unit, kind="deterministic_value", group="coherent", linestyle="--", note="coherent addition of the complex phasors of ALL enabled targets (the engine's coherent power / phasor)")
    if opts["show_incoherent"]:
        p.trace(pan, "incoherent sum", t, yi, "s", unit, kind="deterministic_value", group="incoherent", linestyle=":",
                note="incoherent sum: sqrt(sum |v_i|^2) (voltage) or sum P_i (power): display arithmetic on the engine's per-target values")
    p.val("view_mode", mode, "1", kind="parameter", note="a display choice: no target is enabled or disabled by it")
    p.val("targets_in_scene", tuple(ids), "1", kind="parameter", note="every enabled target is in the scene whatever the view mode")
    p.val("total_gain_db", float(out.value("total_gain_db")), "dB")
    p.val("total_insertion_phase_rad", float(out.value("total_insertion_phase_rad")), "rad")
    pmean = np.nanmean(pt, axis=1)
    for i in range(N):
        p.val(f"{ids[i]}.mean_power_w", float(pmean[i]), "W", note=f"mean power of this echo at the {plane_name}")
        p.val(f"{ids[i]}.mean_voltage_v", float(np.nanmean(vt[i])), "V", note="mean peak voltage")
    pcm, pim = float(np.nanmean(pc)), float(np.nansum(pmean))
    p.val("coherent_mean_power_w", pcm, "W")
    p.val("incoherent_mean_power_w", pim, "W", note="sum of the per-target mean powers")
    if pim > 0.0 and pcm > 0.0:
        p.val("interference_ratio_db", 10.0 * math.log10(pcm / pim), "dB", note="mean coherent over incoherent power: 0 dB for one target; the mean over whole beat periods tends to 0 dB for several, a short window need not")
    if N == 1:
        p.notes.append("One target: the individual and the coherent traces coincide.")
    p.notes.append("Selecting an echo for display hides curves only: the physical scene (every enabled target) and the coherent sum are the same in the three modes. Amplitudes follow V_pk = sqrt(2 P R).")


def _noise_window(p: _Plot, out, opts):
    """The short noise window of the 'realization' option: Stage 4 evaluated on a uniform grid (ext_mixer.build_stage4 with the B5 objects), the seeded E4 envelope realization of the Stage 4
    budget (rx_noise_time.source_from_stage4 + NoiseRegistry.realize_envelope) at the receiver output with the lab's seed (mixer.noise_seed), and the clean output envelope about the
    reference carrier (output phasor x unit transmit envelope). CW only: for a swept or stepped waveform the clean envelope is not slow about a fixed reference."""
    state = p.state
    if not state.rx.noise_enabled:
        raise _Fail("NOT_EVALUATED", "rx.noise_enabled", "the receiver noise budget is not declared (rx.noise_enabled is False): there is no budget to realize", "lab_core")
    scene, ant, chain, ncfg = out.objects["scene"], out.objects["antenna"], out.objects["chain"], out.objects["noise_config"]
    if _ws._kind_of(scene.waveform) != "cw":
        raise _Fail("NOT_EVALUATED", "generator.kind", "a clean / noisy time comparison is supported for the CW waveform only: for a swept or stepped waveform the clean envelope about a fixed "
                                                       "reference carrier is as wide as the sweep, so a seeded envelope realization of the receiver noise (a band of B_n about the carrier) is not scientifically "
                                                       "supported on a slow grid (R-NOISE-ENV-SWEPT); the budget numbers stay available", "lab_compute_b")
    Bn = float(ncfg.noise_bandwidth_hz)
    fs = opts["noise_fs_hz"] if opts["noise_fs_hz"] is not None else 2.0 * Bn
    n = int(opts["noise_n_samples"])
    if n % 2:
        raise LabRefusal("options.noise_n_samples", f"must be even (E4), got {n}")
    fs = float(fs)
    t = float(state.record.t0_s) + np.arange(n, dtype=float) / fs
    f_c = float(ncfg.passband_center_hz)
    r4w = _em.build_stage4(scene, t, ant, chain, ncfg, exclude_uncertain=True)
    reg = _rtn.NoiseRegistry(stage4=r4w)
    reg.add(_rtn.source_from_stage4(r4w, "receiver_output", passband_center_hz=f_c))
    seed = int(state.mixer.noise_seed if opts.get("noise_seed") is None else opts["noise_seed"])
    real = reg.realize_envelope(fs, n, seed, f_ref_hz=f_c, plane="receiver_output", t0_s=float(t[0]))[0]
    ue = _tx_unit_envelope(scene, t, f_c, fs)
    clean = np.asarray(r4w.output_voltage_phasor_v) * ue
    z = np.asarray(real.samples_envelope_v)
    p.call("ext_mixer.build_stage4 on the noise window; rx_noise_time.source_from_stage4 / NoiseRegistry.realize_envelope (E4 seeded realization at the receiver output)")
    p.val("noise_seed", seed, "1", kind="parameter", note="the option noise_seed, or the lab field mixer.noise_seed")
    p.val("noise_fs_hz", fs, "Hz", kind="parameter")
    p.val("noise_window_s", n / fs, "s", kind="parameter")
    return dict(t=t, fs=fs, n=n, f_c=f_c, clean=clean, z=z, noisy=clean + z, real=real, r4w=r4w, Bn=Bn)


def s5_before_after(state: LabState, results, options=None) -> PlotData:
    """s5.before_after. Antenna-port and receive-chain-output coherent phasors of B5 (magnitude and wrapped phase), the per-stage level, the Stage 4 noise budget (rms lines, MODEL) and,
    with noise = 'realization' on a CW scene, ONE seeded E4 draw added to the clean output on a short noise window (kind realization)."""
    return _run("s5.before_after", state, results, options, _before_after)


def _before_after(p: _Plot, out, opts):
    state = p.state
    t = out.array("t_dense_s")
    port, outp = out.array("port_voltage_phasor_v"), out.array("output_voltage_phasor_v")
    r4 = out.objects["stage4"]
    p.view = "clean" if opts["noise"] == "off" else "clean+realization"
    p.call("ext_mixer.build_stage4 (B5): rx_chain.receive_chain port voltage and chain output phasors; rx_noise.rf_snr budget")
    pa = p.panel("Coherent signal before (antenna port) and after (receiver output) the chain", "peak voltage")
    p.trace(pa, "antenna port (R_ref)", t, np.abs(port), "s", "V", kind="deterministic_value", group="port", note="|port voltage phasor| across R_ref")
    p.trace(pa, "receiver output (R_M)", t, np.abs(outp), "s", "V", kind="deterministic_value", group="output", note="|output voltage phasor| across R_M")
    has_budget = "output_noise_voltage_rms_v" in out.derived
    if has_budget:
        rms_out = float(out.value("output_noise_voltage_rms_v"))
        rms_port = math.sqrt(float(out.value("input_noise_power_w")) * float(out.value("reference_impedance_ohm")))
        p.trace(pa, "noise rms at the output (budget)", t, np.full(t.shape, rms_out), "s", "V", kind="model_prediction", group="budget", linestyle=":",
                note="MODEL: rms of the real passband noise at the output, a budget (expected value), NOT a realization; matched source")
        p.trace(pa, "noise rms at the port (budget)", t, np.full(t.shape, rms_port), "s", "V", kind="model_prediction", group="budget", linestyle=":",
                note="MODEL: sqrt(N_in R_ref), source-referred budget")
        for nm in ("receiver_noise_temperature_k", "system_noise_temperature_k", "noise_figure_db", "noise_bandwidth_hz", "input_noise_power_w", "output_noise_power_w", "output_noise_voltage_rms_v"):
            d = out.derived[nm]
            p.val(nm, d.value, d.unit, d.status, d.kind, d.note)
    else:
        p.val("noise_budget", out.derived["noise_budget_status"].value, "1", "NOT_EVALUATED", "indicator", "rx.noise_enabled is False: no budget is declared")
    pb = p.panel("Phase of the coherent phasors (wrapped)", "phase")
    p.trace(pb, "antenna port phase", t, port, "s", "V", kind="deterministic_value", group="port", transform="phase_rad", marker="", note="arg of the complex port phasor, wrapped to (-pi, pi]")
    p.trace(pb, "receiver output phase", t, outp, "s", "V", kind="deterministic_value", group="output", transform="phase_rad", note="arg of the output phasor: the port phase minus the chain insertion phase theta (a LAG)")
    p.val("total_gain_db", float(out.value("total_gain_db")), "dB")
    p.val("total_insertion_phase_rad", float(out.value("total_insertion_phase_rad")), "rad", note="constant phase LAG of the chain, not a delay")
    stg = out.array("stage_voltage_phasor_v")
    names = out.value("stage_names")
    if stg.shape[0] == len(names) and stg.shape[0] > 0:
        idx = np.arange(stg.shape[0] + 1, dtype=float)
        lev = np.concatenate(([np.nanmean(np.abs(port))], np.nanmean(np.abs(stg), axis=1)))
        pc = p.panel("Mean level after each stage (stage 0 = antenna port)", "mean peak voltage", xlabel="stage index (0 = antenna port; " + ", ".join(names) + ")", figure=1)
        p.trace(pc, "level after each stage", idx, lev, "1", "V", kind="deterministic_value", group="stages", marker="o", note="time mean of |coherent voltage| after each stage; the impedance changes of a transformer stage change voltages, not powers")
    p.val("snr_rf_defined", bool(out.value("snr_defined")) if "snr_defined" in out.derived else False, "1", kind="indicator")
    for nm in ("snr_rf_coherent_db", "snr_rf_target_db"):
        if nm in out.arrays:
            a = out.array(nm)
            fin = a[np.isfinite(a)]
            if fin.size:
                p.val(nm + "_median", float(np.median(fin)), "dB", "MODEL", "model_prediction", "median over the record of the Stage 4 RF SNR (a ratio of EXPECTED powers at the receiver, before the mixer)")
    if opts["noise"] == "realization":
        nw = _noise_window(p, out, opts)
        pn = p.panel("Clean and noisy output envelope on the noise window (ONE seeded draw)", "peak voltage", xlabel="time (noise window)", figure=2)
        p.trace(pn, "output, clean", nw["t"], np.abs(nw["clean"]), "s", "V", kind="deterministic_value", group="output", note="|clean output envelope| (deterministic)")
        p.trace(pn, "output, noisy (realization)", nw["t"], np.abs(nw["noisy"]), "s", "V", kind="realization", group="noisy", note="|clean + one E4 draw of the Stage 4 budget noise|; one draw is not a statistic")
        bud = float(np.sqrt(nw["r4w"].output_noise_envelope_mean_square_v2))
        p.trace(pn, "noise envelope rms (budget)", nw["t"], np.full(nw["t"].shape, bud), "s", "V", kind="model_prediction", group="budget", linestyle=":", note="MODEL: sqrt(E|z|^2) = sqrt(2 R N_out)")
        samp = float(np.sqrt(np.mean(np.abs(nw["z"]) ** 2)))
        p.val("noise_envelope_rms_budget_v", bud, "V", "MODEL", "model_prediction", "sqrt(E|z|^2) of the Stage 4 budget (peak-envelope convention)")
        p.val("noise_envelope_rms_sample_v", samp, "V", "EVALUATED", "estimate", "rms of THIS draw (an estimate: it scatters around the budget)")
        p.val("sample_power_relative_se", float(nw["real"].sample_power_relative_se), "1", "MODEL", "model_prediction", "1 / sqrt(M_eff): relative standard error of the sample power (DERIVED, E4)")
        p.val("noise_n_effective_bins", float(nw["real"].n_effective_bins), "1", "MODEL", "model_prediction")
        p.val("phase_reference", "the clean phasor is relative to phi_TX; the draw is circular, so the magnitude statistics do not depend on the reference rotation", "1", "EVALUATED", "indicator")
        p.notes.append("The noisy trace is ONE seeded draw (kind realization) with exactly the budget second-order statistics at the receiver output; it does not clip (the chain is ideal) and a "
                       "single draw is not a statistic. The budget lines are EXPECTED values.")
    p.notes.append("The chain is ideal and linear: no saturation, no bandwidth limit, no receiver delay; plane impedances change voltages but not powers.")


def s5_spectra(state: LabState, results, options=None) -> PlotData:
    """s5.spectra. Amplitude spectra (dsp_spectrum / dsp_window) of the coherent port and output phasors of B5 over the record; with noise = 'realization' (CW) the spectrum of the clean and of
    the noisy output on the noise window with the budget floor sqrt(ENBW E|z|^2 df / B_n) (MODEL)."""
    return _run("s5.spectra", state, results, options, _spectra5)


def _spectra5(p: _Plot, out, opts):
    state = p.state
    t = out.array("t_dense_s")
    fs = _grid_rate(state, t)
    masked = _policy_for_scene(out.objects["scene"], opts)
    port, outp = out.array("port_voltage_phasor_v"), out.array("output_voltage_phasor_v")
    sp = spectrum_of(port, fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked)
    so = spectrum_of(outp, fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked)
    p.view = "clean" if opts["noise"] == "off" else "clean+realization"
    p.call("dsp_spectrum.amplitude_spectrum (two-sided) of the B5 coherent port / output phasors with dsp_window.make_window")
    pa = p.panel("Coherent port and output phasors (relative to the transmitted phase)", "amplitude" if opts["scale"] == "linear" else "level", xlabel=_spectral_axis_label("Hz") + " (offset from f_TX(t))")
    _spectrum_traces(p, pa, [("antenna port", sp, "port", "deterministic_value"), ("receiver output", so, "output", "deterministic_value")], opts, unit="V")
    p.val("resolution_hz", sp.resolution_hz, "Hz", note="1 / T_obs of the samples used")
    p.val("grid_spacing_hz", sp.grid_spacing_hz, "Hz", note="f_s / n_fft, not a resolution")
    p.val("total_gain_db", float(out.value("total_gain_db")), "dB")
    pk = int(np.argmax(sp.amplitude))
    pko = int(np.argmax(so.amplitude))
    if sp.amplitude[pk] > 0.0:
        p.val("output_to_port_peak_db", 20.0 * math.log10(float(so.amplitude[pko]) / float(sp.amplitude[pk])), "dB",
              note="level of the largest line after / before the chain: 20 log10 of the VOLTAGE ratio (equals the power gain only when the impedances are equal)")
    for nm, s in (("port", sp), ("output", so)):
        if s.note:
            p.notes.append(f"{nm}: {s.note}")
    if opts["noise"] == "realization":
        nw = _noise_window(p, out, opts)
        masked_n = "refuse"
        sc = spectrum_of(nw["clean"], nw["fs"], window=opts["window"], n_fft=opts["n_fft"], masked=masked_n)
        sn = spectrum_of(nw["noisy"], nw["fs"], window=opts["window"], n_fft=opts["n_fft"], masked=masked_n)
        pn = p.panel("Output envelope on the noise window: clean, noisy (ONE draw) and the budget floor", "amplitude" if opts["scale"] == "linear" else "level",
                     xlabel=_spectral_axis_label("Hz") + " (offset from the reference carrier)", figure=1)
        items = [("output, clean", sc, "output", "deterministic_value"), ("output, noisy (realization)", sn, "noisy", "realization")]
        peak = _spectrum_traces(p, pn, items, opts, unit="V")
        real = nw["real"]
        psd = real.psd
        floor = math.sqrt(sn.enbw_bins * float(nw["r4w"].output_noise_envelope_mean_square_v2) * real.df_hz / psd.bandwidth_hz)
        f_lo, f_hi = psd.f_low_hz - nw["f_c"], psd.f_high_hz - nw["f_c"]
        xs = np.array([f_lo, f_hi])
        if opts["scale"] == "db":
            ys, yu = _to_db(np.array([floor, floor]), peak), "dB"
        else:
            ys, yu = np.array([floor, floor]), "V"
        p.trace(pn, "budget floor per bin", xs, ys, "Hz", yu, kind="model_prediction", group="budget", linestyle="--",
                note="MODEL: expected amplitude per bin sqrt(ENBW E|z|^2 df / B_n) of the flat band [f_lo, f_hi] (a smooth line; a realization is jagged)")
        p.val("budget_floor_per_bin_v", floor, "V", "MODEL", "model_prediction", "expected amplitude-spectrum level per bin of the noise (window ENBW included)")
        bn_t = nw["Bn"] * nw["n"] / nw["fs"]
        p.val("coherent_integration_gain_db", 10.0 * math.log10(bn_t), "dB", "MODEL", "model_prediction", "10 log10(B_n T_obs): the bin-level SNR of a tone exceeds the RF SNR by this factor")
        p.val("noise_band_hz", (float(f_lo), float(f_hi)), "Hz", kind="parameter", note="the declared flat noise band about the reference carrier")
        p.notes.append("A tone can stand tens of dB above the floor of its bin while the RF SNR is below 0 dB (B_n T_obs gain). The spectrum of ONE draw is jagged (each bin power is exponentially "
                       "distributed: its standard deviation equals its mean); the budget floor is the expected value.")
    p.notes.append("The chain is linear and flat: the output spectrum is the port spectrum scaled by the total voltage gain and rotated by the insertion phase; zero padding never improves the resolution.")


# ====================================================================================================== SCOPE 6 - MIXER AND I/Q
def _cfg6(out):
    """The ExtendedMixerConfig and ExtendedMixerResult of a B6 result (the engine objects of ITS OWN configuration: in isolated mode the canonical upstream)."""
    return out.objects["cfg"], out.objects["r5"]


_LEAK_NOTE = "ASSUMED educational leakage (mixer_leakage through ext_mixer); the laboratory coupling, isolation and leakage mechanisms are UNKNOWN"


def _nan_both(z) -> np.ndarray:
    """A complex array with NaN in BOTH parts wherever either part is NaN (a masked instant is undefined for the whole complex sample: never a 0 V point in one channel). Display only."""
    z = np.asarray(z)
    if z.dtype.kind != "c":
        return z
    bad = np.isnan(z.real) | np.isnan(z.imag)
    return np.where(bad, complex(np.nan, np.nan), z) if bad.any() else z


def _leakage_parts(out):
    """C2b: the leakage / feedthrough terms of a B6 result EXACTLY as E5 returns them (ext_mixer.ExtendedMixerResult.leakage_difference_v (real) / leakage_complex_difference_v (I/Q: the
    leakage term after the I/Q imbalance, a z_L + b conj(z_L)), feedthrough_v), or None when the configuration has no leakage path. No physics here: `total` is the display sum of the engine's
    per-path arrays (voltages add; NaN at the masked instants of the engine)."""
    r5 = out.objects["r5"]
    names = tuple(r5.leakage_names)
    if not names:
        return None
    arch = r5.architecture
    key = "leakage_complex_difference_v" if arch == "iq" else "leakage_difference_v"
    per = out.array(key) if key in out.arrays else np.asarray(getattr(r5, key))
    feed_names = tuple(r5.feedthrough_names)
    feed = (out.array("feedthrough_v") if "feedthrough_v" in out.arrays else None) if feed_names else None
    return dict(names=names, per=per, total=np.sum(per, axis=0), key=key, arch=arch, feed_names=feed_names, feed=feed, output=r5.output)


def leakage_derived(state: LabState, out) -> dict:
    """C2b: {name: Derived} of the leakage of a B6 result (empty without leakage): the path names, the peak and the time mean of each path's difference-channel term, the composition residual of
    the difference channel (display arithmetic: signal - targets - sum of the leakage terms, the ext_mixer composition 'voltages add') and the feedthrough statement. Values are copies of / display
    arithmetic on engine arrays."""
    rows = {}
    lp = _leakage_parts(out)
    if lp is None:
        return rows

    def put(name, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        rows[name] = Derived(name, value, unit, status, kind, note)
    m = state.mixer
    put("leakage_paths", lp["names"], "1", "MODEL", "parameter", f"{_LEAK_NOTE}; mechanism {m.leak_mechanism!r}, {m.leak_amplitude_v:.6g} V peak at the mixer RF input, phase {m.leak_phase_rad:.6g} rad, "
        f"delay {m.leak_delay_s:.6g} s")
    for k, nm in enumerate(lp["names"]):
        a = np.asarray(lp["per"][k])
        fin = a[np.isfinite(a)]
        if not fin.size:
            continue
        put(f"leakage.{nm}.peak_v", float(np.max(np.abs(fin))), "V", note="largest |difference-channel term| of this path over the record (I/Q: the magnitude of the complex term after the imbalance)")
        if lp["arch"] == "iq":
            mu = complex(np.mean(fin))
            put(f"leakage.{nm}.mean_iq_v", (mu.real, mu.imag), "V", note="time mean (I, Q) of the term: with zero differential delay the leak is a CONSTANT, a line at 0 Hz and a shift of the I/Q curve that passes "
                                                                         "through the imbalance (it is NOT the configured offset gamma + j kappa and cannot be told from it on a short arc)")
        else:
            put(f"leakage.{nm}.mean_v", float(np.mean(fin)), "V", note="time mean of the term: with zero differential delay the leak is a constant level (a line at 0 Hz)")
    if lp["output"] == "difference":
        sig = out.array("z_signal_v" if lp["arch"] == "iq" else "if_signal_v")
        tgt = np.asarray(out.objects["r5"].targets_difference_v)
        res = np.asarray(sig) - tgt - lp["total"]
        fin = np.abs(res[np.isfinite(res)])
        if fin.size:
            put("leakage_composition_residual_v", float(np.max(fin)), "V", "EVALUATED", "indicator",
                "max |noise-free channel - targets only - sum of the leakage terms| (display arithmetic on the engine arrays; the ext_mixer composition adds voltages): a rounding residual")
    if lp["feed_names"]:
        put("feedthrough_paths", lp["feed_names"], "1", "MODEL", "parameter", f"{_LEAK_NOTE}; source {m.feed_source!r}, voltage ratio {m.feed_voltage_ratio:.6g}, phase {m.feed_phase_rad:.6g} rad")
        put("feedthrough_in_channel", lp["output"] == "total", "1", "EVALUATED", "indicator",
            "the feedthrough is an RF-scale term near f0 injected at the IF port: it is part of the 'total' output only; the difference channel excludes it (L-LEAKAGE-FEED-DIFFERENCE)")
        if lp["output"] == "total" and lp["feed"] is not None:
            for k, nm in enumerate(lp["feed_names"]):
                a = np.asarray(lp["feed"][k])
                fin = a[np.isfinite(a)]
                if fin.size:
                    put(f"feedthrough.{nm}.peak_v", float(np.max(np.abs(fin))), "V", note="largest |feedthrough term| (I branch / real) over the record")
    return rows


def _leakage_traces(p: _Plot, pan, out, t, *, mode: str):
    """C2b: draw the leakage terms of a B6 result on `pan` (mode 'real': one real trace per path; 'iq': I and Q of each path; 'iq_sum' / 'real_sum': the sum of the paths) plus the derived rows.
    Nothing when the configuration has no leakage. The arrays are the engine's (kind deterministic_value, dashed); a feedthrough is drawn only where it is part of the channel (output 'total')."""
    lp = _leakage_parts(out)
    if lp is None:
        return None
    for nm, d in leakage_derived(p.state, out).items():
        p.derived[nm] = d
    p.call("ext_mixer.simulate (E5) with ExtendedMixerConfig.leakage = mixer_leakage.LeakageConfig: leakage_difference_v / leakage_complex_difference_v / feedthrough_v")
    if mode in ("real", "iq"):
        for k, nm in enumerate(lp["names"]):
            a = _nan_both(lp["per"][k]) if mode == "iq" else lp["per"][k]
            if mode == "real":
                p.trace(pan, f"leakage {nm}", t, np.asarray(a, dtype=float), "s", "V", kind="deterministic_value", group="leakage", linestyle="--",
                        note=f"difference-channel term of the leakage path {nm!r} (included in the channel): {_LEAK_NOTE}")
            else:
                p.trace(pan, f"I leakage {nm}", t, np.real(a), "s", "V", kind="deterministic_value", group="leakage", linestyle="--",
                        note=f"I part of the leakage term {nm!r} after the I/Q imbalance (included in I): {_LEAK_NOTE}")
                p.trace(pan, f"Q leakage {nm}", t, np.imag(a), "s", "V", kind="deterministic_value", group="leakage", linestyle="--",
                        note=f"Q part of the leakage term {nm!r} after the I/Q imbalance (included in Q)")
    elif mode == "iq_sum":
        tot = _nan_both(lp["total"])
        p.trace(pan, "I leakage (all paths)", t, np.real(tot), "s", "V", kind="deterministic_value", group="leakage", linestyle="--", note=f"included in I: {_LEAK_NOTE}")
        p.trace(pan, "Q leakage (all paths)", t, np.imag(tot), "s", "V", kind="deterministic_value", group="leakage", linestyle="--", note="included in Q")
    elif mode == "plane":
        tot = _nan_both(lp["total"])
        p.trace(pan, "leakage term (all paths)", t, tot, "s", "V", kind="deterministic_value", group="leakage", plane=True, linestyle="--",
                note=f"the complex leakage term after the I/Q imbalance, included in z (a fixed point for a zero differential delay): {_LEAK_NOTE}")
    else:
        p.trace(pan, "leakage (all paths)", t, np.asarray(lp["total"], dtype=float), "s", "V", kind="deterministic_value", group="leakage", linestyle="--", note=f"included in the real channel: {_LEAK_NOTE}")
    if lp["feed_names"] and lp["output"] == "total" and lp["feed"] is not None and mode in ("real", "iq"):
        for k, nm in enumerate(lp["feed_names"]):
            p.trace(pan, f"feedthrough {nm}", t, np.asarray(lp["feed"][k], dtype=float), "s", "V", kind="physical_real", group="feedthrough", linestyle="-.",
                    note="RF-scale feedthrough term at the IF port (I branch / real), part of the 'total' output only: ASSUMED")
    # C2b-RV-01: 'channel = targets + leakage' holds for the DIFFERENCE channel only; the 'total' output also holds the sum components of the targets and of the leak and the feedthrough
    comp = (("(voltages add: channel = targets + leakage" + (" + offsets" if lp["arch"] == "iq" else "") + ")") if lp["output"] == "difference" else
            ("(voltages add: the difference channel = targets + leakage" + (" + offsets" if lp["arch"] == "iq" else "") + "; the 'total' output drawn here ALSO contains the sum components "
             "of the targets and of the leak and the feedthrough, so channel - targets - leakage is NOT zero: see Components of the total output)"))
    p.notes.append("LEAKAGE: the dashed traces are the leakage terms of ext_mixer (ASSUMED educational values; the laboratory coupling and mechanisms are UNKNOWN). They are already INSIDE the channel "
                   + comp + "; with zero differential delay a leak is a constant, a line at 0 Hz like an offset "
                   "but passed through the I/Q imbalance, and a delayed leak on a ramp is a beat at -S times its differential delay." +
                   (" The feedthrough is not part of the difference channel (L-LEAKAGE-FEED-DIFFERENCE): it is not drawn here." if lp["feed_names"] and lp["output"] != "total" else ""))
    return lp


_IQ_KEYS = ("i_v", "q_v", "i_signal_v", "q_signal_v")


def _iq_arrays(out) -> dict:
    """{key: array} of the I and Q branch voltages of a B6 result (i_v, q_v and, with a seeded realization, i_signal_v, q_signal_v), with NaN in EVERY branch wherever ANY branch is NaN.
    A masked instant (a ramp restart, uncertain or out of domain) is undefined for the complex sample z = I + jQ, so it is a gap in both channels: the engine's complex arrays carry the mask
    as NaN + 0j at those instants (real part NaN, imaginary part an exact 0 V), and drawing that 0 would show a masked instant as a measurement in Q. Unmasked samples are the engine's values
    (the very arrays when nothing is masked); nothing is filled, interpolated or repaired."""
    keys = [k for k in _IQ_KEYS if k in out.arrays]
    arrs = {k: out.array(k) for k in keys}
    bad = np.zeros(np.asarray(arrs["i_v"]).shape, dtype=bool)
    for a in arrs.values():
        bad |= np.isnan(np.asarray(a))
    if not bad.any():
        return arrs
    return {k: _ro(np.where(bad, np.nan, np.asarray(a, dtype=float))) for k, a in arrs.items()}


def _rf_phase_args(cfg, t):
    """(u, phi(u), phi(t - tau_lo)) with u = t - tau_rx: the RF and LO phase arguments of the accepted Stage 5.3 definitions (v_RF(t) = v_out,4(u); v_LO(t) = A_LO cos(phi(t - tau_lo) + theta))."""
    scene = cfg.scene
    T = scene.build_chain().transmitter
    kw = _ec._tx_phase_kwargs(scene)
    u = np.asarray(t, dtype=float) - float(cfg.delays.rx_delay_s)
    return u, np.asarray(T.phase(u, **kw), dtype=float), np.asarray(T.phase(np.asarray(t, dtype=float) - float(cfg.delays.lo_delay_s), **kw), dtype=float)


def s6_rf_lo(state: LabState, results, options=None) -> PlotData:
    """s6.rf_lo. The two inputs of the mixer: the received RF signal at the mixer input (the per-target and coherent phasors of E5, relative to the transmitted phase; kind representation) and
    the LO (A_LO and its phase theta_LO; multiplier model only); the phase of the RF relative to the LO. signal_view 'rf_waveform' (educationally scaled scene only): the real RF-rate
    waveforms v_RF(t) = Re{v(u) e^{j phi(u)}}, u = t - tau_rx, and v_LO(t) = A_LO cos(phi(t - tau_lo) + theta_LO) of the accepted Stage 5.1 / 5.3 definitions."""
    return _run("s6.rf_lo", state, results, options, _rf_lo)


def _rf_lo(p: _Plot, out, opts):
    state = p.state
    cfg, r5 = _cfg6(out)
    mx = cfg.mixer
    has_lo = mx.model == "multiplier"
    view = opts["signal_view"]
    p.view = view
    N = r5.target_rf_phasor_v.shape[0]
    labs, ids = _row_labels(state, N), _ids_of(state, N)
    p.call("ext_mixer.simulate (E5, B6): target_rf_phasor_v / coherent_rf_phasor_v (the RF phasors at the mixer RF input)")
    theta = float(mx.lo_phase_rad)
    if view == "phasor":
        t = out.array("t_dense_s")
        _open_window(p, cfg.scene, t)
        pa = p.panel("RF at the mixer input (receiver output plane)", "RF peak voltage" + ("" if opts["part"] == "abs" else f" ({opts['part']})"))
        for i in range(N):
            p.trace(pa, f"RF {labs[i]}", t, r5.target_rf_phasor_v[i], "s", "V", kind="representation", group=ids[i], transform=opts["part"],
                    note="complex peak phasor relative to phi_TX(t), baseband equivalent (the carrier is not sampled): Re{v e^{j phi_TX}} is the real RF voltage")
        p.trace(pa, "RF coherent sum", t, r5.coherent_rf_phasor_v, "s", "V", kind="representation", group="coherent", transform=opts["part"], linestyle="--", note="Stage 4 coherent output phasor")
        if has_lo:
            pb = p.panel("LO at the mixer input", "LO peak voltage")
            p.trace(pb, "LO amplitude A_LO", t, np.full(t.shape, float(mx.lo_amplitude_v)), "s", "V", kind="parameter", group="lo",
                    note="the LO is the coherent TX copy A_LO cos(phi_TX + theta_LO): its phasor relative to phi_TX is A_LO e^{j theta_LO}, constant")
        else:
            p.val("lo_amplitude_v", "the conversion-gain model has no LO amplitude parameter (the conversion constant is given directly): no LO trace", "1", status="NOT_EVALUATED", kind="indicator")
        pc = p.panel("Phase of the RF relative to the LO (the argument of the mixing product)", "phase")
        p.trace(pc, "arg(RF) - theta_LO (coherent)", t, r5.coherent_rf_phasor_v * np.exp(-1j * theta), "s", "V", kind="representation", group="coherent", transform="phase_rad",
                note="wrapped phase of the coherent RF phasor relative to the LO phase theta_LO: the lag L + Theta + theta_LO of the difference component")
        for i in range(N):
            p.trace(pc, f"arg(RF) - theta_LO {labs[i]}", t, r5.target_rf_phasor_v[i] * np.exp(-1j * theta), "s", "V", kind="representation", group=ids[i], transform="phase_rad")
        p.trace(pc, "hardware phase Delta (delays)", t, r5.hardware_phase_rad, "s", "rad", kind="deterministic_value", group="delays",
                note="Delta = psi_rx - psi_lo of the receiver-path and LO-path delays (zero for zero delays)")
        p.notes.append("RF and LO are drawn as BASEBAND-EQUIVALENT phasors relative to phi_TX(t) (kind representation): in the laboratory-class scene the carrier is far above any sampling rate "
                       "and is never sampled. Real RF-rate waveforms exist only in the educationally scaled scene (signal_view 'rf_waveform').")
        p.notes.append("The mixer is memoryless and changes neither input. The RF and LO amplitudes differ by orders of magnitude and are on separate panels; nothing is normalised.")
    else:
        if state.scale != "scaled_educational":
            raise _Fail("NOT_EVALUATED", "signal_view", "real RF-rate waveforms exist only in the educationally scaled scene: the lab-class carrier is never sampled (E5 formulation)", "lab_chain.formulation_of")
        if not has_lo:
            raise _Fail("NOT_EVALUATED", "mixer.model", "the conversion-gain model has no LO amplitude: the LO waveform A_LO cos(phi + theta_LO) is not defined", "ext_mixer")
        w = cfg.scene.waveform
        fs = opts.get("window_fs_hz") or 16.0 * float(w.f_max)
        n = int(opts["window_n_samples"])
        t0 = opts.get("window_t0_s")
        t0 = float(state.record.t0_s) if t0 is None else float(t0)
        dmax = max(float(cfg.delays.rx_delay_s), float(cfg.delays.lo_delay_s))
        if t0 < dmax:
            raise _Fail("NOT_EVALUATED", "window_t0_s", f"the window starts at {t0:.9g} s, before the path delay {dmax:.9g} s: the generator and the scene are defined for t >= 0 at t - tau (start the window at or after the delay)", "lab_compute_b")
        t = t0 + np.arange(n, dtype=float) / float(fs)
        chain = cfg.scene.build_chain()
        try:
            chain.signal(t, fs=float(fs), strict=True, **_ec._tx_phase_kwargs(cfg.scene))
        except (ValueError, TypeError) as exc:
            raise _Fail("REFUSED", "window_fs_hz", f"{type(exc).__name__}: {exc}", "tx_chain.signal (sampling guard)") from exc
        u, phi_u, phi_lo = _rf_phase_args(cfg, t)
        r4 = _em.build_stage4(cfg.scene, u, cfg.antenna, cfg.chain, cfg.stage4_noise, exclude_uncertain=True)
        rf = np.real(np.asarray(r4.output_voltage_phasor_v) * np.exp(1j * phi_u))
        lo = float(mx.lo_amplitude_v) * np.cos(phi_lo + theta)
        pa = p.panel("RF at the mixer input (real waveform)", "RF voltage")
        p.trace(pa, "v_RF(t)", t, rf, "s", "V", kind="physical_real", group="rf", note="v_RF(t) = Re{v_out,4(u) e^{j phi_TX(u)}}, u = t - tau_rx (Stage 5.1 / 5.3 definition, educationally scaled scene)")
        pb = p.panel("LO at the mixer input (real waveform)", "LO voltage")
        p.trace(pb, "v_LO(t)", t, lo, "s", "V", kind="physical_real", group="lo", note="v_LO(t) = A_LO cos(phi_TX(t - tau_lo) + theta_LO) (Stage 5.1 / 5.3 definition)")
        p.call("ext_mixer.build_stage4 at the RF instants u; transmitter.Transmitter.phase: v_RF = Re{v e^{j phi_TX}}, v_LO = A_LO cos(phi_TX + theta_LO)")
        p.val("window_fs_hz", float(fs), "Hz", kind="parameter")
        p.val("window_duration_s", n / float(fs), "s", kind="parameter")
        p.notes.append("Real RF-rate waveforms of the educationally scaled scene (kind physical_real): the product k_m v_RF v_LO is the unfiltered mixer output (difference + sum) of block B6 with output = 'total'.")
    p.val("lo_phase_rad", theta, "rad", kind="parameter")
    p.val("rx_delay_s", float(cfg.delays.rx_delay_s), "s", kind="parameter")
    p.val("lo_delay_s", float(cfg.delays.lo_delay_s), "s", kind="parameter")
    if has_lo:
        p.val("lo_amplitude_v", float(mx.lo_amplitude_v), "V", kind="parameter")
    coh = np.abs(np.asarray(r5.coherent_rf_phasor_v))
    p.val("rf_peak_max_v", float(np.nanmax(coh)), "V", note="largest |coherent RF phasor| of the record")


def s6_mixer_out(state: LabState, results, options=None) -> PlotData:
    """s6.mixer_out. The unfiltered mixer output of B6 (ext_mixer.simulate): the real difference voltage, or the I and Q branch voltages (noisy channel and, when a seeded realization is
    present, the noise-free signal), the per-target difference components and, where the grid resolves it (output 'total'), the sum and difference components."""
    return _run("s6.mixer_out", state, results, options, _mixer_out)


def _targets_only_note(output: str, difference_text: str, branch: str = "") -> str:
    """C2b-RV-01: note of the 'targets only (no leakage)' trace. The statement 'channel minus the leakage terms' holds only for the DIFFERENCE output; in the 'total' output the drawn channel
    also contains the sum components of the targets and of the leak and the feedthrough, so the trace is the difference component of the targets alone."""
    if output == "difference":
        return difference_text
    pre = f"{branch} part of the " if branch else "the "
    return (pre + "DIFFERENCE component of the targets alone (ext_mixer targets_difference_v); the 'total' output also contains the sum components of the targets and of the leak "
            "and the feedthrough, so it is NOT the channel minus the leakage terms (see Components of the total output)")


def _mixer_out(p: _Plot, out, opts):
    state = p.state
    cfg, r5 = _cfg6(out)
    t = out.array("t_dense_s")
    arch = r5.architecture
    noisy = bool(r5.noise_contributions)
    N = r5.target_rf_phasor_v.shape[0]
    labs, ids = _row_labels(state, N), _ids_of(state, N)
    p.view = arch + ("/noisy" if noisy else "")
    _open_window(p, cfg.scene, t)
    p.call("ext_mixer.simulate (E5: accepted mixer / iq with delays; E4 seeded noise when requested)")
    kd = "realization" if noisy else "deterministic_value"
    if arch == "real":
        pa = p.panel("Mixer output: real IF channel (unfiltered)", "IF voltage across R_IF")
        p.trace(pa, "IF output" + (" (with noise)" if noisy else ""), t, out.array("if_v"), "s", "V", kind=kd, group="out", note="real channel v_IF = k_m v_RF v_LO, difference component (unfiltered)")
        if noisy and opts["show_signal_only"]:
            p.trace(pa, "IF output, signal only", t, out.array("if_signal_v"), "s", "V", kind="deterministic_value", group="signal", linestyle=":", note="noise-free signal")
        if opts["show_targets"]:
            for i in range(N):
                p.trace(pa, f"difference {labs[i]}", t, out.array("target_difference_v")[i], "s", "V", kind="deterministic_value", group=ids[i], linestyle=":", note="difference component of this target alone")
        if _leakage_traces(p, pa, out, t, mode="real") is not None:
            p.trace(pa, "targets only (no leakage)", t, out.objects["r5"].targets_difference_v, "s", "V", kind="deterministic_value", group="targets", linestyle=":",
                    note=_targets_only_note(r5.output, "the difference channel of the targets alone (ext_mixer targets_difference_v): the channel minus the leakage terms"))
        if "difference_component_v" in out.arrays and opts["show_components"]:
            pb = p.panel("Components of the total output", "voltage across R_IF")
            p.trace(pb, "difference component", t, out.array("difference_component_v"), "s", "V", kind="physical_real", group="difference", note="slow component at |f_b|")
            p.trace(pb, "sum component", t, out.array("sum_component_v"), "s", "V", kind="physical_real", group="sum", note="component near f_TX + f_echo (total output minus difference)")
            p.trace(pb, "total", t, out.array("if_v"), "s", "V", kind="physical_real", group="total", note="difference + sum (the complete unfiltered output)")
    else:
        pa = p.panel("Mixer output: I and Q branches (unfiltered)", "branch voltage across R_IF")
        sfx = " (with noise)" if noisy else ""
        iq = _iq_arrays(out)                                                           # a masked instant is a gap in BOTH branches
        p.trace(pa, "I" + sfx, t, iq["i_v"], "s", "V", kind=kd, group="I", note="in-phase branch I + gamma (offset included)")
        p.trace(pa, "Q" + sfx, t, iq["q_v"], "s", "V", kind=kd, group="Q", note="quadrature branch Q + kappa (offset included)")
        if noisy and opts["show_signal_only"]:
            p.trace(pa, "I, signal only", t, iq["i_signal_v"], "s", "V", kind="deterministic_value", group="I", linestyle=":", note="noise-free")
            p.trace(pa, "Q, signal only", t, iq["q_signal_v"], "s", "V", kind="deterministic_value", group="Q", linestyle=":", note="noise-free")
        if opts["show_targets"]:
            for i in range(N):
                p.trace(pa, f"|difference| {labs[i]}", t, out.array("target_complex_difference_v")[i], "s", "V", kind="representation", group=ids[i], transform="abs", linestyle=":",
                        note="magnitude of the complex difference of this target alone (a representation: no single real channel outputs it)")
        if _leakage_traces(p, pa, out, t, mode="iq") is not None:
            tz = _nan_both(out.objects["r5"].targets_difference_v)
            p.trace(pa, "I targets only (no leakage)", t, np.real(tz), "s", "V", kind="deterministic_value", group="targets", linestyle=":",
                    note=_targets_only_note(r5.output, "I of the targets alone with the configured offsets (ext_mixer targets_difference_v): I minus the leakage terms", "I"))
            p.trace(pa, "Q targets only (no leakage)", t, np.imag(tz), "s", "V", kind="deterministic_value", group="targets", linestyle=":",
                    note=_targets_only_note(r5.output, "Q of the targets alone with the configured offsets: Q minus the leakage terms", "Q"))
        if "difference_component_i_v" in out.arrays and opts["show_components"]:
            pb = p.panel("Components of the total output (I branch)", "I voltage across R_IF")
            p.trace(pb, "difference component I", t, out.array("difference_component_i_v"), "s", "V", kind="physical_real", group="difference")
            p.trace(pb, "sum component I", t, out.array("sum_component_i_v"), "s", "V", kind="physical_real", group="sum")
            p.trace(pb, "total I", t, iq["i_v"], "s", "V", kind="physical_real", group="total")
    p.val("voltage_conversion_g", float(out.value("voltage_conversion")), "1", note="g = k_m A_LO / 2 (multiplier) or sqrt(G_c R_IF / R_RF) (conversion gain): difference-term peak / RF peak")
    p.val("sum_to_difference_ratio", float(out.value("sum_to_difference_ratio")), "1")
    rfp = float(np.nanmax(np.abs(np.asarray(r5.coherent_rf_phasor_v))))
    p.val("difference_peak_expected_v", float(out.value("voltage_conversion")) * rfp, "V", kind="deterministic_value",
          note="g x the largest |coherent RF phasor|: the peak of the difference component of a single ideal target (display arithmetic on engine values)")
    if arch == "iq":
        zmax = float(np.nanmax(np.abs(out.array("z_signal_v"))))
        p.val("max_magnitude_v", zmax, "V", note="largest |z| of the noise-free signal")
    td = out.derived["total_output_evaluated"]
    p.val("total_output_evaluated", td.value, "1", td.status, "indicator", td.note)
    if td.status == "NOT_EVALUATED":
        p.notes.append("The sum component is not in the difference-channel formulation: NOT_EVALUATED here; select mixer.output = 'total' on a scene whose grid resolves it (educationally scaled scene). "
                       "Requesting it where the grid cannot resolve it is REFUSED.")
    ech = np.asarray(out.arrays["echo_frequency_hz"])
    p.val("sum_frequency_hz", float(np.nanmedian(ech)) + float(np.nanmedian(out.truth["lo_frequency_hz"])), "Hz", "DERIVED_CONDITIONAL", "ground_truth",
          note="f_TX + f_echo (median): where the sum component oscillates; an annotation from the simulated truth")
    p.notes.append("The output is unfiltered: the IF filter is block B7, nothing is removed here. A DC level depends on the PHASE and can even be zero (cos of the lag).")


def _spec6_items(p, out, opts, cfg, r5, t):
    fs = _grid_rate(p.state, t)
    masked = _policy_for_scene(cfg.scene, opts)
    items = []
    noisy = bool(r5.noise_contributions)
    if r5.architecture == "iq":
        items.append(("z = I + jQ" + (" (with noise)" if noisy else ""), spectrum_of(out.array("z_v"), fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked), "z", "realization" if noisy else "deterministic_value"))
        if noisy:
            items.append(("z, signal only", spectrum_of(out.array("z_signal_v"), fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked), "signal", "deterministic_value"))
    else:
        items.append(("real channel" + (" (with noise)" if noisy else ""), spectrum_of(out.array("if_v"), fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked), "real", "realization" if noisy else "deterministic_value"))
        if noisy:
            items.append(("real channel, signal only", spectrum_of(out.array("if_signal_v"), fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked), "signal", "deterministic_value"))
    return items


def s6_spectra(state: LabState, results, options=None) -> PlotData:
    """s6.spectra. Output spectra of the I/Q channel (two-sided: one line at +f_b) or of the real channel (a symmetric pair at +-|f_b| of half the amplitude) from B6 with the simulated line
    positions (truth) marked, the image line at the ISR of iq.image_ratio (MODEL) and the 0 Hz line; with inputs = True also the equivalent-baseband spectra of the RF and LO inputs on a
    short envelope window (a second figure)."""
    return _run("s6.spectra", state, results, options, _spectra6)


def _spectra6(p: _Plot, out, opts):
    state = p.state
    cfg, r5 = _cfg6(out)
    t = out.array("t_dense_s")
    arch = r5.architecture
    N = r5.target_rf_phasor_v.shape[0]
    labs, ids = _row_labels(state, N), _ids_of(state, N)
    p.view = arch
    items = _spec6_items(p, out, opts, cfg, r5, t)
    p.call("dsp_spectrum.amplitude_spectrum (two-sided) of the B6 channel with dsp_window.make_window")
    pa = p.panel("Mixer output spectra (baseband)", "amplitude" if opts["scale"] == "linear" else "level", xlabel=_spectral_axis_label("Hz"), figure=0)
    peak = _spectrum_traces(p, pa, items, opts, unit="V")
    main = items[0][1]
    beat = np.asarray(out.truth["beat_frequency_hz"])
    tri = _ws._kind_of(cfg.scene.waveform) == "triangle"
    for i in range(N):
        fb = beat[i][np.isfinite(beat[i])]
        if not fb.size:
            continue
        f = float(np.median(fb))
        levels = (f,)
        if tri:                                                  # the up and the down ramp have beats of opposite sign: one line each
            pos, neg = fb[fb > 0.0], fb[fb < 0.0]
            if pos.size >= 0.1 * fb.size and neg.size >= 0.1 * fb.size:
                levels = (float(np.median(neg)), float(np.median(pos)))
        p.val(f"{ids[i]}.beat_frequency_expected_hz", f, "Hz", kind="ground_truth", note="median simulated beat f_b = f_echo - f_TX = -S tau + f_D of this target (truth annotation, NEVER an estimator input)")
        p.val(f"{ids[i]}.beat_lines_hz", tuple(levels), "Hz", kind="ground_truth", note="line position(s) marked: one for a single beat level, two (up / down ramp) for a triangle")
        lines = sorted({v for lv in levels for v in ((lv,) if arch == "iq" else (lv, -lv))})
        for fl in lines:
            ya = np.array([0.0, peak]) if opts["scale"] == "linear" else np.array([-DISPLAY_FLOOR_DB, 0.0])
            p.trace(pa, f"expected line {labs[i]} at {fl:.6g} Hz", np.array([fl, fl]), ya, "Hz", "V" if opts["scale"] == "linear" else "dB", kind="ground_truth",
                    group=ids[i], linestyle=":", note="position of the line predicted by the simulated beat frequency (truth); the amplitude axis of the marker is arbitrary")
    pk = int(np.argmax(main.amplitude))
    p.val("peak_line_hz", float(main.freq_hz[pk]), "Hz", kind="indicator", note="frequency of the largest bin of the plotted spectrum (readout of the figure)")
    p.val("peak_line_amplitude_v", float(main.amplitude[pk]), "V", kind="indicator")
    p.val("resolution_hz", main.resolution_hz, "Hz", note="1 / T_obs of the samples used")
    p.val("grid_spacing_hz", main.grid_spacing_hz, "Hz", note="f_s / n_fft, not a resolution")
    p.val("enbw_bins", main.enbw_bins, "bins")
    dc = int(np.argmin(np.abs(main.freq_hz)))
    wk6 = _ws._kind_of(cfg.scene.waveform)
    p.val("zero_hz_line_amplitude_v", float(main.amplitude[dc]), "V", kind="indicator",
          note="level of the bin at 0 Hz: a genuine zero-beat target and a configured offset both put a line here" +
               ("" if wk6 == "cw" else f"; on a repeated {wk6} ramp the record is a COMB of lines at multiples of 1 / T_rep, so a line at 0 Hz is generally a comb member of the ideal signal, "
                                       "not a DC offset: compare with the configured offset before concluding"))
    if arch == "iq":
        iq_cfg = cfg.iq
        ir = _iq.image_ratio(iq_cfg.gain_error, iq_cfg.phase_error_rad)
        p.val("isr_db_model", float(ir.image_to_signal_ratio_db), "dB", "MODEL", "model_prediction", "image-to-signal ratio of the I/Q imbalance for ONE constant-frequency tone (iq.image_ratio); the image falls at -f_b")
        p.val("image_free", bool(ir.image_free), "1", kind="indicator")
        if N == 1:
            wk = _ws._kind_of(cfg.scene.waveform)
            fb = float(np.median(beat[0][np.isfinite(beat[0])])) if np.any(np.isfinite(beat[0])) else float("nan")
            if wk != "cw":
                p.val("image_to_signal_measured_db", f"{wk}: a repeated ramp makes the output a COMB of lines at multiples of 1 / T_rep, so the level at the mirror frequency of the main line is a comb "
                      "member of the ideal signal, not an image; the two-line ratio of iq.image_ratio is defined for ONE constant-frequency tone (use a CW scene with a constant velocity)",
                      "1", status="NOT_EVALUATED", kind="indicator")
            elif math.isfinite(fb) and abs(fb) > 3.0 * main.resolution_hz:
                def lv(f):
                    m = np.abs(main.freq_hz - f) <= 0.5 * main.resolution_hz
                    return float(np.max(main.amplitude[m])) if np.any(m) else float("nan")
                f_pk = float(main.freq_hz[pk])                       # the line that IS in the figure (the nearest bin of the beat), and its mirror
                if abs(f_pk - fb) <= main.resolution_hz:
                    a, b = lv(f_pk), lv(-f_pk)
                    if a > 0.0 and b > 0.0:
                        p.val("image_to_signal_measured_db", 20.0 * math.log10(b / a), "dB", kind="indicator",
                              note="level at the mirror -f of the main line over the level of the main line at +f, read on the plotted spectrum (single target, constant beat; noise and leakage included)")
                    else:
                        p.val("image_to_signal_measured_db", "no line is resolved at the mirror frequency (the level is zero in the plotted spectrum): the image is below the numerical floor", "1",
                              status="NOT_EVALUATED", kind="indicator")
                else:
                    p.val("image_to_signal_measured_db", f"the largest line of the plotted spectrum (at {f_pk:.6g} Hz) is not the beat line (expected near {fb:.6g} Hz): a DC offset or another line "
                          "dominates, and the mirror of that line is not an image of the beat", "1", status="NOT_EVALUATED", kind="indicator")
        p.val("dc_offset_configured_v", (float(iq_cfg.dc_offset_i_v), float(iq_cfg.dc_offset_q_v)), "V", kind="parameter", note="gamma + j kappa: a 0 Hz line indistinguishable from a zero-beat target")
    if _leakage_parts(out) is not None:                                                # C2b: a leak is part of the plotted channel
        p.notes.append("LEAKAGE is ON (ASSUMED values): a leak with zero differential delay puts a line at 0 Hz (like an offset or a zero-beat target), a delayed leak on a ramp a line near -S x its "
                       "differential delay; its size is in the derived rows of the mixer output (leakage.<name>.peak_v).")
    p.notes.append("Quadrature: one line at +f_b. One real channel: lines at +-|f_b| of HALF the amplitude (a real tone splits into two complex ones), so the sign of the beat cannot be observed.")
    p.notes.append("Offsets: a line at 0 Hz that a genuine zero-beat target also produces; for a phase-modulated CW beat the image of a harmonic falls on the desired line at the opposite harmonic: "
                   "the ISR is not an observable two-line ratio.")
    for nm, s, _, _ in items:
        if s.note:
            p.notes.append(f"{nm}: {s.note}")
    if opts["inputs"]:
        try:
            _inputs_spectra(p, out, opts, cfg, r5)
        except _Fail as f:
            p.reasons.append(Reason(f.status, f.parameter, "input spectra not drawn: " + f.text, f.source))
            p.warn("the equivalent-baseband spectra of the mixer inputs are not drawn: " + f.text)


def _inputs_spectra(p: _Plot, out, opts, cfg, r5):
    """Figure 1: the equivalent-baseband spectra of the RF (coherent phasor x unit TX envelope) and LO (A_LO e^{j theta} unit envelope at t - tau_lo) on a short envelope window."""
    scene = cfg.scene
    wopts = {"window_fs_hz": opts["window_fs_hz"], "window_n_samples": opts["window_n_samples"], "window_t0_s": None}
    t, fs, f_c, n = _window_grid(p.state, scene, wopts)
    u = t - float(cfg.delays.rx_delay_s)
    if float(u[0]) < 0.0:
        raise _Fail("NOT_EVALUATED", "mixer.rx_delay_s", "the receiver-path delay would start the RF window before t = 0")
    r4 = _em.build_stage4(scene, u, cfg.antenna, cfg.chain, cfg.stage4_noise, exclude_uncertain=True)
    ue_u = _tx_unit_envelope(scene, u, f_c, fs)
    rf = np.asarray(r4.output_voltage_phasor_v) * ue_u
    masked = _policy_for_scene(scene, opts)
    items = [("RF input (coherent, envelope)", spectrum_of(rf, fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked), "rf", "representation")]
    if cfg.mixer.model == "multiplier":
        ue_lo = _tx_unit_envelope(scene, t - float(cfg.delays.lo_delay_s), f_c, fs)
        lo = float(cfg.mixer.lo_amplitude_v) * np.exp(1j * float(cfg.mixer.lo_phase_rad)) * ue_lo
        items.append(("LO input (envelope)", spectrum_of(lo, fs, window=opts["window"], n_fft=opts["n_fft"], masked=masked), "lo", "representation"))
    pb = p.panel("Mixer inputs, equivalent baseband (offset from the reference carrier f_c)", "amplitude" if opts["scale"] == "linear" else "level",
                 xlabel=_spectral_axis_label("Hz") + f" (offset from f_c = {f_c:.6g} Hz)", figure=1)
    _spectrum_traces(p, pb, items, opts, unit="V")
    p.call("ext_mixer.build_stage4 at the RF instants of the window; tx_chain.TransmitChain.complex_envelope (E1): RF = v_out,4(u) x unit envelope; LO = A_LO e^{j theta} x unit envelope")
    p.val("inputs_window_fs_hz", float(fs), "Hz", kind="parameter")
    p.val("inputs_resolution_hz", items[0][1].resolution_hz, "Hz")
    p.notes.append("The input spectra are the BASEBAND-EQUIVALENT ones (offset from the reference carrier), kind representation: a swept RF band and a swept LO are two plateaus that the mixer collapses to the "
                   "narrow beat line (dechirping).")


def s6_iq_traces(state: LabState, results, options=None) -> PlotData:
    """s6.iq_traces. I(t) and Q(t) (and the noise-free ones when a seeded realization is present) of B6; a real channel has I only. The sign of the beat is read from which of the two peaks first."""
    return _run("s6.iq_traces", state, results, options, _iq_traces)


def _iq_traces(p: _Plot, out, opts):
    cfg, r5 = _cfg6(out)
    t = out.array("t_dense_s")
    noisy = bool(r5.noise_contributions)
    kd = "realization" if noisy else "deterministic_value"
    sfx = " (with noise)" if noisy else ""
    p.view = r5.architecture
    _open_window(p, cfg.scene, t)
    p.call("ext_mixer.simulate (E5): i_v, q_v of the accepted I/Q mixer; I = Re z, Q = Im z")
    pan = p.panel("I and Q (same scale)" if r5.architecture == "iq" else "Real channel (= I)", "voltage across R_IF")
    if r5.architecture == "iq":
        iq_a = _iq_arrays(out)                                                         # a masked instant is a gap in BOTH channels (never a 0 V measurement in Q)
        p.trace(pan, "I" + sfx, t, iq_a["i_v"], "s", "V", kind=kd, group="I", note="in-phase channel (Re z), configured offset gamma included")
        p.trace(pan, "Q" + sfx, t, iq_a["q_v"], "s", "V", kind=kd, group="Q", note="quadrature channel (Im z), configured offset kappa included")
        if noisy and opts["show_signal_only"]:
            p.trace(pan, "I, signal only", t, iq_a["i_signal_v"], "s", "V", kind="deterministic_value", group="I", linestyle=":")
            p.trace(pan, "Q, signal only", t, iq_a["q_signal_v"], "s", "V", kind="deterministic_value", group="Q", linestyle=":")
        _leakage_traces(p, pan, out, t, mode="iq_sum")                                  # C2b: the leakage part of I and Q (nothing without leakage)
        z0 = np.abs(out.array("z_signal_v"))
        p.val("amplitude_max_v", float(np.nanmax(z0)), "V", note="largest |z| of the noise-free signal: the common amplitude |z0| = g V of I and Q for one ideal target")
        beat = np.asarray(out.truth["beat_frequency_hz"])
        for i in range(beat.shape[0]):
            fb = beat[i][np.isfinite(beat[i])]
            if fb.size:
                p.val(f"beat_{i}_hz", float(np.median(fb)), "Hz", kind="ground_truth", note="simulated beat (truth annotation): Q peaks AFTER I for f_b > 0 and BEFORE I for f_b < 0")
        iq = cfg.iq
        p.val("iq_gain_error", float(iq.gain_error), "1", kind="parameter")
        p.val("iq_phase_error_rad", float(iq.phase_error_rad), "rad", kind="parameter")
        p.val("dc_offset_i_v", float(iq.dc_offset_i_v), "V", kind="parameter")
        p.val("dc_offset_q_v", float(iq.dc_offset_q_v), "V", kind="parameter")
    else:
        p.trace(pan, "I (real channel)" + sfx, t, out.array("if_v"), "s", "V", kind=kd, group="I", note="the real channel equals I = Re z (no Q exists)")
        if noisy and opts["show_signal_only"]:
            p.trace(pan, "I, signal only", t, out.array("if_signal_v"), "s", "V", kind="deterministic_value", group="I", linestyle=":")
        _leakage_traces(p, pan, out, t, mode="real_sum")                                # C2b: the leakage part of the real channel (nothing without leakage)
        p.val("q_channel", "no Q channel in the real architecture: the sign of the beat cannot be observed", "1", status="NOT_EVALUATED", kind="indicator")
    if noisy:
        p.val("noise_seed", int(r5.noise_seed), "1", kind="parameter")
        p.val("noise_mode", r5.noise_mode, "1", kind="parameter")
        if r5.noise_sample_variance_v2 is not None:
            p.val("noise_sample_variance_v2", tuple(float(v) for v in np.atleast_1d(r5.noise_sample_variance_v2)), "V^2", "EVALUATED", "estimate", "sample variance of THIS draw per branch")
        if r5.noise_expected_difference_variance_v2 is not None:
            p.val("noise_expected_variance_v2", tuple(float(v) for v in np.atleast_1d(r5.noise_expected_difference_variance_v2)), "V^2", "MODEL", "model_prediction", "Stage 5.5 expected variance per branch (budget)")
    p.notes.append("At an unlucky static phase one channel sits near its null and shows no wiggle while the other shows it fully: the reason for using both. Equal amplitudes of I and Q are a property of ideal quadrature.")


def s6_iq_overlay(state: LabState, results, options=None) -> PlotData:
    """s6.iq_overlay. Magnitude and phase of the complex channel (I and Q are drawn once, in s6.iq_traces, not repeated here): |z| = sqrt(I^2 + Q^2) and the WRAPPED phase arg z (np.angle, never unwrapped) of the complex channel z = I + jQ, taken from the arrays of the accepted I/Q
    mixer (B6 magnitude_v / phase_rad). A real channel has no |z| / arg z (they need Q): the real channel is drawn as the only panel with a NOT_EVALUATED statement."""
    return _run("s6.iq_overlay", state, results, options, _iq_overlay)


def _iq_overlay(p: _Plot, out, opts):
    cfg, r5 = _cfg6(out)
    t = out.array("t_dense_s")
    noisy = bool(r5.noise_contributions)
    kd = "realization" if noisy else "deterministic_value"
    p.view = r5.architecture
    _open_window(p, cfg.scene, t)
    p.call("ext_mixer.simulate (E5): i_v, q_v, magnitude_v = |z|, phase_rad = np.angle(z) (wrapped)")
    if r5.architecture == "real":
        pan = p.panel("Real channel (= I)", "voltage")
        p.trace(pan, "I (real channel)", t, out.array("if_v"), "s", "V", kind=kd, group="I", note="only I exists")
        p.val("magnitude_phase", "|z| and arg z need the quadrature channel: the real architecture has none", "1", status="NOT_EVALUATED", kind="indicator")
        return
    pb = p.panel("Magnitude |z|", "|z|")                                               # I and Q themselves are NOT redrawn here: s6.iq_traces holds them (ped-fc-F15)
    p.trace(pb, "|z|", t, out.array("magnitude_v"), "s", "V", kind=kd, group="mag", note="|I + jQ| from the computed arrays, never from a model of them")
    pc = p.panel("Phase arg z (wrapped to (-pi, pi])", "phase")
    p.trace(pc, "arg z (wrapped)", t, out.array("phase_rad"), "s", "rad", kind=kd, group="phase", note="np.angle of the complex channel: the 2 pi jumps are display wraps, not events; NEVER unwrapped here")
    mag = out.array("magnitude_v")
    fin = mag[np.isfinite(mag)]
    p.val("magnitude_mean_v", float(np.mean(fin)), "V")
    p.val("magnitude_ripple_ratio", float((np.max(fin) - np.min(fin)) / (np.max(fin) + np.min(fin))) if fin.size and np.max(fin) + np.min(fin) > 0.0 else float("nan"), "1", kind="indicator",
          note="(max - min) / (max + min) of |z|: 0 for an ideal single target, a ripple at 2 |f_b| for an I/Q imbalance, a beat for several targets")
    p.notes.append("Wrapped phase shows jumps; unwrapping needs less than pi per sample (|f_b| < f_s/2 for a constant beat; |v|max T_slow < lambda/4 for a vibration). Near a tiny magnitude the phase is undefined.")


def s6_iq_plane(state: LabState, results, options=None) -> PlotData:
    """s6.iq_plane. Q against I (EQUAL axis scales) of the computed channels of B6: no fit and no correction. A real channel is drawn on the I axis (Q does not exist, stated)."""
    return _run("s6.iq_plane", state, results, options, _iq_plane)


PLANE_OPEN_CYCLES = 5.0           # the I/Q plane opens on about this many beat cycles: more turns are drawn as a ring of chords (a display choice, not physics)


def _plane_window(p: _Plot, t, out):
    """VAL fix ped-VAL-06: narrow the OPENING window of the I/Q plane (when it was declared) to about PLANE_OPEN_CYCLES turns of the curve, from the median |f_b| of the scene (the truth annotation
    of the figure, used only to choose the window: it feeds no estimator). The arrays stay FULL (Reset shows the whole record); no window is declared when it would hold too few samples."""
    win = p.windows.get(0)
    if win is None:
        return
    beat = np.asarray(out.truth["beat_frequency_hz"], dtype=float)
    fb = np.abs(beat[np.isfinite(beat)])
    fb = fb[fb > 0.0]
    if fb.size == 0:
        return
    tt = np.asarray(t, dtype=float)
    x1 = win[0] + PLANE_OPEN_CYCLES / float(np.median(fb))
    if x1 < win[1] and int(np.searchsorted(tt, x1)) >= MIN_OPEN_SAMPLES:
        p.window(0, win[0], x1)
        p.val("opening_window_s", (win[0], x1), "s", kind="parameter",
              note=f"the x window the plane opens with: about {PLANE_OPEN_CYCLES:g} beat cycles (median |f_b| = {float(np.median(fb)):.6g} Hz); more turns are drawn as a ring of chords between samples; the Reset button shows the whole record")


def _iq_plane(p: _Plot, out, opts):
    cfg, r5 = _cfg6(out)
    t = out.array("t_dense_s")
    noisy = bool(r5.noise_contributions)
    kd = "realization" if noisy else "deterministic_value"
    p.view = r5.architecture
    _open_window(p, cfg.scene, t)
    p.call("ext_mixer.simulate (E5): z = I + jQ of the accepted I/Q mixer")
    if r5.architecture == "iq":
        _plane_window(p, t, out)
        z = out.array("z_v")
        pan = p.panel("Q against I (equal scales)", "Q", xlabel="I", kind="plane")
        p.trace(pan, "z = I + jQ" + (" (with noise)" if noisy else ""), t, z, "s", "V", kind=kd, group="z", plane=True, note="time is the parameter along the curve; masked instants are gaps")
        if noisy and opts["show_signal_only"]:
            p.trace(pan, "z, signal only", t, out.array("z_signal_v"), "s", "V", kind="deterministic_value", group="signal", plane=True, linestyle=":")
        zf = z[np.isfinite(z)]
        span = max(float(np.ptp(zf.real)), float(np.ptp(zf.imag)), 1.0e-12) if zf.size else 1.0e-12
        rm = 0.03 * max(span, 0.0)
        fin = np.flatnonzero(np.isfinite(z))
        w0, w1 = p.windows.get(0, (float(t[0]), float(t[-1])))                # the markers span the OPENING window (their x is only the parameter that selects the visible samples)
        def on_time_axis(poly):
            k, pts = poly
            return w0 + (w1 - w0) * k / max(k.size - 1, 1), pts
        if fin.size:
            p.trace(pan, "start", *on_time_axis(_marker_poly(complex(z[fin[0]]), rm, "circle")), "s", "V", kind="indicator", group="start", plane=True,
                    note="a circle of DISPLAY size at the first valid sample: the time order of the curve")
        iq = cfg.iq
        p.trace(pan, "configured offset (gamma, kappa)", *on_time_axis(_marker_poly(complex(iq.dc_offset_i_v, iq.dc_offset_q_v), rm, "cross")), "s", "V", kind="parameter", group="offset",
                plane=True, note="the DC offsets of the configuration (a cross of DISPLAY size; a short arc cannot identify them from the plot)")
        _leakage_traces(p, pan, out, t, mode="plane")                                   # C2b: the leakage term in the plane (nothing without leakage)
        zz = z[np.isfinite(z)]
        if zz.size > 2:
            cross = float(np.sum(np.imag(np.conj(zz[:-1]) * zz[1:])))
            p.val("rotation_sense_plotted", "counter-clockwise" if cross > 0 else ("clockwise" if cross < 0 else "none"), "1", kind="indicator",
                  note="sign of the sum of Im(conj(z_k) z_{k+1}) over the plotted samples (a readout of the figure; ccw for f_b > 0, cw for f_b < 0)")
        beat = np.asarray(out.truth["beat_frequency_hz"])
        for i in range(beat.shape[0]):
            fb = beat[i][np.isfinite(beat[i])]
            if fb.size:
                p.val(f"beat_{i}_hz", float(np.median(fb)), "Hz", kind="ground_truth", note="simulated beat (truth annotation): counter-clockwise for f_b > 0, clockwise for f_b < 0")
                if float(np.median(np.abs(fb))) > 0.0:                                 # how well the record samples one turn of the curve: fewer than ~10 samples per turn draw a polygon, not a circle
                    p.val(f"samples_per_beat_cycle_{i}", _grid_rate(p.state, t) / float(np.median(np.abs(fb))), "1", kind="indicator",
                          note="record sampling rate of the plotted grid divided by |f_b| (truth annotation): the number of samples per turn of the curve; the plane joins the samples by straight lines, so a "
                               "turn drawn from fewer than about 10 samples is a polygon through them, not a measured circle (the Nyquist limit is 2)")
        p.val("radius_max_v", float(np.nanmax(np.abs(z))), "V")
        p.val("centre_identifiable", "NOT_EVALUATED: a short arc cannot fix the centre; offsets, gain error and phase error are NOT identifiable from it", "1", status="NOT_EVALUATED", kind="indicator")
    else:
        x = out.array("if_v")
        pan = p.panel("Real channel on the I axis (Q does not exist)", "Q", xlabel="I", kind="plane")
        p.trace(pan, "I (real channel), Q = 0", t, x.astype(complex), "s", "V", kind=kd, group="z", plane=True, note="the real architecture has no Q: the point only moves along the I axis")
        p.val("q_channel", "no Q channel in the real architecture", "1", status="NOT_EVALUATED", kind="indicator")
    p.notes.append("The plot forces EQUAL scales: unequal scales would turn a circle into an ellipse and fake an imbalance. Circle fitting and correction belong to the processing scopes.")


# ====================================================================================================== physical versus baseband-equivalent representations (scope 6)
def physical_vs_equivalent(state: LabState, results) -> dict:
    """{name: Derived}: which representations of scope 6 are PHYSICALLY modelled (accepted blocks) and which are baseband equivalents; the status vocabulary of the project. Values are statements
    (str); the status says whether the item exists in this configuration (EVALUATED / MODEL / NOT_EVALUATED / REFUSED)."""
    out = _blocks_of(results).get("B6")
    arch = state.mixer.architecture
    scaled = state.scale == "scaled_educational"
    rows = {}

    def put(name, value, status, note, kind="indicator"):
        rows[name] = Derived(name, value, "1", status, kind, note)
    put("rf_input", "baseband-equivalent phasor relative to phi_TX(t) (representation)" + ("; real RF-rate waveform available (scaled scene)" if scaled else "; the real RF waveform is NOT sampled (lab-class scene)"), "EVALUATED",
        "v_RF(t) = Re{v e^{j phi_TX}}: the phasor is the engine's definition of the signal at the mixer input", "representation")
    put("lo", ("baseband-equivalent phasor A_LO e^{j theta_LO} relative to phi_TX(t) (representation)" if state.mixer.model == "multiplier" else "no LO amplitude in the conversion-gain model"),
        "EVALUATED" if state.mixer.model == "multiplier" else "NOT_EVALUATED", "v_LO(t) = A_LO cos(phi_TX(t - tau_lo) + theta_LO)", "representation")
    put("difference_component", "physically modelled: real voltage across R_IF of the accepted Stage 5 mixer through E5", "EVALUATED", "the slow component at |f_b|; unfiltered", "indicator")
    sum_ok = out is not None and out.status == "EVALUATED" and "total_output_evaluated" in out.derived and out.derived["total_output_evaluated"].status == "EVALUATED"
    put("sum_component", "physically modelled where the grid resolves it (output 'total', educationally scaled scene); never sampled in the lab-class scene",
        "EVALUATED" if sum_ok else "NOT_EVALUATED", "component near f_TX + f_echo: needs RF-rate sampling", "indicator")
    put("complex_z", "I + jQ is a REPRESENTATION: no single real channel outputs it" if arch == "iq" else "no complex channel in the real architecture", "EVALUATED" if arch == "iq" else "NOT_EVALUATED",
        "two real branch voltages of the accepted I/Q mixer, combined for display", "representation")
    put("iq_imbalance_and_offsets", "gain error, phase error and DC offsets of the accepted I/Q mixer (iq.IQConfig)" if arch == "iq" else "not applicable to the real architecture",
        "MODEL" if arch == "iq" else "NOT_EVALUATED", "ISR of one tone from iq.image_ratio (linear model)")
    m = state.mixer
    if m.leakage_enabled:                                         # C2b: the C1 leakage fields reach ext_mixer.ExtendedMixerConfig.leakage (lab_chain.build_leakage)
        feed = (f"; feedthrough {m.feed_source!r} (part of the 'total' output only, excluded from the difference channel)" if m.feedthrough_enabled else "; no feedthrough path")
        put("leakage_feedthrough", f"physically modelled terms of the accepted 5.4 mixing (mixer_leakage through ext_mixer): ONE leakage path {m.leak_mechanism!r} at the mixer RF input" + feed +
            "; drawn in s6.mixer_out, s6.iq_traces and s6.iq_plane", "MODEL", f"{_LEAK_NOTE} (L-LEAKAGE-ASSUMED)")
    else:
        put("leakage_feedthrough", "a laboratory control that is OFF in this configuration (mixer.leakage_enabled False): no leakage or feedthrough term is added (the engine default), nothing drawn",
            "NOT_EVALUATED", "switch mixer.leakage_enabled on to add ONE ASSUMED leakage path (and optionally one feedthrough) through ext_mixer.ExtendedMixerConfig.leakage")
    put("lo_phase_noise", "not modelled (E4 covers thermal receiver noise only)", "NOT_EVALUATED", "no phase noise, no 1/f noise")
    nm = state.mixer.noise_mode
    put("noise", "off: no realization" if nm == "off" else f"one seeded realization ({nm}), kind realization", "EVALUATED" if nm != "off" else "NOT_EVALUATED", "a realization is not a bound; budget numbers are MODEL")
    return rows


# ====================================================================================================== dispatch
_FUNCS = MappingProxyType({
    "s4.geometry": s4_geometry, "s4.signals": s4_signals, "s4.inst_freq": s4_inst_freq, "s4.spectra": s4_spectra, "s4.position": s4_position, "s4.velocity_doppler": s4_velocity_doppler,
    "s5.echoes_sum": s5_echoes_sum, "s5.before_after": s5_before_after, "s5.spectra": s5_spectra,
    "s6.rf_lo": s6_rf_lo, "s6.mixer_out": s6_mixer_out, "s6.spectra": s6_spectra, "s6.iq_traces": s6_iq_traces, "s6.iq_overlay": s6_iq_overlay, "s6.iq_plane": s6_iq_plane})


def plot_data(plot_id: str, state: LabState, results, options=None) -> PlotData:
    """The PlotData of one plot of scopes 4-6 (`plot_id` in PLOT_IDS). `results`: a lab_chain.ChainRun (or {block: BlockOut}). Never raises for an engine reason: the PlotData says
    REFUSED / NOT_EVALUATED / NEEDS_RUN / NOT_COMPUTED / STALE with the engine's named parameter; an invalid OPTION is a LabRefusal('options.<name>')."""
    f = _FUNCS.get(plot_id)
    if f is None:
        raise LabRefusal("plot_id", f"unknown plot id {plot_id!r} (known: {sorted(_FUNCS)})")
    if not isinstance(state, LabState):
        raise LabRefusal("state", "must be a LabState")
    return f(state, results, options)


def all_plot_data(block: str, state: LabState, results, options=None) -> dict:
    """{plot_id: PlotData} of the plots of a scope ('B4' | 'B5' | 'B6'); `options`: {plot_id: options} (missing plots use the defaults)."""
    if block not in PLOT_IDS:
        raise LabRefusal("block", f"must be one of {tuple(PLOT_IDS)}, got {block!r}")
    options = options or {}
    for k in options:
        if k not in PLOT_IDS[block]:
            raise LabRefusal(f"options.{k}", f"not a plot of {block}")
    return {pid: plot_data(pid, state, results, options.get(pid)) for pid in PLOT_IDS[block]}


# ====================================================================================================== derived quantities of each scope
def _fresh(state, results, block):
    """(BlockOut or None, raw): the block result when it is EVALUATED and CURRENT for `state` (its hash is the state's); an obsolete or missing result gives None."""
    out = _blocks_of(results).get(block)
    if out is None or out.status != "EVALUATED" or out.state_hash != _block_hash(state, block):
        return None, out
    return out, out


def _merge(rows: dict, extra) -> None:
    for k, v in extra.items():
        rows.setdefault(k, v)


def derived_quantities_s4(state: LabState, results) -> dict:
    """{name: lab_chain.Derived} of scope 4: the B4 quantities (peak speed, first-order peak Doppler, mechanical frequency, excursion, effective cross section ...), the geometry of the lab
    state (ranges, angles, pattern factors, delays) and the oscillation figures of motion_target.LaboratoryOscillationCase (MODEL where first order), plus the block status."""
    rows = {}
    out, raw = _fresh(state, results, "B4")
    rows["block_status"] = Derived("block_status", "NOT_COMPUTED" if raw is None else raw.status, "1", "EVALUATED" if out is not None else "NOT_EVALUATED", "indicator",
                                   "status of block B4 (targets)")
    if out is not None:
        _merge(rows, dict(out.derived))
    g = s4_geometry(state, None)
    if g.evaluated:
        _merge(rows, dict(g.derived))
    if state.targets.enabled:
        for tid, f in TB.oscillation_figures(_scene_state(state)).items():
            for nm, (v, u) in f.items():
                st = "MODEL" if nm == "peak_doppler_hz" else ("DERIVED_CONDITIONAL" if nm == "max_slow_time_period_s" else "EVALUATED")
                rows.setdefault(f"{tid}.{nm}", Derived(f"{tid}.{nm}", float(v), u, st, "model_prediction" if st != "EVALUATED" else "deterministic_value",
                                                        "motion_target.LaboratoryOscillationCase (display of the engine's closed forms)"))
    return rows


def derived_quantities_s5(state: LabState, results) -> dict:
    """{name: lab_chain.Derived} of scope 5: the B5 receive-chain and noise-budget quantities (total gain and phase, noise temperature, figure, bandwidth, noise power, rms, RF SNR median ...)."""
    rows = {}
    out, raw = _fresh(state, results, "B5")
    rows["block_status"] = Derived("block_status", "NOT_COMPUTED" if raw is None else raw.status, "1", "EVALUATED" if out is not None else "NOT_EVALUATED", "indicator", "status of block B5 (receiver)")
    if out is None:
        return rows
    _merge(rows, dict(out.derived))
    # C2b: ONE polarization factor reaches the engine (lab_chain.effective_plf): the scalar rx.pol_factor ('scalar') or the PLF derived by polarization.monostatic_link ('states', pol_factor inactive)
    pm = state.rx.polarization_model
    rows.setdefault("polarization_model", Derived("polarization_model", pm, "1", "MODEL" if pm == "states" else "EVALUATED", "parameter",
                                                  "'scalar': the input rx.pol_factor; 'states': DERIVED from the transmit / receive polarization states and an odd-bounce (identity) target"))
    rows.setdefault("plf_effective", Derived("plf_effective", float(C.effective_plf(state)), "1", "MODEL" if pm == "states" else "EVALUATED", "model_prediction" if pm == "states" else "parameter",
                                             "the polarization loss factor fed to antenna_pattern.effective_target_reflection (never both models: no double counting)"))
    for nm in ("snr_rf_coherent_db", "snr_rf_target_db"):
        if nm in out.arrays:
            a = out.array(nm)
            fin = a[np.isfinite(a)]
            if fin.size:
                rows[nm + "_median"] = Derived(nm + "_median", float(np.median(fin)), "dB", "MODEL", "model_prediction", "median over the record of the Stage 4 RF SNR (a ratio of expected powers)")
    rows["noise_realization"] = Derived("noise_realization", "chosen in the mixer block (mixer.noise_mode, mixer.noise_seed); the clean / noisy comparison of s5.before_after draws ONE seeded E4 draw "
                                        "of this budget on a short window (CW only)", "1", "MODEL", "indicator", "a budget is an expected value; a realization is one draw")
    return rows


def derived_quantities_s6(state: LabState, results) -> dict:
    """{name: lab_chain.Derived} of scope 6: the B6 quantities (conversion constant, delays, noise status, total-output status), the image-to-signal ratio of the I/Q imbalance (iq.image_ratio,
    MODEL) and the physical-versus-equivalent table of the representations."""
    rows = {}
    out, raw = _fresh(state, results, "B6")
    rows["block_status"] = Derived("block_status", "NOT_COMPUTED" if raw is None else raw.status, "1", "EVALUATED" if out is not None else "NOT_EVALUATED", "indicator", "status of block B6 (mixer + I/Q)")
    if out is not None:
        _merge(rows, dict(out.derived))
        cfg, r5 = _cfg6(out)
        if r5.architecture == "iq":
            ir = _iq.image_ratio(cfg.iq.gain_error, cfg.iq.phase_error_rad)
            rows["isr_db_model"] = Derived("isr_db_model", float(ir.image_to_signal_ratio_db), "dB", "MODEL", "model_prediction", "iq.image_ratio of the configured imbalance (one constant tone)")
            rows["irr_db_model"] = Derived("irr_db_model", float(ir.image_rejection_ratio_db), "dB", "MODEL", "model_prediction", "image rejection ratio")
    elif state.mixer.architecture == "iq":
        ir = TB.image_rejection(state)
        rows["isr_db_model"] = Derived("isr_db_model", float(ir["isr_db"]), "dB", "MODEL", "model_prediction", "iq.image_ratio of the configured imbalance (one constant tone)")
    if out is not None:
        _merge(rows, leakage_derived(state, out))                                     # C2b: the leakage rows (none without leakage)
    _merge(rows, physical_vs_equivalent(state, results))
    return rows


def derived_quantities(block: str, state: LabState, results) -> dict:
    f = {"B4": derived_quantities_s4, "B5": derived_quantities_s5, "B6": derived_quantities_s6}.get(block)
    if f is None:
        raise LabRefusal("block", f"must be one of {BLOCKS_B}, got {block!r}")
    return f(state, results)


# ====================================================================================================== controls (ControlSpec registry of each scope)
_TARGET_FIELDS = ("enabled", "name", "motion", "range_m", "velocity_mps", "osc_amplitude_m", "osc_frequency_hz", "osc_phase_rad", "reflection_mag", "reflection_phase_rad", "rcs_m2",
                  "azimuth_deg", "elevation_deg")
_S4_STYLE = MappingProxyType({                       # the rails of range_m, velocity_mps, osc_amplitude_m and osc_frequency_hz depend on the scene scale: S4_RAILS (C2b)
    "osc_amplitude_m": dict(display_unit="mm", scale=1.0e-3),
    "osc_phase_rad": dict(slider=(-6.283185307179586, 6.283185307179586, 0.01)), "reflection_mag": dict(slider=(0.0, 1.0, 0.01)),
    "reflection_phase_rad": dict(slider=(-6.283185307179586, 6.283185307179586, 0.01)), "rcs_m2": dict(slider=(0.0, 20.0, 0.1)),
    "azimuth_deg": dict(slider=(-90.0, 90.0, 0.5)), "elevation_deg": dict(slider=(-90.0, 90.0, 0.5))})
# C2b: SCALE-AWARE rails (min, max, step) in the DISPLAY units of the scope-4 widgets (m, m/s, mm, Hz) of the four fields whose natural size depends on the scene scale. Every value of every
# preset of a scale (lab_core.preset_names(), the reference presets included, and the default scene) lies INSIDE its scale's rail: the lab_ui widening fallback ('the range widens, never
# clamps') is a safety net, never the way a preset is reached (tests/test_lab_c2b_rails.py). The rails are DISPLAY choices (a slider range), not physics; the field's own legal domain is
# lab_core's and is unchanged. Derivation of each rail (all values of the scale's default scene; lambda_min = c / f_max, f_rep = 1 / T_rep):
#   osc_amplitude_m   lab 0 ... 20 mm (pre-C2b rail): peak phase excursion 4 pi x / lambda_min = 2.2 rad at the end (lambda_min = 113 mm). scaled 0 ... 40 mm (lambda_min = 200 mm):
#                     2.5 rad at the end, the same order of phase excursion as the lab rail, rounded up so the scaled default 30 mm (and its 3 mm preset) is inside; step 0.2 mm (3 and 30 mm on
#                     the grid). The lab 0 ... 20 mm rail could not hold the scaled default 30 mm (audit gap).
#   osc_frequency_hz  lab 0 ... 5 Hz = f_rep / 10 (f_rep = 50 Hz). scaled 0 ... 10 Hz: f_rep / 10 = 8.2 Hz (f_rep = 81.6 Hz) rounded up. Step 0.01 Hz in both: the researcher's 0.2 Hz case is
#                     20 steps from 0, reachable exactly; the scaled 2 Hz example is 200 steps. The left end 0 is kept (lab_app.repair_rail moves it to the first legal step, as before).
#   range_m           0 ... 10 m in both scales: it holds every preset of both (largest 3.94 m) and is the rail the browser tests click (test_lab_view_b_browser: 50 % = 5 m).
#   velocity_mps      -5 ... 5 m/s in both scales: it holds every preset (largest 0.2 m/s); a narrower scale-specific rail would gain nothing.
S4_RAILS = MappingProxyType({
    "lab_class_example": MappingProxyType({"range_m": (0.0, 10.0, 0.01), "velocity_mps": (-5.0, 5.0, 0.01), "osc_amplitude_m": (0.0, 20.0, 0.1), "osc_frequency_hz": (0.0, 5.0, 0.01)}),
    "scaled_educational": MappingProxyType({"range_m": (0.0, 10.0, 0.01), "velocity_mps": (-5.0, 5.0, 0.01), "osc_amplitude_m": (0.0, 40.0, 0.2), "osc_frequency_hz": (0.0, 10.0, 0.01)}),
})


def s4_rail(field: str, scale: str):
    """(min, max, step) of the scope-4 slider of target field `field` in the scene scale `scale` (display units: m, m/s, mm, Hz, rad, deg, 1, m^2), or None for a field without a slider."""
    if scale not in S4_RAILS:
        raise LabRefusal("scale", f"must be one of {tuple(S4_RAILS)}, got {scale!r}")
    if field in S4_RAILS[scale]:
        return S4_RAILS[scale][field]
    st = _S4_STYLE.get(field)
    return None if st is None else st.get("slider")


_S5_PATHS = ("rx.gain_dbi", "rx.f_ref_hz", "rx.law", "rx.aperture_size_m", "rx.lna_gain_db", "rx.cable_loss_db", "rx.phase_stage_rad", "rx.matching_r_out_ohm", "rx.reference_impedance_ohm",
             "rx.noise_enabled", "rx.noise_bandwidth_hz", "rx.antenna_temperature_k", "rx.lna_noise_figure_db", "rx.pattern", "rx.pattern_width_m", "rx.pattern_height_m", "rx.pattern_diameter_m",
             "rx.pol_factor", "mixer.noise_seed",
             # C2b: the C1 polarization link (rx.pol_factor is the 'scalar' model and is INACTIVE under 'states': one authoritative PLF, never both)
             "rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg", "rx.pol_rx_state", "rx.pol_rx_angle_deg")
# C2b: the receive boresight (C1 fields) is exposed only once lab_core.BORESIGHT_ROTATION_RELEASED is set by its owner: until then any rotation is REFUSED by validation
# (L-BORESIGHT-ROTATION-PENDING), so a widget could only produce refusals (build_lab/C1/DECISIONS_PENDING.md). The lab_text_b direction rows are rotation-aware since C2b.
_S5_BORESIGHT_PATHS = ("rx.boresight_azimuth_deg", "rx.boresight_elevation_deg")
_S6_PATHS = ("mixer.architecture", "mixer.model", "mixer.k_m_per_v", "mixer.lo_amplitude_v", "mixer.conversion_gain_db", "mixer.sum_to_difference_ratio", "mixer.if_impedance_ohm",
             "mixer.lo_phase_rad", "mixer.iq_gain_error", "mixer.iq_phase_error_rad", "mixer.iq_dc_offset_i_v", "mixer.iq_dc_offset_q_v", "mixer.output", "mixer.rx_delay_s", "mixer.lo_delay_s",
             "mixer.noise_mode", "mixer.noise_seed", "mixer.noise_additive_density_v2_hz", "mixer.noise_additive_band_hz", "mixer.noise_stage4_budget",
             # C2b: the C1 mixer leakage (ONE mixer_leakage.LeakagePath named 'leak', optionally ONE FeedthroughPath named 'feed'; ASSUMED educational values, laboratory coupling UNKNOWN).
             # Plain number fields (FloatText): no slider rail is declared for them (the leakage values span decades and are ASSUMED; a rail would suggest a typical value).
             "mixer.leakage_enabled", "mixer.leak_mechanism", "mixer.leak_amplitude_v", "mixer.leak_phase_rad", "mixer.leak_delay_s", "mixer.leak_lo_port",
             "mixer.feedthrough_enabled", "mixer.feed_source", "mixer.feed_voltage_ratio", "mixer.feed_phase_rad")
_STYLE56 = MappingProxyType({
    "rx.gain_dbi": dict(slider=(-10.0, 40.0, 0.5)), "rx.lna_gain_db": dict(slider=(-20.0, 60.0, 0.5)), "rx.cable_loss_db": dict(slider=(0.0, 20.0, 0.1)),
    "rx.phase_stage_rad": dict(slider=(-6.283185307179586, 6.283185307179586, 0.01)), "rx.lna_noise_figure_db": dict(slider=(0.0, 20.0, 0.1)),
    "rx.antenna_temperature_k": dict(slider=(0.0, 1000.0, 1.0)), "rx.pol_factor": dict(slider=(0.0, 1.0, 0.01)),
    "mixer.lo_phase_rad": dict(slider=(-6.283185307179586, 6.283185307179586, 0.01)), "mixer.iq_gain_error": dict(slider=(-0.5, 0.5, 0.001)),
    "mixer.iq_phase_error_rad": dict(slider=(-0.5, 0.5, 0.001)), "mixer.iq_dc_offset_i_v": dict(slider=(-0.1, 0.1, 0.0005)), "mixer.iq_dc_offset_q_v": dict(slider=(-0.1, 0.1, 0.0005)),
    "mixer.conversion_gain_db": dict(slider=(-30.0, 10.0, 0.5))})
# B1b (AUD-03): ONE presentation per physical parameter. rx.polarization_model / pol_tx_state / pol_tx_angle_deg are also scope-2 controls: their widget kind, unit, rail and label come
# from the ONE definition lab_compute_a.SHARED_STYLE / SHARED_LABELS (toggle buttons; a -180 ... 180 deg slider = the field's whole legal range), so lab_view_*._ensure_control shares ONE
# widget between the two scopes (before: toggle buttons / slider in scope 2, a dropdown / a FloatText here: two widget objects of one field). The RECEIVE-side state and angle (scope 5
# only) take the presentation of their transmit counterparts (same legal range -180 ... 180 deg, same choices), so the four polarization controls of scope 5 look alike.
_POL_STYLE = MappingProxyType({
    **{p: dict(_CA.SHARED_STYLE[p], label=_CA.SHARED_LABELS[p]) for p in _CA.SHARED_WITH_SCOPE5},
    "rx.pol_rx_state": dict(_CA.SHARED_STYLE["rx.pol_tx_state"], label="RX polarization state"),
    "rx.pol_rx_angle_deg": dict(_CA.SHARED_STYLE["rx.pol_tx_angle_deg"], label="RX linear polarization angle")})


def _target_paths(state: LabState) -> tuple:
    return tuple(f"targets[{t.id}].{f}" for t in state.targets.targets for f in _TARGET_FIELDS)


def control_paths(block: str, state=None) -> tuple:
    """The lab field paths of the controls of a scope ('B4' targets of the state, 'B5', 'B6')."""
    st = state if state is not None else L.default_state()
    if block == "B4":
        return _target_paths(st)
    if block == "B5":
        return _S5_PATHS + (_S5_BORESIGHT_PATHS if L.BORESIGHT_ROTATION_RELEASED else ())
    if block == "B6":
        return _S6_PATHS
    raise LabRefusal("block", f"must be one of {BLOCKS_B}, got {block!r}")


def controls(block: str, state=None) -> tuple:
    """The `lab_ui.ControlSpec` list of a scope: every widget is a REAL lab parameter (path -> LabState field -> fmcwsim parameter, unit, bounds, tooltip, invalidated blocks); the spec carries
    the blocks that a change invalidates in each mode. No decorative control exists."""
    st = state if state is not None else L.default_state()
    out = []
    for path in control_paths(block, st):
        if block == "B4":
            fld = path.rsplit(".", 1)[1]
            kw = dict(_S4_STYLE.get(fld, {}))
            if fld in S4_RAILS[st.scale]:                                        # C2b: the rail of the state's scene scale
                kw["slider"] = S4_RAILS[st.scale][fld]
        else:
            kw = dict(_POL_STYLE.get(path) or _STYLE56.get(path, {}))
        out.append(U.control_spec(path, st, **kw))
    return tuple(out)


def controls_s4(state=None) -> tuple:
    return controls("B4", state)


def controls_s5(state=None) -> tuple:
    return controls("B5", state)


def controls_s6(state=None) -> tuple:
    return controls("B6", state)


# ====================================================================================================== the target editor semantics (scope 4 owns them; the widget is lab_ui.TargetTable)
@dataclass(frozen=True)
class TargetChange:
    """The result of a target-editor operation: the new state, what changed and which blocks are obsolete in each mode (lab_core.changed_blocks). Immutable."""
    action: str
    target_ids: tuple
    state: LabState
    invalidated_integrated: tuple
    invalidated_isolated: tuple
    message: str


def _change(action: str, ids, old: LabState, new: LabState, message: str) -> TargetChange:
    iso = dataclasses.replace(old, mode="isolated")
    iso_new = dataclasses.replace(new, mode="isolated")
    integ = dataclasses.replace(old, mode="integrated")
    integ_new = dataclasses.replace(new, mode="integrated")
    return TargetChange(action, tuple(ids), new, tuple(L.changed_blocks(integ, integ_new)), tuple(L.changed_blocks(iso, iso_new)), message)


def new_target_id(state: LabState) -> str:
    """The first free identifier 't<n>' of the target list."""
    used = {t.id for t in state.targets.targets}
    n = 1
    while f"t{n}" in used:
        n += 1
    return f"t{n}"


def add_target(state: LabState, **fields) -> TargetChange:
    """Add one target (a new, independent, ENABLED row; the others are untouched). Defaults: a static target 0.5 m beyond the last one; `fields` override any TargetSpec field except
    'id' (assigned). More than lab_core.MAX_TARGETS is a LabRefusal('targets')."""
    if "id" in fields:
        raise LabRefusal("targets.id", "the identifier is assigned by the editor")
    tid = new_target_id(state)
    last = state.targets.targets[-1]
    base = dict(id=tid, name=f"target {tid[1:]}", motion="static", range_m=round(last.range_m + 0.5, 6), osc_amplitude_m=0.0)
    base.update(fields)
    try:
        spec = L.TargetSpec(**base)
    except TypeError as exc:
        raise LabRefusal("targets", str(exc)) from exc
    new = L.add_target(state, spec)
    return _change("add", (tid,), state, new, f"target {tid} added")


def remove_target(state: LabState, tid: str) -> TargetChange:
    """Remove one target. The last target, and the last ENABLED target, cannot be removed (the scene needs one: L-NO-TARGET, parameter 'targets')."""
    t = state.targets.by_id(tid)
    if len(state.targets.targets) <= 1:
        raise LabRefusal("targets", "the last target cannot be removed: the scene needs at least one target")
    if t.enabled and len(state.targets.enabled) <= 1:
        raise LabRefusal("targets", f"{tid} is the last ENABLED target: enable another one before removing it (L-NO-TARGET)")
    new = L.remove_target(state, tid)
    return _change("remove", (tid,), state, new, f"target {tid} removed")


def set_target_enabled(state: LabState, tid: str, enabled: bool) -> TargetChange:
    """Enable or disable ONE target (the other targets are untouched). Disabling the last enabled target is a LabRefusal (parameter 'targets[<id>].enabled')."""
    t = state.targets.by_id(tid)
    if not isinstance(enabled, (bool, np.bool_)):
        raise LabRefusal(f"targets[{tid}].enabled", f"must be a bool, got {enabled!r}")
    if t.enabled and not enabled and len(state.targets.enabled) <= 1:
        raise LabRefusal(f"targets[{tid}].enabled", "the last enabled target cannot be disabled (L-NO-TARGET): the scene needs at least one")
    new = L.set_field(state, f"targets[{tid}].enabled", bool(enabled))
    return _change("enable" if enabled else "disable", (tid,), state, new, f"target {tid} {'enabled' if enabled else 'disabled'}")


def edit_target(state: LabState, tid: str, **fields) -> TargetChange:
    """Edit fields of ONE target atomically (lab_core.set_fields: dependent fields change together, the domain is validated on the final values). 'id' cannot be edited."""
    state.targets.by_id(tid)
    if not fields:
        raise LabRefusal(f"targets[{tid}]", "no field to edit")
    for k in fields:
        if k == "id" or k not in L.TargetSpec.specs():
            raise LabRefusal(f"targets[{tid}].{k}", "unknown or read-only target field")
    new = L.set_fields(state, {f"targets[{tid}].{k}": v for k, v in fields.items()})
    return _change("edit", (tid,), state, new, f"target {tid}: " + ", ".join(sorted(fields)))


def reference_scene_names() -> tuple:
    """The named reference scenarios of ext_reference (PB4) the lab can load: lab_core.reference_preset_names()."""
    return tuple(L.reference_preset_names())


def reference_targets(state_or_scale="lab_class_example", name=None) -> tuple:
    """The targets of a reference scenario: of the named ext_reference scenario, or of the default scene of the scale: one oscillating target at the researcher's f_m = 0.2 Hz in the lab-class
    scene (the only value of the laboratory case that is not an example), at 2 Hz (an EXAMPLE) in the educationally scaled scene."""
    if name is not None:
        if name not in L.reference_preset_names():
            raise LabRefusal("name", f"unknown reference scenario {name!r} (known: {reference_scene_names()})")
        return L.preset_state(name).targets.targets
    scale = state_or_scale.scale if isinstance(state_or_scale, LabState) else state_or_scale
    return L.default_state(scale).targets.targets


def load_reference_scene(state: LabState, name=None) -> TargetChange:
    """Replace the target list by the reference scene (the oscillation case of the scale: 0.2 Hz lab-class, 2 Hz educationally scaled; or the scene of a named ext_reference scenario). Only
    the TARGETS change: the other blocks keep the user's configuration."""
    refs = reference_targets(state, name)
    new = L.set_field(state, "targets", refs)
    return _change("reference", tuple(t.id for t in refs), state, new, f"reference scene {name or 'default of the scale'} loaded ({len(refs)} target(s))")


def scene_summary(state: LabState) -> tuple:
    """One text line per target ('id: motion, range, ... [enabled|disabled]') for the editor."""
    lines = []
    for t in state.targets.targets:
        if t.motion == "oscillating":
            d = f"oscillating about {t.range_m:.4g} m, x_r = {t.osc_amplitude_m * 1e3:.4g} mm at f_m = {t.osc_frequency_hz:.4g} Hz (mechanical)"
        elif t.motion == "constant_velocity":
            d = f"constant velocity {t.velocity_mps:.4g} m/s (> 0 receding) from {t.range_m:.4g} m"
        else:
            d = f"static at {t.range_m:.4g} m"
        lines.append(f"{t.id} ({t.name}): {d}, |Gamma| = {t.reflection_mag:.3g}, sigma_ref = {t.rcs_m2:.3g} m^2 [{'enabled' if t.enabled else 'disabled'}]")
    return tuple(lines)


__all__ = ["LABEL", "BLOCKS_B", "PLOT_IDS", "PLOT_BLOCK", "PLOT_STATUSES", "TraceData", "PanelData", "PlotData", "OptionSpec", "SpectrumOut", "ReadoutRow", "TargetChange", "OPTION_SPECS",
           "option_specs", "default_options", "check_options", "plot_data", "all_plot_data", "s4_geometry", "s4_signals", "s4_inst_freq", "s4_spectra", "s4_position", "s4_velocity_doppler",
           "s5_echoes_sum", "s5_before_after", "s5_spectra", "s6_rf_lo", "s6_mixer_out", "s6_spectra", "s6_iq_traces", "s6_iq_overlay", "s6_iq_plane", "derived_quantities",
           "derived_quantities_s4", "derived_quantities_s5", "derived_quantities_s6", "controls", "controls_s4", "controls_s5", "controls_s6", "control_paths", "physical_vs_equivalent",
           "new_target_id", "add_target", "remove_target", "set_target_enabled", "edit_target", "reference_scene_names", "reference_targets", "load_reference_scene", "scene_summary",
           "decimate_minmax", "decimate_plot", "window_plot", "cursor_readout", "nearest_index", "to_figure_specs", "spectrum_of", "S4_RAILS", "s4_rail", "leakage_derived"]
