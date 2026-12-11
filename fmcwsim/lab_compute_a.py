"""A1a_compute - the COMPUTE LAYER of the laboratory scopes 1-3 (signal generation / VCO, transmission, propagation). SYNTHETIC.

Notes: build_lab/A1a_compute/IMPLEMENTATION_NOTES.md. Pure Python, no widgets, deterministic. For every primary plot of the three scopes this module returns a typed `PlotData`
(read-only arrays with SI units and kinds, axis labels, derived quantities with statuses, the fmcwsim calls used, validity notes) built from the `lab_chain.BlockOut` results (B1
generator, B2 transmitter + antenna, B3 propagation) and from fmcwsim functions ONLY. The only arithmetic here is display arithmetic (axes, dB, degrees, unit scaling, a
sum of per-target arrays, differences of two engine arrays); every physical quantity comes from the engine (waveform, wave_spectrum, transmitter, tx_chain, antenna_pattern,
motion_scene, radar_equation, dsp_radar) and the pedagogical text of `lab_text_a` is not imported (a test compares plot ids, derived keys and control paths with it).

PUBLIC API
  plot_data(plot_id, state, results=None, options=None) -> PlotData            one of PLOT_IDS (also the per-plot functions plot_b1_inst_frequency ... plot_b3_frequencies)
  derived_quantities(scope_id, state, results=None, options=None) -> {name: lab_chain.Derived}
  controls(scope_id, state=None) -> [lab_ui.ControlSpec]                       every control is a real LabState field (field_registry), none is decorative; a target field is the
                                                                                MIRROR of scope 4's ControlSpec (scope4_specs); C2a
  linked_target_rows(state) -> (row, ...)                                       scope 3: the read-only rows of the target fields scope 4 owns (copies of the state; C2a)
  option_specs(plot_id) -> (OptionSpec, ...)  /  resolve_options(plot_id, options) -> dict   plot-local display / window options (never reach the engine as parameters of the radar)
  figure_spec(plot) -> lab_ui.FigureSpec                                         a PlotData as the figure the view renders (annotations become dotted lines / markers)
  decimate_extrema(x, y, max_points, x_range=None) -> (x, y, idx)                min / max decimation that keeps the extrema (display only; the data are never decimated)
  suggest_view(state) -> {path: value}                                           generator view window (spectrum_*) fitted to the scene (apply with lab_core.set_fields)
  plot_hash(plot_id, state) -> str                                               the hash PlotData.state_hash is compared with (block hash; scope 3 adds the target angles under a TX pattern)
  suggest_sfcw_plan(state) -> {path: value}                                      the stepped-frequency plan of the scaled scene (empty for the laboratory-class scale)
  coupling_key(block, state) -> str / GUARDED_BLOCKS                             what a B1 / B2 / B3 result reads beyond lab_core.block_hash (finding G1): lab_view_a.guard_cache uses it
  control_paths(scope_id, state) / effective_state(state, block)                 the field paths of the controls / the state a block is evaluated on (isolated: canonical upstream)
  PlotData / Series / Annotation / PanelInfo / OptionSpec / PlotSpec, PLOTS, SCOPES, PLOT_IDS

STATUSES. A PlotData has status EVALUATED | REFUSED | NOT_EVALUATED | NEEDS_RUN (mirrors the block when the plot is built from a block result; REFUSED carries the ENGINE's named
parameter) and `stale` (the supplied block result belongs to another configuration: it is carried but must be flagged, never shown as current). Derived quantities use the project
vocabulary EVALUATED | MODEL | DERIVED_CONDITIONAL | NOT_EVALUATED | REFUSED; nothing is certified.

COST. Every plot is declared cost class 'auto' (`PlotSpec.cost_class`, measured in the tests). The scope-3 plots do NOT use the record-length B3 result (a lab-class B3 is cost class
'run'): they evaluate the very same engine functions (motion_scene.simulate, radar_equation, wave echo window) on their own short view grid and say so (`PlotData.source`); when a
B3 result is supplied its arrays are reused where they are the same arrays (power versus distance) and the tests compare the two paths instant by instant.

C2a (campaign C, 2026-11-30; build_lab/C2a/IMPLEMENTATION_NOTES.md). Scope 2 exposes the C1 fields tx.line_loss_db, tx.boresight_azimuth_deg / _elevation_deg and the
polarization model / TX state (rx.polarization_model, rx.pol_tx_state, rx.pol_tx_angle_deg: fields of the rx block, shared with scope 5) and derives the power budget of the
EQUIVALENT configuration (P_PA, line loss, P_t at the antenna, D, eta, G_t, P_rad, P_loss line + antenna, EIRP) and the polarization loss factor of the link (polarization.monostatic_link);
every per-target antenna quantity (factor, angle off the boresight, marker on the antenna-frame cuts, 'Q_t toward the target') is now ROTATION-AWARE (lab_chain.placed_antenna /
PlacedAntenna(pattern, Orientation)), so it agrees with B2 whatever the boresight. Scope 3 no longer duplicates the target fields scope 4 owns: it shows the propagation
controls, the range as a MIRROR of scope 4's authoritative control (the identical ControlSpec of lab_compute_b.controls('B4')) and the target angles (also scope 4's spec) only
while they are inputs of B3 (a transmit pattern on the evaluated state); the other target fields are read-only linked rows (`linked_target_rows`). Per target it adds the explicit
free-space spreading factors 4 pi R^2 (one way) and (4 pi R^2)^2 (two way) from the range equation; the atmospheric loss and the clutter stay explicit GAPS (no invented model).

SIGNED CONVENTIONS (project): R(t) radar-target range, v = dR/dt > 0 RECEDING; f_D = -2 v / lambda; complex beat f_b = f_echo - f_TX = -S tau + f_D; I/Q line at +f_b; echo
phase -4 pi R / lambda; R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m) with f_m the MECHANICAL frequency (not the Doppler frequency). The Stage 3 offset
`frequency_offsets_hz` has the opposite sign (f_TX - f_echo); this module reports the project sign f_echo - f_TX.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from . import antenna_pattern as _ap
from . import dsp_radar as _dr
from . import lab_chain as _chain
from . import lab_core as L
from . import lab_ui as _ui
from . import motion_scene as _ms
from . import radar_equation as _req
from . import target as _tg
from . import transmitter as _tx
from . import wave_spectrum as _ws
from . import waveform as _wf
from .lab_chain import Derived, Reason
from .lab_core import LabRefusal, LabState

LABEL = "SYNTHETIC"
SCOPES = ("scope1_generation", "scope2_tx", "scope3_propagation")
TX_APERTURE_PATHS = ("tx.pattern_width_m", "tx.pattern_height_m", "tx.pattern_diameter_m")
SCOPE_BLOCK = MappingProxyType({"scope1_generation": "B1", "scope2_tx": "B2", "scope3_propagation": "B3"})
S1_FREQ, S1_SIGNAL, S1_SPECTRUM = "b1.inst_frequency", "b1.signal", "b1.spectrum"
S2_SIGNALS, S2_SPECTRA, S2_PATTERN = "b2.signals", "b2.spectra", "b2.pattern"
S3_SIGNALS, S3_POWER, S3_FREQ = "b3.signals", "b3.power_distance", "b3.frequencies"
PLOT_IDS = MappingProxyType({SCOPES[0]: (S1_FREQ, S1_SIGNAL, S1_SPECTRUM), SCOPES[1]: (S2_SIGNALS, S2_SPECTRA, S2_PATTERN), SCOPES[2]: (S3_SIGNALS, S3_POWER, S3_FREQ)})
PLOT_STATUSES = ("EVALUATED", "REFUSED", "NOT_EVALUATED", "NEEDS_RUN")
SERIES_STYLES = ("line", "stem", "markers")
ANNOTATION_KINDS = ("hline", "vline", "point")
MAX_POINTS = 6000                                 # default budget of decimate_extrema (the display budget of lab_ui)
AUTO_BUDGET_S = L.AUTO_BUDGET_S                   # a cost class 'auto' plot must be computed faster than this on the default scenes (EMPIRICAL budget of lab_core)
UNITS = MappingProxyType({"x": "SI base unit of the series (s, Hz, m, deg for angles); engineering prefixes are label business", "y": "SI unit of the data; the transform (dB ...) gives the displayed unit",
                          "elapsed_s": "s (measured, machine dependent)"})
KINDS = _chain.KINDS
CONVENTIONS = MappingProxyType(dict(_chain.CONVENTIONS, **{
    "stale": "a PlotData built from a block result whose hash is not the hash of the displayed configuration has stale = True: it must carry a STALE flag, never be shown as current",
    "dB": "20 log10 |y| for amplitudes (db20), 10 log10 |y| for powers and power densities (db10); an exact zero is -inf (a gap), never clamped",
    "angles": "pattern angles in degrees (the lab's angle unit: targets[*].azimuth_deg); azimuth from +x toward +y, elevation toward +z, boresight +x; data in radians are in `arrays`",
    "echo_sign": "f_echo - f_TX = -(Stage 3 frequency_offsets_hz) = -S tau + f_D (project sign)",
    "scope3_view": "scope-3 plots are evaluated on their own short view grid with the engine functions of B3; B3 of the record is cost class 'run' in the lab-class scene"}))
VALIDITY_NOTE = ("SYNTHETIC. Every number is an EXAMPLE or UNKNOWN (laboratory values UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case). Idealised models "
                 "(linear VCO, ideal linear amplifier, uniform-aperture patterns, free space, point targets); nothing is certified; clutter is DEFERRED (REFUSED by name); no hardware claim.")
_ALLOWED_NAME = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-. ()[]+")


def _nm(text: str) -> str:
    """A legal series / trace name (lab_core.Trace rule: letters, digits, _ - . ( ) [ ] + and spaces, at most 80 characters, no double underscore)."""
    s = "".join(ch if ch in _ALLOWED_NAME else " " for ch in str(text))
    while "__" in s:
        s = s.replace("__", "_")
    s = " ".join(s.split())
    return s[:80] or "series"


def _ro(a):
    return _chain._share(np.asarray(a))


def _refuse(parameter: str, message: str):
    return LabRefusal(parameter, message)


# ====================================================================================================== containers
@dataclass(frozen=True, eq=False)
class Series:
    """One curve: `x`, `y` (1-D, read-only; the SAME objects as the block arrays when the block holds them; x finite, y may hold NaN = masked / undefined) with their SI units,
    the `kind` (lab_chain.KINDS), the `panel` it belongs to, the display `transform` of lab_ui ('real' | 'imag' | 'abs' | 'db20' | 'db10' | 'phase_rad' | 'phase_deg') applied to
    `y` for display (complex y allowed), the drawing `style` ('line' | 'stem' | 'markers') and its provenance."""
    name: str
    x: np.ndarray
    y: np.ndarray
    x_unit: str
    y_unit: str
    kind: str = "deterministic_value"
    panel: int = 0
    transform: str = "real"
    style: str = "line"
    source: str = ""
    note: str = ""

    def __post_init__(self):
        L._check_result_name("series", self.name)
        x, y = np.asarray(self.x), np.asarray(self.y)
        if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
            raise _refuse(f"series[{self.name}]", f"x and y must be 1-D arrays of the same length, got {x.shape} and {y.shape}")
        if x.dtype.kind not in "fiu" or y.dtype.kind not in "fiuc":
            raise _refuse(f"series[{self.name}]", f"x must be real and y real or complex numbers (dtype {x.dtype} / {y.dtype})")
        if x.size and not np.all(np.isfinite(x)):
            raise _refuse(f"series[{self.name}].x", "the axis must be finite")
        if self.transform not in _ui.TRANSFORMS:
            raise _refuse(f"series[{self.name}].transform", f"must be one of {tuple(_ui.TRANSFORMS)}, got {self.transform!r}")
        if self.style not in SERIES_STYLES:
            raise _refuse(f"series[{self.name}].style", f"must be one of {SERIES_STYLES}, got {self.style!r}")
        if self.kind not in KINDS:
            raise _refuse(f"series[{self.name}].kind", f"must be one of {tuple(KINDS)}, got {self.kind!r}")
        object.__setattr__(self, "x", _chain._share(x))
        object.__setattr__(self, "y", _chain._share(y))

    def values(self) -> np.ndarray:
        """The displayed y (the transform applied; float). Display arithmetic only."""
        y, t = self.y, self.transform
        with np.errstate(divide="ignore", invalid="ignore"):
            if t == "real":
                return np.real(y).astype(float)
            if t == "imag":
                return np.imag(y).astype(float)
            if t == "abs":
                return np.abs(y).astype(float)
            if t == "db20":
                return 20.0 * np.log10(np.abs(y))
            if t == "db10":
                return 10.0 * np.log10(np.abs(y))
            ang = np.angle(y)
            return ang if t == "phase_rad" else np.degrees(ang)

    def display_unit(self) -> str:
        return {"db20": "dB", "db10": "dB", "phase_rad": "rad", "phase_deg": "deg"}.get(self.transform, self.y_unit)

    def nearest(self, x0: float) -> int:
        """Index of the sample whose x is nearest to `x0` (no interpolation); -1 for an empty series."""
        x = self.x
        if x.size == 0:
            return -1
        if x.size > 1 and np.all(x[1:] >= x[:-1]):
            j = int(np.searchsorted(x, x0))
            if j <= 0:
                return 0
            if j >= x.size:
                return int(x.size - 1)
            return j if abs(x[j] - x0) < abs(x[j - 1] - x0) else j - 1
        return int(np.argmin(np.abs(x - x0)))

    def decimated(self, max_points: int = MAX_POINTS, x_range=None):
        """(x, displayed values, indices) of the min / max decimation of this series (display only)."""
        return decimate_extrema(self.x, self.values(), max_points, x_range)


@dataclass(frozen=True)
class PanelInfo:
    """One panel (axes) of a plot: the series with this panel index share its y axis (same displayed unit)."""
    title: str
    ylabel: str
    y_log: bool = False


@dataclass(frozen=True)
class Annotation:
    """A reference line or a marker drawn with the data: 'hline' (y), 'vline' (x) or 'point' (x, y) on `panel`; values in the SI unit of the axis they refer to (`x_unit`, `y_unit`)."""
    kind: str
    name: str
    x: object = None
    y: object = None
    x_unit: str = ""
    y_unit: str = ""
    panel: int = 0
    text: str = ""
    status: str = "EVALUATED"
    transform: str = "real"           # display transform of `y` ('db10' for a power density marker), as for Series

    def __post_init__(self):
        if self.kind not in ANNOTATION_KINDS:
            raise _refuse("annotation.kind", f"must be one of {ANNOTATION_KINDS}, got {self.kind!r}")
        if self.transform not in _ui.TRANSFORMS:
            raise _refuse("annotation.transform", f"must be one of {tuple(_ui.TRANSFORMS)}, got {self.transform!r}")


@dataclass(frozen=True)
class OptionSpec:
    """A plot-local option (a display / window choice of one plot, never a parameter of the radar): name, kind ('choice' | 'float' | 'int' | 'bool'), default (None = automatic /
    the block's own grid), choices, bounds, unit, tooltip."""
    name: str
    label: str
    kind: str
    default: object
    choices: tuple = ()
    lo: object = None
    hi: object = None
    unit: str = ""
    tooltip: str = ""
    optional: bool = False


@dataclass(frozen=True, eq=False)
class PlotData:
    """The data of one plot (read-only). status in PLOT_STATUSES; `stale` True when the block result handed in does not belong to `state`; `series` / `panels` / `annotations` are what
    is drawn; `derived` the derived quantities of the plot with statuses; `arrays` extra named arrays (e.g. the angle in radians) with their `units` and `kinds` maps; `window` documents the window / grid (and the
    scaled / lab-class mode); `options` the resolved options; `source` says where the numbers come from ('block_result' | 'block_result+engine' | 'view_evaluation')."""
    plot_id: str
    scope_id: str
    block: str
    title: str
    status: str
    mode: str
    scale: str
    state_hash: str
    stale: bool
    cost_class: str
    elapsed_s: float
    source: str
    x_label: str
    x_unit: str
    x_log: bool
    panels: tuple
    series: tuple
    annotations: tuple
    derived: MappingProxyType
    arrays: MappingProxyType
    units: MappingProxyType
    kinds: MappingProxyType
    window: MappingProxyType
    options: MappingProxyType
    engine_calls: tuple
    warnings: tuple
    reasons: tuple
    notes: tuple
    formulation: str
    standard_upstream: object
    validity_note: str = VALIDITY_NOTE
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL

    @property
    def evaluated(self) -> bool:
        return self.status == "EVALUATED"

    @property
    def is_current(self) -> bool:
        """True when the plot belongs to the displayed configuration and is evaluated (a stale or refused plot is never current)."""
        return self.status == "EVALUATED" and not self.stale

    def series_named(self, name: str) -> Series:
        for s in self.series:
            if s.name == name:
                return s
        raise _refuse("series", f"{self.plot_id} has no series {name!r}; series: {[s.name for s in self.series]}")

    def names(self) -> tuple:
        return tuple(s.name for s in self.series)

    def readout(self, x_cursor: float, hidden=()) -> list:
        """Nearest-sample readout of every visible series at `x_cursor` (SI): [(name, index, x, displayed value, display unit, raw sample)]. No interpolation."""
        rows = []
        for s in self.series:
            if s.name in hidden:
                continue
            j = s.nearest(x_cursor)
            if j < 0:
                continue
            rows.append((s.name, j, float(s.x[j]), float(s.values()[j]), s.display_unit(), s.y[j]))
        return rows

    def value(self, name: str):
        try:
            return self.derived[name].value
        except KeyError:
            raise _refuse("derived", f"{self.plot_id} has no derived quantity {name!r}; derived: {sorted(self.derived)}") from None

    def summary(self) -> str:
        lines = [f"{self.plot_id} [{self.block}] {self.title}: {self.status}{' STALE' if self.stale else ''} [{self.mode}, {self.scale}] cost {self.cost_class}, "
                 f"{self.elapsed_s * 1e3:.1f} ms, source {self.source}", f"  window: {dict(self.window)}", f"  series: {list(self.names())}"]
        lines += [f"  REASON {r.status} ({r.parameter}): {r.text}" for r in self.reasons]
        lines += [f"  WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass(frozen=True)
class PlotSpec:
    """Registry entry of one plot: id, scope, block, title, options, declared cost class and the builder."""
    plot_id: str
    scope_id: str
    block: str
    title: str
    options: tuple
    cost_class: str
    builder: object = field(repr=False, compare=False, default=None)


# ====================================================================================================== display helpers
def decimate_extrema(x, y, max_points: int = MAX_POINTS, x_range=None):
    """Min / max decimation for DISPLAY: (x, y, idx) with at most about `max_points` points that keep the minimum and the maximum of every bucket (NaN buckets keep their first
    sample), in x order; `idx` indexes the ORIGINAL arrays. `x_range` = (x0, x1) first restricts to that window (zoom). The data and the readouts are never decimated."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise _refuse("decimate", f"x and y must be 1-D arrays of the same length, got {x.shape} and {y.shape}")
    if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)) or max_points < 4:
        raise _refuse("max_points", f"must be an integer >= 4, got {max_points!r}")
    base = np.arange(x.size)
    if x_range is not None:
        x0, x1 = float(x_range[0]), float(x_range[1])
        if not x1 >= x0:
            raise _refuse("x_range", f"x0 <= x1 required, got {x_range!r}")
        base = np.nonzero((x >= x0) & (x <= x1))[0]
    n = base.size
    if n <= max_points:
        return x[base], y[base], base
    nb = max_points // 2
    edges = np.linspace(0, n, nb + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = y[base[a:b]]
        if np.all(np.isnan(seg)):
            out.append(a)
            continue
        out.extend(sorted({a + int(np.nanargmin(seg)), a + int(np.nanargmax(seg))}))
    idx = base[np.asarray(out, dtype=int)]
    return x[idx], y[idx], idx


def _deg(a):
    return np.degrees(np.asarray(a, dtype=float))


# ====================================================================================================== options
def _opt(name, label, kind, default, **kw) -> OptionSpec:
    return OptionSpec(name, label, kind, default, **kw)


_WIN_OPTS = (_opt("t_start_s", "start of the window", "float", None, unit="s", lo=-1.0e6, hi=1.0e6, optional=True, tooltip="None = the block's own grid"),
             _opt("t_stop_s", "end of the window", "float", None, unit="s", lo=-1.0e6, hi=1.0e6, optional=True, tooltip="None = the block's own grid"),
             _opt("n_points", "points", "int", None, lo=8, hi=200000, optional=True, tooltip="None = the block's own grid; a value re-evaluates the closed-form law on that many points"))
_S1_FREQ_OPTS = _WIN_OPTS + (_opt("show_voltage", "control voltage panel", "bool", True, tooltip="draw v(t) = V_0 + (f - f_0)/K_v on its own panel (chirps)"),)
_S1_SIGNAL_OPTS = (_opt("form", "complex form", "choice", "parts", choices=("parts", "modulus_phase"), tooltip="envelope / baseband: real and imaginary parts, or modulus and wrapped phase"),
                   _opt("scale_by_a_in", "multiply by A_in", "bool", False, tooltip="False: the unit-amplitude generator; True: the signal at the amplifier input (A_in = tx.a_in_v, engine path of scope 2)"),
                   _opt("n_cycles", "cycles drawn", "float", 20.0, unit="1", lo=1.0, hi=1.0e9, optional=True,
                        tooltip="draw only the first n cycles of the oscillation at the window start (default 20, so single cycles are visible); None = the whole view window (thousands of cycles are drawn as a filled band)"))
_S1_SPEC_OPTS = (_opt("quantity", "quantity", "choice", "amplitude", choices=("amplitude", "psd"), tooltip="amplitude spectrum (dB re 1 V) or power spectral density (dB re 1 V^2/Hz)"),
                 _opt("axis", "frequency axis", "choice", "auto", choices=("auto", "rf_equivalent"), tooltip="envelope / baseband: offset f - f_c (auto) or RF-equivalent f_c + f"),
                 _opt("show_lines", "Fourier-series lines", "bool", True, tooltip="the exact line spectrum of a repeating waveform (E1), when it exists"),
                 _opt("show_model", "band-density MODEL", "bool", True, tooltip="stationary-phase band density (long linear sweeps only; MODEL, status shown)"))
_S2_SIG_OPTS = (_opt("form", "complex form", "choice", "parts", choices=("parts", "modulus_phase"), tooltip="envelope / baseband: real and imaginary parts, or modulus and wrapped phase"),)
_S2_SPEC_OPTS = (_opt("quantity", "quantity", "choice", "amplitude", choices=("amplitude", "psd"), tooltip="amplitude spectrum (dB re 1 V) or power spectral density (dB re 1 V^2/Hz)"),
                 _opt("axis", "frequency axis", "choice", "auto", choices=("auto", "rf_equivalent"), tooltip="envelope / baseband: offset f - f_c (auto) or RF-equivalent f_c + f"))
_S2_PAT_OPTS = (_opt("quantity", "quantity", "choice", "normalized_db", choices=("normalized_db", "gain_dbi"), tooltip="normalised power pattern F in dB (0 dB at the peak) or the directional gain G = eta D F in dBi"),
                _opt("n_angles", "angles", "int", None, lo=11, hi=20001, optional=True, tooltip="None = the 361 angles of the block; a value re-evaluates the pattern"))
_S3_SIG_OPTS = (_opt("fs_hz", "sampling rate", "float", None, unit="Hz", lo=1.0e-3, hi=1.0e13, optional=True, tooltip="None = fitted to the scene (8 x the largest envelope frequency)"),
                _opt("n_samples", "samples", "int", None, lo=8, hi=1 << 20, optional=True, tooltip="None = fitted to the scene (about 6 round-trip delays)"),
                _opt("t0_s", "window start", "float", None, unit="s", lo=-1.0e6, hi=1.0e6, optional=True, tooltip="None = record t0 + 2 x the largest delay (engine default of the helper)"),
                _opt("f_c_hz", "reference carrier", "float", None, unit="Hz", lo=0.0, hi=1.0e13, optional=True, tooltip="None = band centre of the generator"),
                _opt("apply_amplitudes", "range-equation amplitudes", "bool", False, tooltip="False: unit amplitude copies; True: multiply by the Stage 3 amplitudes a_i (W^0.5/m) and add the coherent sum"),
                _opt("carrier_phase", "carrier phase of the delay", "bool", True, tooltip="include exp(-j 2 pi f_c tau): the complex envelope about f_c of the PHYSICAL echo (False: the shifted envelope only)"),
                _opt("form", "complex form", "choice", "parts", choices=("parts", "modulus_phase"), tooltip="real and imaginary parts, or modulus and wrapped phase"))
_S3_POWER_OPTS = (_opt("n_points", "ranges", "int", None, lo=8, hi=4001, optional=True, tooltip="None = the 121 log-spaced ranges of B3"),
                  _opt("r_min_m", "smallest range", "float", None, unit="m", lo=1.0e-6, hi=1.0e9, optional=True, tooltip="None = a quarter of the nearest target"),
                  _opt("r_max_m", "largest range", "float", None, unit="m", lo=1.0e-6, hi=1.0e9, optional=True, tooltip="None = four times the farthest target"),
                  _opt("pattern_toward_target", "pattern toward the target", "bool", True, tooltip="with a transmit pattern: also draw the density in the direction of each target (f_t x Q_t)"))
_S3_FREQ_OPTS = (_opt("span", "time span", "choice", "repetitions", choices=("repetitions", "reset_zoom", "record", "custom", "mechanical"),
                      tooltip="repetitions: n repetitions from the record start; reset_zoom: a few delays around the first waveform junction; record: the whole record (coarse); custom: t_start_s / t_span_s; "
                              "mechanical: n_periods of the slowest oscillating target from the record start (only the difference panel: the ramp panel is unreadable at that scale)"),
                 _opt("n_periods", "mechanical periods", "float", 1.0, lo=0.01, hi=1000.0, tooltip="periods 1/f_m of the slowest oscillating target drawn by span 'mechanical'"),
                 _opt("n_repetitions", "repetitions", "int", 3, lo=1, hi=1000, tooltip="repetitions drawn by span 'repetitions' (1 ms for CW)"),
                 _opt("t_start_s", "window start", "float", None, unit="s", lo=-1.0e6, hi=1.0e6, optional=True, tooltip="span 'custom' (None = record t0)"),
                 _opt("t_span_s", "window length", "float", None, unit="s", lo=1.0e-15, hi=1.0e6, optional=True, tooltip="span 'custom'"),
                 _opt("n_points", "points", "int", 1201, lo=16, hi=200000, tooltip="instants of the view grid"),
                 _opt("absolute", "absolute frequencies panel", "bool", True, tooltip="draw f_TX and f_echo on their own panel (the difference panel is always drawn)"),
                 _opt("decompose", "delay and Doppler parts", "bool", False, tooltip="also draw the Doppler part (scene truth, exact) and the delay part (total - Doppler)"))


def _check_option(plot_id: str, o: OptionSpec, v):
    p = f"options.{o.name}"
    if v is None:
        if o.optional or o.default is None:
            return None
        raise _refuse(p, f"{plot_id}: option {o.name!r} must not be None")
    if o.kind == "bool":
        if not isinstance(v, (bool, np.bool_)):
            raise _refuse(p, f"{plot_id}: must be a bool, got {v!r}")
        return bool(v)
    if o.kind == "choice":
        if v not in o.choices:
            raise _refuse(p, f"{plot_id}: must be one of {o.choices}, got {v!r}")
        return v
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise _refuse(p, f"{plot_id}: must be a number, got {v!r}")
    if o.kind == "int":
        if isinstance(v, (float, np.floating)):
            raise _refuse(p, f"{plot_id}: must be an integer, got {v!r}")
        v = int(v)
    else:
        v = float(v)
        if not math.isfinite(v):
            raise _refuse(p, f"{plot_id}: must be finite, got {v!r}")
    if o.lo is not None and v < o.lo:
        raise _refuse(p, f"{plot_id}: must be >= {o.lo}, got {v!r}")
    if o.hi is not None and v > o.hi:
        raise _refuse(p, f"{plot_id}: must be <= {o.hi}, got {v!r}")
    return v


def option_specs(plot_id: str) -> tuple:
    """The OptionSpec tuple of a plot."""
    return _plot_spec(plot_id).options


def resolve_options(plot_id: str, options=None) -> dict:
    """The validated options of a plot with defaults filled in. An unknown option name, a wrong type or a value outside the bounds is a LabRefusal naming 'options.<name>' (no
    silent clamping, no silent default)."""
    spec = _plot_spec(plot_id)
    given = dict(options or {})
    names = {o.name for o in spec.options}
    for k in given:
        if k not in names:
            raise _refuse(f"options.{k}", f"{plot_id}: unknown option (known: {sorted(names)})")
    return {o.name: (_check_option(plot_id, o, given[o.name]) if o.name in given else o.default) for o in spec.options}


# ====================================================================================================== block access and the plot collector
def _runner():
    return _chain.ChainRunner()


def _peek(results, block: str):
    """The BlockOut of `block` in `results` (a lab_chain.ChainRun, a {block: BlockOut} mapping, a BlockOut) or None; never computes anything."""
    if results is None:
        return None
    if isinstance(results, _chain.ChainRun):
        return results.blocks.get(block)
    if isinstance(results, _chain.BlockOut):
        return results if results.block == block else None
    if isinstance(results, Mapping):
        return results.get(block)
    raise _refuse("results", f"must be a ChainRun, a {{block: BlockOut}} mapping, a BlockOut or None, got {type(results).__name__}")


def _get_block(state: LabState, results, block: str, *, explicit: bool = False):
    """The BlockOut of `block` from `results` or, when it holds none, computed through the lab_chain.ChainRunner (the cost gate included). A result handed in is NEVER recomputed;
    whether it belongs to `state` is reported by the caller (stale)."""
    bo = _peek(results, block)
    if bo is None:
        bo = _runner().block(state, block, explicit=explicit)
    return bo


def _view_gate(state: LabState, block: str):
    """None when the blocks B1 ... `block` of `state` (each on its own canonical upstream in the isolated mode) are runnable according to lab_core.validate, else
    (status, reasons): REFUSED with the validation findings of the first refused block (the ENGINE's named parameter), or NOT_EVALUATED when an upstream block is the refused one.
    The same decision lab_chain.ChainRunner takes before it computes a block, without computing anything."""
    cs = L.canonical_state(state, block).with_mode("integrated")
    rep = L.validate(cs)
    for b in L.BLOCKS[:L.BLOCKS.index(block) + 1]:
        bs = rep.blocks[b]
        if not bs.runnable:
            rs = [Reason("REFUSED", f.parameter, f"{f.id}: {f.summary} -- {f.reason}", f"lab_core.validate ({f.source})") for f in bs.findings if f.status == "REFUSED"]
            if b == block:
                return "REFUSED", rs or [Reason("REFUSED", None, f"block {b} is refused", "lab_core.validate")]
            return "NOT_EVALUATED", [Reason("NOT_EVALUATED", None, f"upstream block {b} is REFUSED", "lab_chain")] + rs
    return None


def effective_state(state: LabState, block: str) -> LabState:
    """The state a block is evaluated on: `state` (integrated) or its canonical-upstream version (isolated: lab_core.canonical_state)."""
    return L.canonical_state(state, block) if state.mode == "isolated" else state


def _reason_from_exc(exc, source: str) -> Reason:
    """A REFUSED Reason carrying the NAMED parameter of the exception (`.parameter` of LabRefusal / the engine's refusals; None when the engine's exception names none: the text then
    carries the engine's message, no parameter is invented)."""
    if isinstance(exc, MemoryError):
        return Reason("REFUSED", None, "an engine array does not fit in memory (a transmit pattern whose aperture is millions of wavelengths wide needs an enormous quadrature grid, or a record / window "
                      f"that is too long): {str(exc)[:120]}", source)
    par = getattr(exc, "parameter", None)
    return Reason("REFUSED", str(par) if par else None, str(exc), source)


class _Unavailable(Exception):
    """Raised inside a plot body when a needed quantity is not available (the plot becomes REFUSED / NOT_EVALUATED with these reasons)."""

    def __init__(self, status: str, reasons):
        super().__init__("; ".join(r.text for r in reasons))
        self.status, self.reasons = status, tuple(reasons)


class _Ctx:
    """The collector of one plot (series, annotations, derived ...) that `_finish` freezes into a PlotData."""

    def __init__(self, plot_id: str, state: LabState, bo, opts: dict, spec: PlotSpec):
        self.plot_id, self.state, self.bo, self.opts, self.spec = plot_id, state, bo, opts, spec
        self.series, self.panels, self.annotations = [], [], []
        self.derived, self.arrays, self.units, self.kinds = {}, {}, {}, {}
        self.window, self.calls, self.warnings, self.reasons, self.notes = {}, [], [], [], []
        self.peek = None                      # scope-3 view plots: the CURRENT B3 result handed in (reused where it holds the same arrays), else None
        self.source = "block_result"
        self.x_label, self.x_unit, self.x_log = "", "", False

    def panel(self, title: str, ylabel: str, y_log: bool = False) -> int:
        self.panels.append(PanelInfo(title, ylabel, y_log))
        return len(self.panels) - 1

    def add(self, name, x, y, x_unit, y_unit, *, panel=0, kind="deterministic_value", transform="real", style="line", source="", note="") -> Series:
        s = Series(_nm(name), x, y, x_unit, y_unit, kind, panel, transform, style, source, note)
        if any(t.name == s.name for t in self.series):
            raise _refuse("series", f"{self.plot_id}: duplicate series name {s.name!r}")
        self.series.append(s)
        return s

    def array(self, name, a, unit, kind="deterministic_value"):
        """An extra named array of the plot (read-only; the same object when already read-only) with its SI unit and its kind."""
        if kind not in KINDS:
            raise _refuse("array.kind", f"must be one of {tuple(KINDS)}, got {kind!r}")
        self.arrays[name] = _ro(a)
        self.units[name] = unit
        self.kinds[name] = kind

    def mark(self, kind, name, *, x=None, y=None, x_unit="", y_unit="", panel=0, text="", status="EVALUATED", transform="real"):
        self.annotations.append(Annotation(kind, name, x, y, x_unit, y_unit, panel, text, status, transform))

    def val(self, name, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        if status not in _chain.DERIVED_STATUSES:
            raise _refuse("status", f"derived status {status!r} not in {_chain.DERIVED_STATUSES}")
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self.derived[name] = Derived(name, value, unit, status, kind, note)

    def call(self, text):
        if text not in self.calls:
            self.calls.append(text)

    def warn(self, text):
        if text and text not in self.warnings:
            self.warnings.append(str(text))


def _plot_spec(plot_id: str) -> PlotSpec:
    try:
        return PLOTS[plot_id]
    except KeyError:
        raise _refuse("plot_id", f"unknown plot {plot_id!r}; plots: {tuple(PLOTS)}") from None


def _plot_extras(plot_id: str, state: LabState) -> dict:
    """What a plot reads beyond the hash of its block in lab_core (the dependency graph of lab_core is exact for the block arrays it was written for; these plots also show
    quantities that depend on fields the graph does not list for the block). Each entry is verified by a test that moves the field and compares the plots."""
    spec = _plot_spec(plot_id)
    eff = effective_state(state, spec.block)
    ex = {}
    if spec.block == "B1":
        ex["c_mps"] = state.propagation.c_mps                                          # wavelength / range resolution / unambiguous range = c / (...)
        if plot_id == S1_SIGNAL:
            ex["a_in_v"] = state.tx.a_in_v                                              # option 'multiply by A_in'
    elif spec.block == "B2":
        ex["c_mps"] = state.propagation.c_mps                                            # the scene is built inside the block; the pattern wavelength is c / f_min (VAL fix sci-VAL-02: B2 does not read the delay model or the clutter request)
        if plot_id == S2_PATTERN:
            ex["targets"] = [[t.id, t.azimuth_deg, t.elevation_deg] for t in state.targets.enabled]       # the markers and the per-target factors follow the ENABLED targets
            ex["polarization"] = [L.get_field(state, p) for p in POLARIZATION_FIELDS]                    # C2a: the PLF of the link shown with the pattern (rx fields: not in the B2 hash)
    elif eff.tx.pattern != "none":
        ex["angles"] = [[t.azimuth_deg, t.elevation_deg] for t in eff.targets.enabled]  # the echo amplitude of B3 carries f_t(angles); since VAL2 fix sci-VAL2-01 lab_core's B3 hash reads them too (the plot key stays: defense in depth)
    return ex


GUARDED_BLOCKS = ("B1", "B2", "B3")


def coupling_key(block: str, state: LabState) -> str:
    """What a block RESULT of scopes 1-3 reads beyond lab_core.block_hash (finding G1 of A1a_compute; the dependency graph of lab_core missed these couplings; since VAL2 fixes sci-VAL2-01 / 02
    the hash of B2 reads c and the hash of B3 the angles under a TX pattern, so this key is DEFENSE IN DEPTH for B2 / B3 and still the only carrier for B1's c), as a SHA-256 hex digest;
    '' for a block that has none. B1: c (the SFCW unambiguous range c / (2 df) is stored in the block); B2: the propagation fields (the scene, hence the pattern wavelength c / f_min
    and the delay model, is built inside the block) and WHICH targets are enabled (the directions are in lab_core's B2 hash whenever a transmit pattern is selected, and the block does not
    read them otherwise); B3: the directions of the enabled targets when a transmit pattern is selected
    (the amplitudes carry the pattern factor toward each target). Two states with the same block hash and the same key give the same block result; `lab_view_a.guard_cache` makes a
    ResultCache refuse an entry stored under another key (never served as current)."""
    if block not in GUARDED_BLOCKS:
        return ""
    if block == "B1":
        ex = {"c_mps": float(state.propagation.c_mps)}
    elif block == "B2":
        ex = {"c_mps": float(state.propagation.c_mps), "enabled_targets": [t.id for t in state.targets.enabled]}
    elif state.tx.pattern != "none":
        ex = {"angles": [[t.azimuth_deg, t.elevation_deg] for t in state.targets.enabled]}
    else:
        return ""
    return hashlib.sha256(json.dumps({"block": block, "extras": ex}, sort_keys=True, default=repr).encode("utf-8")).hexdigest()


def plot_hash(plot_id: str, state: LabState) -> str:
    """The hash that says whether a plot belongs to `state` (SHA-256 hex): the lab_core.block_hash of the plot's block extended with what the plot reads beyond it (see
    _plot_extras: scope 1 reads c for its derived wavelength, scope 2 the propagation fields and the enabled targets' directions, scope 3 the target angles under a transmit
    pattern). A view that compares `PlotData.state_hash` with this value never shows an obsolete plot as current, whatever the block graph of lab_core says. It equals the plain
    block hash when the extension is empty."""
    h = L.block_hash(state, _plot_spec(plot_id).block)
    ex = _plot_extras(plot_id, state)
    if not ex:
        return h
    return hashlib.sha256(json.dumps({"block": h, "extras": ex}, sort_keys=True, default=repr).encode("utf-8")).hexdigest()


def _empty(spec: PlotSpec, state: LabState, bo, opts: dict, status: str, reasons, elapsed: float, stale: bool, warnings=(), formulation=None) -> PlotData:
    return PlotData(spec.plot_id, spec.scope_id, spec.block, spec.title, status, state.mode, state.scale, plot_hash(spec.plot_id, state), stale, spec.cost_class, elapsed, "block_result",
                    "", "", False, (), (), (), MappingProxyType({}), MappingProxyType({}), MappingProxyType({}), MappingProxyType({}), MappingProxyType({}), MappingProxyType(dict(opts)), (), tuple(warnings),
                    tuple(reasons), (), formulation if formulation is not None else _chain.formulation_of(state), getattr(bo, "standard_upstream", None))


MAX_APERTURE_WAVELENGTHS = MappingProxyType({"rectangular_aperture": 25.0, "circular_aperture": 300.0})
APERTURE_COST_NOTE = ("EMPIRICAL cost bound of this machine, not physics: the directivity quadrature of antenna_pattern costs about (aperture / lambda)^2 -- rectangular 0.5 s at 30 wavelengths, "
                      "4 s at 100, 18 s at 200 (circular: 0.05 s at 200) -- and its grid exceeds the memory for an aperture of millions of wavelengths")


def _aperture_cost_reason(state: LabState):
    """A REFUSED Reason (the engine's parameter name of the offending dimension) when the transmit aperture is so many wavelengths wide that B2 (which evaluates the pattern's
    directivity) would take longer than the 'auto' budget or exhaust the memory; None otherwise. The lab_core validation has no such bound (reported); this guard only keeps the plots
    interactive when they have to compute the block themselves."""
    t = state.tx
    if t.pattern == "none":
        return None
    lam = float(_chain.pattern_wavelength_m(state))
    dims = {"width_m": t.pattern_width_m, "height_m": t.pattern_height_m} if t.pattern == "rectangular_aperture" else {"diameter_m": t.pattern_diameter_m}
    name, size = max(dims.items(), key=lambda kv: kv[1])
    n = size / lam
    limit = MAX_APERTURE_WAVELENGTHS[t.pattern]
    if n <= limit:
        return None
    return Reason("REFUSED", name, f"the transmit aperture is {n:.4g} wavelengths wide (lambda = c / f_min = {lam:.4g} m): more than the {limit:g} wavelengths this laboratory evaluates "
                  f"({APERTURE_COST_NOTE}). Make the aperture smaller or the wavelength longer.", "lab_compute_a (cost bound)")


def _placed_tx(pat, state: LabState):
    """C2a (C1 residual sci-C1-R01): the transmit pattern `pat` placed with the tx.boresight_* orientation of `state`, exactly as B2 places it (lab_chain._compute_b2:
    PlacedAntenna(pattern) at the identity, PlacedAntenna(pattern, Orientation(az, el, 0)) otherwise). Every scope-2 / 3 consumer of a per-target factor, an angle off the boresight or an
    antenna-frame marker uses it, so a rotated boresight can never be contradicted by an unrotated rebuild."""
    ori = L.antenna_orientation(state.tx)
    return _ap.PlacedAntenna(pat) if ori is None else _ap.PlacedAntenna(pat, ori)


def _antenna_frame_angles_deg(placed, t) -> tuple:
    """(azimuth, elevation) [deg] of the direction of target `t` in the ANTENNA frame of `placed` (antenna_pattern.PlacedAntenna.direction_in_antenna_frame, angles_from_direction):
    where its marker belongs on the antenna-frame cuts of B2. At the identity orientation it is the target's own (radar-frame) azimuth / elevation up to rounding; the caller keeps the
    declared angles there (bit identity with the pre-C2a markers)."""
    u_a = placed.direction_in_antenna_frame(_chain._direction(t))
    az, el = _ap.angles_from_direction(u_a)
    return float(np.degrees(az)), float(np.degrees(el))


def _b2_inconsistent(bo, state: LabState) -> bool:
    """True when a B2 result that carries the SAME lab_core hash as `state` was nevertheless computed for another scene: the block hash of lab_core does not read the propagation
    fields (the scene, hence the pattern wavelength c / f_min, is built inside B2) nor the enabled targets and their directions when no transmit pattern is selected. The result's
    own engine objects tell: scene.c, the pattern wavelength and the per-target pattern factors are compared with the current state (cheap)."""
    if bo.status != "EVALUATED" or "scene" not in bo.objects:
        return False
    eff = effective_state(state, "B2")
    scene = bo.objects["scene"]
    if scene.c != eff.propagation.c_mps:                    # VAL fix sci-VAL-02: B2 builds its scene with the exact model whatever the user's delay model (it never reads it): only c is compared
        return True
    if "wavelength_pattern_m" in bo.derived and bo.value("wavelength_pattern_m") != _chain.pattern_wavelength_m(eff):
        return True
    ft = bo.arrays.get("target_pattern_factor_tx")
    en = eff.targets.enabled
    if ft is not None:
        if ft.size != len(en):
            return True
        pat = bo.objects.get("tx_pattern")
        if pat is not None:
            placed = _placed_tx(pat, eff)                   # C2a: the rotation-aware antenna (the boresight of the CURRENT state), exactly what B2 evaluates
            if not np.array_equal(np.array([float(placed.pattern_factor(_chain._direction(t))) for t in en]), ft):
                return True
    return False


def _isolated_note(state: LabState, block: str):
    if state.mode != "isolated":
        return None
    up = _chain.standard_upstream_description(state)
    return _chain.ISOLATED_UPSTREAM_NOTE + " | " + "; ".join(f"{k}: {v}" for k, v in up.items() if k != block)


def _build(plot_id: str, state: LabState, results, options, body, *, view: bool = False) -> PlotData:
    """The common frame of every plot: validate the options, get the block, run `body(ctx)`, turn an engine refusal into a REFUSED PlotData that names the ENGINE's parameter,
    freeze. Block plots (view False; B1, B2) read the arrays of the block result (computed through the ChainRunner when `results` holds none; a result of another configuration is
    used but flagged `stale`). View plots (view True; scope 3) evaluate the engine on their own short grid for the CURRENT state: a current block result decides refusals and
    donates arrays that are the same arrays, an obsolete one is ignored, none is computed (the record-length B3 is cost class 'run' in the lab-class scene); they are never stale."""
    spec = _plot_spec(plot_id)
    if not isinstance(state, LabState):
        raise _refuse("state", "must be a LabState")
    opts = resolve_options(plot_id, options)
    t0 = time.perf_counter()
    cur = L.block_hash(state, spec.block)
    if spec.block in ("B2", "B3") and _peek(results, spec.block) is None:                    # the plot would have to compute B2 (or stand on it): keep it interactive
        why = _aperture_cost_reason(effective_state(state, "B2"))
        if why is not None:
            return _empty(spec, state, None, opts, "REFUSED" if spec.block == "B2" else "NOT_EVALUATED",
                          [why] if spec.block == "B2" else [Reason("NOT_EVALUATED", None, "upstream block B2 is REFUSED", "lab_chain"), why], time.perf_counter() - t0, False)
    if view:
        peek = _peek(results, spec.block)
        if peek is not None and peek.state_hash != cur:
            peek = None                                                      # an obsolete result never decides anything
        if peek is not None and peek.status in ("REFUSED", "NOT_EVALUATED"):
            return _empty(spec, state, peek, opts, peek.status, peek.reasons or [Reason(peek.status, None, f"block {spec.block} is {peek.status}", "lab_chain")],
                          time.perf_counter() - t0, False, peek.warnings, peek.formulation)
        if peek is None:
            gate = _view_gate(state, spec.block)
            if gate is not None:
                return _empty(spec, state, None, opts, gate[0], gate[1], time.perf_counter() - t0, False)
        bo, stale, form, std = None, False, _chain.formulation_of(state), _isolated_note(state, spec.block)
        c = _Ctx(plot_id, state, None, opts, spec)
        c.peek = peek if (peek is not None and peek.status == "EVALUATED") else None
    else:
        try:
            bo = _get_block(state, results, spec.block)
        except (ValueError, TypeError, ArithmeticError, MemoryError) as exc:
            if isinstance(exc, LabRefusal) and getattr(exc, "parameter", "") in ("results", "state"):
                raise
            return _empty(spec, state, None, opts, "REFUSED", [_reason_from_exc(exc, "lab_chain")], time.perf_counter() - t0, False)
        stale = bo.state_hash != cur or (spec.block == "B2" and _b2_inconsistent(bo, state))
        if bo.status != "EVALUATED":
            return _empty(spec, state, bo, opts, bo.status, bo.reasons or [Reason(bo.status, None, f"block {spec.block} is {bo.status}", "lab_chain")], time.perf_counter() - t0,
                          stale, bo.warnings, bo.formulation)
        form, std = bo.formulation, bo.standard_upstream
        c = _Ctx(plot_id, state, bo, opts, spec)
    try:
        body(c)
    except _Unavailable as exc:
        return _empty(spec, state, bo, opts, exc.status, exc.reasons, time.perf_counter() - t0, stale, bo.warnings if bo else (), form)
    except (ValueError, TypeError, ArithmeticError, MemoryError) as exc:
        return _empty(spec, state, bo, opts, "REFUSED", [_reason_from_exc(exc, "engine / lab_chain")], time.perf_counter() - t0, stale, bo.warnings if bo else (), form)
    for w in (bo.warnings if bo else ()):
        c.warn(w)
    if stale:
        c.warn("STALE: the block result belongs to another configuration than the displayed one; it must not be read as current")
    return PlotData(spec.plot_id, spec.scope_id, spec.block, spec.title, "EVALUATED", state.mode, state.scale, plot_hash(plot_id, state), stale, spec.cost_class, time.perf_counter() - t0, c.source,
                    c.x_label, c.x_unit, c.x_log, tuple(c.panels), tuple(c.series), tuple(c.annotations), MappingProxyType(dict(c.derived)), MappingProxyType(dict(c.arrays)),
                    MappingProxyType(dict(c.units)), MappingProxyType(dict(c.kinds)), MappingProxyType(dict(c.window)), MappingProxyType(dict(opts)), tuple(c.calls), tuple(c.warnings), tuple(c.reasons),
                    tuple(c.notes), form, std)


def _need_arrays(bo, names, why: str, *, source: str):
    """Raise _Unavailable when the block did not produce `names` (the engine refused part of the block: its reasons are carried)."""
    miss = [n for n in names if n not in bo.arrays]
    if miss:
        rs = [r for r in bo.reasons if r.status in ("REFUSED", "NOT_EVALUATED")] or [Reason("NOT_EVALUATED", None, f"{bo.block}: {why} is not available (missing {miss})", source)]
        raise _Unavailable("REFUSED" if any(r.status == "REFUSED" for r in rs) else "NOT_EVALUATED", rs)


def _kind_of(bo, name: str) -> str:
    return bo.kinds.get(name, "deterministic_value")


# ====================================================================================================== scope 1 - signal generation and VCO
def _na(name: str, unit: str, why: str, status: str = "NOT_EVALUATED", kind: str = "deterministic_value") -> Derived:
    return Derived(name, None, unit, status, kind, why)


S1_DERIVED_KEYS = ("f_min", "f_max", "span", "slope", "t_rep", "wavelength", "voltage_swing", "bt_product", "range_resolution", "unambiguous_range", "view_window", "view_cover")


def _derived_s1(state: LabState, bo) -> dict:
    """The derived quantities of scope 1 from the B1 result and fmcwsim (dsp_radar). Keys = S1_DERIVED_KEYS plus f_centre / representation / reference_carrier."""
    w = bo.objects["waveform"]
    g = state.generator
    cmps = float(state.propagation.c_mps)
    kind = g.kind
    chirp = isinstance(w, _wf.LinearFMWaveform)
    d = {}

    def put(name, value, unit, status="EVALUATED", note="", k="deterministic_value"):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        d[name] = Derived(name, value, unit, status, k, note)

    put("f_min", bo.value("f_min_hz"), "Hz", note="waveform.Waveform.f_min")
    put("f_max", bo.value("f_max_hz"), "Hz", note="waveform.Waveform.f_max (SFCW: f_0 + (N - 1) df)")
    put("span", bo.value("bandwidth_hz"), "Hz", note="waveform.Waveform.bandwidth = f_max - f_min (CW: 0; SFCW: (N - 1) df, NOT the synthetic bandwidth N df)")
    if chirp:
        put("slope", bo.value("slope_hz_per_s"), "Hz/s", note="S = B / T_c (waveform.ChirpConfig.slope)")
        put("voltage_swing", bo.value("control_voltage_swing_v"), "V", note="V_pp = B / K_v (display arithmetic of two parameters)")
        put("bt_product", float(g.bandwidth_hz) * float(g.chirp_s), "1", note="B T_c (display arithmetic of two parameters): the flat-band MODEL needs it >= 100")
        put("range_resolution", float(_dr.range_resolution_bandwidth(float(g.bandwidth_hz), cmps)), "m", note="dsp_radar.range_resolution_bandwidth: c / (2 B), a nominal SCALE (not a -3 dB width)")
    else:
        why = "defined for the linear sweeps only (sawtooth, triangle)" if kind != "sfcw" else "an SFCW has no continuous slope / control voltage"
        d["slope"] = _na("slope", "Hz/s", why)
        d["voltage_swing"] = _na("voltage_swing", "V", why)
        d["bt_product"] = _na("bt_product", "1", why)
        if kind == "sfcw":
            put("range_resolution", float(_dr.range_resolution_bandwidth(float(w.synthetic_bandwidth), cmps)), "m",
                note="dsp_radar.range_resolution_bandwidth(N df): c / (2 N df), the synthetic-bandwidth resolution scale")
        else:
            d["range_resolution"] = _na("range_resolution", "m", "a CW signal has no bandwidth: no range resolution")
    if kind == "sfcw":
        put("unambiguous_range", float(_dr.range_from_delay(1.0 / float(w.df), cmps)), "m", note="dsp_radar.range_from_delay(1 / df) = c / (2 df): the step profile repeats beyond it")
        put("sfcw_synthetic_bandwidth", float(w.synthetic_bandwidth), "Hz", note="N df (the bandwidth of the step formulation)")
    else:
        d["unambiguous_range"] = _na("unambiguous_range", "m", "defined for stepped frequency only")
    T = float(bo.value("t_rep_s"))
    if math.isfinite(T):
        put("t_rep", T, "s", note="waveform.Waveform.T_rep")
    else:
        d["t_rep"] = _na("t_rep", "s", "a CW signal has no repetition")
    put("wavelength", float(_dr.wavelength(float(bo.value("f_min_hz")), cmps)), "m", note="dsp_radar.wavelength(f_min, c) = c / f_min (the lowest frequency of the sweep)")
    put("f_centre", 0.5 * (float(bo.value("f_min_hz")) + float(bo.value("f_max_hz"))), "Hz", note="band centre (f_min + f_max) / 2 (display arithmetic)")
    if "spectrum_t_obs_s" in bo.derived:
        t_obs = float(bo.value("spectrum_t_obs_s"))
        put("view_window", t_obs, "s", note="N_view / f_s: the generator view window (E1), independent of the IF-rate record")
        if math.isfinite(T):
            put("view_cover", t_obs / T, "1", note="T_obs / T_rep: >= 1 means the window holds a whole repetition")
        else:
            d["view_cover"] = _na("view_cover", "1", "a CW signal has no repetition")
        spec = bo.objects["spectrum"]
        put("representation", spec.representation, "1", k="indicator", note="rf: the real signal; envelope: complex envelope about f_c; baseband: envelope about the band centre")
        put("reference_carrier", float(spec.f_c_hz) if spec.f_c_hz is not None else float("nan"), "Hz", note="f_c of the envelope representation (NaN for rf)")
    else:
        why = "; ".join(r.text for r in bo.reasons if r.status == "REFUSED") or "the generator view window is not available"
        d["view_window"] = _na("view_window", "s", why, "REFUSED")
        d["view_cover"] = _na("view_cover", "1", why, "REFUSED")
    return d


def _warn_f_c_ignored(c: "_Ctx", spec) -> None:
    """A control that does nothing says so: generator.spectrum_f_c_hz is read ONLY by the 'envelope' representation (the engine takes the band centre for 'baseband' and the real
    carrier is the signal itself for 'rf'), so a value set under another representation is IGNORED here (no silent effect)."""
    fc = c.state.generator.spectrum_f_c_hz
    if fc is not None and spec.representation in ("baseband", "rf"):
        used = f"the band centre {float(spec.f_c_hz):.9g} Hz" if spec.f_c_hz is not None else "no reference carrier (the real RF signal)"
        c.warn(f"generator.spectrum_f_c_hz = {float(fc):.9g} Hz is IGNORED in the {spec.representation!r} representation (used: {used}); it applies only to 'envelope'")


def _s1_window_note(spec) -> str:
    return (f"generator VIEW window (E1): {spec.n_samples} samples at {spec.fs_hz:.6g} Hz = {spec.t_obs_s:.6g} s, representation {spec.representation!r}"
            + (f" about f_c = {spec.f_c_hz:.9g} Hz" if spec.f_c_hz is not None else ""))


def _body_s1_freq(c: _Ctx):
    bo, o = c.bo, c.opts
    w = bo.objects["waveform"]
    custom = any(o[k] is not None for k in ("t_start_s", "t_stop_s", "n_points"))
    if not custom:
        t, f = bo.array("law_t_s"), bo.array("law_frequency_hz")
        v = bo.arrays.get("law_control_voltage_v")
        c.call(f"waveform.{type(w).__name__}.inst_frequency (B1 law grid, {t.size} points)")
        c.window["grid"] = "B1 law grid: 3 repetitions (1 ms for CW), 1201 points"
    else:
        dflt = _chain.generator_law_grid(w)
        a = float(dflt[0] if o["t_start_s"] is None else o["t_start_s"])
        b = float(dflt[-1] if o["t_stop_s"] is None else o["t_stop_s"])
        if not b > a:
            raise _refuse("options.t_stop_s", f"t_stop_s must exceed t_start_s (got {a!r} ... {b!r})")
        n = int(_chain.N_LAW if o["n_points"] is None else o["n_points"])
        t = np.linspace(a, b, n)
        f = np.asarray(w.inst_frequency(t), dtype=float)
        v = np.asarray(w.control_voltage(t), dtype=float) if isinstance(w, _wf.LinearFMWaveform) else None
        c.call(f"waveform.{type(w).__name__}.inst_frequency (re-evaluated on {n} points)")
        c.window["grid"] = f"re-evaluated closed-form law on {n} points"
    T = float(bo.value("t_rep_s"))
    c.x_label, c.x_unit = "time t", "s"
    c.window.update(t_start_s=float(t[0]), t_stop_s=float(t[-1]), n_points=int(t.size), repetitions_shown=(float(t[-1] - t[0]) / T if math.isfinite(T) else None),
                    waveform=type(w).__name__, scale=c.state.scale)
    p0 = c.panel("instantaneous frequency", "f(t)")
    c.add("f(t) commanded frequency", t, f, "s", "Hz", panel=p0, source="B1.law_t_s / law_frequency_hz" if not custom else "waveform.inst_frequency")
    if v is not None and o["show_voltage"]:
        p1 = c.panel("control voltage", "v(t)")
        c.add("v(t) control voltage", t, v, "s", "V", panel=p1, source="B1.law_control_voltage_v" if not custom else "waveform.control_voltage",
              note="affine copy of f(t): v = V_0 + (f - f_0) / K_v")
    c.mark("hline", "f_min", y=float(bo.value("f_min_hz")), y_unit="Hz", panel=p0, text="lowest frequency")
    c.mark("hline", "f_max", y=float(bo.value("f_max_hz")), y_unit="Hz", panel=p0, text="highest frequency")
    if "sfcw_step_frequencies_hz" in bo.arrays:
        c.array("sfcw_step_frequencies_hz", bo.array("sfcw_step_frequencies_hz"), "Hz")
    c.derived.update(_derived_s1(c.state, bo))
    c.notes.append("Closed-form law of an ideal linear VCO with instantaneous resets (educational simplification); the vertical segments are the straight line between two samples across a reset.")


def _s1_complex_series(c: _Ctx, t, x, x_unit_t, y_unit, base: str, form: str, rep: str, source: str, *, panel_offset: int = 0, note: str = ""):
    """Add the series of a (possibly complex) window signal: RF real; envelope / baseband real + imaginary parts or modulus + phase. Returns the panel indices."""
    if np.iscomplexobj(x):
        if form == "parts":
            p = c.panel(f"{base} (complex envelope)", "envelope parts")
            c.add(f"{base} real part I", t, x, x_unit_t, y_unit, panel=p, transform="real", source=source, note=note)
            c.add(f"{base} imaginary part Q", t, x, x_unit_t, y_unit, panel=p, transform="imag", source=source, note=note)
            return (p,)
        p = c.panel(f"{base} modulus", "modulus")
        q = c.panel(f"{base} phase", "phase")
        c.add(f"{base} modulus", t, x, x_unit_t, y_unit, panel=p, transform="abs", source=source, note=note)
        c.add(f"{base} phase (wrapped)", t, x, x_unit_t, "rad", panel=q, transform="phase_rad", source=source, note=note)
        return (p, q)
    p = c.panel(f"{base} (real RF signal)", "s(t)")
    c.add(f"{base} RF", t, x, x_unit_t, y_unit, panel=p, source=source, note=note)
    return (p,)


def _body_s1_signal(c: _Ctx):
    bo, o = c.bo, c.opts
    _need_arrays(bo, ("window_t_s", "window_signal_v"), "the generator view window", source="wave_spectrum.signal_spectrum")
    spec = bo.objects["spectrum"]
    w = bo.objects["waveform"]
    t, x = bo.array("window_t_s"), bo.array("window_signal_v")
    unit = "V"
    base = "generator signal"
    src = "B1.window_t_s / window_signal_v"
    if o["scale_by_a_in"]:
        g, a_in = c.state.generator, float(c.state.tx.a_in_v)
        kw = {"phi0": g.phi0_rad}
        if not (g.kind == "cw" and g.phase_model == "vco"):
            kw["model"] = g.phase_model
        tr = _tx.Transmitter(w, _tx.TxConfig(0.0, 0.0, 50.0), A_in=a_in)
        if spec.representation == "rf":
            x = np.asarray(tr.signal(t, fs=spec.fs_hz, strict=True, **kw), dtype=float)
        else:
            x = np.asarray(tr.complex_envelope(t, spec.f_c_hz, fs=spec.fs_hz, strict=True, **kw))
        c.call("transmitter.Transmitter(0 dB, 0 rad).signal / complex_envelope (amplifier INPUT, A_in)")
        base = "signal at amplifier input"
        src = "transmitter.Transmitter(A_in)"
        c.window["amplitude_v"] = a_in
    else:
        c.window["amplitude_v"] = 1.0
        c.notes.append("Unit-amplitude generator output (1 V peak): the amplitude A_in = tx.a_in_v is applied in scope 2 (option 'multiply by A_in' shows it here).")
    c.x_label, c.x_unit = "time t (generator view window)", "s"
    n_full = int(t.size)
    drawn_cycles = None
    if o["n_cycles"] is not None:                                                # the first n cycles at the window start, so single cycles are visible (display window only)
        f_start = float(np.asarray(w.inst_frequency(np.array([float(t[0])])), dtype=float)[0])
        f_osc = abs(f_start if spec.representation == "rf" else f_start - float(spec.f_c_hz))
        if f_osc > 0.0:
            n_keep = min(n_full, max(8, int(math.ceil(float(o["n_cycles"]) * float(spec.fs_hz) / f_osc)) + 1))
            if n_keep < n_full:
                t, x, drawn_cycles = t[:n_keep], x[:n_keep], float(o["n_cycles"])
    _s1_complex_series(c, t, x, "s", unit, base, o["form"], spec.representation, src)
    c.call("wave_spectrum.signal_spectrum (E1) + wave_spectrum._samples: cos(phi) or exp(j (phi - 2 pi f_c t))")
    T = float(bo.value("t_rep_s"))
    _warn_f_c_ignored(c, spec)
    c.window.update(representation=spec.representation, fs_hz=float(spec.fs_hz), n_samples=int(spec.n_samples), t_obs_s=float(spec.t_obs_s),
                    f_c_hz=(float(spec.f_c_hz) if spec.f_c_hz is not None else None), scale=c.state.scale, description=_s1_window_note(spec),
                    cycles_at_f_max=float(bo.value("f_max_hz")) * float(spec.t_obs_s) if spec.representation == "rf" else None,
                    n_samples_drawn=int(t.size), drawn_cycles=drawn_cycles, drawn_t_stop_s=float(t[-1]))
    if drawn_cycles is not None:
        c.notes.append(f"Only the first {drawn_cycles:g} cycles of the view window ({t.size} of {n_full} samples, up to t = {float(t[-1]):.6g} s) are drawn so that single cycles are visible; the spectrum plot uses the whole "
                       "window. Set 'cycles drawn' to none to draw all of it.")
    if math.isfinite(T):
        k = 1
        while k * T < float(t[-1]) and k < 50:
            c.mark("vline", f"repetition boundary {k}", x=k * T, x_unit="s", panel=0, text="end of repetition")
            k += 1
    if spec.representation == "rf":
        c.notes.append("RF representation: the real signal cos(phi(t)); a window of microseconds holds thousands of RF cycles (the picture is decimated for display, the readout is exact).")
    else:
        c.notes.append(f"Equivalent baseband (complex envelope) about the reference carrier f_c = {spec.f_c_hz:.9g} Hz: the same physical signal as the RF one (s = Re{{envelope exp(j 2 pi f_c t)}}); "
                       "f_c is a CHOICE of the representation, the envelope phase is meaningful only together with it.")
    c.derived.update({k: v for k, v in _derived_s1(c.state, bo).items() if k in ("representation", "reference_carrier", "view_window", "view_cover", "f_min", "f_max", "t_rep")})
    if spec.representation == "rf":
        c.val("window_cycles_at_f_max", c.window["cycles_at_f_max"], "1", note="RF cycles of the highest frequency inside the window (display arithmetic)")


def _line_aliasing_estimate(state: LabState, w, bo, spec):
    """LineSpectrum.aliasing_estimate_v of the lines drawn by the spectrum plot (the same engine call as B1: wave_spectrum.line_spectrum with the generator's phase model / phase / carrier),
    or None when the engine did not evaluate it (None: 2 fs above MAX_SAMPLES, or a CW line that is exact)."""
    g = state.generator
    kw = {}
    if g.spectrum_representation == "envelope":
        kw["f_c_hz"] = g.spectrum_f_c_hz if g.spectrum_f_c_hz is not None else _ws.baseband_carrier(w)
    try:
        ls = _ws.line_spectrum(w, g.spectrum_fs_hz, representation=g.spectrum_representation, amplitude_v=1.0, phi0_rad=g.phi0_rad, strict=True, model=g.phase_model, **kw)
    except _ws.WaveSpectrumRefusal:
        return None
    est = ls.aliasing_estimate_v
    return None if est is None else float(est)


def _body_s1_spectrum(c: _Ctx):
    bo, o = c.bo, c.opts
    _need_arrays(bo, ("spectrum_freq_hz", "spectrum_amplitude_v"), "the generator spectrum", source="wave_spectrum.signal_spectrum")
    spec = bo.objects["spectrum"]
    w = bo.objects["waveform"]
    rep = spec.representation
    fc = float(spec.f_c_hz) if spec.f_c_hz is not None else 0.0
    shift = 0.0
    if o["axis"] == "rf_equivalent":
        if rep == "rf":
            raise _refuse("options.axis", "'rf_equivalent' applies to the envelope / baseband representations ('rf' is already absolute)")
        shift = fc
    f = bo.array("spectrum_freq_hz") if shift == 0.0 else _ro(shift + bo.array("spectrum_freq_hz"))
    c.x_label = "frequency f" + (" (absolute RF)" if rep == "rf" else (" (RF-equivalent f_c + f)" if shift else " (offset f - f_c)"))
    c.x_unit = "Hz"
    quantity = o["quantity"]
    p0 = c.panel("spectrum of the generated signal", "amplitude spectrum" if quantity == "amplitude" else "power spectral density")
    if quantity == "amplitude":
        c.add("amplitude spectrum", f, bo.array("spectrum_amplitude_v"), "Hz", "V", panel=p0, transform="db20", source="B1.spectrum_amplitude_v",
              note="|DFT| / sum(w): a bin-centred tone of peak amplitude A reads A (RF: one-sided)")
        if o["show_lines"] and "line_freq_hz" in bo.arrays:
            lf = bo.array("line_freq_hz")
            c.add("Fourier-series lines", lf if shift == 0.0 else _ro(shift + lf), bo.array("line_amplitude_v"), "Hz", "V", panel=p0, kind=_kind_of(bo, "line_amplitude_v"),
                  transform="db20", style="stem", source="B1.line_freq_hz / line_amplitude_v",
                  note="lines of the SAMPLED repetition (E1 line_spectrum: the DFT of one repetition at the view rate, not a windowed record); numerical, with aliasing of the reset skirts: "
                       "the self-convergence estimate is the derived 'line_aliasing_estimate' (exact only for a CW line)")
            est = _line_aliasing_estimate(c.state, w, bo, spec)
            if est is not None:
                c.val("line_aliasing_estimate", est, "V", "DERIVED_CONDITIONAL", "estimate",
                      note="largest difference between the plotted lines and the same series at twice the sampling rate (wave_spectrum.LineSpectrum.aliasing_estimate_v): an ESTIMATE of the numerical (aliasing) "
                           "error of the line amplitudes, not a bound")
    else:
        c.add("power spectral density", f, bo.array("spectrum_psd_v2_per_hz"), "Hz", "V^2/Hz", panel=p0, transform="db10", source="B1.spectrum_psd_v2_per_hz",
              note="modified periodogram of the windowed record")
    lo, hi = float(bo.value("f_min_hz")), float(bo.value("f_max_hz"))
    lo_ax, hi_ax = (lo, hi) if rep == "rf" else (lo - fc, hi - fc)             # band edges on the axis of the spectrum object (absolute RF or offset from f_c)
    T = float(bo.value("t_rep_s"))
    snap_note = " (the window is a SNAPSHOT of a part of one repetition: the spectrum shows the instantaneous frequency, NOT this band)" if (math.isfinite(T) and spec.t_obs_s < T) else ""
    c.mark("vline", "f_min (nominal band edge)", x=lo_ax + shift, x_unit="Hz", panel=p0, text="lowest frequency of the sweep" + snap_note)
    c.mark("vline", "f_max (nominal band edge)", x=hi_ax + shift, x_unit="Hz", panel=p0, text="highest frequency of the sweep" + snap_note)
    cover = float(spec.t_obs_s) / T if math.isfinite(T) else float("nan")
    _warn_f_c_ignored(c, spec)
    c.window.update(representation=rep, fs_hz=float(spec.fs_hz), n_samples=int(spec.n_samples), n_fft=int(spec.n_fft), t_obs_s=float(spec.t_obs_s), window=spec.window_name,
                    f_c_hz=(float(spec.f_c_hz) if spec.f_c_hz is not None else None), axis=spec.axis_kind if not shift else "RF-equivalent frequency f_c + f [Hz]",
                    cover=cover, scale=c.state.scale, description=_s1_window_note(spec))
    c.call("wave_spectrum.signal_spectrum (E1) amplitude_spectrum / periodogram")
    c.derived.update({k: v for k, v in _derived_s1(c.state, bo).items() if k in ("f_min", "f_max", "span", "representation", "reference_carrier", "view_window", "view_cover", "t_rep")})
    c.val("resolution_cell", float(spec.bin_spacing_hz), "Hz", note="1 / T_obs (zero padding never improves it): wave_spectrum.SignalSpectrum.bin_spacing_hz")
    c.val("grid_spacing", float(spec.grid_spacing_hz), "Hz", note="fs / n_fft: NOT a resolution")
    c.val("mainlobe_3db", float(spec.mainlobe_3db_hz), "Hz", note=f"-3 dB main-lobe width of the {spec.window_name!r} window for this T_obs")
    c.val("total_power", float(spec.total_power_v2), "V^2", note="window-weighted mean power of the record (unit-amplitude generator)")
    c.val("aliasing_guard", spec.aliasing_guard_status, "1", kind="indicator", note=f"fs / (2 max|f - f_c|) = {spec.nyquist_ratio:.6g}")
    c.val("window", spec.window_name, "1", kind="indicator")
    snapshot = math.isfinite(T) and spec.t_obs_s < T
    if snapshot:
        why = "the window is a SNAPSHOT of a part of one repetition: a band statement needs a window of at least one repetition (generator view: use suggest_view or a longer window)"
        c.val("band_power_fraction", None, "1", "NOT_EVALUATED", "estimate", note=why)
        c.val("occupied_bandwidth_99", None, "Hz", "NOT_EVALUATED", "estimate", note=why)
    else:
        try:
            bp = _ws.power_in_band(spec, lo_ax, hi_ax)
            c.val("band_power_fraction", float(bp.fraction_of_total), "1", "DERIVED_CONDITIONAL", "estimate",
                  note="fraction of the record's power inside [f_min, f_max] (wave_spectrum.power_in_band); valid when the window covers whole repetitions of a sweep")
            ob = _ws.occupied_bandwidth(spec, 0.99)
            c.val("occupied_bandwidth_99", float(ob.bandwidth_hz), "Hz", "DERIVED_CONDITIONAL", "estimate",
                  note="width holding 99 % of the record's power (wave_spectrum.occupied_bandwidth); valid when the window covers whole repetitions of a sweep")
            c.call("wave_spectrum.power_in_band / occupied_bandwidth")
        except _ws.WaveSpectrumRefusal as exc:
            c.val("band_power_fraction", None, "1", "NOT_EVALUATED", note=str(exc))
    if isinstance(w, _wf.LinearFMWaveform) and o["show_model"]:
        try:
            m = _ws.stationary_phase_prediction(w, 1.0, rep)
            c.call("wave_spectrum.stationary_phase_prediction (MODEL)")
            applicable = m.model_validity_status == "MODEL_APPLICABLE"
            rect = spec.window_name == "rectangular"
            if applicable and not rect:
                # a sweep visits every frequency at a known time, so a time window multiplies the plateau by w(t(f))^2 (time-frequency mapping, not leakage): the model level is that of the RECTANGULAR window
                c.val("band_density_model", float(m.density_v2_per_hz), "V^2/Hz", "DERIVED_CONDITIONAL", "model_prediction",
                      note=f"level of the RECTANGULAR window; the {spec.window_name!r} window tapers the plateau (it is neither flat nor at this level: mean(PSD) of the central tenth is about 0.67 x this level "
                           "for Hann over two repetitions at B T_c = 1000, 1.28 x at the band edges, EMPIRICAL); choose the rectangular window to compare. " + m.model_validity_status)
                if quantity == "psd":
                    c.warn(f"band-density MODEL not drawn: the {spec.window_name!r} time window shapes the plateau of a swept signal (each frequency is visited at one time and weighted by the window there); "
                           "only the rectangular window gives the flat level A^2/(2B) x duty")
            else:
                c.val("band_density_model", float(m.density_v2_per_hz), "V^2/Hz", "MODEL" if applicable else "NOT_EVALUATED", "model_prediction", note=m.model_validity_status)
            c.val("time_bandwidth_product", float(m.time_bandwidth_product), "1", note="B T_c")
            if applicable and rect and quantity == "psd":
                xs = np.array([lo_ax + shift, hi_ax + shift])
                c.add("band density MODEL", xs, np.full(2, float(m.density_v2_per_hz)), "Hz", "V^2/Hz", panel=p0, kind="model_prediction", transform="db10", source="wave_spectrum.stationary_phase_prediction",
                      note="flat plateau A^2 / (2 B) (RF) or A^2 / B (envelope), times the duty; valid for B T_c >> 1 as a many-bin average")
        except _ws.WaveSpectrumRefusal as exc:
            c.val("band_density_model", None, "V^2/Hz", "NOT_EVALUATED", note=str(exc))
    if "line_spectrum_status" in bo.derived and bo.derived["line_spectrum_status"].status != "EVALUATED" and o["show_lines"] and quantity == "amplitude":
        c.val("line_spectrum", None, "V", "NOT_EVALUATED", "indicator", note=bo.derived["line_spectrum_status"].value)
    c.notes.append("A finite record: the resolution cell is 1 / T_obs; swept signals are not band-limited to [f_min, f_max]; levels near the numerical floor are FFT rounding, not signal.")


# ====================================================================================================== scope 2 - transmission (amplifier and antenna)
S2_DERIVED_KEYS = ("a_in", "a_out", "p_in", "p_t", "p_t_dbm", "p_rad", "p_loss", "gain_pa_db", "gain_t_dbi", "eirp", "eirp_dbm", "u_max", "d_pattern_dbi", "hpbw_az", "hpbw_el", "r_far_field",
                   # C2a: the feed-line budget of the EQUIVALENT configuration (C1 B2 values) and the polarization of the link
                   "p_pa_out", "line_loss_db", "p_line_loss", "p_loss_total", "plf_link")
# (p_antenna_loss = p_loss, directivity_declared_dbi, efficiency and polarization_model are always present too, as extras of the table: they are not quantities of the text module)
S2_POLARIZATION_KEYS = ("polarization_model", "pol_tx_state", "pol_rx_state", "plf_link", "plf_link_db", "plf_cross_polar")
POLARIZATION_FIELDS = ("rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg", "rx.pol_rx_state", "rx.pol_rx_angle_deg", "rx.pol_factor")
_NO_CHAIN = "no declared transmit chain (tx.chain_declared False): there is no amplifier output and no feed line; the engine default stage acts (0 dB, 0 dBi, eta = 1)"


def _derived_s2_budget(state: LabState, bo) -> dict:
    """C2a: the feed-line rows of the scope-2 budget. The engine budget of B2 is tx_chain.PowerBudget of the EQUIVALENT configuration (TxConfig(gain_db - line_loss_db), C1): its P_t is
    the power AT THE ANTENNA TERMINALS, P_rad = eta P_t, P_loss = (1 - eta) P_t, EIRP = G_t P_t. The amplifier output P_PA = P_t 10^(L/10), the line dissipation P_PA - P_t and the total
    dissipation are the C1 display arithmetic of lab_chain on that same budget (no physics here; read from the block). Keys p_pa_out, line_loss_db, gain_pa_nominal_db, p_line_loss,
    p_antenna_loss, p_loss_total."""
    d = {}
    if state.tx.chain_declared and "p_pa_out_w" in bo.derived:
        for key, src, unit, note in (("p_pa_out", "p_pa_out_w", "W", "P_PA = G_p P_in: power at the AMPLIFIER OUTPUT, before the feed line (= P_t 10^(L_line/10); lab_chain B2, display arithmetic on tx_chain.PowerBudget)"),
                                     ("line_loss_db", "line_loss_db", "dB", "L_line: matched dissipative feed line between the amplifier and the antenna (tx.line_loss_db); folded into the equivalent amplifier gain G_PA - L_line"),
                                     ("gain_pa_nominal_db", "gain_pa_nominal_db", "dB", "G_PA of the amplifier itself (tx.gain_db); 'gain_pa_db' is the equivalent G_PA - L_line the engine evaluates"),
                                     ("p_line_loss", "p_line_loss_w", "W", "P_line = P_PA - P_t: dissipated in the feed line"),
                                     ("p_antenna_loss", "p_antenna_loss_w", "W", "(1 - eta) P_t: dissipated in the antenna (tx_chain.PowerBudget.P_loss)"),
                                     ("p_loss_total", "p_dissipated_total_w", "W", "P_line + (1 - eta) P_t = P_PA - P_rad: everything that is NOT radiated (line + antenna)")):
            v = bo.value(src)
            d[key] = Derived(key, v.item() if isinstance(v, (np.floating, np.integer)) else v, unit, "EVALUATED", "parameter" if key in ("line_loss_db", "gain_pa_nominal_db") else "deterministic_value", note)
    else:
        why = _NO_CHAIN if not state.tx.chain_declared else "the block carries no feed-line budget"
        for key, unit in (("p_pa_out", "W"), ("line_loss_db", "dB"), ("gain_pa_nominal_db", "dB"), ("p_line_loss", "W")):
            d[key] = _na(key, unit, why)
        p_loss = float(bo.value("p_loss_w")) if "p_loss_w" in bo.derived else None
        d["p_antenna_loss"] = Derived("p_antenna_loss", p_loss, "W", "EVALUATED" if p_loss is not None else "NOT_EVALUATED", "deterministic_value", "(1 - eta) P_t of the engine default antenna (eta = 1)")
        d["p_loss_total"] = Derived("p_loss_total", p_loss, "W", "EVALUATED" if p_loss is not None else "NOT_EVALUATED", "deterministic_value", "no feed line: only the antenna dissipation")
    return d


def _derived_s2_polarization(state: LabState) -> dict:
    """C2a: the polarization of the link as the engine sees it (one value reaches antenna_pattern.effective_target_reflection: lab_chain.effective_plf). 'scalar': the scalar rx.pol_factor
    of scope 5 (no state is defined); 'states': polarization.monostatic_link(transmit state, receive state, ScatteringMatrix.identity()) (lab_core.polarization_link: odd-bounce target, the
    only scattering exposed), whose PLF REPLACES rx.pol_factor (never both). Keys S2_POLARIZATION_KEYS. A pure function of the rx polarization fields (POLARIZATION_FIELDS): plot_hash of
    the pattern plot reads them."""
    rx = state.rx
    d = {"polarization_model": Derived("polarization_model", rx.polarization_model, "1", "EVALUATED", "indicator",
                                       "'scalar': PLF = rx.pol_factor (scope 5); 'states': PLF DERIVED from the transmit and receive polarization states (polarization.monostatic_link, odd-bounce target)")}
    plf = float(_chain.effective_plf(state))
    if rx.polarization_model == "states":
        link = L.polarization_link(rx)
        for key, side, kind, ang in (("pol_tx_state", "transmit", rx.pol_tx_state, rx.pol_tx_angle_deg), ("pol_rx_state", "receive", rx.pol_rx_state, rx.pol_rx_angle_deg)):
            s = link.tx if key == "pol_tx_state" else link.rx
            j = s.jones
            jx, jy = complex(j[0]), complex(j[1])
            txt = (f"linear {ang:g} deg" if kind == "linear" else kind) + f": Jones ({jx.real:.4g}{jx.imag:+.4g}j, {jy.real:.4g}{jy.imag:+.4g}j), sense {s.sense}"
            d[key] = Derived(key, txt, "1", "EVALUATED", "parameter",
                             f"polarization.PolarizationState of the {side} antenna (IEEE sense; own-propagation naming)" + (" -- the receive state is set in scope 5 (rx.pol_rx_state)" if key == "pol_rx_state" else ""))
        d["plf_link"] = Derived("plf_link", plf, "1", "MODEL", "model_prediction",
                                "polarization.monostatic_link(tx, rx, ScatteringMatrix.identity()).plf: the ONE polarization loss factor fed to the echo (it replaces rx.pol_factor, never both)")
        d["plf_cross_polar"] = Derived("plf_cross_polar", float(link.plf_cross_polar_antenna), "1", "MODEL", "model_prediction",
                                       "PLF of the orthogonal receive state: plf + plf_cross_polar = reflected power fraction (1 for the identity target): energy conservation")
    else:
        why = "scalar model: no polarization state is defined; the PLF is the scalar rx.pol_factor of scope 5"
        d["pol_tx_state"] = _na("pol_tx_state", "1", why, kind="indicator")
        d["pol_rx_state"] = _na("pol_rx_state", "1", why, kind="indicator")
        d["plf_link"] = Derived("plf_link", plf, "1", "EVALUATED", "parameter", "the scalar rx.pol_factor (scope 5): the ONE polarization loss factor fed to the echo")
        d["plf_cross_polar"] = _na("plf_cross_polar", "1", why)
    if plf > 0.0:
        d["plf_link_db"] = Derived("plf_link_db", 10.0 * math.log10(plf), "dB", d["plf_link"].status, d["plf_link"].kind, "10 log10 PLF: the change of the echo POWER (display arithmetic)")
    else:
        d["plf_link_db"] = _na("plf_link_db", "dB", "PLF = 0: no echo (REFUSED by the zero-echo rule L-ZERO-ECHO-PLF of scope 5)")
    return d


def _derived_s2(state: LabState, bo) -> dict:
    """Derived quantities of scope 2 from the B2 result (tx_chain.PowerBudget, antenna_pattern characteristics). Keys: S2_DERIVED_KEYS plus extras and, per enabled target,
    '<id>.pattern_factor_tx', '<id>.eirp_toward_w', '<id>.gain_toward_dbi', '<id>.off_boresight_deg'."""
    d = {}

    def put(name, value, unit, status="EVALUATED", note="", k="deterministic_value"):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        d[name] = Derived(name, value, unit, status, k, note)

    for key, src, unit, note in (("a_in", "a_in_v", "V", "tx_chain.PowerBudget.A_in: peak amplitude at the amplifier input"),
                                 ("a_out", "a_out_v", "V", "tx_chain.PowerBudget.A_out = g A_in: peak amplitude at the antenna terminals"),
                                 ("p_in", "p_in_w", "W", "A_in^2 / (2 R_load)"), ("p_t", "p_t_w", "W", "A_out^2 / (2 R_load) = G_p P_in / L_line (G_p = 10^(G_PA/10), L_line = 10^(L_dB/10); the engine evaluates the equivalent amplifier G_PA - L_dB): carrier power at the antenna terminals"),
                                 ("p_rad", "p_rad_w", "W", "eta P_t: power delivered to space by the antenna"), ("p_loss", "p_loss_w", "W", "(1 - eta) P_t: dissipated in the antenna"),
                                 ("gain_pa_db", "gain_pa_db", "dB", "power gain of the equivalent amplifier G_PA - L_dB (= tx.gain_db without a feed line)"), ("gain_t_dbi", "gain_t_dbi", "dBi", "G_t = eta D (dB)"),
                                 ("eirp", "eirp_w", "W", "EIRP = G_t P_t: an equivalent power, not a power that flows"), ("p_t_dbm", "p_t_dbm", "dBm", "10 log10(P_t / 1 mW)"),
                                 ("eirp_dbm", "eirp_dbm", "dBm", "10 log10(EIRP / 1 mW)")):
        if src in bo.derived:
            put(key, bo.value(src), unit, note=note)
        else:
            d[key] = _na(key, unit, "not available for this configuration")
    put("u_max", float(bo.value("eirp_w")) / (4.0 * math.pi), "W/sr", note="EIRP / (4 pi): the peak radiation intensity (display arithmetic)")
    put("amplitude_gain", float(bo.value("amplitude_gain")), "1", note="g = 10^((G_PA - L_dB)/20): tx_chain voltage gain of the equivalent amplifier (amplifier and feed line)")
    put("insertion_phase", float(bo.value("insertion_phase_rad")), "rad", note="constant insertion phase theta of the amplifier")
    put("directivity_declared_dbi", float(bo.value("directivity_dbi")), "dBi", note="D of the antenna block (the declared peak value)")
    put("efficiency", float(bo.value("efficiency")), "1", note="eta")
    put("pattern", bo.value("pattern"), "1", "EVALUATED" if bo.value("pattern") == "none" else "MODEL", k="indicator",
        note="'none': factor 1 in every direction (NOT an isotropic antenna)" if bo.value("pattern") == "none" else "idealized far-field aperture pattern without phase (E2)")
    pat = bo.objects.get("tx_pattern")
    if state.tx.pattern != "none" and pat is not None:
        try:
            ch = pat.characterize()
            if ch.directivity_dbi is not None:
                put("d_pattern_dbi", ch.directivity_dbi, "dBi", "MODEL", "antenna_pattern.AntennaPattern.directivity: 4 pi / solid angle of the pattern (an independent input of the declared D)",
                    k="model_prediction")
            else:
                d["d_pattern_dbi"] = _na("d_pattern_dbi", "dBi", str(ch.not_evaluated.get("directivity", "not evaluable")))
            for key, val, nm in (("hpbw_az", ch.beamwidth_azimuth_rad, "azimuth"), ("hpbw_el", ch.beamwidth_elevation_rad, "elevation")):
                if val is not None:
                    put(key, val, "rad", "MODEL", f"half-power beamwidth of the {nm} cut (antenna_pattern.AntennaPattern.beamwidth_3db)", k="model_prediction")
                else:
                    d[key] = _na(key, "rad", ch.not_evaluated.get(f"beamwidth_{nm}", "no half-power points in the front half-space"))
            for key, val, nm in (("sll_az_db", ch.sidelobe_azimuth_db, "azimuth"), ("sll_el_db", ch.sidelobe_elevation_db, "elevation")):
                if val is not None:
                    put(key, val, "dB", "MODEL", f"peak side-lobe level of the {nm} cut (antenna_pattern.AntennaPattern.sidelobe_level_db)", k="model_prediction")
                else:
                    d[key] = _na(key, "dB", ch.not_evaluated.get(f"sidelobe_{nm}", "no side lobe in the front half-space"))
            if ch.directivity_dbi is not None:
                put("directivity_difference_db", float(bo.value("directivity_dbi")) - float(ch.directivity_dbi), "dB", "MODEL", k="model_prediction",
                    note="D declared - D of the pattern (ADVISORY: the lab keeps the two independent; |difference| > 1 dB is flagged by the validity table)")
            if "far_field_distance_m" in bo.derived and not _scaled_far_field(effective_state(state, "B2")):
                put("r_far_field", bo.value("far_field_distance_m"), "m", "MODEL", "radar_equation.far_field_distance: 2 d^2 / lambda", k="model_prediction")
            elif "far_field_distance_m" in bo.derived:                             # V2 fix V1-01: the scaled scene shows the refusal's closed form (one number per concept)
                r_ff_sc = _s2_r_far_field_m(state, bo)
                if r_ff_sc is not None:
                    put("r_far_field", r_ff_sc, "m", "MODEL", _R_FF_SCALED_NOTE, k="model_prediction")
                else:
                    d["r_far_field"] = _na("r_far_field", "m", "scaled scene: the far-field distance " + _R_FF_SCALED_TEXT + " needs an enabled target with a peak speed below c")
            else:
                d["r_far_field"] = _na("r_far_field", "m", "no aperture size")
        except (ValueError, TypeError, _ap.PatternRefusal) as exc:
            for key, unit in (("d_pattern_dbi", "dBi"), ("hpbw_az", "rad"), ("hpbw_el", "rad"), ("r_far_field", "m")):
                d[key] = _na(key, unit, str(exc), "REFUSED")
    else:
        for key, unit in (("d_pattern_dbi", "dBi"), ("hpbw_az", "rad"), ("hpbw_el", "rad"), ("r_far_field", "m")):
            d[key] = _na(key, unit, "pattern 'none': no angular information (factor 1 in every direction)")
    d.update(_derived_s2_budget(state, bo))
    if "target_pattern_factor_tx" in bo.arrays and pat is not None:
        ft = bo.array("target_pattern_factor_tx")
        gt = float(bo.value("gain_t_dbi"))
        placed = _placed_tx(pat, state)                    # C2a: rotation-aware (the factor array of B2 was evaluated with this very placement)
        for i, t in enumerate(state.targets.enabled[:ft.size]):
            with np.errstate(divide="ignore"):
                gdbi = gt + 10.0 * math.log10(float(ft[i])) if ft[i] > 0 else float("-inf")
            r_ff = _s2_r_far_field_m(state, bo)                                  # V2 fix V1-01: the B2 value on the lab-class scene, the refusal's closed form on the scaled one
            ffn = _near_field_note(float(t.range_m), r_ff, _r_ff_text(state))
            st_i = _far_field_cond("EVALUATED" if state.tx.pattern == "none" else "MODEL", float(t.range_m), r_ff)
            put(f"{t.id}.pattern_factor_tx", float(ft[i]), "1", st_i, note="normalised power pattern toward the target (antenna_pattern.PlacedAntenna.pattern_factor)" + ffn,
                k="deterministic_value" if state.tx.pattern == "none" else "model_prediction")
            put(f"{t.id}.eirp_toward_w", float(bo.array("target_eirp_w")[i]), "W", st_i, note="EIRP x pattern factor toward the target" + ffn,
                k="deterministic_value" if state.tx.pattern == "none" else "model_prediction")
            put(f"{t.id}.gain_toward_dbi", gdbi, "dBi", "EVALUATED" if state.tx.pattern == "none" else "MODEL", note="G_t + 10 log10 F toward the target (display arithmetic)")
            put(f"{t.id}.off_boresight_deg", float(np.degrees(placed.off_boresight_angle(_chain._direction(t)))), "deg", note="angle between the boresight and the target direction (antenna_pattern.PlacedAntenna.off_boresight_angle)")
            if L.antenna_orientation(state.tx) is not None:          # C2a: a rotated boresight: where the target sits on the antenna-frame cuts
                az_a, el_a = _antenna_frame_angles_deg(placed, t)
                put(f"{t.id}.antenna_azimuth_deg", az_a, "deg", note="azimuth of the target direction in the ANTENNA frame (PlacedAntenna.direction_in_antenna_frame): its position on the azimuth cut")
                put(f"{t.id}.antenna_elevation_deg", el_a, "deg", note="elevation of the target direction in the ANTENNA frame: its position on the elevation cut")
    return d


def _body_s2_signals(c: _Ctx):
    bo, o = c.bo, c.opts
    _need_arrays(bo, ("tx_window_t_s", "tx_before_signal_v", "tx_after_signal_v"), "the TX signal window", source="ext_chain._generator_stage")
    gs = bo.objects["generator_stage"]
    spec = gs.spectrum
    t, xb, xa = bo.array("tx_window_t_s"), bo.array("tx_before_signal_v"), bo.array("tx_after_signal_v")
    c.x_label, c.x_unit = "time t (generator view window)", "s"
    cplx = np.iscomplexobj(xa)
    form = o["form"]
    lab_b, lab_a = "before TX (amplifier input)", "after TX (antenna terminals)"
    if not cplx:
        p = c.panel("signal before and after the transmitter (real RF)", "s(t)")
        c.add(lab_b, t, xb, "s", "V", panel=p, source="B2.tx_before_signal_v")
        c.add(lab_a, t, xa, "s", "V", panel=p, source="B2.tx_after_signal_v")
    elif form == "parts":
        p0, p1 = c.panel("real part (I) of the complex envelope", "Re"), c.panel("imaginary part (Q) of the complex envelope", "Im")
        for lab, x, src in ((lab_b, xb, "B2.tx_before_signal_v"), (lab_a, xa, "B2.tx_after_signal_v")):
            c.add(f"{lab} I", t, x, "s", "V", panel=p0, transform="real", source=src)
            c.add(f"{lab} Q", t, x, "s", "V", panel=p1, transform="imag", source=src)
    else:
        p0, p1 = c.panel("modulus of the complex envelope", "modulus"), c.panel("phase of the complex envelope", "phase")
        for lab, x, src in ((lab_b, xb, "B2.tx_before_signal_v"), (lab_a, xa, "B2.tx_after_signal_v")):
            c.add(f"{lab} modulus", t, x, "s", "V", panel=p0, transform="abs", source=src)
            c.add(f"{lab} phase (wrapped)", t, x, "s", "rad", panel=p1, transform="phase_rad", source=src)
    c.call("ext_chain._generator_stage: tx_chain.TransmitChain signal / complex_envelope on the generator view window; transmitter.Transmitter(0 dB, 0 rad) for 'before'")
    _warn_f_c_ignored(c, spec)
    c.window.update(representation=spec.representation, fs_hz=float(spec.fs_hz), n_samples=int(spec.n_samples), t_obs_s=float(spec.t_obs_s),
                    f_c_hz=(float(spec.f_c_hz) if spec.f_c_hz is not None else None), scale=c.state.scale, description=_s1_window_note(spec),
                    shared_with="the generator view window of scope 1 (generator.spectrum_*)")
    c.derived.update({k: v for k, v in _derived_s2(c.state, bo).items() if "." not in k})          # the per-target quantities belong to the pattern plot
    f_ref = float(bo.arrays["law_frequency_hz"][0]) if "law_frequency_hz" in bo.arrays else float("nan")
    th = float(bo.value("insertion_phase_rad"))
    if f_ref > 0:
        c.val("insertion_time_advance", th / (2.0 * math.pi * f_ref), "s", note="theta / (2 pi f) evaluated at f = f(0) = f_min (display arithmetic): the carrier advance of a constant phase for a CW or narrow-band signal; on a sweep the equivalent advance changes with f(t) (smaller at higher f), the phase advance theta is the constant")
    c.notes.append("Ideal linear, memoryless amplifier with constant gain and insertion phase, matched terminals; the antenna acts on the radiated power, not on this voltage.")


def _before_spectrum(bo, c: _Ctx):
    """The E1 spectrum of the amplifier INPUT signal on the very window of the 'after' spectrum (same engine call as ext_chain._generator_stage with amplitude A_in and without the
    insertion phase)."""
    gs = bo.objects["generator_stage"]
    sp = gs.spectrum
    scene = bo.objects["scene"]
    w = scene.waveform
    kw = {}
    if scene.phase_model is not None:
        kw["model"] = scene.phase_model
    f_c = sp.f_c_hz if sp.representation == "envelope" else None
    out = _ws.signal_spectrum(w, sp.fs_hz, representation=sp.representation, n_samples=sp.n_samples, t0_s=sp.t0_s, amplitude_v=gs.budget.A_in, phi0_rad=scene.phi0, f_c_hz=f_c,
                              window=sp.window_name, strict=True, **kw)
    c.call("wave_spectrum.signal_spectrum (E1) of the amplifier INPUT (amplitude A_in, no insertion phase) on the window of the 'after' spectrum")
    return out


def _body_s2_spectra(c: _Ctx):
    bo, o = c.bo, c.opts
    _need_arrays(bo, ("tx_spectrum_freq_hz", "tx_spectrum_amplitude_v"), "the TX spectrum", source="ext_chain._generator_stage")
    gs = bo.objects["generator_stage"]
    sp = gs.spectrum
    bef = _before_spectrum(bo, c)
    rep = sp.representation
    shift = 0.0
    if o["axis"] == "rf_equivalent":
        if rep == "rf":
            raise _refuse("options.axis", "'rf_equivalent' applies to the envelope / baseband representations ('rf' is already absolute)")
        shift = float(sp.f_c_hz)
    fa = bo.array("tx_spectrum_freq_hz")
    fa = fa if shift == 0.0 else _ro(shift + fa)
    fb = bef.freq_hz if shift == 0.0 else _ro(shift + bef.freq_hz)
    c.x_label = "frequency f" + (" (absolute RF)" if rep == "rf" else (" (RF-equivalent f_c + f)" if shift else " (offset f - f_c)"))
    c.x_unit = "Hz"
    q = o["quantity"]
    p0 = c.panel("spectra before and after the transmitter", "amplitude spectrum" if q == "amplitude" else "power spectral density")
    if q == "amplitude":
        c.add("before TX spectrum", fb, bef.amplitude_spectrum_v, "Hz", "V", panel=p0, transform="db20", source="wave_spectrum.signal_spectrum(A_in)")
        c.add("after TX spectrum", fa, bo.array("tx_spectrum_amplitude_v"), "Hz", "V", panel=p0, transform="db20", source="B2.tx_spectrum_amplitude_v")
    else:
        c.add("before TX spectrum", fb, bef.psd_v2_per_hz, "Hz", "V^2/Hz", panel=p0, transform="db10", source="wave_spectrum.signal_spectrum(A_in)")
        c.add("after TX spectrum", fa, bo.array("tx_spectrum_psd_v2_per_hz"), "Hz", "V^2/Hz", panel=p0, transform="db10", source="B2.tx_spectrum_psd_v2_per_hz")
    ab, aa = np.asarray(bef.amplitude_spectrum_v, dtype=float), np.asarray(bo.array("tx_spectrum_amplitude_v"), dtype=float)
    sel = ab >= 1.0e-6 * float(np.max(ab))
    with np.errstate(divide="ignore", invalid="ignore"):
        gain_db = 20.0 * np.log10(aa[sel] / ab[sel])
    gain_db = gain_db[np.isfinite(gain_db)]
    g_eng = float(bo.value("gain_pa_db"))
    if gain_db.size:
        med = float(np.median(gain_db))
        c.val("gain_from_spectra_db", med, "dB", "EVALUATED", "estimate", note="median over the bins within 120 dB of the peak of 20 log10(|after| / |before|): the vertical distance of the two curves (display arithmetic of two engine spectra)")
        c.val("gain_from_spectra_spread_db", float(np.max(np.abs(gain_db - med))), "dB", "EVALUATED", "estimate", note="largest deviation of that ratio from its median over the same bins (FFT rounding)")
    c.val("gain_pa_db_engine", g_eng, "dB", note="tx_chain power gain of the equivalent amplifier G_PA - L_dB (the value the vertical distance must equal)")
    _warn_f_c_ignored(c, sp)
    c.window.update(representation=rep, fs_hz=float(sp.fs_hz), n_samples=int(sp.n_samples), n_fft=int(sp.n_fft), t_obs_s=float(sp.t_obs_s), window=sp.window_name,
                    f_c_hz=(float(sp.f_c_hz) if sp.f_c_hz is not None else None), scale=c.state.scale, description=_s1_window_note(sp), shared_with="the generator view window of scope 1")
    c.derived.update({k: v for k, v in _derived_s2(c.state, bo).items() if k in ("a_in", "a_out", "gain_pa_db", "amplitude_gain", "insertion_phase", "p_in", "p_t")})
    c.val("resolution_cell", float(sp.bin_spacing_hz), "Hz", note="1 / T_obs (shared with scope 1; zero padding never improves it)")
    c.notes.append("A linear, memoryless amplifier scales the whole spectrum by g and creates no new frequency; the absence of harmonics is a property of the MODEL, not of any amplifier.")


def _body_s2_pattern(c: _Ctx):
    bo, o = c.bo, c.opts
    names = ("pattern_angle_rad", "pattern_azimuth_power", "pattern_elevation_power", "pattern_azimuth_gain_dbi", "pattern_elevation_gain_dbi")
    _need_arrays(bo, names, "the pattern cuts", source="antenna_pattern")
    pat = bo.objects["tx_pattern"]
    g_t = float(bo.value("gain_t_dbi"))
    q = o["quantity"]
    if o["n_angles"] is None:
        alpha = bo.array("pattern_angle_rad")
        f_az, f_el = bo.array("pattern_azimuth_power"), bo.array("pattern_elevation_power")
        g_az, g_el = bo.array("pattern_azimuth_gain_dbi"), bo.array("pattern_elevation_gain_dbi")
        c.call("antenna_pattern.AntennaPattern.power_pattern (B2 cuts, 361 angles)")
    else:
        alpha = _ro(np.linspace(-0.5 * math.pi, 0.5 * math.pi, int(o["n_angles"])))
        f_az = _ro(np.asarray(pat.power_pattern(_ap.direction_from_angles(alpha, 0.0)), dtype=float))
        f_el = _ro(np.asarray(pat.power_pattern(_ap.direction_from_angles(0.0 * alpha, alpha)), dtype=float))
        with np.errstate(divide="ignore"):
            g_az = _ro(np.where(f_az > 0.0, g_t + 10.0 * np.log10(np.where(f_az > 0.0, f_az, 1.0)), np.nan))
            g_el = _ro(np.where(f_el > 0.0, g_t + 10.0 * np.log10(np.where(f_el > 0.0, f_el, 1.0)), np.nan))
        c.call(f"antenna_pattern.AntennaPattern.power_pattern ({alpha.size} angles, re-evaluated)")
    ang = _ro(_deg(alpha))
    kind = _kind_of(bo, "pattern_azimuth_power")
    c.x_label, c.x_unit = "angle off the boresight", "deg"
    pa, pe = c.panel("azimuth cut (elevation 0)", "pattern"), c.panel("elevation cut (azimuth 0)", "pattern")
    if q == "normalized_db":
        c.add("azimuth cut F", ang, f_az, "deg", "1", panel=pa, kind=kind, transform="db10", source="B2.pattern_azimuth_power")
        c.add("elevation cut F", ang, f_el, "deg", "1", panel=pe, kind=kind, transform="db10", source="B2.pattern_elevation_power")
    else:
        c.add("azimuth cut gain", ang, g_az, "deg", "dBi", panel=pa, kind=kind, source="B2.pattern_azimuth_gain_dbi")
        c.add("elevation cut gain", ang, g_el, "deg", "dBi", panel=pe, kind=kind, source="B2.pattern_elevation_gain_dbi")
    c.array("angle_rad", alpha, "rad", "coordinate")
    c.array("azimuth_power", f_az, "1", kind)
    c.array("elevation_power", f_el, "1", kind)
    c.array("azimuth_gain_dbi", g_az, "dBi", kind)
    c.array("elevation_gain_dbi", g_el, "dBi", kind)
    en = c.state.targets.enabled
    ft = bo.array("target_pattern_factor_tx")
    r_ff_s2 = _s2_r_far_field_m(c.state, bo)                                   # V2 fix V1-01: one far-field number per concept (see _tx_far_field_m)
    rotated = L.antenna_orientation(c.state.tx) is not None
    placed = _placed_tx(pat, c.state)
    for i, t in enumerate(en[:ft.size]):
        f_i = float(ft[i])
        with np.errstate(divide="ignore"):
            yn = 10.0 * math.log10(f_i) if f_i > 0 else float("-inf")
        yv, yu = (yn, "dB") if q == "normalized_db" else (g_t + yn, "dBi")
        # C2a (C1 residual sci-C1-R01): the cuts are ANTENNA-frame cuts, so a marker sits at the target's ANTENNA-frame angles; at the identity orientation those are its declared
        # (radar-frame) angles, kept as declared (no rounding through the rotation: the pre-C2a markers bit for bit)
        x_az, x_el = _antenna_frame_angles_deg(placed, t) if rotated else (float(t.azimuth_deg), float(t.elevation_deg))
        txt = f"{t.id} ({t.azimuth_deg:g} deg az, {t.elevation_deg:g} deg el): F = {f_i:.4g}"
        if rotated:
            txt += f" (antenna frame: {x_az:.4g} deg az, {x_el:.4g} deg el; boresight {c.state.tx.boresight_azimuth_deg:g} / {c.state.tx.boresight_elevation_deg:g} deg)"
        mst = _far_field_cond("EVALUATED" if c.state.tx.pattern == "none" else "MODEL", float(t.range_m), r_ff_s2)
        if mst == "DERIVED_CONDITIONAL":
            txt += f" (R = {t.range_m:g} m < R_ff = {r_ff_s2:.4g} m: outside the far field)"
        c.mark("point", f"{t.id} on the azimuth cut", x=x_az, y=yv, x_unit="deg", y_unit=yu, panel=pa, text=txt, status=mst)
        c.mark("point", f"{t.id} on the elevation cut", x=x_el, y=yv, x_unit="deg", y_unit=yu, panel=pe, text=txt, status=mst)
    if r_ff_s2 is not None:
        near = [t.id for t in en if float(t.range_m) < r_ff_s2]
        if near:
            c.warn(f"far field: target(s) {', '.join(near)} are closer than R_ff = {_r_ff_text(c.state)} = {r_ff_s2:.4g} m of the transmit aperture; the angular factor F is a far-field result and is used outside its domain "
                   "(the markers are flagged DERIVED_CONDITIONAL; conclusions about those targets are not supported)")
    c.window.update(pattern=c.state.tx.pattern, wavelength_m=float(bo.value("wavelength_pattern_m")), n_angles=int(alpha.size), angle_range_deg=(-90.0, 90.0), scale=c.state.scale,
                    description="front half-space cuts at the single wavelength c / f_min")
    c.derived.update(_derived_s2(c.state, bo))
    c.derived.update(_derived_s2_polarization(c.state))
    c.call("polarization.monostatic_link / lab_chain.effective_plf (the polarization loss factor of the link; a function of the rx polarization fields, read by plot_hash)")
    if rotated:
        c.notes.append(f"Rotated boresight ({c.state.tx.boresight_azimuth_deg:g} deg az, {c.state.tx.boresight_elevation_deg:g} deg el): the cuts are in the ANTENNA frame (angle off the "
                       "boresight); each target marker sits at its antenna-frame angles and its factor is PlacedAntenna(pattern, Orientation).pattern_factor, the factor B2 applies.")
    c.val("wavelength_pattern", float(bo.value("wavelength_pattern_m")), "m", note="c / f_min: the single wavelength at which the apertures are evaluated")
    if c.state.tx.pattern == "none":
        c.notes.append("Pattern 'none': the angular factor is 1 in every direction (a flat 0 dB line): no angular information, which is NOT an isotropic antenna (the declared directivity still applies at the peak).")
    else:
        c.notes.append("Idealised uniform-aperture pattern (scalar far-field theory, no phase, front half-space); the peak gain is the DECLARED directivity of the antenna block, the pattern gives only the angular factor.")
    c.notes.append("The curve is sampled on a finite grid of angles: a very narrow null can look shallower than it is (option 'angles').")


# ====================================================================================================== scope 3 - propagation
S3_DERIVED_KEYS = ("tau_min", "tau_max", "lam", "f_d_peak", "beat_static_min", "beat_static_max", "eirp", "r_period", "r_far_field", "v_peak", "r_first", "q_t_first", "q_b_first", "a_b_first", "phase_cw_first",
                   "atmospheric_loss", "clutter")          # C2a: the two propagation GAPS, stated explicitly (never a value)
ATMOSPHERIC_GAP = ("GAP: the engine has no atmospheric / medium attenuation model (radar_equation is free-space spreading only); no loss value is invented. A propagation loss "
                   "control would need an engine model first (DECISIONS_PENDING)")
CLUTTER_GAP = "GAP: clutter is DEFERRED (not implemented in the engine); propagation.clutter 'requested' is REFUSED by name, so no clutter return exists"
SPREADING_R0_M = 1.0                 # reference range of the spreading-loss derived quantities (a DECLARED constant of the display, not a parameter of the radar)


def _nice_ceil(x: float) -> float:
    """The smallest 1-2-5 x 10^k that is >= x (display arithmetic of a default sampling rate)."""
    if not (math.isfinite(x) and x > 0.0):
        raise _refuse("fs_hz", f"cannot fit a sampling rate to {x!r}")
    e = math.floor(math.log10(x))
    for m in (1.0, 2.0, 5.0, 10.0):
        if x <= m * 10.0 ** e * (1.0 + 1e-12):
            return m * 10.0 ** e
    return 10.0 ** (e + 1)


def _range_extent(state: LabState) -> tuple:
    """(closest, farthest) radar-target range [m] over the enabled targets and the record window t0 ... t0 + T_obs from the DECLARED trajectories (display arithmetic of the
    kinematics of lab_chain._trajectory: t_ref = 0); (None, None) without a target."""
    en = state.targets.enabled
    if not en:
        return None, None
    t0 = state.record.t0_s
    t1 = t0 + state.record.t_obs_s
    lo, hi = math.inf, 0.0
    for t in en:
        if t.motion == "constant_velocity":
            a, b = sorted((t.range_m + t.velocity_mps * t0, t.range_m + t.velocity_mps * t1))
        elif t.motion == "oscillating":
            a, b = t.range_m - t.osc_amplitude_m, t.range_m + t.osc_amplitude_m
        else:
            a = b = t.range_m
        lo, hi = min(lo, a), max(hi, b)
    return lo, hi


# V2 fix V1-01 (one number per concept): on the educationally scaled scene (lab_core.PATTERN_FARFIELD_SCALES) the far-field distance the lab SHOWS (scope-2 / scope-3 row
# 'r_far_field', the near-field flags, the R_ff line of the power-distance plot) is the ONE closed form of the refusal L-PATTERN-FARFIELD and of the scope-2/3 validity chip
# (lab_core.pattern_farfield_distance_m: max(2 d^2 / lambda(f_hi), N_LAMBDA lambda(f_hi))), which is also the equation lab_text_a prints beside the row (_R_FF_DERIVED_LATEX).
# The laboratory-class scene keeps the conventional 2 d^2 / lambda(f0) of radar_equation.far_field_distance (unchanged, bit for bit).
_R_FF_SCALED_TEXT = "max(2 d^2 / lambda(f_hi), 10 lambda(f_hi))"
_R_FF_SCALED_NOTE = ("lab_core.pattern_farfield_distance_m: " + _R_FF_SCALED_TEXT + " (scaled scene: f_hi = f_max (c + v_pk) / (c - v_pk); the threshold of the refusal "
                     "L-PATTERN-FARFIELD and of the far-field condition; N_LAMBDA = 10 is a PROJECT CONVENTION)")


def _scaled_far_field(eff: LabState) -> bool:
    """True on a scene whose shown far-field distance is the refusal's closed form (lab_core.PATTERN_FARFIELD_SCALES)."""
    return eff.scale in L.PATTERN_FARFIELD_SCALES


def _r_ff_text(eff: LabState) -> str:
    """The formula of the far-field distance shown on `eff` (for notes, warnings and the plot line)."""
    return _R_FF_SCALED_TEXT if _scaled_far_field(eff) else "2 d^2 / lambda"


def _tx_far_field_m(eff: LabState, d, lam_f0=None):
    """The far-field distance [m] of a transmit aperture of largest dimension d shown on `eff` (the state the block runs on): on the scaled scene the refusal's closed form
    (None without an enabled target or with v_pk >= c, as lab_core / lab_text_a: never guessed); elsewhere 2 d^2 / lambda(f0) (`lam_f0`, default the pattern wavelength)."""
    if d is None:
        return None
    if _scaled_far_field(eff):
        ff = L.pattern_farfield_distance_m(eff, float(d))
        return None if ff is None else float(ff[0])
    return float(_req.far_field_distance(d, _chain.pattern_wavelength_m(eff) if lam_f0 is None else lam_f0))


def _s2_r_far_field_m(state: LabState, bo):
    """The far-field distance [m] of the TX aperture for the scope-2 rows and markers: the B2 value 2 d^2 / lambda on the laboratory-class scene (unchanged), the refusal's
    closed form on the scaled scene (evaluated on the state B2 runs on); None without a pattern / aperture size."""
    if state.tx.pattern == "none" or "far_field_distance_m" not in bo.derived:
        return None
    eff = effective_state(state, "B2")
    if not _scaled_far_field(eff):
        return float(bo.value("far_field_distance_m"))
    pat = bo.objects.get("tx_pattern")
    return _tx_far_field_m(eff, None if pat is None else pat.aperture_size_m)


def _r_far_field_m(eff: LabState):
    """The far-field distance [m] of the transmit aperture shown on `eff`: 2 d^2 / lambda (radar_equation.far_field_distance) on the laboratory-class scene, the refusal's closed
    form on the scaled scene (V2 fix V1-01); None without a pattern / aperture size (no invented value)."""
    if eff.tx.pattern == "none":
        return None
    try:
        pat = _chain.tx_pattern(eff)
        if pat.aperture_size_m is None:
            return None
        return _tx_far_field_m(eff, pat.aperture_size_m)
    except (ValueError, TypeError, _ap.PatternRefusal):
        return None


def _near_field_note(r_m: float, r_ff, formula: str = "2 d^2 / lambda") -> str:
    """'' when the range is beyond the far-field distance (or none is defined); otherwise the condition text appended to the note of a far-field quantity."""
    if r_ff is None or not (r_m < r_ff):
        return ""
    return (f" [INSIDE THE FAR-FIELD DISTANCE: R = {r_m:.4g} m < R_ff = {formula} = {r_ff:.4g} m of the transmit aperture; the spreading law and the angular pattern are far-field results, "
            "so this number is the model value outside its domain, not a prediction]")


def _far_field_cond(base: str, r_m: float, r_ff) -> str:
    """The derived status of a far-field quantity: DERIVED_CONDITIONAL inside the far-field distance of the transmit aperture, `base` otherwise."""
    return "DERIVED_CONDITIONAL" if (r_ff is not None and r_m < r_ff) else base


def _s3_probe(eff: LabState, w, override=None) -> float:
    """The instant at which the per-target derived quantities of scope 3 are evaluated: the middle of the first ramp (middle of the first dwell for stepped frequency, 1 ms for CW)
    after the record start; `override` replaces it (a number)."""
    if override is not None:
        return float(override)
    t0 = float(eff.record.t0_s)
    if isinstance(w, _wf.LinearFMWaveform):
        return t0 + 0.5 * float(w.cfg.Tc)
    if isinstance(w, _wf.SteppedFrequencyWaveform):
        return t0 + 0.5 * float(w.T_step)
    return t0 + 1.0e-3


def _s3_derived(eff: LabState, scene, effs, probe=None) -> dict:
    """The derived quantities of scope 3 from the engine: global (S3_DERIVED_KEYS) and, per enabled target, the values at the probe instant (see _s3_probe)."""
    d = {}

    def put(name, value, unit, status="EVALUATED", note="", k="deterministic_value"):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        d[name] = Derived(name, value, unit, status, k, note)

    w = scene.waveform
    cmps = float(eff.propagation.c_mps)
    chain = scene.build_chain()
    bud = chain.budget()
    en = eff.targets.enabled
    lam = float(_dr.wavelength(float(w.f_min), cmps))
    lo, hi = _range_extent(eff)
    put("lam", lam, "m", note="dsp_radar.wavelength(f_min, c): the wavelength at the lowest frequency of the sweep (nominal)")
    d["atmospheric_loss"] = _na("atmospheric_loss", "dB", ATMOSPHERIC_GAP)
    d["clutter"] = _na("clutter", "1", CLUTTER_GAP, kind="indicator")
    put("eirp", float(bud.eirp), "W", note="tx_chain.PowerBudget.eirp (scope 2)")
    vpk = max((t.peak_speed_mps for t in en), default=0.0)
    put("v_peak", vpk, "m/s", note="largest radial speed in the scene: |v| or 2 pi f_m x_r (display arithmetic of the declared kinematics)")
    put("f_d_peak", abs(float(_dr.doppler_from_velocity(vpk, lam))), "Hz", note="dsp_radar.doppler_from_velocity: 2 |v|max / lambda (first order, lambda = c / f_min, the LOWEST generator frequency). For a swept radar every Doppler, wavelength and phase-index figure "
                                                  "depends on the instantaneous carrier: the other scopes state their own wavelength with each number")
    if lo is not None:
        put("tau_min", float(_dr.delay_from_range(lo, cmps)), "s", note="dsp_radar.delay_from_range(R_min) = 2 R_min / c over the record window (declared kinematics)")
        put("tau_max", float(_dr.delay_from_range(hi, cmps)), "s", note="dsp_radar.delay_from_range(R_max) = 2 R_max / c over the record window (declared kinematics)")
    else:
        d["tau_min"] = _na("tau_min", "s", "no enabled target")
        d["tau_max"] = _na("tau_max", "s", "no enabled target")
    if isinstance(w, _wf.LinearFMWaveform) and lo is not None:
        S = float(w.cfg.slope)
        put("beat_static_min", abs(float(_dr.beat_frequency(lo, 0.0, S, lam, cmps))), "Hz", note="dsp_radar.beat_frequency: S tau of the nearest static echo (the offset f_TX - f_echo, magnitude)")
        put("beat_static_max", abs(float(_dr.beat_frequency(hi, 0.0, S, lam, cmps))), "Hz", note="dsp_radar.beat_frequency: S tau of the farthest static echo (magnitude)")
    else:
        for key in ("beat_static_min", "beat_static_max"):
            d[key] = _na(key, "Hz", "defined for the linear sweeps (sawtooth, triangle) with at least one target")
    T = float(w.T_rep)
    if math.isfinite(T):
        put("r_period", float(_dr.range_from_delay(T, cmps)), "m", note="dsp_radar.range_from_delay(T_rep) = c T_rep / 2: ranges that differ by this give the same echo frequency law")
    else:
        d["r_period"] = _na("r_period", "m", "a CW signal has no repetition")
    rff = _r_far_field_m(eff)
    if eff.tx.pattern != "none":
        try:
            pat = _chain.tx_pattern(eff)
            if pat.aperture_size_m is not None and not _scaled_far_field(eff):
                put("r_far_field", float(_req.far_field_distance(pat.aperture_size_m, _chain.pattern_wavelength_m(eff))), "m", "MODEL",
                    "radar_equation.far_field_distance: 2 d^2 / lambda of the transmit aperture", "model_prediction")
            elif pat.aperture_size_m is not None:                                       # V2 fix V1-01: the scaled scene shows the refusal's closed form (one number per concept)
                if rff is not None:
                    put("r_far_field", rff, "m", "MODEL", _R_FF_SCALED_NOTE, "model_prediction")
                else:
                    d["r_far_field"] = _na("r_far_field", "m", "scaled scene: the far-field distance " + _R_FF_SCALED_TEXT + " needs an enabled target with a peak speed below c")
            else:
                d["r_far_field"] = _na("r_far_field", "m", "the pattern has no aperture size")
        except (ValueError, TypeError, _ap.PatternRefusal) as exc:
            d["r_far_field"] = _na("r_far_field", "m", str(exc), "REFUSED")
    else:
        d["r_far_field"] = _na("r_far_field", "m", "no transmit pattern: the far-field distance of the aperture is not defined")
    if en:                                                                              # the range equation at the MEAN range of the first enabled target (list order), TX pattern factor included
        first = en[0]
        gam1 = effs[0].gamma_eff if effs else first.reflection
        eq1 = _req.RadarEquation(chain, _tg.PointTarget(max(float(first.range_m), 1.0e-12), gam1), first.rcs_m2, cmps)
        put("r_first", float(first.range_m), "m", k="parameter", note="mean range of the first enabled target (the range of the power-density figures)")
        ffn, ffs = _near_field_note(float(first.range_m), rff, _r_ff_text(eff)), _far_field_cond("EVALUATED", float(first.range_m), rff)
        put("q_t_first", float(eq1.power_density_at_target), "W/m^2", ffs, note="radar_equation.RadarEquation.power_density_at_target: EIRP / (4 pi R^2) at the mean range (boresight)" + ffn)
        put("q_b_first", float(eq1.power_density_at_radar), "W/m^2", ffs, note="radar_equation.RadarEquation.power_density_at_radar: sigma Q_t / (4 pi R^2) (with the transmit pattern factor through Gamma_eff)" + ffn)
        put("a_b_first", float(eq1.wave_amplitude_at_radar), "W^0.5/m", ffs, note="radar_equation.RadarEquation.wave_amplitude_at_radar: sqrt(2 Q_b), a wave amplitude, not a voltage" + ffn)
        put("phase_cw_first", float((2.0 * math.pi * float(w.f_min) * float(_dr.delay_from_range(first.range_m, cmps))) % (2.0 * math.pi)), "rad",
            note="2 pi f_min tau (mod 2 pi) with tau = dsp_radar.delay_from_range(R): the CW phase lag of the first target at the lowest frequency (display arithmetic of two engine values)")
    else:
        for key, unit in (("r_first", "m"), ("q_t_first", "W/m^2"), ("q_b_first", "W/m^2"), ("a_b_first", "W^0.5/m"), ("phase_cw_first", "rad")):
            d[key] = _na(key, unit, "no enabled target")
    # ---- per target at the probe instant
    if not en:
        return d
    tp = _s3_probe(eff, w, probe)
    t_arr = np.array([tp])
    s3 = _ms.simulate(scene, t_arr, exclude_uncertain=True).stage3
    gt = _ms.ground_truth(scene, t_arr)
    put("t_probe", tp, "s", k="parameter", note="the instant of the per-target quantities (middle of the first ramp / dwell after the record start)")
    f_tx = float(s3.tx_frequency_hz[0])
    put("f_tx_probe", f_tx, "Hz", note="transmitted frequency at the probe instant")
    put("lam_probe", float(_dr.wavelength(f_tx, cmps)), "m", note="c / f_TX(t_probe)")
    for i, t in enumerate(en):
        p = f"{t.id}."
        tau, rr = float(s3.delays_s[i, 0]), float(s3.reflection_ranges_m[i, 0])
        off = -float(s3.frequency_offsets_hz[i, 0])                       # project sign f_echo - f_TX
        dop = float(gt.doppler_hz[i, 0])
        lag = float(s3.phase_lags_rad[i, 0])
        cond = "DERIVED_CONDITIONAL" if t.motion == "oscillating" else "EVALUATED"
        unc_note = "" if t.motion != "oscillating" else "; oscillating target: the numerical bound of the Stage 3.5 amplitude / summation terms is NOT_EVALUATED (never invented)"
        put(p + "delay_s", tau, "s", note="round-trip delay tau(t_probe) of the exact retarded-time model (E3b)")
        put(p + "reflection_range_m", rr, "m", note="range at the reflection instant (motion_scene Stage 3 result)")
        put(p + "round_trip_check_m", float(_dr.range_from_delay(tau, cmps)), "m", note="dsp_radar.range_from_delay(tau) = c tau / 2 (the delay counted ONCE; for a moving target it is not the reflection range)")
        if math.isfinite(lag):
            put(p + "phase_lag_rad", lag, "rad", cond, note="L = phi_TX - phi_echo (Stage 3): the echo phase relative to the transmitted phase is -L" + unc_note)
            put(p + "echo_phase_wrapped_rad", float(_dr.wrap_phase(-lag)), "rad", cond, note="-L wrapped to (-pi, pi] (dsp_radar.wrap_phase): the phase shift of the echo" + unc_note)
        else:
            for nm in ("phase_lag_rad", "echo_phase_wrapped_rad"):
                d[p + nm] = _na(p + nm, "rad", "the probe instant is near a waveform segment boundary (uncertain): phase-dependent outputs are NaN there, never repaired")
        put(p + "echo_minus_tx_hz", off, "Hz", note="f_echo - f_TX = -S tau + f_D (project sign; the Stage 3 offset has the opposite sign)")
        put(p + "doppler_hz", dop, "Hz", note="exact Doppler (kappa - 1) f_TX(t_tx) of the scene (motion_scene.ground_truth: the scene definition, not an estimate)", k="ground_truth")
        put(p + "delay_offset_hz", off - dop, "Hz", note="echo - TX frequency minus the Doppler part: -S tau for a linear ramp (display arithmetic of two engine values)")
        gam = effs[i].gamma_eff if effs else t.reflection
        eq = _req.RadarEquation(chain, _tg.PointTarget(max(rr, 1.0e-12), gam), t.rcs_m2, cmps)
        eq0 = _req.RadarEquation(chain, _tg.PointTarget(SPREADING_R0_M, gam), t.rcs_m2, cmps)
        ffn_i, ffs_i = _near_field_note(rr, rff, _r_ff_text(eff)), _far_field_cond("EVALUATED", rr, rff)
        put(p + "power_density_target_w_m2", float(eq.power_density_at_target), "W/m^2", ffs_i, note="radar_equation.RadarEquation.power_density_at_target: EIRP / (4 pi R^2) at the reflection range, on the boresight" + ffn_i)
        put(p + "power_density_radar_w_m2", float(s3.power_densities[i, 0]), "W/m^2", ffs_i, note="backscattered density at the radar's aperture plane (E3b, zeroth order in v/c): EIRP sigma / ((4 pi)^2 R^4)" + ffn_i)
        put(p + "amplitude_wm", float(s3.amplitudes[i, 0]), "W^0.5/m", ffs_i, note="wave amplitude sqrt(2 Q_b) of the echo at the aperture plane (not a voltage)" + ffn_i)
        put(p + "spreading_loss_one_way_db", float(10.0 * math.log10(eq0.power_density_at_target / eq.power_density_at_target)), "dB",
            note=f"10 log10(Q_t({SPREADING_R0_M:g} m) / Q_t(R)) = 20 log10(R / {SPREADING_R0_M:g} m): ONE spreading step (radar_equation, display ratio)")
        if eq.power_density_at_radar > 0.0 and eq0.power_density_at_radar > 0.0:
            put(p + "spreading_loss_echo_db", float(10.0 * math.log10(eq0.power_density_at_radar / eq.power_density_at_radar)), "dB",
                note=f"10 log10(Q_b({SPREADING_R0_M:g} m) / Q_b(R)) = 40 log10(R / {SPREADING_R0_M:g} m): TWO spreading steps (out and back), counted once each")
        else:
            d[p + "spreading_loss_echo_db"] = _na(p + "spreading_loss_echo_db", "dB", "zero reflection factor: no echo")
        # C2a: the ABSOLUTE free-space spreading of each leg, from the engine's range equation (display ratios of engine values, no model of the lab): one way EIRP / Q_t = 4 pi R^2,
        # two way EIRP sigma / Q_b = (4 pi R^2)^2 (sigma = |Gamma_eff|^2 sigma_ref of the engine). Free space only: the atmospheric loss is a GAP (key 'atmospheric_loss').
        put(p + "spreading_one_way_db_m2", float(10.0 * math.log10(eq.eirp / eq.power_density_at_target)), "dB(m^2)", ffs_i,
            note="10 log10(EIRP / Q_t) = 10 log10(4 pi R^2 / 1 m^2): ONE-WAY free-space spreading (radar -> target) at the reflection range (radar_equation.RadarEquation)" + ffn_i)
        if eq.power_density_at_radar > 0.0 and eq.rcs > 0.0:
            put(p + "spreading_two_way_db_m4", float(10.0 * math.log10(eq.eirp * eq.rcs / eq.power_density_at_radar)), "dB(m^4)", ffs_i,
                note="10 log10(EIRP sigma / Q_b) = 10 log10((4 pi R^2)^2 / 1 m^4): TWO-WAY free-space spreading (out AND back; the two legs multiply, each counted once)" + ffn_i)
        else:
            d[p + "spreading_two_way_db_m4"] = _na(p + "spreading_two_way_db_m4", "dB(m^4)", "zero cross-section (|Gamma_eff| = 0): no echo, the two-way factor is not defined by the engine values")
    return d


def _s3_setup(c: _Ctx):
    eff = effective_state(c.state, "B3")
    if not eff.targets.enabled:
        raise _Unavailable("NOT_EVALUATED", [Reason("NOT_EVALUATED", "targets", "no enabled target: there is no echo to propagate", "lab_compute_a")])
    scene, effs = _chain.build_scene(eff, rx_factors=False)
    c.call("lab_chain.build_scene (motion_scene.MotionSceneConfig of the shared scene; transmit pattern factor only)")
    return eff, scene, effs


def _body_s3_freq(c: _Ctx):
    eff, scene, effs = _s3_setup(c)
    o = c.opts
    w = scene.waveform
    rec = eff.record
    T = float(w.T_rep)
    fin = math.isfinite(T)
    en = eff.targets.enabled
    cmps = float(eff.propagation.c_mps)
    lo, hi = _range_extent(eff)
    tau_max = float(_dr.delay_from_range(max(hi, 1.0e-9), cmps))
    n = int(o["n_points"])
    span = o["span"]
    if span == "repetitions":
        a = float(rec.t0_s)
        length = o["n_repetitions"] * T if fin else 1.0e-3
        t = np.linspace(a, a + length, n)
        desc = f"{o['n_repetitions']} repetition(s) from the record start" if fin else "1 ms of the CW signal from the record start"
    elif span == "reset_zoom":
        if not fin:
            raise _refuse("options.span", "'reset_zoom' needs a repeating waveform (a CW signal has no junction)")
        k = math.floor(float(rec.t0_s) / T) + 1
        tb = k * T
        t = np.linspace(tb - 4.0 * tau_max, tb + 8.0 * tau_max, n)
        desc = f"from -4 to +8 round-trip delays around the junction at t = {tb:.9g} s"
    elif span == "mechanical":
        fm = [float(tg.osc_frequency_hz) for tg in en if tg.motion == "oscillating" and tg.osc_frequency_hz > 0.0]
        if not fm:
            raise _refuse("options.span", "'mechanical' needs an enabled oscillating target (it draws periods of the mechanical frequency f_m)")
        a = float(rec.t0_s)
        t = np.linspace(a, a + float(o["n_periods"]) / min(fm), n)
        desc = f"{o['n_periods']:g} mechanical period(s) of the slowest oscillating target (f_m = {min(fm):g} Hz) from the record start; only the difference panel"
    elif span == "record":
        t = np.linspace(float(rec.t0_s), float(rec.t0_s) + float(rec.t_obs_s), n)
        desc = "the whole record, coarse: a repeating waveform is aliased by this sampling, read the difference panel"
    else:
        if o["t_span_s"] is None:
            raise _refuse("options.t_span_s", "span 'custom' needs t_span_s")
        a = float(rec.t0_s if o["t_start_s"] is None else o["t_start_s"])
        t = np.linspace(a, a + float(o["t_span_s"]), n)
        desc = "custom window"
    r = _ms.simulate(scene, t, exclude_uncertain=True)
    s3 = r.stage3
    c.call("motion_scene.simulate (E3b echoes on the view grid; the Stage 3 result in .stage3; E3b is verified, not formally accepted)")
    c.source = "view_evaluation"
    ftx = s3.tx_frequency_hz
    off = s3.frequency_offsets_hz
    diff = -off                                                           # project sign f_echo - f_TX
    fech = ftx[None, :] - off
    c.x_label, c.x_unit = "time t", "s"
    pabs = c.panel("transmitted and echo frequencies", "frequency") if (o["absolute"] and span != "mechanical") else None
    pdif = c.panel("echo minus transmitted frequency", "f_echo - f_TX")
    pdop = c.panel("Doppler part of the offset (scene truth)", "f_D") if o["decompose"] else None
    if pabs is not None:
        c.add("f_TX(t)", t, ftx, "s", "Hz", panel=pabs, source="motion_scene.simulate .stage3.tx_frequency_hz")
    for i, tg in enumerate(en):
        if pabs is not None:
            c.add(f"f_echo {tg.id}", t, fech[i], "s", "Hz", panel=pabs, source="f_TX - Stage 3 frequency_offsets_hz", note="NaN at the instants the engine marks uncertain (segment boundaries)")
        c.add(f"f_echo - f_TX {tg.id}", t, diff[i], "s", "Hz", panel=pdif, source="-(Stage 3 frequency_offsets_hz)", note="project sign: -S tau + f_D")
    if o["decompose"]:
        gt = _ms.ground_truth(scene, t)
        c.call("motion_scene.ground_truth (the exact Doppler of the scene definition, evaluation only)")
        for i, tg in enumerate(en):
            c.add(f"Doppler part {tg.id}", t, gt.doppler_hz[i], "s", "Hz", panel=pdop, kind="ground_truth", source="motion_scene.ground_truth .doppler_hz", note="exact (kappa - 1) f(t_tx); drawn for comparison")
            c.add(f"delay part {tg.id}", t, diff[i] - gt.doppler_hz[i], "s", "Hz", panel=pdif, source="total - Doppler part", note="-S tau (display arithmetic of two engine arrays)")
    c.array("tx_frequency_hz", ftx, "Hz")
    c.array("echo_minus_tx_frequency_hz", diff, "Hz", "representation")
    c.array("echo_frequency_hz", fech, "Hz", "representation")
    c.array("delays_s", s3.delays_s, "s")
    c.array("uncertain", s3.uncertain, "bool", "indicator")
    c.window.update(span=span, description=desc, t_start_s=float(t[0]), t_stop_s=float(t[-1]), n_points=int(t.size), n_uncertain=int(np.count_nonzero(s3.uncertain)),
                    tau_max_s=tau_max, t_rep_s=(T if fin else None), scale=eff.scale, record_t0_s=float(rec.t0_s))
    c.derived.update(_s3_derived(eff, scene, effs))
    c.val("n_uncertain_instants", int(np.count_nonzero(s3.uncertain)), "1", "EVALUATED", "indicator", note="instants near a waveform segment boundary: the engine masks the phase-dependent outputs there (gaps, never repaired)")
    if o["decompose"]:
        c.notes.append("Delay and Doppler parts: the Doppler part (kappa - 1) f_TX(t_tx) follows the instantaneous TRANSMITTED frequency, so on a sweep it carries the ripple of the ramp (up to about B / (2 f_0) of its value); "
                       "the delay part -S tau is the RANGE term: it swings with R(t) and, for a millimetre-scale oscillation, is an order of magnitude larger than the Doppler part (the beat follows the range).")
    if span == "mechanical" and fin:
        c.warn("span 'mechanical': the window holds many repetitions, sampled coarsely (the ramp panel is not drawn); read the slow swing of the difference, not the individual ramps. The range (delay) "
               "term -S tau(t) and the Doppler term are separated by the option 'delay and Doppler parts'")
    if span == "record" and fin:
        c.warn("span 'record': the transmitted frequency of a repeating waveform is aliased by this coarse sampling; read the difference panel (the offset of a static echo is constant)")
    c.notes.append("The difference panel is the quantity the mixer (scope 6) turns into the beat; no mixer and no filter act here. Within the first delay after a ramp reset the echo carries the PREVIOUS ramp, so the offset jumps by about B (use the 'reset_zoom' span).")


def _s3_cplx(c: _Ctx, name: str, t, z, unit: str, form: str, panels, *, kind="deterministic_value", source=""):
    if form == "parts":
        c.add(f"{name} real part", t, z, "s", unit, panel=panels[0], transform="real", kind=kind, source=source)
        c.add(f"{name} imaginary part", t, z, "s", unit, panel=panels[1], transform="imag", kind=kind, source=source)
    else:
        c.add(f"{name} modulus", t, z, "s", unit, panel=panels[0], transform="abs", kind=kind, source=source)
        c.add(f"{name} phase (wrapped)", t, z, "s", "rad", panel=panels[1], transform="phase_rad", kind=kind, source=source)


def _s3_default_window(eff: LabState, w, fc: float, tau_max: float) -> tuple:
    """(fs_hz, n_samples) of the scope-3 signal window fitted to the scene: fs = 1-2-5 ceiling of 8 x the largest envelope frequency (20 / tau_max for a constant envelope) and
    about six round-trip delays, 64 ... 4096 samples."""
    f_dev = max(abs(float(w.f_min) - fc), abs(float(w.f_max) - fc))
    fs = _nice_ceil(8.0 * f_dev) if f_dev > 0.0 else _nice_ceil(20.0 / max(tau_max, 1.0e-30))
    n = int(min(4096, max(64, math.ceil(6.0 * tau_max * fs))))
    return fs, n


def _body_s3_signals(c: _Ctx):
    eff, scene, effs = _s3_setup(c)
    o = c.opts
    w = scene.waveform
    en = eff.targets.enabled
    cmps = float(eff.propagation.c_mps)
    fc = float(_ws.baseband_carrier(w)) if o["f_c_hz"] is None else float(o["f_c_hz"])
    _, hi = _range_extent(eff)
    tau_max = float(_dr.delay_from_range(max(hi, 1.0e-9), cmps))
    fs_d, n_d = _s3_default_window(eff, w, fc, tau_max)
    fs = float(o["fs_hz"]) if o["fs_hz"] is not None else fs_d
    n = int(o["n_samples"]) if o["n_samples"] is not None else n_d
    t0 = o["t0_s"]
    if t0 is None and isinstance(w, _wf.SteppedFrequencyWaveform):
        t0 = float(w.T_step) - 2.0 * tau_max                                   # a window around the first step boundary shows the delay
    try:
        ew = _chain.echo_envelope_window(eff, fs, n, t0_s=t0, f_c_hz=fc)
    except ValueError as exc:
        if getattr(exc, "parameter", None) is None and "alias" in str(exc):          # the engine's sampling guard names no parameter: the option that sets the rate is the offender
            err = LabRefusal("options.fs_hz" if o["fs_hz"] is not None else "options.f_c_hz", f"{exc} (sampling guard of the engine)")
            err.__cause__ = exc
            raise err from exc
        raise
    c.call("lab_chain.echo_envelope_window (transmitter.Transmitter.complex_envelope at the retarded instants t - tau_i(t), tau_i from motion_scene.simulate)")
    c.source = "view_evaluation"
    t, delays, tx_env, ech = ew["t_s"], ew["delays_s"], ew["tx_envelope"], ew["echo_envelopes"]
    r = _ms.simulate(scene, t, exclude_uncertain=True)
    s3 = r.stage3
    c.call("motion_scene.simulate (uncertain flags and amplitudes at the window instants)")
    unc = np.asarray(s3.uncertain, dtype=bool)
    copies = np.array(ech, copy=True)
    if o["carrier_phase"]:
        copies = copies * np.exp(-2j * math.pi * fc * delays)
    if o["apply_amplitudes"]:
        refl = np.array([np.angle(complex(sp.reflection)) for sp in scene.targets])
        copies = copies * s3.amplitudes * np.exp(1j * refl)[:, None]
    copies = np.where(unc[None, :], complex(np.nan, np.nan), copies)
    unit = "W^0.5/m" if o["apply_amplitudes"] else "V"
    form = o["form"]
    c.x_label, c.x_unit = "time t", "s"
    if form == "parts":
        panels = (c.panel("real part of the envelope", "Re"), c.panel("imaginary part of the envelope", "Im"))
    else:
        panels = (c.panel("modulus of the envelope", "modulus"), c.panel("phase of the envelope", "phase"))
    if not o["apply_amplitudes"]:
        _s3_cplx(c, "transmitted", t, tx_env, "V", form, panels, source="transmitter.Transmitter.complex_envelope (unit-amplitude generator, 1 V)")
    for i, tg in enumerate(en):
        _s3_cplx(c, f"echo {tg.id}", t, copies[i], unit, form, panels, source="envelope at t - tau_i(t)")
    if o["apply_amplitudes"] and len(en) > 1:
        tot = np.where(unc, complex(np.nan, np.nan), np.sum(np.where(unc[None, :], 0.0, copies), axis=0))
        _s3_cplx(c, "coherent sum", t, tot, unit, form, panels, source="sum of the per-target copies (display arithmetic)")
    c.array("t_s", t, "s", "coordinate")
    c.array("delays_s", delays, "s")
    c.array("uncertain", unc, "bool", "indicator")
    c.array("tx_envelope", tx_env, "V")
    c.array("echo_envelopes", copies, unit, "representation")
    nunc = int(np.count_nonzero(unc))
    c.window.update(fs_hz=fs, n_samples=n, t_start_s=float(t[0]), t_stop_s=float(t[-1]), f_c_hz=fc, tau_max_s=tau_max, scale=eff.scale, n_uncertain=nunc,
                    description=("scaled educational scene (c = %.6g m/s): delays of milliseconds" % cmps) if eff.scale == "scaled_educational" else
                    "lab-class example scene: delays of nanoseconds, so the window is nanoseconds long (the carrier is never sampled: the envelope removes it)")
    c.derived.update(_s3_derived(eff, scene, effs))
    c.val("n_uncertain_instants", nunc, "1", "EVALUATED", "indicator", note="window instants the engine marks uncertain (masked: gaps, never repaired)")
    c.val("window_resolves_delay", float(delays.min()) * fs, "1", note="smallest round-trip delay in the window in samples (display arithmetic): below about 1 the delay shows only as the phase of the envelope")
    if o["carrier_phase"]:
        c.notes.append("The copies include the carrier phase exp(-j 2 pi f_c tau): they are the complex envelope about f_c of the PHYSICAL echo (for CW with f_c = f_0 the delay shows as the constant phase -4 pi R / lambda).")
    else:
        c.notes.append("The copies are the transmitted envelope shifted by tau WITHOUT the carrier phase exp(-j 2 pi f_c tau) (that factor is in the Stage 3 phase lag).")
    c.notes.append("A wave at the aperture plane relative to the transmitted phase, not a received voltage; the reflection phase arg(Gamma) of the target is included only with the range-equation amplitudes.")


def _body_s3_power(c: _Ctx):
    eff, scene, effs = _s3_setup(c)
    o = c.opts
    en = eff.targets.enabled
    cmps = float(eff.propagation.c_mps)
    chain = scene.build_chain()
    b3 = c.peek
    default_grid = o["n_points"] is None and o["r_min_m"] is None and o["r_max_m"] is None
    # the B3 arrays are reused only where they cannot depend on anything the B3 hash of lab_core ignores: with a transmit pattern Q_b carries f_t(target angles) (see plot_hash)
    if default_grid and eff.tx.pattern == "none" and b3 is not None and b3.status == "EVALUATED" and "sweep_range_m" in b3.arrays and b3.array("sweep_range_m").size == _chain.N_SWEEP:
        rng = b3.array("sweep_range_m")
        qt, qb = b3.array("sweep_power_density_at_target_w_m2"), b3.array("sweep_power_density_at_radar_w_m2")
        c.source = "block_result"
        c.call("B3 sweep arrays (radar_equation.RadarEquation, reused)")
    else:
        rm = np.array([t.max_range_m for t in en])
        lo = max(1.0e-3, 0.25 * float(np.min([max(t.range_m - (t.osc_amplitude_m if t.motion == "oscillating" else 0.0), 1.0e-3) for t in en]))) if o["r_min_m"] is None else float(o["r_min_m"])
        hi = 4.0 * float(np.max(rm)) if o["r_max_m"] is None else float(o["r_max_m"])
        if not hi > lo:
            raise _refuse("options.r_max_m", f"r_max_m must exceed r_min_m (got {lo!r} ... {hi!r})")
        n = _chain.N_SWEEP if o["n_points"] is None else int(o["n_points"])
        rng = _ro(np.geomspace(lo, hi, n))
        qt_, qb_ = np.empty((len(en), n)), np.empty((len(en), n))
        for i, t in enumerate(en):
            gam = effs[i].gamma_eff if effs else t.reflection
            for k, r in enumerate(rng):
                eq = _req.RadarEquation(chain, _tg.PointTarget(float(r), gam), t.rcs_m2, cmps)
                qt_[i, k], qb_[i, k] = eq.power_density_at_target, eq.power_density_at_radar
        qt, qb = _ro(qt_), _ro(qb_)
        c.source = "view_evaluation"
        c.call("radar_equation.RadarEquation.power_density_at_target / power_density_at_radar (range sweep)")
    c.x_label, c.x_unit, c.x_log = "range R", "m", True
    p0 = c.panel("power density against range", "power density")
    c.add("Q_t at the target (boresight)", rng, qt[0], "m", "W/m^2", panel=p0, transform="db10", source="B3.sweep_power_density_at_target_w_m2" if c.source == "block_result" else "RadarEquation",
          note="EIRP / (4 pi R^2): one spreading step; identical for every target on the boresight")
    pat_on = eff.tx.pattern != "none"
    ft = None
    if pat_on:
        placed = _chain.placed_antenna(eff, "tx")            # C2a (C1 residual sci-C1-R01): the ROTATION-AWARE antenna, the factor B2 / B3 apply (identity: PlacedAntenna(pattern) as before)
        ft = np.array([float(placed.pattern_factor(_chain._direction(t))) for t in en])
    for i, t in enumerate(en):
        c.add(f"Q_b backscattered {t.id}", rng, qb[i], "m", "W/m^2", panel=p0, transform="db10", source="B3.sweep_power_density_at_radar_w_m2" if c.source == "block_result" else "RadarEquation",
              note="sigma Q_t / (4 pi R^2): the second, independent spreading step; the transmit pattern factor enters through the effective reflection")
        if pat_on and o["pattern_toward_target"]:
            c.add(f"Q_t toward {t.id}", rng, ft[i] * qt[0], "m", "W/m^2", panel=p0, kind="model_prediction", transform="db10",
                  note="f_t Q_t: the density in the direction of the target (the pattern factor times the boresight density; display multiplication of two engine values)")
    for i, t in enumerate(en):
        gam = effs[i].gamma_eff if effs else t.reflection
        eq = _req.RadarEquation(chain, _tg.PointTarget(max(float(t.range_m), 1.0e-12), gam), t.rcs_m2, cmps)
        c.mark("point", f"Q_t at {t.id}", x=float(t.range_m), y=float(eq.power_density_at_target), x_unit="m", y_unit="W/m^2", panel=p0, text=f"{t.id}: R = {t.range_m:g} m", transform="db10")
        c.mark("point", f"Q_b at {t.id}", x=float(t.range_m), y=float(eq.power_density_at_radar), x_unit="m", y_unit="W/m^2", panel=p0, text=f"{t.id}: R = {t.range_m:g} m", transform="db10")
    r_ff = _r_far_field_m(eff)
    if r_ff is not None:
        if float(rng[0]) <= r_ff <= float(rng[-1]):
            c.mark("vline", "far-field distance R_ff", x=r_ff, x_unit="m", panel=p0, text=f"R_ff = {_r_ff_text(eff)}: the curves are far-field results only to the right of this line", status="MODEL")
        near = [t.id for t in en if float(t.range_m) < r_ff]
        if near:
            c.warn(f"far field: target(s) {', '.join(near)} are closer than R_ff = {_r_ff_text(eff)} = {r_ff:.4g} m of the transmit aperture; the spreading laws and the pattern factor are far-field results, "
                   "so Q_t, Q_b and a_b of those targets are the model values outside their domain (derived quantities flagged DERIVED_CONDITIONAL); the conclusion is not supported")
    c.array("sweep_range_m", rng, "m", "coordinate")
    c.array("power_density_target_w_m2", qt, "W/m^2")
    c.array("power_density_radar_w_m2", qb, "W/m^2")
    c.window.update(r_min_m=float(rng[0]), r_max_m=float(rng[-1]), n_points=int(rng.size), scale=eff.scale, description="log-spaced ranges from a quarter of the nearest to four times the farthest target (a plotting device, not a trajectory)")
    c.derived.update(_s3_derived(eff, scene, effs))
    c.val("reference_range", SPREADING_R0_M, "m", "EVALUATED", "parameter", "R0 of the spreading-loss quantities (a declared constant of the display)")
    c.notes.append("Free-space spreading only (no atmosphere, no receive aperture, no losses); far-field results: the curves diverge as R tends to 0 and are drawn also where the far-field model is invalid.")
    if pat_on:
        c.notes.append("With a transmit pattern the pattern factor enters the echo density through the effective reflection Gamma sqrt(f_t); Q_t of the first curve is the boresight value (option 'pattern toward the target' adds f_t Q_t).")


# ====================================================================================================== registry and public functions
def plot_b1_inst_frequency(state: LabState, results=None, options=None) -> PlotData:
    """Scope 1, plot 1: instantaneous frequency (and control voltage) against time. B1 arrays `law_*` (or the closed-form law re-evaluated on a window / more points)."""
    return _build(S1_FREQ, state, results, options, _body_s1_freq)


def plot_b1_signal(state: LabState, results=None, options=None) -> PlotData:
    """Scope 1, plot 2: the generated signal against time in the generator view window (RF real signal or complex envelope / baseband). B1 arrays `window_*`."""
    return _build(S1_SIGNAL, state, results, options, _body_s1_signal)


def plot_b1_spectrum(state: LabState, results=None, options=None) -> PlotData:
    """Scope 1, plot 3: the frequency spectrum of the generated signal (E1): amplitude or PSD in dB, Fourier-series lines, the stationary-phase band MODEL."""
    return _build(S1_SPECTRUM, state, results, options, _body_s1_spectrum)


def plot_b2_signals(state: LabState, results=None, options=None) -> PlotData:
    """Scope 2, plot 1: the signal before and after the transmitter (amplifier input, antenna terminals) on the generator view window. B2 arrays `tx_*`."""
    return _build(S2_SIGNALS, state, results, options, _body_s2_signals)


def plot_b2_spectra(state: LabState, results=None, options=None) -> PlotData:
    """Scope 2, plot 2: the spectra before and after the transmitter (E1); the vertical distance is G_PA."""
    return _build(S2_SPECTRA, state, results, options, _body_s2_spectra)


def plot_b2_pattern(state: LabState, results=None, options=None) -> PlotData:
    """Scope 2, plot 3: the transmit antenna pattern (azimuth and elevation cuts, E2) with the target directions. B2 arrays `pattern_*`."""
    return _build(S2_PATTERN, state, results, options, _body_s2_pattern)


def plot_b3_signals(state: LabState, results=None, options=None) -> PlotData:
    """Scope 3, plot 1: the transmitted envelope and the delayed / propagated copies of every target on a short window (lab_chain.echo_envelope_window)."""
    return _build(S3_SIGNALS, state, results, options, _body_s3_signals, view=True)


def plot_b3_power_distance(state: LabState, results=None, options=None) -> PlotData:
    """Scope 3, plot 2: power density against range (radar_equation): Q_t at the target and Q_b backscattered at the radar, one per target."""
    return _build(S3_POWER, state, results, options, _body_s3_power, view=True)


def plot_b3_frequencies(state: LabState, results=None, options=None) -> PlotData:
    """Scope 3, plot 3: the instantaneous transmitted and echo frequencies and their difference (project sign), E3b on a short view grid."""
    return _build(S3_FREQ, state, results, options, _body_s3_freq, view=True)


_TITLES = {S1_FREQ: "Instantaneous frequency against time", S1_SIGNAL: "Generated signal against time", S1_SPECTRUM: "Frequency spectrum of the generated signal",
           S2_SIGNALS: "Signal before and after the transmitter", S2_SPECTRA: "Spectra before and after the transmitter", S2_PATTERN: "Antenna radiation pattern",
           S3_SIGNALS: "Original and propagated signals", S3_POWER: "Power density against propagation distance", S3_FREQ: "Instantaneous transmitted and echo frequencies"}
_BUILDERS = {S1_FREQ: (plot_b1_inst_frequency, _S1_FREQ_OPTS), S1_SIGNAL: (plot_b1_signal, _S1_SIGNAL_OPTS), S1_SPECTRUM: (plot_b1_spectrum, _S1_SPEC_OPTS),
             S2_SIGNALS: (plot_b2_signals, _S2_SIG_OPTS), S2_SPECTRA: (plot_b2_spectra, _S2_SPEC_OPTS), S2_PATTERN: (plot_b2_pattern, _S2_PAT_OPTS),
             S3_SIGNALS: (plot_b3_signals, _S3_SIG_OPTS), S3_POWER: (plot_b3_power_distance, _S3_POWER_OPTS), S3_FREQ: (plot_b3_frequencies, _S3_FREQ_OPTS)}
PLOTS = MappingProxyType({pid: PlotSpec(pid, scope, SCOPE_BLOCK[scope], _TITLES[pid], _BUILDERS[pid][1], "auto", _BUILDERS[pid][0])
                          for scope, pids in PLOT_IDS.items() for pid in pids})


def plot_data(plot_id: str, state: LabState, results=None, options=None) -> PlotData:
    """The PlotData of `plot_id` (one of PLOT_IDS) for `state`. `results`: a lab_chain.ChainRun, a {block: BlockOut} mapping, a BlockOut or None (the block is then computed
    through lab_chain.ChainRunner; scope-3 plots never need the record-length B3). `options`: see option_specs(plot_id); unknown names / bad values are a LabRefusal."""
    return _plot_spec(plot_id).builder(state, results, options)


def scope_plots(scope_id: str, state: LabState, results=None, options=None) -> dict:
    """{plot_id: PlotData} of the three plots of a scope (`options`: {plot_id: {option: value}})."""
    if scope_id not in PLOT_IDS:
        raise _refuse("scope_id", f"unknown scope {scope_id!r} (known: {SCOPES})")
    opt = options or {}
    return {pid: plot_data(pid, state, results, opt.get(pid)) for pid in PLOT_IDS[scope_id]}


DERIVED_KEYS = MappingProxyType({SCOPES[0]: S1_DERIVED_KEYS, SCOPES[1]: S2_DERIVED_KEYS, SCOPES[2]: S3_DERIVED_KEYS})
_DERIVED_UNITS = MappingProxyType({"f_min": "Hz", "f_max": "Hz", "span": "Hz", "slope": "Hz/s", "t_rep": "s", "wavelength": "m", "voltage_swing": "V", "bt_product": "1", "range_resolution": "m",
                                   "unambiguous_range": "m", "view_window": "s", "view_cover": "1", "a_in": "V", "a_out": "V", "p_in": "W", "p_t": "W", "p_t_dbm": "dBm", "p_rad": "W",
                                   "p_loss": "W", "gain_pa_db": "dB", "gain_t_dbi": "dBi", "eirp": "W", "eirp_dbm": "dBm", "u_max": "W/sr", "d_pattern_dbi": "dBi", "hpbw_az": "rad",
                                   "hpbw_el": "rad", "r_far_field": "m", "tau_min": "s", "tau_max": "s", "lam": "m", "f_d_peak": "Hz", "beat_static_min": "Hz", "beat_static_max": "Hz",
                                   "r_period": "m", "v_peak": "m/s", "r_first": "m", "q_t_first": "W/m^2", "q_b_first": "W/m^2", "a_b_first": "W^0.5/m", "phase_cw_first": "rad",
                                   "p_pa_out": "W", "line_loss_db": "dB", "p_line_loss": "W", "p_antenna_loss": "W", "p_loss_total": "W", "directivity_declared_dbi": "dBi", "efficiency": "1",
                                   "polarization_model": "1", "plf_link": "1", "atmospheric_loss": "dB", "clutter": "1"})


def derived_quantities(scope_id: str, state: LabState, results=None, options=None) -> MappingProxyType:
    """{name: lab_chain.Derived} of a scope (keys DERIVED_KEYS[scope_id] plus extras; scope 3 also '<id>.<quantity>' per enabled target at the probe instant; options
    {'t_probe_s': number} overrides it). A quantity that does not exist for the configuration, or whose engine object is refused, is present with value None and the status
    NOT_EVALUATED / REFUSED and the reason in its note (never silently absent). A stale block result is used but every note says so."""
    if scope_id not in PLOT_IDS:
        raise _refuse("scope_id", f"unknown scope {scope_id!r} (known: {SCOPES})")
    if not isinstance(state, LabState):
        raise _refuse("state", "must be a LabState")
    opts = dict(options or {})
    for k in opts:
        if k != "t_probe_s":
            raise _refuse(f"options.{k}", "unknown option of derived_quantities (known: ['t_probe_s'])")
    block = SCOPE_BLOCK[scope_id]
    keys = DERIVED_KEYS[scope_id]
    cur = L.block_hash(state, block)

    def unavailable(status, why):
        return MappingProxyType({k: _na(k, _DERIVED_UNITS.get(k, "1"), why, status) for k in keys})

    try:
        if block in ("B2", "B3") and _peek(results, block) is None:
            why = _aperture_cost_reason(effective_state(state, "B2"))
            if why is not None:
                return unavailable("REFUSED" if block == "B2" else "NOT_EVALUATED", why.text)
        if scope_id == SCOPES[2]:
            peek = _peek(results, block)
            if peek is not None and peek.state_hash != cur:
                peek = None
            if peek is not None and peek.status in ("REFUSED", "NOT_EVALUATED"):
                return unavailable(peek.status, "; ".join(r.text for r in peek.reasons) or f"block {block} is {peek.status}")
            if peek is None:
                gate = _view_gate(state, block)
                if gate is not None:
                    return unavailable(gate[0], "; ".join(r.text for r in gate[1]))
            eff = effective_state(state, block)
            if not eff.targets.enabled:
                return unavailable("NOT_EVALUATED", "no enabled target")
            scene, effs = _chain.build_scene(eff, rx_factors=False)
            return MappingProxyType(_s3_derived(eff, scene, effs, opts.get("t_probe_s")))
        bo = _get_block(state, results, block)
        if bo.status != "EVALUATED":
            return unavailable(bo.status, "; ".join(r.text for r in bo.reasons) or f"block {block} is {bo.status}")
        d = _derived_s1(state, bo) if scope_id == SCOPES[0] else dict(_derived_s2(state, bo), **_derived_s2_polarization(state))
        if bo.state_hash != cur or (block == "B2" and _b2_inconsistent(bo, state)):
            d = {k: Derived(v.name, v.value, v.unit, v.status, v.kind, "[STALE: result of another configuration] " + v.note) for k, v in d.items()}
        return MappingProxyType(d)
    except (ValueError, TypeError, ArithmeticError, MemoryError) as exc:
        return unavailable("REFUSED", f"{getattr(exc, 'parameter', type(exc).__name__)}: {exc}")


# ====================================================================================================== controls (real LabState fields only)
def _targets_of(state) -> tuple:
    return tuple(state.targets.targets)


def _control_table(scope_id: str, state: LabState) -> list:
    """[(path, keyword arguments of lab_ui.control_spec)] of a scope: the scope's own block fields plus the shared fields it reads."""
    sl = lambda lo, hi, step: dict(widget="slider", slider=(lo, hi, step))
    if scope_id == SCOPES[0]:
        return [("generator.kind", dict(label="Waveform", widget="toggle_buttons")),
                ("generator.f0_hz", dict(label="Carrier / start frequency f0", widget="slider")),
                ("generator.bandwidth_hz", dict(label="Bandwidth B", widget="slider")),
                ("generator.chirp_s", dict(label="Chirp duration Tc", widget="slider")),
                ("generator.idle_s", dict(label="Idle time after each ramp", display_unit="ms", scale=1.0e-3)),
                ("generator.k_v_hz_per_v", dict(label="VCO sensitivity Kv")),
                ("generator.v0_v", dict(label="Control voltage V0 at f0")),
                ("generator.sfcw_step_hz", dict(label="Step spacing df")),
                ("generator.sfcw_n_steps", dict(label="Number of steps N")),
                ("generator.sfcw_t_step_s", dict(label="Dwell time per step")),
                ("generator.phase_model", dict(label="Phase model")),
                ("generator.phi0_rad", dict(label="Phase offset phi0", **sl(-math.pi, math.pi, 0.01))),
                ("tx.a_in_v", dict(label="Amplitude A_in", widget="slider")),
                ("generator.spectrum_representation", dict(label="Representation of the view")),
                ("generator.spectrum_fs_hz", dict(label="View sampling rate")),
                ("generator.spectrum_n_samples", dict(label="View samples")),
                ("generator.spectrum_window", dict(label="Spectral window")),
                ("generator.spectrum_f_c_hz", dict(label="Reference carrier f_c"))]
    if scope_id == SCOPES[1]:
        out = [("tx.chain_declared", dict(label="Declare the transmit chain")),
               ("tx.gain_db", dict(label="Amplifier gain G_PA", widget="slider")),
               ("tx.line_loss_db", dict(label="Feed-line loss L_line (PA -> antenna)", **SHARED_STYLE["tx.line_loss_db"])),
               ("tx.phase_rad", dict(label="Insertion phase theta", **sl(-math.pi, math.pi, 0.01))),
               ("tx.r_load_ohm", dict(label="Reference impedance R_load")),
               ("tx.a_in_v", dict(label="Amplitude A_in", widget="slider")),
               ("tx.antenna_directivity_dbi", dict(label="Antenna directivity D", widget="slider")),
               ("tx.antenna_efficiency", dict(label="Antenna efficiency eta", **sl(0.05, 1.0, 0.01))),
               ("tx.pattern", dict(label="Antenna pattern", widget="toggle_buttons")),
               ("tx.pattern_width_m", dict(label="Aperture width a", widget="slider")),
               ("tx.pattern_height_m", dict(label="Aperture height b", widget="slider")),
               ("tx.pattern_diameter_m", dict(label="Aperture diameter d", widget="slider")),
               ("tx.boresight_azimuth_deg", dict(label="Boresight azimuth (radar frame)", **SHARED_STYLE["tx.boresight_azimuth_deg"])),
               ("tx.boresight_elevation_deg", dict(label="Boresight elevation (radar frame)", **SHARED_STYLE["tx.boresight_elevation_deg"])),
               ("rx.polarization_model", dict(label=SHARED_LABELS["rx.polarization_model"], **SHARED_STYLE["rx.polarization_model"])),
               ("rx.pol_tx_state", dict(label=SHARED_LABELS["rx.pol_tx_state"], **SHARED_STYLE["rx.pol_tx_state"])),
               ("rx.pol_tx_angle_deg", dict(label=SHARED_LABELS["rx.pol_tx_angle_deg"], **SHARED_STYLE["rx.pol_tx_angle_deg"]))]
        for t in _targets_of(state):
            out.append((f"targets[{t.id}].azimuth_deg", dict(label=f"{t.id} azimuth", mirror="B4")))
            out.append((f"targets[{t.id}].elevation_deg", dict(label=f"{t.id} elevation", mirror="B4")))
        return out
    if scope_id == SCOPES[2]:
        out = [("propagation.c_mps", dict(label="Propagation speed c")),
               ("propagation.delay_model", dict(label="Delay model")),
               ("propagation.clutter", dict(label="Clutter (DEFERRED: REFUSED by name)"))]
        pattern_on = effective_state(state, "B3").tx.pattern != "none"
        for t in _targets_of(state):
            p = f"targets[{t.id}]."
            # C2a: ONE authoritative control per target field. Scope 4 owns the target fields; scope 3 shows the distance as a MIRROR of scope 4's control (the identical ControlSpec of
            # lab_compute_b.controls('B4'): same unit, legal range and rail) and the angles only while they are inputs of B3 (VAL2 fix sci-VAL2-01: a transmit pattern on the evaluated
            # state; the echo amplitudes then carry f_t toward the target). The other target fields are read-only linked rows (linked_target_rows).
            out.append((p + "range_m", dict(label=f"{t.id} range R (scope 4 field)", mirror="B4")))
            if pattern_on:
                out += [(p + "azimuth_deg", dict(label=f"{t.id} azimuth (scope 4 field)", mirror="B4")),
                        (p + "elevation_deg", dict(label=f"{t.id} elevation (scope 4 field)", mirror="B4"))]
        return out
    raise _refuse("scope_id", f"unknown scope {scope_id!r} (known: {SCOPES})")


# C2a: the presentation of the C1 fields this module exposes. A field that another scope also shows (rx.polarization_model / pol_tx_state / pol_tx_angle_deg in scope 5) must be built
# with the SAME widget type, display unit and rail there, so that lab_view_*._ensure_control shares ONE widget. B1b (AUD-03): this table is the ONE definition; lab_compute_b.controls('B5')
# builds those three fields from it (and from SHARED_LABELS), so scopes 2 and 5 present them identically and share one widget per field. Rails are the
# LEGAL range of the field (lab_core registry) where it is bounded and short (angles), an EXAMPLE window of the legal range otherwise (the line loss: 0 ... 30 dB of the legal 0 ... 100 dB;
# the rail widens, never clamps, when the state holds another value).
SHARED_STYLE = MappingProxyType({
    "tx.line_loss_db": dict(widget="slider", slider=(0.0, 30.0, 0.1)),
    "tx.boresight_azimuth_deg": dict(widget="slider", slider=(-180.0, 180.0, 0.5)),
    "tx.boresight_elevation_deg": dict(widget="slider", slider=(-90.0, 90.0, 0.5)),
    "rx.polarization_model": dict(widget="toggle_buttons"),
    "rx.pol_tx_state": dict(widget="toggle_buttons"),
    "rx.pol_tx_angle_deg": dict(widget="slider", slider=(-180.0, 180.0, 0.5)),
})
# B1b (AUD-03): the labels of the fields scopes 2 and 5 share (ONE row per field is shown by both scopes: whichever scope builds it first, the label is the same)
SHARED_LABELS = MappingProxyType({"rx.polarization_model": "Polarization model", "rx.pol_tx_state": "TX polarization state", "rx.pol_tx_angle_deg": "TX linear polarization angle"})
# B1b (AUD-03): the fields of scope 2 that scope 5 shows too (lab_compute_b.controls('B5')); each is presented from SHARED_STYLE / SHARED_LABELS in both scopes
SHARED_WITH_SCOPE5 = ("rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg")
# C2a: the target fields of scope 3. MIRRORED: shown as a mirror of scope 4's control (always); PATTERN_MIRRORED: mirrored only while a transmit pattern is on (inputs of B3 then); LINKED:
# documented by scope 3 (they reach the propagation) but edited in scope 4 only (read-only rows here).
S3_MIRRORED_TARGET_FIELDS = ("range_m",)
S3_PATTERN_MIRRORED_TARGET_FIELDS = ("azimuth_deg", "elevation_deg")
S3_LINKED_TARGET_FIELDS = ("enabled", "motion", "velocity_mps", "osc_amplitude_m", "osc_frequency_hz", "osc_phase_rad", "reflection_mag", "reflection_phase_rad", "rcs_m2")
LINKED_NAVIGATION_HINT = "edit in scope 4 (tab '4 Targets'): one authoritative value per field"


def control_paths(scope_id: str, state: LabState | None = None) -> tuple:
    """The LabState field paths of the controls of a scope (targets expanded for the targets of `state`; scope 3: the target angles only while a transmit pattern is on)."""
    st = state if state is not None else L.default_state()
    return tuple(p for p, _ in _control_table(scope_id, st))


def scope4_specs(state: LabState) -> dict:
    """{path: ControlSpec} of scope 4's target controls (lab_compute_b.controls('B4'): the AUTHORITATIVE presentation of every target field: unit, display unit, legal range, rail)."""
    from . import lab_compute_b as _cb                   # imported here: lab_compute_b is not needed by the rest of this module
    return {s.path: s for s in _cb.controls("B4", state)}


def controls(scope_id: str, state: LabState | None = None) -> list:
    """The `lab_ui.ControlSpec` list of a scope: every one is a field of `lab_core.field_registry` (widget -> LabState field -> fmcwsim parameter, unit, bounds, tooltip, the blocks a
    change invalidates); none is decorative. `state` provides the targets (one group of controls per target) and the engineering prefixes of the labels. A target field is the MIRROR of
    scope 4's control (`scope4_specs`: the identical ControlSpec, only the label differs)."""
    st = state if state is not None else L.default_state()
    out, s4 = [], None
    for p, kw in _control_table(scope_id, st):
        kw = dict(kw)
        if kw.pop("mirror", None):
            s4 = scope4_specs(st) if s4 is None else s4
            if p not in s4:
                raise _refuse(p, "scope 4 has no control for this target field (the mirror needs its authoritative ControlSpec)")
            out.append(dataclasses.replace(s4[p], label=kw["label"]))
        else:
            out.append(_ui.control_spec(p, st, **kw))
    # VAL2 fix ui-VALF-05: the aperture of an E2 pattern must be >= 1 wavelength (antenna_pattern.MIN_APERTURE_WAVELENGTHS) and the pattern wavelength is c / f0 of the SCENE (1 m on the scaled
    # educational scene, 0.14 m at laboratory class): the default rail (0.25 x ... 4 x the 0.22 m default) never reached a valid aperture on the scaled scene. The rail of the TX aperture
    # dimensions now spans 1 ... 12 wavelengths of the scene (the rail widens, never clamps, when the state holds another value)
    if scope_id == SCOPES[1]:
        lam = float(_chain.pattern_wavelength_m(st))
        for i, s in enumerate(out):
            if s.path in TX_APERTURE_PATHS and s.widget == "slider":
                lo, hi = lam * (1.0 + 1.0e-6) / s.scale, 12.0 * lam / s.scale
                out[i] = dataclasses.replace(s, slider=(lo, hi, (hi - lo) / 200.0))
    return out


def linked_target_rows(state: LabState) -> tuple:
    """C2a: the READ-ONLY rows of scope 3 for the target fields scope 4 owns (S3_LINKED_TARGET_FIELDS) and, without a transmit pattern, the angles: per target (list order) a dict
    {'id', 'name', 'enabled', 'paths' (the linked field paths), 'values' {path: state value}, 'active' {path: bool}, 'text' (one line: copies of the LabState values in SI with their
    units; inactive fields omitted), 'hint' (where to edit)}. Display only: no computation, no widget, no second authoritative value."""
    pattern_on = effective_state(state, "B3").tx.pattern != "none"
    fields = S3_LINKED_TARGET_FIELDS + (() if pattern_on else S3_PATTERN_MIRRORED_TARGET_FIELDS)
    units = {"velocity_mps": "m/s", "osc_amplitude_m": "m", "osc_frequency_hz": "Hz", "osc_phase_rad": "rad", "reflection_phase_rad": "rad", "rcs_m2": "m^2", "azimuth_deg": "deg",
             "elevation_deg": "deg"}
    out = []
    for t in _targets_of(state):
        paths = tuple(f"targets[{t.id}].{f}" for f in fields)
        values = {p: L.get_field(state, p) for p in paths}
        active = {p: bool(_ui._is_active(state, p)[0]) for p in paths}
        parts = []
        for p in paths:
            if not active[p] or p.endswith(".enabled"):
                continue
            f = p.rsplit(".", 1)[1]
            v = values[p]
            parts.append(f"{f} = {v}" if isinstance(v, str) else f"{f} = {float(v):.6g}" + (f" {units[f]}" if f in units else ""))
        text = f"{t.id} ({t.name}, {'enabled' if t.enabled else 'DISABLED'}): " + ", ".join(parts)
        out.append(MappingProxyType(dict(id=t.id, name=t.name, enabled=bool(t.enabled), paths=paths, values=MappingProxyType(values), active=MappingProxyType(active), text=text,
                                         hint=LINKED_NAVIGATION_HINT)))
    return tuple(out)


# ====================================================================================================== figure and view helpers
def figure_spec(plot: PlotData, *, annotations: bool = True):
    """The lab_ui.FigureSpec of an EVALUATED PlotData (series -> LineSpec with their transforms; 'hline' / 'vline' annotations -> dotted two-point lines; 'point' annotations ->
    markers). A plot that is not evaluated has nothing to draw (LabRefusal naming the status): the view draws the watermark instead."""
    if not isinstance(plot, PlotData):
        raise _refuse("plot", "must be a PlotData")
    if plot.status != "EVALUATED" or not plot.series:
        raise _refuse("plot", f"{plot.plot_id} is {plot.status}: nothing to draw")
    lines = {i: [] for i in range(len(plot.panels))}
    allx = np.concatenate([s.x for s in plot.series if s.x.size])
    x_lo, x_hi = float(np.min(allx)), float(np.max(allx))
    for s in plot.series:
        tr = L.Trace(s.name, s.x, s.y, plot.x_unit, s.y_unit, plot.block, s.kind)
        kw = dict(marker="o", linestyle="None") if s.style in ("stem", "markers") else {}
        if not kw and s.transform == "imag":
            kw = dict(linestyle="--")                                           # I solid, Q dashed: the two parts of one panel stay distinguishable where they overlap
        lines[s.panel].append(_ui.LineSpec(tr, label=s.name, transform=s.transform, **kw))
    if annotations:
        for a in plot.annotations:
            if a.panel not in lines or not lines[a.panel]:
                continue
            unit = lines[a.panel][0].y_unit()
            if a.kind == "hline":
                tr = L.Trace(_nm(a.name), np.array([x_lo, x_hi]), np.full(2, float(a.y)), plot.x_unit, a.y_unit or unit, plot.block, "bound")
                lines[a.panel].append(_ui.LineSpec(tr, transform=a.transform, linestyle=":"))
            elif a.kind == "vline":
                vals = np.concatenate([l.values()[np.isfinite(l.values())] for l in lines[a.panel] if l.values().size])
                if vals.size == 0:
                    continue
                tr = L.Trace(_nm(a.name), np.array([float(a.x), float(a.x)]), np.array([float(np.min(vals)), float(np.max(vals))]), plot.x_unit, unit, plot.block, "bound")
                lines[a.panel].append(_ui.LineSpec(tr, transform="real", linestyle=":"))
            else:
                if a.x is None or a.y is None or not (math.isfinite(float(a.x)) and math.isfinite(float(a.y))):
                    continue
                tr = L.Trace(_nm(a.name), np.array([float(a.x)]), np.array([float(a.y)]), plot.x_unit, a.y_unit or unit, plot.block, "deterministic_value")
                lines[a.panel].append(_ui.LineSpec(tr, transform=a.transform, marker="o", linestyle="None"))
    panels = tuple(_ui.PanelSpec(tuple(lines[i]), title=p.title, ylabel=p.ylabel, y_log=p.y_log) for i, p in enumerate(plot.panels) if lines[i])
    return _ui.FigureSpec(plot.plot_id, plot.title, panels, xlabel=plot.x_label, x_log=plot.x_log, block=plot.block)


def suggest_view(state: LabState) -> dict:
    """The generator view window (generator.spectrum_fs_hz / spectrum_n_samples) fitted to the scene, as {path: value} for lab_core.set_fields (the view fields are 'local': they
    change only scope 1 and the TX window of scope 2). Repeating waveform: the smallest rate with f_s > 4 x the largest instantaneous frequency of the representation that makes
    f_s T_rep an integer, two whole repetitions (exact line spectrum, spectrum of the whole sweep); when two repetitions would not fit in memory (lab-class carrier: GHz-rate
    sampling of seconds) the rate is the 1-2-5 ceiling and the window a 4096-sample SNAPSHOT (the spectrum is then a short-time spectrum: scope 1 says so). The representation and
    the window shape stay the user's."""
    g = state.generator
    w = _chain.build_waveform(state)
    rep = g.spectrum_representation
    if rep == "rf":
        f_dev = float(w.f_max)
    else:
        fc = g.spectrum_f_c_hz if (rep == "envelope" and g.spectrum_f_c_hz is not None) else float(_ws.baseband_carrier(w))
        f_dev = max(abs(float(w.f_min) - fc), abs(float(w.f_max) - fc))
    T = float(w.T_rep)
    if f_dev <= 0.0:
        return {"generator.spectrum_fs_hz": g.spectrum_fs_hz, "generator.spectrum_n_samples": g.spectrum_n_samples}
    if math.isfinite(T):
        M = math.ceil(4.0 * f_dev * T)
        if M >= 8 and 2 * M <= _ws.MAX_SAMPLES:
            return {"generator.spectrum_fs_hz": M / T, "generator.spectrum_n_samples": 2 * M}
    return {"generator.spectrum_fs_hz": _nice_ceil(4.0 * f_dev), "generator.spectrum_n_samples": 4096}


SCALED_SFCW_STEPS = 8
SCALED_SFCW_DWELL_S = 4.0e-3


def suggest_sfcw_plan(state: LabState) -> dict:
    """The stepped-frequency plan of the educationally scaled scene as {path: value} for lab_core.set_fields (empty for any other scale: the lab-class defaults are its own plan). It is the
    plan of the verified reference scenarios `ref_sfcw_*_scaled_*` (E1 / PB4): N = 8 steps of df = B / N (the synthetic bandwidth N df equals the generator's chirp bandwidth B, 4 kHz in
    the default scaled scene) and a dwell of 4 ms, longer than the round-trip delay 2 R / c of the scaled targets (ms). The lab-class step plan (5.05 MHz, 0.5 ms) applied to a
    1 kHz carrier would be a 500 MHz band at a wavelength of 1 m."""
    if state.scale != "scaled_educational":
        return {}
    g = state.generator
    return {"generator.sfcw_n_steps": SCALED_SFCW_STEPS, "generator.sfcw_step_hz": float(g.bandwidth_hz) / SCALED_SFCW_STEPS, "generator.sfcw_t_step_s": SCALED_SFCW_DWELL_S}


__all__ = ["LabRefusal", "Series", "PanelInfo", "Annotation", "OptionSpec", "PlotSpec", "PlotData", "PLOTS", "PLOT_IDS", "SCOPES", "SCOPE_BLOCK", "DERIVED_KEYS", "plot_data", "scope_plots",
           "plot_b1_inst_frequency", "plot_b1_signal", "plot_b1_spectrum", "plot_b2_signals", "plot_b2_spectra", "plot_b2_pattern", "plot_b3_signals", "plot_b3_power_distance",
           "plot_b3_frequencies", "derived_quantities", "controls", "control_paths", "option_specs", "resolve_options", "figure_spec", "decimate_extrema", "suggest_view", "effective_state", "plot_hash", "coupling_key", "GUARDED_BLOCKS", "suggest_sfcw_plan",
           "SHARED_STYLE", "SHARED_LABELS", "SHARED_WITH_SCOPE5", "S3_MIRRORED_TARGET_FIELDS", "S3_PATTERN_MIRRORED_TARGET_FIELDS", "S3_LINKED_TARGET_FIELDS", "LINKED_NAVIGATION_HINT", "linked_target_rows", "scope4_specs",
           "POLARIZATION_FIELDS", "S2_POLARIZATION_KEYS", "ATMOSPHERIC_GAP", "CLUTTER_GAP"]

