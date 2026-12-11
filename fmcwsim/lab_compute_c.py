"""A1c_compute - the COMPUTE LAYER of scopes 7-9 (IF filters, ADC, digital processing) of the nine-scope FMCW laboratory (fmcwsim/lab_compute_c.py). SYNTHETIC.

Notes: build_lab/A1c_compute/IMPLEMENTATION_NOTES.md. Pure Python, deterministic, NO widgets. Every plot of the three scopes is produced as a typed `PlotData` (read-only
arrays + units + axis labels + derived quantities with statuses + engine calls + validity notes) from the `lab_chain.BlockOut` results (B7 / B8 / B9) and from fmcwsim
functions ONLY. The only arithmetic here is display arithmetic (axes, dB, unit scaling, transposition of a matrix, selection of a bin / chirp / segment) and the reading of
the view options; no filter, quantizer, transform or estimator is implemented in this module (every transform goes through fmcwsim: if_filter, if_cascade, ext_if, if_aaf,
adc, adc_nonideal, adc_range, adc_noise, dsp_spectrum, dsp_slowtime, dsp_tf, dsp_rdmap, dsp_detect, dsp_motion, dsp_sfcw, dsp_sfcw_motion, stage8, dsp_radar).

PUBLIC API (stable once tested)
* `PlotData`, `Series`, `Image2D`, `Marker`, `VLine`, `HLine`, `Region`, `Panel`, `Readout`: the typed containers.
* `ViewOptions` (frozen, validated; `ViewOptions.from_mapping(dict)`): the view settings that are NOT LabState fields (spectrum window, spectrogram segment, selected chirp /
  bin, CA-CFAR parameters ...).
* `plot_ids(scope)`, `plot_data(plot_id, state, results, options=None, *, explicit=False)`, `scope_plots(scope, state, results, options=None, ...)`, one function per plot
  (`s7_response`, ..., `s9_cfar`), `derived_quantities(scope, state, results, options=None)`, `controls(scope, state=None)`, `view_controls(scope)`, `disabled_controls(scope, state)`,
  `plot_availability(plot_id, state)`, `plot_cost(plot_id)`, the ADC examples (`adc_examples`, `apply_adc_example`), and the display helpers `decimate_extrema`, `zoom`, `readout`.
* C2c (campaign C): the scope-7 description of the post sections (if_chain.post_sections), the scope-8 channel inspection (`ViewOptions.s8_channel`, `S8_CHANNELS`), the scope-9
  acquisition editors (`ACQUISITION_EDITORS`, `acquisition_editor_values`, `apply_acquisition`: they WRITE record.fs_hz / record.n_samples through lab_core.set_acquisition) and the
  acquisition / resolution separation (`ACQUISITION_GROUPS`, `acquisition_table`). Notes: build_lab/C2c/IMPLEMENTATION_NOTES.md.
* `results` is a `lab_chain.ChainRun`, a mapping {block: BlockOut} or one `BlockOut`.

STATUSES of a plot: EVALUATED | NOT_REQUESTED | NOT_APPLICABLE | NOT_EVALUATED | REFUSED | NEEDS_RUN | STALE. A plot that is not EVALUATED carries NO series and says why (the
engine's named parameter when an engine refused). A result of an obsolete configuration (the block hash differs from the state) is STALE: never drawn as current.

THE ESTIMATOR RULE. Every estimate shown here (beat ridge, range profile, Doppler spectrum, displacement, spectra of the record) is computed from the digitalized record /
the simulation-side analog signal ONLY; the simulated ground truth is evaluated AFTER the estimates (`Series.role == 'truth'` / `'theory'`), kept in separate series, and never
handed to an estimator (the estimator calls run under `lab_chain._no_truth`, a runtime guard that refuses `motion_scene.ground_truth`).

SIGNED CONVENTIONS (project): R(t) radar-target range, v = dR/dt > 0 receding, f_D = -2 v / lambda, complex beat f_b = f_echo - f_TX = -S tau + f_D, I/Q line at +f_b, echo
phase -4 pi R / lambda. R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m): f_m is the MECHANICAL frequency, not the Doppler frequency.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from . import adc as _adc
from . import adc_noise as _an
from . import adc_nonideal as _ani
from . import adc_range as _ar
from . import dsp_cfar as _cf
from . import dsp_detect as _dd
from . import dsp_motion as _dm
from . import dsp_radar as _dr
from . import dsp_record as _rec
from . import dsp_sfcw as _sf
from . import dsp_slowtime as _st
from . import dsp_spectrum as _dsp
from . import dsp_tf as _tf
from . import dsp_window as _dw
from . import ext_chain as _ec
from . import ext_if as _ei
from . import if_aaf as _aaf
from . import if_filter as _flt
from . import if_noise as _nz
from . import lab_chain as C
from . import lab_core as L
from . import lab_text_c as _T
from . import lab_ui as U
from . import motion_scene as _ms
from .lab_chain import Derived, Reason
from .lab_core import LabRefusal, LabState

LABEL = "SYNTHETIC"
SCOPES = ("S7", "S8", "S9")
SCOPE_BLOCK = MappingProxyType({"S7": "B7", "S8": "B8", "S9": "B9"})
BLOCK_SCOPE = MappingProxyType({v: k for k, v in SCOPE_BLOCK.items()})
PLOT_IDS = MappingProxyType({
    "S7": ("s7_response", "s7_waveform", "s7_spectrum", "s7_beat", "s7_spectrogram", "s7_iq", "s7_phase_delay", "s7_impulse_step"),
    "S8": ("s8_sampling", "s8_quantized", "s8_spectra", "s8_error", "s8_transfer"),
    "S9": ("s9_matrix", "s9_range_profile", "s9_doppler", "s9_rd_map", "s9_range_time", "s9_position", "s9_displacement", "s9_spectrogram", "s9_motion_spectrum", "s9_cfar"),
})
PRIMARY_IDS = MappingProxyType({
    "S7": ("s7_response", "s7_waveform", "s7_spectrum", "s7_beat", "s7_spectrogram", "s7_iq"),
    "S8": ("s8_sampling", "s8_quantized", "s8_spectra", "s8_error"),
    "S9": ("s9_matrix", "s9_range_profile", "s9_doppler", "s9_rd_map", "s9_range_time", "s9_position", "s9_displacement", "s9_spectrogram", "s9_motion_spectrum"),
})
PLOT_SCOPE = MappingProxyType({p: s for s, ps in PLOT_IDS.items() for p in ps})
PLOT_STATUSES = ("EVALUATED", "NOT_REQUESTED", "NOT_APPLICABLE", "NOT_EVALUATED", "REFUSED", "NEEDS_RUN", "STALE")
ROLES = ("signal", "estimate", "theory", "truth", "model", "reference")
UNITS_NOTE = C.UNITS_NOTE
VALIDITY_NOTE = C.VALIDITY_NOTE
CONVENTIONS = C.CONVENTIONS
KINDS = C.KINDS
TRUTH_ROLES = ("theory", "truth")

# the declared cost class of the (re)computation of each plot FROM AN EXISTING chain result: 'auto' = a debounced automatic update (measured below lab_core.AUTO_BUDGET_S on the
# reference scenes, tests/test_lab_compute_c_cost.py), 'run' = the Run button (a heavy transform of a long / large record). EMPIRICAL (this machine); the chain blocks themselves
# keep their own lab_core cost classes.
PLOT_COST = MappingProxyType({
    "s7_response": "auto", "s7_waveform": "auto", "s7_spectrum": "auto", "s7_beat": "auto", "s7_spectrogram": "auto", "s7_iq": "auto", "s7_phase_delay": "auto", "s7_impulse_step": "auto",
    "s8_sampling": "auto", "s8_quantized": "auto", "s8_spectra": "auto", "s8_error": "auto", "s8_transfer": "auto",
    "s9_matrix": "auto", "s9_range_profile": "auto", "s9_doppler": "auto", "s9_rd_map": "auto", "s9_range_time": "auto", "s9_position": "auto", "s9_displacement": "auto",
    "s9_spectrogram": "auto", "s9_motion_spectrum": "auto", "s9_cfar": "run",
})


# the plots whose cost depends on a VIEW option: they are 'auto' at the defaults and return NEEDS_RUN (named option) when the STFT would exceed STFT_AUTO_MAX_OPS, until the Run button of
# the plot is pressed (ui-A1c-F04: hop = 1 on the 20 090-sample reference record froze the kernel for 21 s). EMPIRICAL on this machine: the cost is about 1.7e-6 s per frame x segment sample
# (measured: 1232 frames of 392 samples 0.5 s, 4925 frames 2.3 s, 19 699 frames 8.4 s; lab-class record 3116 frames of 160 samples 0.7 s), so the cap keeps one STFT plot below
# lab_core.AUTO_BUDGET_S = 0.75 s.
CONDITIONAL_RUN_PLOTS = ("s7_beat", "s7_spectrogram")
STFT_AUTO_MAX_OPS = 4.5e5
FLAT_SWING_ULPS = 1000.0       # scope 8: a quantizer input whose peak-to-peak is within this many ulp of its largest |value| has NO swing (EMPIRICAL policy, see _s8_derived_all)

# view option -> the plots of its scope whose PlotData it changes (a test compares this table with the actual dependence: a plot outside the list is bit-identical when the option changes)
VIEW_OPTION_PLOTS = MappingProxyType({
    "s7_noise": ("s7_waveform", "s7_spectrum", "s7_beat", "s7_spectrogram", "s7_iq"),
    "s7_spectrum_window": ("s7_spectrum",), "s7_spectrum_n_fft": ("s7_spectrum",), "s7_spectrum_normalization": ("s7_spectrum",), "s7_spectrum_source": ("s7_spectrum",),
    "s7_stft_segment": ("s7_beat", "s7_spectrogram"), "s7_stft_hop": ("s7_beat", "s7_spectrogram"), "s7_stft_window": ("s7_beat", "s7_spectrogram"), "s7_stft_n_fft": ("s7_beat", "s7_spectrogram"),
    "s7_spectrogram_source": ("s7_spectrogram",),
    "s7_response_f_min_hz": ("s7_response", "s7_phase_delay"), "s7_response_f_max_hz": ("s7_response", "s7_phase_delay"), "s7_response_points": ("s7_response", "s7_phase_delay"),
    "s7_time_end_s": ("s7_impulse_step",), "s7_time_points": ("s7_impulse_step",),
    "s8_view_samples": ("s8_sampling", "s8_quantized", "s8_error"),
    "s8_channel": ("s8_sampling", "s8_quantized", "s8_spectra", "s8_error", "s8_transfer"),        # C2c: the I / Q channel inspection of an I/Q receiver (every scope-8 plot)
    "s8_spectrum_window": ("s8_spectra",), "s8_spectrum_n_fft": ("s8_spectra",), "s8_amplitude_v": ("s8_spectra", "s8_error"),
    "s8_transfer_points": ("s8_transfer",), "s8_transfer_scatter": ("s8_transfer",),
    "s9_chirp_index": ("s9_range_profile", "s9_doppler"), "s9_range_bin": ("s9_range_profile", "s9_doppler"), "s9_range_m": ("s9_range_profile", "s9_doppler"),
    "s9_doppler_n_fft": ("s9_doppler",),
    "s9_cfar_n_train": ("s9_cfar",), "s9_cfar_n_guard": ("s9_cfar",), "s9_cfar_pfa": ("s9_cfar",), "s9_cfar_edge": ("s9_cfar",), "s9_cfar_sum_rtol": ("s9_cfar",),
    "s9_cfar_doppler_index": ("s9_cfar",),
    "s9_map_dynamic_range_db": ("s9_rd_map",),                  # the colour-range row of the range-Doppler map; every map is also re-drawn with the new floor (DRAW_OPTIONS)
})
# options that only change how an existing PlotData is drawn (decimation budget, spectrogram colour floor): no plot is recomputed, the drawn ones are re-rendered
DISPLAY_ONLY_OPTIONS = ("max_points", "s9_stft_dynamic_range_db")
DRAW_OPTIONS = ("s9_map_dynamic_range_db",)              # in VIEW_OPTION_PLOTS (one plot carries a derived row of it) AND a re-render of the other plots


def view_option_effect(names) -> tuple:
    """(plot ids to recompute | None, redraw) for a set of changed view options: None = every plot of the scope (an option the table does not know is never assumed harmless), redraw =
    a display option changed, so the plots that are NOT recomputed must still be re-rendered. The scope of the plot ids is the caller's (plots of other scopes are simply absent)."""
    names = tuple(names)
    plots, redraw = [], False
    for n in names:
        if n in DISPLAY_ONLY_OPTIONS or n in DRAW_OPTIONS:
            redraw = True
        if n in VIEW_OPTION_PLOTS:
            plots.extend(VIEW_OPTION_PLOTS[n])
        elif n not in DISPLAY_ONLY_OPTIONS:
            return None, True
    return tuple(dict.fromkeys(plots)), redraw


class _Stop(Exception):
    """Internal control flow: a plot that cannot be produced (status, named parameter, text)."""

    def __init__(self, status: str, parameter, text: str):
        super().__init__(text)
        self.status, self.parameter, self.text = status, parameter, text


def _refuse(parameter: str, message: str):
    return LabRefusal(parameter, message)


# ====================================================================================================== containers
def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _share(a):
    if isinstance(a, np.ndarray) and not a.flags.writeable:
        return a
    return _ro(a)


def _safe_name(name: str) -> str:
    """A lab_core trace name (letters, digits and _ - . ( ) [ ] + and spaces; no double underscore; at most 80 characters)."""
    out = "".join(ch if (ch.isalnum() and ch.isascii()) or ch in "_-.()[]+ " else " " for ch in str(name))
    while "__" in out:
        out = out.replace("__", "_")
    out = " ".join(out.split())
    return (out or "trace")[:80]


@dataclass(frozen=True, eq=False)
class Series:
    """One curve: x (SI base unit), y (real or complex; NaN = masked / not defined), their units and axis labels, the `role` (signal | estimate | theory | truth | model | reference),
    the `kind` (lab_chain.KINDS), the `panel` it is drawn in, the `style` ('line' | 'steps' | 'stem' | 'markers' | 'plane' for a complex trace drawn as Q versus I), a note.
    Full resolution: decimation is a display helper (`decimate_extrema`), never applied to the data."""
    name: str
    x: np.ndarray
    y: np.ndarray
    x_unit: str
    y_unit: str
    role: str = "signal"
    kind: str = "deterministic_value"
    panel: int = 0
    style: str = "line"
    note: str = ""
    x_label: str = ""
    y_label: str = ""
    x2: object = None                 # an optional SECOND x axis on the same samples (e.g. the speed v = -lambda f_D / 2 under the Doppler axis), same length as x
    x2_unit: str = ""

    def __post_init__(self):
        if self.x2 is not None:
            x2 = np.asarray(self.x2, dtype=float)
            if x2.shape != np.asarray(self.x).shape:
                raise _refuse(f"series[{self.name}].x2", "the second axis must have the shape of x")
            object.__setattr__(self, "x2", _share(x2))
        if self.role not in ROLES:
            raise _refuse("series.role", f"must be one of {ROLES}, got {self.role!r}")
        if self.kind not in KINDS:
            raise _refuse("series.kind", f"must be one of {tuple(KINDS)}, got {self.kind!r}")
        x, y = np.asarray(self.x), np.asarray(self.y)
        if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
            raise _refuse(f"series[{self.name}]", f"x and y must be 1-D arrays of the same length, got {x.shape} and {y.shape}")
        if x.dtype.kind not in "biuf" or y.dtype.kind not in "biufc":
            raise _refuse(f"series[{self.name}]", "x must be real and y numeric")
        if not np.all(np.isfinite(x)):
            raise _refuse(f"series[{self.name}].x", "the axis must be finite")
        object.__setattr__(self, "x", _share(x.astype(float, copy=False)))
        object.__setattr__(self, "y", _share(y))
        if self.style not in ("line", "steps", "stem", "markers", "plane"):
            raise _refuse("series.style", f"unknown style {self.style!r}")

    @property
    def is_truth(self) -> bool:
        return self.role in TRUTH_ROLES

    @property
    def is_complex(self) -> bool:
        return np.iscomplexobj(self.y)

    def trace(self, block: str = "") -> L.Trace:
        """The lab_core.Trace of this series (snapshot / export / lab_ui.LineSpec); a truth / theory series is a 'ground_truth' trace."""
        kind = "ground_truth" if self.is_truth else ("estimate" if self.role == "estimate" else self.kind)
        return L.Trace(_safe_name(self.name), self.x, self.y, self.x_unit, self.y_unit, block, kind)

    def nearest(self, x0: float) -> int:
        return _nearest(self.x, float(x0))


@dataclass(frozen=True, eq=False)
class Image2D:
    """A two-dimensional field z(y, x) (rows = y, columns = x), real or complex (the display transform magnitude / dB / phase is display arithmetic: `magnitude`, `db`, `phase`),
    with its axes, units and the colour-bar label. `mask` (bool, same shape) marks the cells that carry NO physical meaning (drawn masked, never filled). `role`: signal | estimate."""
    name: str
    z: np.ndarray
    x: np.ndarray
    y: np.ndarray
    x_unit: str
    y_unit: str
    z_unit: str
    z_label: str
    role: str = "estimate"
    kind: str = "estimate"
    note: str = ""
    mask: object = None
    x_label: str = ""
    y_label: str = ""

    def __post_init__(self):
        z, x, y = np.asarray(self.z), np.asarray(self.x), np.asarray(self.y)
        if z.ndim != 2 or x.ndim != 1 or y.ndim != 1 or z.shape != (y.size, x.size):
            raise _refuse(f"image[{self.name}]", f"z must have shape (len(y), len(x)) = ({y.size}, {x.size}), got {z.shape}")
        if self.role not in ROLES or self.kind not in KINDS:
            raise _refuse(f"image[{self.name}]", "unknown role or kind")
        object.__setattr__(self, "z", _share(z))
        object.__setattr__(self, "x", _share(x.astype(float, copy=False)))
        object.__setattr__(self, "y", _share(y.astype(float, copy=False)))
        if self.mask is not None:
            m = np.asarray(self.mask, dtype=bool)
            if m.shape != z.shape:
                raise _refuse(f"image[{self.name}].mask", "the mask must have the shape of z")
            object.__setattr__(self, "mask", _share(m))

    def magnitude(self) -> np.ndarray:
        return np.abs(self.z)

    def phase(self) -> np.ndarray:
        return np.angle(self.z)

    def db(self, reference: float = 1.0, floor_db: float | None = None) -> np.ndarray:
        """20 log10(|z| / reference) in dB (display arithmetic); `floor_db` replaces everything below it (None: no floor, -inf kept)."""
        with np.errstate(divide="ignore"):
            out = 20.0 * np.log10(np.abs(self.z) / float(reference))
        return out if floor_db is None else np.maximum(out, float(floor_db))

    def at(self, x0: float, y0: float) -> tuple:
        """Nearest-cell readout (row, column, x, y, value)."""
        j, i = _nearest(self.x, float(x0)), _nearest(self.y, float(y0))
        return i, j, float(self.x[j]), float(self.y[i]), self.z[i, j]


@dataclass(frozen=True)
class Marker:
    """Points drawn on a panel (peaks, theory values, detections ...): arrays x, y with their units; `role` as for a Series."""
    name: str
    x: np.ndarray
    y: np.ndarray
    x_unit: str
    y_unit: str
    role: str = "estimate"
    panel: int = 0
    note: str = ""

    def __post_init__(self):
        object.__setattr__(self, "x", _share(np.atleast_1d(np.asarray(self.x, dtype=float))))
        object.__setattr__(self, "y", _share(np.atleast_1d(np.asarray(self.y, dtype=float))))
        if self.x.shape != self.y.shape:
            raise _refuse(f"marker[{self.name}]", "x and y must have the same shape")
        if self.role not in ROLES:
            raise _refuse("marker.role", f"must be one of {ROLES}")


@dataclass(frozen=True)
class VLine:
    name: str
    x: float
    x_unit: str
    role: str = "reference"
    panel: object = None            # None = every panel
    note: str = ""


@dataclass(frozen=True)
class HLine:
    name: str
    y: float
    y_unit: str
    role: str = "reference"
    panel: int = 0
    note: str = ""


@dataclass(frozen=True)
class Region:
    """A span of the x axis (a masked run, the start-up transient, a resolution cell ...): [x0, x1] in `x_unit`."""
    name: str
    x0: float
    x1: float
    x_unit: str
    kind: str = "indicator"
    panel: object = None
    note: str = ""


@dataclass(frozen=True)
class Panel:
    """One axes of the figure: title, y label, y unit (the unit of its series), `y_log`, `equal_axis` (the I/Q plane)."""
    title: str = ""
    ylabel: str = ""
    y_unit: str = ""
    y_log: bool = False
    equal_axis: bool = False


@dataclass(frozen=True, eq=False)
class PlotData:
    """The data of ONE plot. status in PLOT_STATUSES; a plot that is not EVALUATED has no series / images and says why in `reason` (+ `parameter`, the ENGINE's named parameter for
    a refusal) and `reasons`. `series`, `images`, `markers`, `vlines`, `hlines`, `regions` are drawn in the `panels` (shared x axis `x_unit`); `derived`: named quantities with statuses;
    `engine_calls`: the fmcwsim functions used; `x_range_hint`: the suggested initial x window (the data are full resolution); `truth_after_estimates`: True when truth / theory series
    exist (they were evaluated after the estimates and are separate series). SYNTHETIC."""
    plot_id: str
    scope_id: str
    block: str
    title: str
    status: str
    reason: str
    parameter: object
    mode: str
    scale: str
    state_hash: str
    cost_class: str
    elapsed_s: float
    panels: tuple
    x_label: str
    x_unit: str
    series: tuple = ()
    images: tuple = ()
    markers: tuple = ()
    vlines: tuple = ()
    hlines: tuple = ()
    regions: tuple = ()
    derived: MappingProxyType = MappingProxyType({})
    engine_calls: tuple = ()
    warnings: tuple = ()
    reasons: tuple = ()
    notes: tuple = ()
    x_log: bool = False
    x_range_hint: object = None
    children: tuple = ()
    formulation: str = ""
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    units_note: str = UNITS_NOTE
    truth_after_estimates: bool = False
    theory_preview: bool = False        # True: drawn from the CONTROLS of the block alone (analytic response of the designed filters), while the block itself has no current result (VAL fix ped-VAL-01)

    @property
    def evaluated(self) -> bool:
        return self.status == "EVALUATED"

    def get(self, name: str):
        for s in self.series:
            if s.name == name:
                return s
        for s in self.images:
            if s.name == name:
                return s
        raise _refuse("name", f"plot {self.plot_id} has no series / image {name!r}; names: {[s.name for s in self.series] + [i.name for i in self.images]}")

    def series_by_role(self, *roles) -> tuple:
        return tuple(s for s in self.series if s.role in roles)

    def estimate_series(self) -> tuple:
        return self.series_by_role("estimate")

    def truth_series(self) -> tuple:
        return self.series_by_role(*TRUTH_ROLES)

    def traces(self) -> tuple:
        """lab_core.Trace objects of every series (for snapshot / export)."""
        return tuple(s.trace(self.block) for s in self.series)

    def scalars(self) -> tuple:
        """lab_core.Scalar objects of the finite numeric derived quantities (for snapshot / export)."""
        out = []
        for d in self.derived.values():
            if isinstance(d.value, (int, float, np.integer, np.floating)) and not isinstance(d.value, bool) and math.isfinite(float(d.value)):
                out.append(L.Scalar(_safe_name(f"{self.plot_id}.{d.name}"), float(d.value), d.unit, self.block, d.kind))
        return tuple(out)

    def summary(self) -> str:
        lines = [f"{self.plot_id} [{self.status}] {self.title}: {self.reason}" if self.reason else f"{self.plot_id} [{self.status}] {self.title}",
                 f"  series {len(self.series)}, images {len(self.images)}, markers {len(self.markers)}, derived {len(self.derived)}, engine calls {len(self.engine_calls)}"]
        lines += [f"  REASON {r.status} ({r.parameter}): {r.text}" for r in self.reasons]
        lines += [f"  WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


# ====================================================================================================== display helpers (zoom / decimation / cursor readout)
def _nearest(x: np.ndarray, x0: float) -> int:
    """Index of the sample of `x` nearest to x0 (x need not be sorted); -1 for an empty array."""
    x = np.asarray(x)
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


def decimate_extrema(x, y, max_points: int = 6000) -> tuple:
    """Min / max envelope decimation for DISPLAY: returns (x_d, y_d, index) with at most about `max_points` samples, keeping the first and the last sample and, in every bucket, the
    positions of the minimum and the maximum of |y| (complex y: the magnitude decides, the original values are returned; NaN buckets keep their first sample). The data themselves
    are never decimated. An array that already fits is returned unchanged (index = arange)."""
    x, y = np.asarray(x), np.asarray(y)
    n = x.size
    if max_points < 4:
        raise _refuse("max_points", f"must be at least 4, got {max_points}")
    if n <= max_points:
        return x, y, np.arange(n)
    nb = max(1, max_points // 2 - 1)
    edges = np.linspace(0, n, nb + 1).astype(int)
    idx = [0]
    mag = np.abs(y) if np.iscomplexobj(y) else y
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = mag[a:b]
        if np.all(np.isnan(seg)):
            idx.append(a)
            continue
        idx.extend(sorted({a + int(np.nanargmin(seg)), a + int(np.nanargmax(seg))}))
    idx.append(n - 1)
    idx = np.unique(np.asarray(idx, dtype=int))
    return x[idx], y[idx], idx


def zoom(plot: PlotData, x0: float, x1: float, max_points: int = 6000) -> dict:
    """The series of a plot restricted to x in [x0, x1] and decimated with `decimate_extrema`: {name: (x, y, index into the FULL array)}. Pure display arithmetic."""
    if not x1 > x0:
        raise _refuse("zoom", f"need x1 > x0, got ({x0}, {x1})")
    out = {}
    for s in plot.series:
        sel = np.flatnonzero((s.x >= x0) & (s.x <= x1))
        xd, yd, k = decimate_extrema(s.x[sel], s.y[sel], max_points)
        out[s.name] = (xd, yd, sel[k])
    return out


@dataclass(frozen=True)
class Readout:
    """The nearest-sample value of one series at a cursor position (a copy of the data, never an interpolation)."""
    name: str
    role: str
    panel: int
    index: int
    x: float
    y: object
    x_unit: str
    y_unit: str


def readout(plot: PlotData, x0: float, hidden=()) -> tuple:
    """Nearest-sample readout of every visible series of a plot at the cursor position x0 (SI base unit of the plot x axis): values are copies of the data arrays."""
    out = []
    for s in plot.series:
        if s.name in hidden or s.x.size == 0:
            continue
        k = _nearest(s.x, x0)
        out.append(Readout(s.name, s.role, s.panel, k, float(s.x[k]), s.y[k].item() if hasattr(s.y[k], "item") else s.y[k], s.x_unit, s.y_unit))
    return tuple(out)


# ====================================================================================================== view options (NOT LabState fields)
_WINDOWS = ("rectangular", "hann", "hamming", "blackman")
S8_CHANNELS = ("both", "I", "Q")                  # C2c: the converter channels of scope 8 a view can select (I / Q exist only on an I/Q receiver: adc_nonideal.convert_iq)


@dataclass(frozen=True)
class ViewOptions:
    """The view settings of the three scopes that are NOT LabState fields (they never reach a block, never invalidate a result; a change re-renders / re-computes the view only).
    Every field is validated (a bad value is a LabRefusal naming the field). None = 'the default of the view' (documented with each field). The LabState fields that the scopes
    also show (IF chain, ADC, record, DSP: FFT size, window, kept window, STFT segment and hop, bracket, declared range) are controls bound to the state: see `controls()`."""
    max_points: int = 6000                        # display decimation budget (the helper `decimate_extrema`)
    # ---- scope 7
    s7_noise: str = "signal_only"                 # 'signal_only' | 'with_noise' (the filtered E4 realization, when the mixer produced one)
    s7_spectrum_window: str = "hann"
    s7_spectrum_n_fft: object = None              # None = the record length (zero padding never improves the resolution)
    s7_spectrum_normalization: str = "amplitude"  # 'amplitude' (V) | 'psd' (V^2/Hz)
    s7_spectrum_source: str = "longest_run"       # 'longest_run' (E6: the longest unmasked run, never filled) | 'masked_zero' (the whole record, masked samples = explicit 0 V)
    s7_stft_segment: object = None                # samples per segment; None = about 1/16 of the record (view default, EMPIRICAL)
    s7_stft_hop: object = None                    # None = half a segment
    s7_stft_window: str = "hann"
    s7_stft_n_fft: object = None
    s7_spectrogram_source: str = "output"         # 'output' | 'input' of the chain
    s7_response_f_min_hz: object = None           # None = 1e-4 f_max (at least 1 mHz)
    s7_response_f_max_hz: object = None           # None = the Nyquist frequency of the dense grid
    s7_response_points: int = 400
    s7_time_end_s: object = None                  # None = 8 / (2 pi f_c,LP) (as B7)
    s7_time_points: int = 600
    # ---- scope 8
    s8_view_samples: int = 64                     # the suggested initial window of the time plots (the data are the whole record)
    s8_spectrum_window: str = "hann"
    s8_spectrum_n_fft: object = None
    s8_amplitude_v: object = None                 # sine amplitude of the conditional SQNR; None = half the peak-to-peak of the analog samples
    s8_transfer_points: int = 2001
    s8_transfer_scatter: int = 200                # number of record samples overlaid on the transfer curve
    s8_channel: str = "both"                      # C2c: the converter channel(s) drawn: 'both' (default: the pre-C2c plots), 'I' or 'Q' (an I/Q receiver only; NOT_APPLICABLE, named, on a real one)
    # ---- scope 9
    s9_chirp_index: object = None                 # selected chirp of the profile plots; None = the middle chirp
    s9_range_bin: object = None                   # selected range bin (index into the profile); None = the route's own bin, else the strongest
    s9_range_m: object = None                     # selected range [m]: the nearest profile bin (used when s9_range_bin is None)
    s9_doppler_n_fft: object = None               # None = the DSP n_fft when declared, else the number of chirps
    s9_cfar_n_train: object = 8                   # training cells per side (int, or (range, doppler))
    s9_cfar_n_guard: object = 2
    s9_cfar_pfa: float = 1.0e-4
    s9_cfar_edge: str = "not_evaluated"           # 'not_evaluated' | 'truncate' (dsp_cfar)
    s9_cfar_sum_rtol: object = None               # None = the engine default 1e-3; raise it only KNOWINGLY (the engine refuses a large dynamic range by name)
    s9_cfar_doppler_index: object = None          # Doppler column of the one-dimensional CFAR view; None = the strongest cell
    s9_map_dynamic_range_db: float = 60.0         # display floor below the strongest cell of a map
    s9_stft_dynamic_range_db: float = 60.0

    def __post_init__(self):
        def pos_int(name, lo=1, hi=1 << 24, optional=False):
            v = getattr(self, name)
            if v is None and optional:
                return
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not lo <= v <= hi:
                raise _refuse(f"options.{name}", f"must be an integer in [{lo}, {hi}]{' or None' if optional else ''}, got {v!r}")

        def choice(name, allowed):
            if getattr(self, name) not in allowed:
                raise _refuse(f"options.{name}", f"must be one of {allowed}, got {getattr(self, name)!r}")

        def pos_float(name, optional=False, lo_open=True):
            v = getattr(self, name)
            if v is None and optional:
                return
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(float(v)) or (float(v) <= 0.0 if lo_open else float(v) < 0.0):
                raise _refuse(f"options.{name}", f"must be a positive finite number{' or None' if optional else ''}, got {v!r}")

        pos_int("max_points", 4, 10_000_000)
        choice("s7_noise", ("signal_only", "with_noise"))
        choice("s7_spectrum_window", _WINDOWS)
        pos_int("s7_spectrum_n_fft", 8, 1 << 24, True)
        choice("s7_spectrum_normalization", ("amplitude", "psd"))
        choice("s7_spectrum_source", ("longest_run", "masked_zero"))
        pos_int("s7_stft_segment", 4, 1 << 24, True)
        pos_int("s7_stft_hop", 1, 1 << 24, True)
        choice("s7_stft_window", _WINDOWS)
        pos_int("s7_stft_n_fft", 8, 1 << 24, True)
        choice("s7_spectrogram_source", ("output", "input"))
        pos_float("s7_response_f_min_hz", True)
        pos_float("s7_response_f_max_hz", True)
        pos_int("s7_response_points", 8, 100000)
        pos_float("s7_time_end_s", True)
        pos_int("s7_time_points", 8, 1000000)
        pos_int("s8_view_samples", 2, 1 << 24)
        choice("s8_spectrum_window", _WINDOWS)
        pos_int("s8_spectrum_n_fft", 8, 1 << 24, True)
        pos_float("s8_amplitude_v", True)
        pos_int("s8_transfer_points", 16, 1000000)
        pos_int("s8_transfer_scatter", 0, 1000000)
        choice("s8_channel", S8_CHANNELS)
        pos_int("s9_chirp_index", 0, 1 << 24, True)
        pos_int("s9_range_bin", 0, 1 << 24, True)
        pos_float("s9_range_m", True, lo_open=False)
        pos_int("s9_doppler_n_fft", 4, 1 << 24, True)
        for nm in ("s9_cfar_n_train", "s9_cfar_n_guard"):
            v = getattr(self, nm)
            vals = v if isinstance(v, (tuple, list)) else (v,)
            if not (1 <= len(vals) <= 2) or any(isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, np.integer)) or a < (1 if nm.endswith("train") else 0) for a in vals):
                raise _refuse(f"options.{nm}", f"must be a non-negative integer (training cells at least 1) or a pair (range, Doppler), got {v!r}")
            if isinstance(v, list):
                object.__setattr__(self, nm, tuple(v))
        pos_float("s9_cfar_pfa")
        if not float(self.s9_cfar_pfa) < 1.0:
            raise _refuse("options.s9_cfar_pfa", f"must be in (0, 1), got {self.s9_cfar_pfa!r}")
        choice("s9_cfar_edge", ("not_evaluated", "truncate"))
        pos_float("s9_cfar_sum_rtol", True)
        pos_int("s9_cfar_doppler_index", 0, 1 << 24, True)
        pos_float("s9_map_dynamic_range_db")
        pos_float("s9_stft_dynamic_range_db")

    @classmethod
    def from_mapping(cls, d=None) -> "ViewOptions":
        """Options from a mapping (unknown keys are a LabRefusal; a ViewOptions is returned unchanged)."""
        if d is None:
            return cls()
        if isinstance(d, ViewOptions):
            return d
        known = {f.name for f in dataclasses.fields(cls)}
        for k in d:
            if k not in known:
                raise _refuse(f"options.{k}", f"unknown view option (known: {sorted(known)})")
        return cls(**dict(d))

    def replace(self, **kw) -> "ViewOptions":
        return ViewOptions.from_mapping({**dataclasses.asdict(self), **kw})


def _opts(options) -> ViewOptions:
    return ViewOptions.from_mapping(options)


# ====================================================================================================== bridge to lab_ui (data only; no widget)
def to_figure_spec(plot: PlotData, *, hidden=()) -> "U.FigureSpec":
    """The lab_ui.FigureSpec of the SERIES of an evaluated plot (one PanelSpec per panel that has lines, a shared x axis; a complex line is drawn as |z|, a plane series as Q versus I on an
    equal-scale plane). Images (maps, spectrograms) are not part of a FigureSpec: the view renders `PlotData.images` itself. Pure data conversion (no widget is created)."""
    if not plot.evaluated:
        raise _refuse("plot", f"{plot.plot_id} is {plot.status}: there is no figure to build ({plot.reason})")
    lines = [s for s in plot.series if s.name not in hidden]
    if not lines:
        raise _refuse("plot", f"{plot.plot_id} has no series (an image-only plot)")
    block = plot.block
    if any(s.style == "plane" for s in lines):
        ls = tuple(U.LineSpec(s.trace(block), label=s.name, plane=True) for s in lines if s.style == "plane")
        panels = (U.PanelSpec(ls, title=plot.title, ylabel=plot.panels[0].ylabel if plot.panels else "", equal_axis=True),)
    else:
        panels = []
        for i, p in enumerate(plot.panels):
            ps = tuple(U.LineSpec(s.trace(block), label=s.name, transform="abs" if s.is_complex else "real") for s in lines if s.panel == i)
            if ps:
                panels.append(U.PanelSpec(ps, title=p.title, ylabel=p.ylabel, y_log=p.y_log))
        panels = tuple(panels)
    return U.FigureSpec(plot.plot_id, plot.title, panels, plot.x_label, plot.x_log, block)


# ====================================================================================================== results plumbing, builder, gating
def _block(results, B: str):
    """The BlockOut of block B in `results` (a ChainRun, a mapping {block: BlockOut} or one BlockOut); None when absent."""
    if results is None:
        return None
    if isinstance(results, C.BlockOut):
        return results if results.block == B else None
    if isinstance(results, C.ChainRun):
        return results.blocks.get(B)
    if isinstance(results, (dict, MappingProxyType)):
        return results.get(B)
    raise _refuse("results", f"must be a lab_chain.ChainRun, a mapping {{block: BlockOut}} or a BlockOut, got {type(results).__name__}")


class _Build:
    """Mutable collector of one plot (frozen into a PlotData)."""

    def __init__(self, plot_id: str, state: LabState, opts: ViewOptions, block_out=None):
        self.plot_id, self.state, self.o = plot_id, state, opts
        self.scope = PLOT_SCOPE[plot_id]
        self.block = SCOPE_BLOCK[self.scope]
        self.b = block_out
        self.series, self.images, self.markers, self.vlines, self.hlines, self.regions = [], [], [], [], [], []
        self.derived, self.calls, self.warnings, self.reasons, self.notes = {}, [], [], [], []
        self.t0 = time.perf_counter()
        self.x_range_hint = None
        self.x_log = False
        self.truth = False
        self.explicit = False                # the Run button of the plot was pressed (`explicit=True`)
        self.theory_only = False             # a theory-preview plot of scope 7 drawn without a block result (see S7_THEORY_PLOTS)
        self._children = ()

    # ---- content
    def add(self, name, x, y, x_unit, y_unit, *, role="signal", kind="deterministic_value", panel=0, style="line", note="", x_label="", y_label="", x2=None, x2_unit=""):
        s = Series(name, x, y, x_unit, y_unit, role, kind, panel, style, note, x_label, y_label, x2, x2_unit)
        if s.is_truth:
            self.truth = True
        self.series.append(s)
        return s

    def image(self, name, z, x, y, x_unit, y_unit, z_unit, z_label, **kw):
        im = Image2D(name, z, x, y, x_unit, y_unit, z_unit, z_label, **kw)
        self.images.append(im)
        return im

    def mark(self, name, x, y, x_unit, y_unit, *, role="estimate", panel=0, note=""):
        m = Marker(name, x, y, x_unit, y_unit, role, panel, note)
        if role in TRUTH_ROLES:
            self.truth = True
        self.markers.append(m)

    def vline(self, name, x, x_unit, *, role="reference", panel=None, note=""):
        if role in TRUTH_ROLES:
            self.truth = True
        self.vlines.append(VLine(name, float(x), x_unit, role, panel, note))

    def hline(self, name, y, y_unit, *, role="reference", panel=0, note=""):
        self.hlines.append(HLine(name, float(y), y_unit, role, panel, note))

    def region(self, name, x0, x1, x_unit, *, kind="indicator", panel=None, note=""):
        self.regions.append(Region(name, float(x0), float(x1), x_unit, kind, panel, note))

    def val(self, name, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        if status not in C.DERIVED_STATUSES:
            raise _refuse("status", f"derived status {status!r} not in {C.DERIVED_STATUSES}")
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self.derived[name] = Derived(name, value, unit, status, kind, note)

    def call(self, text):
        if text not in self.calls:
            self.calls.append(text)

    def warn(self, text):
        if text and str(text) not in self.warnings:
            self.warnings.append(str(text))

    def reason(self, status, parameter, text, source="lab_compute_c"):
        self.reasons.append(Reason(status, parameter, text, source))

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    # ---- freezing
    def _meta(self):
        st = self.state
        b = self.b
        return dict(plot_id=self.plot_id, scope_id=self.scope, block=self.block, title=_TITLES[self.plot_id], mode=st.mode, scale=st.scale,
                    state_hash=L.block_hash(st, self.block), cost_class=PLOT_COST[self.plot_id], elapsed_s=time.perf_counter() - self.t0,
                    formulation=(b.formulation if b is not None else C.formulation_of(st)))

    def stopped(self, status: str, parameter, text: str) -> PlotData:
        if status not in PLOT_STATUSES or status == "EVALUATED":
            raise _refuse("status", f"a stopped plot has a non-EVALUATED status, got {status!r}")
        rs = [Reason(status if status in C.DERIVED_STATUSES else "NOT_EVALUATED", parameter, text, "lab_compute_c")] + list(self.reasons)
        pn = _PANELS.get(self.plot_id, (Panel(),))
        return PlotData(**self._meta(), status=status, reason=text, parameter=parameter, panels=tuple(pn), x_label=_XLABEL.get(self.plot_id, ""), x_unit=_XUNIT.get(self.plot_id, ""),
                        reasons=tuple(rs), warnings=tuple(self.warnings), notes=tuple(self.notes), x_log=self.x_log)

    def finish(self, panels, x_label: str, x_unit: str) -> PlotData:
        if not self.series and not self.images:
            raise _refuse("plot", f"{self.plot_id}: an EVALUATED plot needs at least one series or image")
        n_panels = len(panels)
        for s in self.series:
            if not 0 <= s.panel < n_panels:
                raise _refuse(f"series[{s.name}].panel", f"panel {s.panel} outside 0 ... {n_panels - 1}")
        for s in self.series:
            if s.x_unit != x_unit and s.style != "plane":
                raise _refuse(f"series[{s.name}].x_unit", f"every series of a plot shares the x unit {x_unit!r}, got {s.x_unit!r}")
        return PlotData(**self._meta(), status="EVALUATED", reason="", parameter=None, panels=tuple(panels), x_label=x_label, x_unit=x_unit, series=tuple(self.series),
                        images=tuple(self.images), markers=tuple(self.markers), vlines=tuple(self.vlines), hlines=tuple(self.hlines), regions=tuple(self.regions),
                        derived=MappingProxyType(dict(self.derived)), engine_calls=tuple(self.calls), warnings=tuple(dict.fromkeys(self.warnings)), reasons=tuple(self.reasons),
                        notes=tuple(self.notes), x_log=self.x_log, x_range_hint=self.x_range_hint, children=tuple(self._children), truth_after_estimates=self.truth, theory_preview=self.theory_only)


_TITLES = MappingProxyType({
    "s7_response": "Filter frequency response", "s7_waveform": "Input and output waveform", "s7_spectrum": "Input and output spectrum", "s7_beat": "Beat frequency versus time: theory and estimate",
    "s7_spectrogram": "Time-frequency spectrogram of the filtered signal", "s7_iq": "I/Q trajectory before and after the chain", "s7_phase_delay": "Phase response and group delay",
    "s7_impulse_step": "Impulse response and step response",
    "s8_sampling": "Analog waveform and sampling instants", "s8_quantized": "Sampled and quantized waveform", "s8_spectra": "Spectra before and after digitization",
    "s8_error": "Quantization error versus time", "s8_transfer": "Quantizer transfer curve",
    "s9_matrix": "Fast-time versus slow-time matrix", "s9_range_profile": "Range profile", "s9_doppler": "Doppler spectrum", "s9_rd_map": "Range-Doppler map", "s9_range_time": "Range-time map",
    "s9_position": "Position (range) versus time", "s9_displacement": "Displacement versus time", "s9_spectrogram": "Time-frequency spectrogram of the digital record",
    "s9_motion_spectrum": "Spectrum of the estimated oscillatory motion", "s9_cfar": "CA-CFAR detection and threshold",
})
_PANELS = {}
_XLABEL = {}
_XUNIT = {}


def plot_ids(scope: str, primary_only: bool = False) -> tuple:
    """The plot ids of a scope ('S7' | 'S8' | 'S9', or its block 'B7' ... 'B9'); the same ids as lab_text_c."""
    sc = BLOCK_SCOPE.get(scope, scope)
    if sc not in PLOT_IDS:
        raise _refuse("scope", f"unknown scope {scope!r} (known: {SCOPES})")
    return PRIMARY_IDS[sc] if primary_only else PLOT_IDS[sc]


def plot_cost(plot_id: str) -> str:
    """The declared cost class of the (re)computation of a plot from an existing chain result: 'auto' | 'run'."""
    if plot_id not in PLOT_COST:
        raise _refuse("plot_id", f"unknown plot {plot_id!r}")
    return PLOT_COST[plot_id]


def _first_refusal(b) -> tuple:
    for r in b.reasons:
        if r.status == "REFUSED":
            return r.parameter, r.text
    for r in b.reasons:
        return r.parameter, r.text
    return None, f"{b.block} {b.status}"


def _root_cause(results, B: str) -> str:
    """'Bk [engine parameter]: text' of the first REFUSED block UPSTREAM of block B in `results` (what 'upstream block B7 is REFUSED' of a downstream block hides); '' when none is held."""
    for k in L.BLOCKS:
        if k == B:
            break
        try:
            bo = _block(results, k)
        except LabRefusal:
            return ""
        if bo is not None and bo.status == "REFUSED":
            p, txt = _first_refusal(bo)
            txt = str(txt)
            return f"{k}" + (f" [{p}]" if p else "") + f": {txt[:200]}" + (" ..." if len(txt) > 200 else "")     # the engine's text can run to several lines: the named parameter and the head are what the learner needs
    return ""


def _gate(bld: _Build, b, explicit: bool, results=None):
    """Status gate of the block that feeds a plot: absent, NEEDS_RUN, REFUSED, NOT_EVALUATED, NOT_REQUESTED, STALE (obsolete configuration)."""
    B = bld.block
    if b is None:
        raise _Stop("NOT_EVALUATED", None, f"no result for block {B} (the chain was not run up to it)")
    if b.status == "NEEDS_RUN":
        raise _Stop("NEEDS_RUN", None, f"block {B} has not been run (cost class 'run': press Run)")
    if b.status == "REFUSED":
        p, txt = _first_refusal(b)
        raise _Stop("REFUSED", p, txt)
    if b.status == "NOT_EVALUATED":
        p, txt = _first_refusal(b)
        root = _root_cause(results, B)
        raise _Stop("NOT_EVALUATED", p, txt + (f" (root cause: {root})" if root and root not in txt else ""))
    if b.status == "NOT_REQUESTED":
        if b.state_hash != L.block_hash(bld.state, B):         # VAL fix ped-VAL-01: 'no IF chain' belongs to the PREVIOUS configuration (the chain was just enabled): STALE, never current
            raise _Stop("STALE", None, f"the {B} result ('{'; '.join(b.notes) if b.notes else 'not requested'}') belongs to an obsolete configuration: press Run / Update to compute the current one")
        raise _Stop("NOT_REQUESTED", None, ("; ".join(b.notes) if b.notes else f"block {B} is not requested")
                    + (". To study the chain: tick 'enabled' in the controls of this scope, then press Run / Update" if B == "B7" else ""))
    if b.state_hash != L.block_hash(bld.state, B):
        raise _Stop("STALE", None, f"the {B} result belongs to an obsolete configuration (its hash differs from the current state): run the chain again")
    if PLOT_COST[bld.plot_id] == "run" and not explicit:
        raise _Stop("NEEDS_RUN", None, f"plot {bld.plot_id} has the declared cost class 'run' (a heavy view of a long record): press Run")


OUT_OF_DOMAIN_KEY = C.OOD_UNMASKED          # 'out_of_domain_unmasked_n': lab_chain B8 / B9 (G1 fix pass 1, G-01)


def out_of_domain_count(b):
    """The number of dense analog instants that the ENGINE flags out of its far-field domain (Stage 4.1 `out_of_domain_any`) and that reached block `b` unmasked: lab_chain's B8 / B9
    derived indicator `out_of_domain_unmasked_n` (present only when > 0, i.e. on the no-IF route of a near-field state); None when the block carries no such flag. Read, never
    recomputed."""
    if b is None:
        return None
    d = b.derived.get(OUT_OF_DOMAIN_KEY)
    return None if d is None else int(d.value)


def _flag_out_of_domain(bld: _Build, b, results) -> None:
    """H1 (G-01 display part): a scope-8 / 9 plot of a block that carries the engine's out-of-domain flag says so (WARNING with the count, the learner's explanation as a note, the
    count as a derived indicator). The plot stays EVALUATED with the engine's values unchanged: nothing is masked, refused or recomputed (a masking / refusal policy is a
    researcher decision, build_lab/H1/DECISIONS_PENDING.md)."""
    n = out_of_domain_count(b)
    if n is None:
        return
    b8 = b if b.block == "B8" else _block(results, "B8")
    t_dense = b8.arrays.get("t_dense_s") if b8 is not None and out_of_domain_count(b8) == n else None
    bld.warn(_T.out_of_domain_warning(n, None if t_dense is None else int(np.asarray(t_dense).size), bld.block))
    bld.note(_T.OUT_OF_DOMAIN_EXPLANATION)
    bld.val(OUT_OF_DOMAIN_KEY, n, "1 (dense analog instants)", "EVALUATED", "indicator",
            f"lab_chain {b.block}: engine-flagged out-of-domain instants (out_of_domain_any) left unmasked on the no-IF route; absent when 0 (never a validity certificate)")


def _run_plot(plot_id: str, core, state, results, options, explicit: bool) -> PlotData:
    if not isinstance(state, LabState):
        raise _refuse("state", f"must be a LabState, got {type(state).__name__}")
    o = _opts(options)
    scope = PLOT_SCOPE[plot_id]
    B = SCOPE_BLOCK[scope]
    b = _block(results, B)
    bld = _Build(plot_id, state, o, b)
    bld.explicit = bool(explicit)
    try:
        ok, status, par, why = plot_availability(plot_id, state)        # a function of the state only: a plot the waveform / route cannot produce is never drawn, whatever the results
        if not ok:
            raise _Stop(status, par, why)
        gate_stop = None
        try:
            _gate(bld, b, explicit, results)
        except _Stop as stop:
            # VAL fix ped-VAL-01: the analytic response of the IF filters is a function of the IF-chain CONTROLS alone; it is drawn as a labelled PREVIEW when the chain is disabled, not yet
            # computed, refused, or its block result belongs to a disabled chain (never when an obsolete EVALUATED chain result is held: that case stays STALE as before)
            theory_ok = plot_id in S7_THEORY_PLOTS and (stop.status in ("NOT_REQUESTED", "REFUSED", "NOT_EVALUATED", "NEEDS_RUN")
                                                        or (stop.status == "STALE" and b is not None and b.status == "NOT_REQUESTED"))
            if not theory_ok:
                raise
            gate_stop = stop
            bld.theory_only = True
            bld.warn(f"THEORY PREVIEW: the IF chain has no current result ({stop.status}: {stop.text}). The curves are the analytic response of the filters designed from the current IF controls; "
                     "no chain result is used.")
        if gate_stop is None:
            if scope in ("S8", "S9"):
                _flag_out_of_domain(bld, b, results)
            return core(bld, b, results)
        try:
            return core(bld, b, results)
        except (_Stop, ValueError, ArithmeticError):
            # the filters cannot even be designed (an engine refusal of the IF controls): the block's own refusal, with ITS named parameter, is the answer, as before the preview existed
            bld.theory_only = False
            bld.warnings = [w for w in bld.warnings if not w.startswith("THEORY PREVIEW")]
            return bld.stopped(gate_stop.status, gate_stop.parameter, gate_stop.text)
    except _Stop as stop:
        return bld.stopped(stop.status, stop.parameter, stop.text)
    except (ValueError, ArithmeticError) as exc:                  # an engine refusal keeps the ENGINE's named parameter; nothing is clamped, nothing is drawn
        par = getattr(exc, "parameter", None) or type(exc).__name__
        return bld.stopped("REFUSED", par, f"{type(exc).__name__}: {exc}")


def _plot(plot_id: str, x_label: str, x_unit: str):
    """Decorator: `core(bld, b, results)` fills the builder and returns the tuple of Panels (or a (panels, x_label, x_unit) triple); the wrapper gates, runs, freezes and converts
    engine refusals into a REFUSED plot that carries the engine's named parameter."""
    _XLABEL[plot_id], _XUNIT[plot_id] = x_label, x_unit

    def deco(core):
        def wrapper(bld, b, results):
            out = core(bld, b, results)
            panels, xl, xu = out if (isinstance(out, tuple) and len(out) == 3 and isinstance(out[1], str)) else (out, x_label, x_unit)
            return bld.finish(panels, xl, xu)
        wrapper.__name__ = core.__name__

        def fn(state, results, options=None, *, explicit: bool = False) -> PlotData:
            return _run_plot(plot_id, wrapper, state, results, options, explicit)
        fn.__name__ = core.__name__
        fn.__doc__ = core.__doc__
        fn.plot_id = plot_id
        _REGISTRY[plot_id] = fn
        return fn
    return deco


_REGISTRY = {}


def plot_data(plot_id: str, state: LabState, results, options=None, *, explicit: bool = False) -> PlotData:
    """The PlotData of ONE plot (`plot_ids`): `results` a ChainRun / {block: BlockOut} / BlockOut, `options` a ViewOptions or a mapping, `explicit=True` the Run button (needed by the
    plots of declared cost class 'run'). Never raises for an unsupported / refused / obsolete situation: it returns a PlotData with that status and the reason. Raises LabRefusal
    only for a bad plot id, a bad option or a wrong argument type."""
    if plot_id not in _REGISTRY:
        raise _refuse("plot_id", f"unknown plot {plot_id!r} (known: {tuple(PLOT_SCOPE)})")
    return _REGISTRY[plot_id](state, results, options, explicit=explicit)


def scope_plots(scope: str, state: LabState, results, options=None, *, explicit: bool = False, primary_only: bool = False) -> MappingProxyType:
    """{plot_id: PlotData} of every plot of a scope."""
    return MappingProxyType({p: plot_data(p, state, results, options, explicit=explicit) for p in plot_ids(scope, primary_only)})


def _runs(t: np.ndarray, mask: np.ndarray) -> list:
    """[(t_start, t_end)] of the contiguous True runs of a mask on the instants t (display arithmetic)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    idx = np.flatnonzero(m)
    br = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[br + 1]])
    ends = np.concatenate([idx[br], [idx[-1]]])
    return [(float(t[a]), float(t[b])) for a, b in zip(starts, ends)]


def _fill_zero(x) -> tuple:
    """(array with the non-finite samples replaced by the EXPLICIT placeholder 0, number replaced): the convention of the B8 masked_policy 'placeholder_zero' (never an interpolation)."""
    x = np.asarray(x)
    bad = ~np.isfinite(x)
    return (np.where(bad, 0.0, x) if bad.any() else x), int(bad.sum())


def _nominal_fs(state: LabState) -> float:
    return float(state.record.fs_hz)


def _dense_fs(state: LabState) -> float:
    return float(state.record.fs_hz) * int(L.dense_factor(state))


# ====================================================================================================== SCOPE 7 - IF filters (block B7)
HALF_POWER_DB = 10.0 * math.log10(0.5)              # -3.0103 dB (display constant)
MAX_REGIONS = 400                                   # display cap of the shaded runs of one plot (announced in the notes when it applies)


S7_THEORY_PLOTS = ("s7_response", "s7_phase_delay", "s7_impulse_step")      # functions of the IF-chain CONTROLS only (the analytic response of the designed filters): drawn as a preview without a chain run


def _s7_chain(b7, bld=None):
    ch = b7.objects.get("chain") if b7 is not None else None
    if ch is not None and b7.objects.get("p") is not None:
        return ch
    if bld is not None and getattr(bld, "theory_only", False):
        bld.call("lab_chain.design_if_chain (if_filter.design of the IF-chain controls: analytic response, no chain run)")
        return C.design_if_chain(bld.state)
    raise _Stop("NOT_REQUESTED", "if_chain.enabled", "the IF chain is disabled: the mixer channels go to the ADC unchanged")


def _s7_signals(bld: _Build, b7):
    """The signal-only (default) or signal + filtered-noise view of the chain (ext_if.ExtendedIFResult.channels)."""
    p = b7.objects["p"]
    if bld.o.s7_noise == "with_noise":
        if not getattr(p, "noise_available", False):
            raise _Stop("NOT_EVALUATED", "options.s7_noise", "the mixer produced no noise realization (enable the E4 noise in the receiver / mixer blocks): there is nothing to filter")
        bld.call("ext_if.ExtendedIFResult.channels(noise=True) (the E4 realization filtered by linearity)")
        bld.note(p.noise_status if isinstance(getattr(p, "noise_status", None), str) else "noise through the chain: a seeded realization, NOT_CERTIFIED, no bound")
        return p.channels(noise=True)
    if getattr(p, "noise_available", False):
        bld.note("the mixer carries a noise realization that this view leaves OUT (signal only: every estimate on it is OPTIMISTIC); select options.s7_noise = 'with_noise'")
    bld.call("ext_if.ExtendedIFResult.channels() (signal-only view)")
    return p.channels()


def _s7_wave(bld: _Build, b7) -> dict:
    """The signals of the waveform / I-Q plots: B7's own arrays (the same read-only objects) in the signal-only view, the channels of the noisy view otherwise."""
    if bld.o.s7_noise == "signal_only":
        a = b7.arrays
        iq = "input_i_v" in a
        d = dict(t=a["t_dense_s"], iq=iq, masked=a["masked"], warm_up=a["warm_up"])
        if iq:
            d.update(in_i=a["input_i_v"], in_q=a["input_q_v"], out_i=a["output_i_v"], out_q=a["output_q_v"], out_z=a["output_z_v"])
        else:
            d.update(inp=a["input_v"], out=a["output_v"])
        bld.call("lab_chain B7 arrays (ext_if.ExtendedIFResult.channels(), signal-only)")
        if getattr(b7.objects["p"], "noise_available", False):
            bld.note("the mixer carries a noise realization that this view leaves OUT (signal only: every estimate on it is OPTIMISTIC); select options.s7_noise = 'with_noise'")
        return d
    sig = _s7_signals(bld, b7)
    iq = sig.architecture == "iq"
    d = dict(t=np.asarray(sig.t_s), iq=iq, masked=np.asarray(sig.masked), warm_up=np.asarray(sig.warm_up))
    if iq:
        d.update(in_i=sig.input_i_v, in_q=sig.input_q_v, out_i=sig.output_i_v, out_q=sig.output_q_v, out_z=sig.output_z_v)
    else:
        d.update(inp=sig.input_v, out=sig.output_v)
    return d


def _s7_targets(bld: _Build, b7):
    """(t_s, rows (n_t, N), ids): the THEORETICAL beat of every enabled target on the dense grid (B7 truth side: the accepted Stage 5 beat_frequency_hz via ext_if.theoretical_beats)."""
    th = b7.truth.get("theory_beat_hz")
    if th is None:
        return None
    ids = tuple(t.id for t in bld.state.targets.enabled)
    th = np.atleast_2d(th)
    if th.shape[0] != len(ids):
        ids = tuple(f"target{i}" for i in range(th.shape[0]))
    return b7.arrays["t_dense_s"], th, ids


def _s7_nominal_beats(state: LabState) -> tuple:
    """The NOMINAL theoretical beat of every enabled target (signed, project convention f_b = -2 S R / c - 2 v / lambda of the up ramp; CW and SFCW: the Doppler term alone), from the
    scene DEFINITION (the mean range of a static / oscillating target, R0 + v t_mid of a constant-velocity one) through dsp_radar.beat_frequency. THEORY side (truth), never an estimator input;
    the instantaneous beat of the oscillating target swings around it by 2 S x_r / c."""
    g, c = state.generator, state.propagation.c_mps
    S = float(g.slope_hz_per_s) if g.kind in ("sawtooth", "triangle") else 0.0
    lam = float(_dr.wavelength(g.f0_hz, c))
    t_mid = state.record.t0_s + 0.5 * state.record.t_obs_s
    out = []
    for t in state.targets.enabled:
        r, v = (t.range_m + t.velocity_mps * t_mid, t.velocity_mps) if t.motion == "constant_velocity" else (t.range_m, 0.0)
        out.append(float(_dr.beat_frequency(r, v, S, lam, c)) if S != 0.0 else float(_dr.doppler_from_velocity(v, lam)))     # CW / SFCW: no sweep, the Doppler term alone
    return tuple(out)


def _s7_f_grid(state: LabState, o: ViewOptions) -> np.ndarray:
    """The frequency grid of the response plots: log-spaced, default = the grid of B7 (1e-4 f_max ... the Nyquist frequency of the dense grid, 400 points)."""
    f_hi = float(o.s7_response_f_max_hz) if o.s7_response_f_max_hz is not None else 0.5 * _dense_fs(state)
    f_lo = float(o.s7_response_f_min_hz) if o.s7_response_f_min_hz is not None else max(f_hi * 1.0e-4, 1.0e-3)
    if not f_hi > f_lo:
        raise _Stop("NOT_EVALUATED", "options.s7_response_f_min_hz", f"the frequency range needs f_min < f_max, got ({f_lo:.6g}, {f_hi:.6g}) Hz")
    return np.geomspace(f_lo, f_hi, int(o.s7_response_points))


def _s7_estimate(sig):
    try:
        return _ei.estimate_beat(sig)
    except ValueError as exc:
        return exc


def _s7_view_record(sig, source: str, fs_hz: float):
    """(record, n_filled): the filtered output (or the input) as a dsp_record.SampledRecord for the STFT; masked samples are the EXPLICIT 0 V placeholder (never an interpolation)."""
    iq = sig.architecture == "iq"
    if source == "output":
        x = np.asarray(sig.output_z_v) if iq else np.asarray(sig.output_v)
    else:
        x = (np.asarray(sig.input_i_v) + 1j * np.asarray(sig.input_q_v)) if iq else np.asarray(sig.input_v)
    xf, nfill = _fill_zero(x)
    t = np.asarray(sig.t_s)
    return _rec.from_arrays(xf, fs_hz, float(t[0]), t_s=t), nfill


def _s7_default_segment(state: LabState, n: int) -> int:
    """The default STFT segment of the S7 views (a VIEW default, EMPIRICAL, never a physical statement): four repetitions of a repeating waveform (so that every segment holds complete ramps and
    the reset comb is not mistaken for the beat), else 1/16 of the record; at least 16 samples and at most a quarter of the record / 4096."""
    t_rep = state.generator.t_rep_s
    if math.isfinite(t_rep) and t_rep > 0.0:
        seg = 4 * int(round(t_rep * _dense_fs(state)))
    else:
        seg = n // 16
    return max(4, min(max(16, seg), 4096, max(4, n // 4)))


def _s7_stft_params(state: LabState, o: ViewOptions, n: int) -> tuple:
    seg = int(o.s7_stft_segment) if o.s7_stft_segment is not None else _s7_default_segment(state, n)
    hop = int(o.s7_stft_hop) if o.s7_stft_hop is not None else max(1, seg // 2)
    return seg, hop, o.s7_stft_window, (int(o.s7_stft_n_fft) if o.s7_stft_n_fft is not None else None)


def _s7_stft_guard(bld: _Build, n: int, seg: int, hop: int, n_fft):
    """The cost of an STFT view grows with frames x segment: above STFT_AUTO_MAX_OPS the plot waits for its Run button (NEEDS_RUN naming the option), never computed silently."""
    frames = max(0, (n - seg) // max(hop, 1) + 1)
    ops = frames * max(seg, int(n_fft) if n_fft else seg)
    if ops > STFT_AUTO_MAX_OPS and not bld.explicit:
        raise _Stop("NEEDS_RUN", "options.s7_stft_hop",
                    f"the STFT of {frames} frames of {seg} samples (hop {hop}, {ops:.3g} frame-samples > {STFT_AUTO_MAX_OPS:.3g}) is expensive (about {1.7e-6 * ops:.1f} s on this machine, EMPIRICAL): "
                    "press Run of this plot, or raise the hop / shorten the segment")


def _s7_derived_all(bld: _Build, b7) -> dict:
    """Every derived quantity of the scope (a dict name -> Derived): the plots select from it; `derived_quantities('S7', ...)` returns it."""
    st, o = bld.state, bld.o
    ch = _s7_chain(b7, bld)
    lp, hp = ch.lpf, ch.hpf
    d = {}
    if bld.plot_id in ("s7_response", "s7_waveform", "s7_beat"):      # VAL fix sci-VAL-06: the output amplitude is NOT the analog |H(f_b)| times the line (first-order hold of the E5 nodes)
        for w in getattr(b7, "warnings", ()):
            if "first-order hold" in str(w):
                bld.warn(w)
                bld.note("compare amplitudes with care: the IF output is the chain response to the first-order hold of the E5 nodes, so its gain at f_b is about sinc^2(f_b / f_grid) below the analog "
                         "|H(f_b)| drawn in the response curve; oversampling >= 4 (record block) removes most of the difference")

    def put(name, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        d[name] = Derived(name, value, unit, status, kind, note)

    desc = f"low-pass {lp.family} order {lp.order} f_c = {lp.fc_hz:.6g} Hz" + (f" (ripple {lp.ripple_db:.6g} dB)" if lp.ripple_db else "")
    if hp is not None:
        desc = f"high-pass {hp.family} order {hp.order} f_c = {hp.fc_hz:.6g} Hz; " + desc
    # C2c (C1 residual sci-C1-R07): the post sections of the EVALUATED engine chain (if_cascade.IFChain.post) are part of the description; each is read from the engine object, not from
    # the state, so the text describes exactly the chain B7 propagated
    post = tuple(getattr(ch, "post", ()) or ())
    for k, ps in enumerate(post):
        desc += f"; post low-pass {k + 1} {ps.family} order {ps.order} f_c = {ps.fc_hz:.6g} Hz" + (f" (ripple {ps.ripple_db:.6g} dB)" if ps.ripple_db else "")
    topo = ("HP x " if hp is not None else "") + "gain x LP" + (f" x {len(post)} post LP" if post else "")
    put("chain_description", desc + f"; gain {ch.gain_v:.6g}", "1",
        note=f"{topo} in series (if_cascade.IFChain(hpf, gain_v, lpf, post)), no loading between sections (project assumption)"
             + (f"; the {len(post)} post section(s) are identical to the LPF (if_chain.post_sections): the low-pass factor appears {len(post) + 1} times" if post else ""))
    put("post_sections", len(post), "1", kind="parameter", note="further low-pass sections after the LPF in the evaluated chain (if_cascade.IFChain.post; if_chain.post_sections)")
    put("topology", topo, "1", kind="parameter", note="the sections of the evaluated chain, in signal order")
    put("gain_v", float(ch.gain_v), "1", kind="parameter")
    put("gain_db", 20.0 * math.log10(float(ch.gain_v)), "dB", kind="parameter", note="display arithmetic 20 log10 G")
    put("lpf_fc_hz", float(lp.fc_hz), "Hz", kind="parameter",
        note=("Chebyshev I: the edge of the ripple band (magnitude -ripple dB), NOT the -3 dB point" if lp.family == "chebyshev1" else "the -3.01 dB corner (Butterworth / RC / Bessel with the 'mag' normalisation)"))
    if hp is not None:
        put("hpf_fc_hz", float(hp.fc_hz), "Hz", kind="parameter")
    for nm in ("dc_gain", "dc_blocked", "centroid_s", "dirac_weight", "bound_status", "n_masked", "n_warm_up", "memory_horizon_s", "settling_time_s"):
        if b7 is not None and nm in b7.derived:
            d[nm] = b7.derived[nm]
    s_lp = _flt.settling(lp)
    put("settling_1pct_lpf_s", float(s_lp.t_s_1pct_s), "s", note="descriptive step-response metric of the low-pass section (if_filter.settling), never a warm-up mask")
    put("settling_2pct_lpf_s", float(s_lp.t_s_2pct_s), "s")
    if s_lp.overshoot is not None:
        put("overshoot_lpf", float(s_lp.overshoot), "1", note="(max s - H(0)) / H(0) of the low-pass step response")
    if hp is not None:
        put("settling_1pct_hpf_s", float(_flt.settling(hp).t_s_1pct_s), "s")
    nb = _flt.noise_bandwidth(lp)
    put("noise_bandwidth_lpf_hz", float(nb.one_sided_hz), "Hz", note="one-sided white-noise bandwidth of the low-pass section; differs from the cutoff (if_filter.noise_bandwidth)")
    # the amplifier noise density e_n: a noise BUDGET (the white input-referred density through the chain, if_noise.output_variance), not a time-domain realization: the lab's noisy view
    # filters the E4 mixer noise realization only (ui-A1c-F03: e_n had no visible effect and the interface did not say so)
    en = float(getattr(ch, "e_n_v_per_sqrt_hz", 0.0))
    put("amplifier_noise_density_v_per_sqrt_hz", en, "V/sqrt(Hz)", kind="parameter", note="one-sided input-referred white density of the amplifier (an EXAMPLE value); used by the noise BUDGET row only")
    if en > 0.0:
        try:
            ov = _nz.output_variance(ch, _nz.amplifier_source(ch))
            if math.isfinite(ov.total_variance_v2):
                put("amplifier_noise_output_rms_v", math.sqrt(float(ov.total_variance_v2)), "V", "MODEL", "model_prediction",
                    "rms at the chain output of the white amplifier noise e_n (if_noise.output_variance: e_n^2 G^2 |H(0)|^2 B_n for the low-pass chain), independent of the other sources "
                    "(PROJECT ASSUMPTION); a time-averaged MODEL budget: the realization of the noisy view does NOT contain it (it filters the E4 mixer noise only)")
            else:
                put("amplifier_noise_output_rms_v", math.nan, "V", "NOT_EVALUATED", "model_prediction", ov.total_note)
        except ValueError as exc:
            put("amplifier_noise_output_rms_v", math.nan, "V", "NOT_EVALUATED", "model_prediction", f"{exc}")
    fs = _nominal_fs(st)
    put("nyquist_hz", 0.5 * fs, "Hz", note="f_s / 2 of the nominal (ADC) grid (display arithmetic)")
    _, mag_n, _, _ = _ei.chain_transfer_on(ch, np.array([0.5 * fs]))
    put("chain_mag_db_at_nyquist", float(mag_n[0]), "dB", note="analytic |H| of the chain at f_s / 2")
    # the theoretical beats (THEORY side) through the chain: a multicomponent scene is never reduced to one frequency
    nom = () if bld.theory_only else _s7_nominal_beats(st)            # (a theory PREVIEW carries no scene-dependent row: see S7_THEORY_PLOTS)
    if nom:
        ids = tuple(t.id for t in st.targets.enabled)
        fb = np.abs(np.array(nom))
        put("fb_theory_nominal_hz", tuple(nom), "Hz", "EVALUATED", "ground_truth", f"nominal theoretical beat per target {ids} (signed; THEORY side, from the scene definition through dsp_radar.beat_frequency)")
        ok = np.isfinite(fb) & (fb > 0.0)
        if ok.any():
            _, mag, _, gd = _ei.chain_transfer_on(ch, np.where(ok, fb, 1.0))
            put("chain_mag_db_at_fb", tuple(float(v) if o_ else math.nan for v, o_ in zip(mag, ok)), "dB", note="analytic |H_chain| at each target's theoretical beat (steady state)")
            put("chain_group_delay_at_fb_s", tuple(float(v) if o_ else math.nan for v, o_ in zip(gd, ok)), "s", note="analytic chain group delay at each theoretical beat")
            put("lpf_mag_db_at_fb_max", float(_flt.response(lp, [float(np.max(fb[ok]))]).mag_db[0]), "dB", note="low-pass section alone, at the largest theoretical beat")
            if st.adc.enabled:
                put("alias_of_fb_hz", tuple(float(_aaf.alias_frequency(float(v), fs).alias_hz) if o_ else math.nan for v, o_ in zip(fb, ok)), "Hz",
                    note="if_aaf.alias_frequency: where each beat lands after the sampler (equal to the beat while f_b <= f_s / 2)")
    if hp is not None and not bld.theory_only:
        osc = [t for t in st.targets.enabled if t.motion == "oscillating"]
        if osc:
            fm = min(t.osc_frequency_hz for t in osc)
            put("hpf_mag_db_at_fm", float(_flt.response(hp, [fm]).mag_db[0]), "dB", note=f"high-pass magnitude at the MECHANICAL frequency f_m = {fm:.6g} Hz (not a Doppler frequency)")
    # the three filter roles
    M = int(L.dense_factor(st))
    if not bld.theory_only:                                          # the analog role reads the ADC / oversampling choice: not part of a preview
        put("analog_if_role", "the analog IF chain acts on the dense analog grid before the sampler" if M > 1 else
            "oversample = 1: the E5 samples ARE the ADC samples, so the chain acts on samples already at the ADC rate: it filters but cannot anti-alias",
            "1", "MODEL", "indicator", "IF filtering (this scope) versus analog anti-alias filtering (if_aaf.alias_frequency: a component above f_s / 2 folds BEFORE any digital filter) versus digital filtering (scope 9, dsp_*)")
    put("digital_filtering_role", "digital filtering and the window of the spectral estimators act AFTER the sampler (scope 9): they cannot remove an alias created by the sampler", "1", "MODEL", "indicator")
    # estimated beat (from the filtered signal) next to the theory (compared AFTER the estimate)
    for nm in ("beat_estimate_hz", "beat_resolution_hz", "beat_theory_window_mean_hz", "beat_difference_bins", "beat_nearest_target", "beat_estimate_status"):
        if b7 is not None and nm in b7.derived:
            d[nm] = b7.derived[nm]
    put("noise_included", o.s7_noise == "with_noise", "1", "EVALUATED", "indicator", "the view contains the filtered noise realization" if o.s7_noise == "with_noise" else "signal-only view")
    return d


def _est_label(state: LabState) -> str:
    """The name of the single-tone beat estimate in the plots: with several targets it is ONE line (the strongest), never a per-target estimate."""
    return "estimated beat (single-tone fit)" if len(state.targets.enabled) <= 1 else "strongest line (single-tone estimate)"


def _s7_beat_rows(bld: _Build, b7, d: dict, est=None):
    """Refine the estimate-versus-theory rows of B7 (in place, in the dict `d`; fix pass sci-A1c-F5). The engine row `beat_difference_bins` compares the single-tone fit with the UNWEIGHTED mean of
    the theory over the estimate window; that window includes the retrace / transition samples of the ramp, whose theory beat is far from the settled one, so the mean overstates the
    discrepancy (the fit is a least-squares tone, not an average of the instantaneous frequency). Added: the SETTLED nominal beat (the median of the theory over the same window, a
    property of the theory alone) and its difference in bins. With several targets a single-tone estimate says nothing about the others: only the NEAREST target keeps a difference."""
    if "beat_difference_bins" not in d or "beat_estimate_hz" not in d:
        return
    if est is None:
        est = _s7_estimate(b7.objects["p"].channels())
    th = b7.truth.get("theory_beat_hz")
    if isinstance(est, Exception) or th is None:
        return
    t = np.asarray(b7.arrays["t_dense_s"])
    m = (t >= est.window_s[0]) & (t <= est.window_s[1])
    rows = np.atleast_2d(th)
    settled = []
    for r in rows:
        v = np.asarray(r)[m]
        v = v[np.isfinite(v)]
        settled.append(float(np.median(v)) if v.size else math.nan)
    settled = np.array(settled)
    cmp_ = settled if est.signed else np.abs(settled)
    res = float(est.resolution_hz)
    near = int(d["beat_nearest_target"].value) if "beat_nearest_target" in d else int(np.nanargmin(np.abs(est.f_hz - cmp_)))
    multi = rows.shape[0] > 1
    keep = np.arange(rows.shape[0]) == near

    def only_nearest(vals):
        vals = np.asarray(vals, dtype=float)
        return tuple(float(v) if (not multi or k) else math.nan for v, k in zip(vals, keep))

    old = d["beat_difference_bins"]
    d["beat_difference_bins"] = Derived("beat_difference_bins", only_nearest(old.value), old.unit, old.status, old.kind,
                                        (old.note + "; " if old.note else "") + "difference of the single-tone fit and the UNWEIGHTED window mean of the theory, which includes the transition samples of the ramp: "
                                        "it overstates the discrepancy of a settled beat" + ("; several targets: only the NEAREST target is compared (NaN for the others: one tone says nothing about them)" if multi else ""))
    d["beat_theory_settled_hz"] = Derived("beat_theory_settled_hz", tuple(float(v) for v in settled), "Hz", "EVALUATED", "ground_truth",
                                          "per target: the median of the theory beat over the estimate window = the settled nominal beat (compared AFTER the estimate)")
    d["beat_difference_settled_bins"] = Derived("beat_difference_settled_bins", only_nearest((est.f_hz - cmp_) / res), "1", "EVALUATED", "indicator",
                                                "(estimate - settled nominal beat) / (1 / T_obs): the retrace samples of the window are not averaged in" + ("; nearest target only" if multi else ""))


def _pick(d: dict, names) -> MappingProxyType:
    return {n: d[n] for n in names if n in d}


_S7_DERIVED_NAMES = MappingProxyType({
    "s7_response": ("chain_description", "topology", "post_sections", "gain_v", "gain_db", "lpf_fc_hz", "hpf_fc_hz", "dc_gain", "dc_blocked", "noise_bandwidth_lpf_hz", "amplifier_noise_density_v_per_sqrt_hz",
                    "amplifier_noise_output_rms_v", "fb_theory_nominal_hz", "chain_mag_db_at_fb",
                    "lpf_mag_db_at_fb_max", "nyquist_hz", "chain_mag_db_at_nyquist", "alias_of_fb_hz", "hpf_mag_db_at_fm", "analog_if_role", "digital_filtering_role"),
    "s7_waveform": ("chain_description", "n_masked", "n_warm_up", "memory_horizon_s", "settling_1pct_lpf_s", "bound_status", "noise_included"),
    "s7_spectrum": ("chain_description", "fb_theory_nominal_hz", "chain_mag_db_at_fb", "beat_estimate_hz", "beat_resolution_hz", "nyquist_hz", "alias_of_fb_hz", "noise_included"),
    "s7_beat": ("fb_theory_nominal_hz", "beat_estimate_hz", "beat_resolution_hz", "beat_theory_window_mean_hz", "beat_difference_bins", "beat_theory_settled_hz", "beat_difference_settled_bins",
                "beat_nearest_target", "beat_estimate_status",
                "chain_group_delay_at_fb_s", "noise_included"),
    "s7_spectrogram": ("fb_theory_nominal_hz", "settling_1pct_lpf_s", "memory_horizon_s", "noise_included"),
    "s7_iq": ("chain_description", "n_masked", "n_warm_up", "noise_included"),
    "s7_phase_delay": ("chain_description", "centroid_s", "chain_group_delay_at_fb_s", "fb_theory_nominal_hz"),
    "s7_impulse_step": ("dirac_weight", "dc_gain", "centroid_s", "settling_1pct_lpf_s", "settling_2pct_lpf_s", "overshoot_lpf", "settling_1pct_hpf_s", "noise_bandwidth_lpf_hz"),
})


def _attach(bld: _Build, d: dict, plot_id: str):
    for k, v in _pick(d, _S7_DERIVED_NAMES[plot_id]).items():
        bld.derived[k] = v


def _theory_series(bld: _Build, tt, panel: int, x_unit="s", real=False):
    t, rows, ids = tt
    for r, tid in zip(rows, ids):
        bld.add(f"theory beat {tid}", t, np.abs(r) if real else r, x_unit, "Hz", role="theory", kind="ground_truth", panel=panel,
                note="THEORY (truth side): the accepted Stage 5 per-target beat f_echo - f_LO, drawn next to the estimate, never an estimator input")


_PANELS["s7_response"] = (Panel("magnitude", "|H|", "dB"),)


@_plot("s7_response", "frequency", "Hz")
def s7_response(bld: _Build, b7, results):
    """Plot 1 of scope 7: the analytic frequency response of the IF chain (and of its sections) with the corner frequencies, the Nyquist frequency and the theoretical beats of every target."""
    st, o = bld.state, bld.o
    ch = _s7_chain(b7, bld)
    f = _s7_f_grid(st, o)
    r = C.if_frequency_response(ch, f)
    bld.call("lab_chain.if_frequency_response -> ext_if.chain_transfer_on (the accepted if_cascade.chain_response)")
    bld.x_log = True
    n_post = len(tuple(getattr(ch, "post", ()) or ()))
    bld.add("chain total", r["freq_hz"], r["mag_db"], "Hz", "dB", role="model",
            note=("HP x " if ch.hpf is not None else "") + "gain x LP" + (f" x {n_post} post LP (post sections identical to the LPF, every one included)" if n_post else "") + ", steady state")
    bld.add("low-pass section", f, _flt.response(ch.lpf, f).mag_db, "Hz", "dB", role="model",
            note="if_filter.response of the low-pass section alone (no gain)" + (f"; the chain holds it {n_post + 1} times (LPF + {n_post} post section(s))" if n_post else ""))
    bld.call("if_filter.response (each section)")
    if ch.hpf is not None:
        bld.add("high-pass section", f, _flt.response(ch.hpf, f).mag_db, "Hz", "dB", role="model", note="if_filter.response of the high-pass section alone (no gain)")
    bld.vline("low-pass corner", ch.lpf.fc_hz, "Hz", role="reference")
    if ch.hpf is not None:
        bld.vline("high-pass corner", ch.hpf.fc_hz, "Hz", role="reference")
    bld.vline("Nyquist f_s/2", 0.5 * _nominal_fs(st), "Hz", role="reference", note="half the nominal (ADC) sampling rate")
    bld.hline("half power (gain - 3.01 dB)", 20.0 * math.log10(ch.gain_v) + HALF_POWER_DB, "dB", note="the -3.01 dB level below the gain")
    nom = () if bld.theory_only else _s7_nominal_beats(st)           # a PREVIEW is a function of the IF controls alone: no scene-dependent marker (it would go stale with an edit of another scope)
    ids = tuple(tg.id for tg in st.targets.enabled)
    fb = np.abs(np.array(nom)) if nom else np.zeros(0)
    ok = fb > 0
    if ok.any():
        _, mag, _, _ = _ei.chain_transfer_on(ch, fb[ok])
        bld.mark("theoretical beats through the chain", fb[ok], mag, "Hz", "dB", role="theory", note=f"|nominal theoretical beat| of {[i for i, k in zip(ids, ok) if k]}: one marker per target (THEORY)")
    d = _s7_derived_all(bld, b7)
    _attach(bld, d, "s7_response")
    return (Panel("magnitude", "|H| (dB)", "dB"),)


_PANELS["s7_waveform"] = (Panel("waveform", "V", "V"),)


@_plot("s7_waveform", "time", "s")
def s7_waveform(bld: _Build, b7, results):
    """Plot 2 of scope 7: the signal before and after the chain on the common time axis (the samples are the analog arrays of B7; masked samples are NaN, never filled)."""
    w = _s7_wave(bld, b7)
    t = w["t"]
    kind = "realization" if bld.o.s7_noise == "with_noise" else "deterministic_value"
    if w["iq"]:
        bld.add("input I", t, w["in_i"], "s", "V", kind=kind, panel=0)
        bld.add("output I", t, w["out_i"], "s", "V", kind=kind, panel=0)
        bld.add("input Q", t, w["in_q"], "s", "V", kind=kind, panel=1)
        bld.add("output Q", t, w["out_q"], "s", "V", kind=kind, panel=1)
        panels = (Panel("I channel", "V", "V"), Panel("Q channel", "V", "V"))
    else:
        bld.add("input", t, w["inp"], "s", "V", kind=kind, panel=0)
        bld.add("output", t, w["out"], "s", "V", kind=kind, panel=0)
        panels = (Panel("real channel", "V", "V"),)
    sig = w
    runs = _runs(t, sig["masked"])
    for a, bb in runs[:MAX_REGIONS]:
        bld.region("masked (NaN output)", a, bb, "s", kind="indicator", note="masked samples are never filled or interpolated")
    if len(runs) > MAX_REGIONS:
        bld.note(f"{len(runs)} runs of masked samples; only the first {MAX_REGIONS} are shaded (display cap; the NaN of the output marks every one of them)")
    for a, bb in _runs(t, sig["warm_up"]):
        bld.region("start-up transient (warm-up)", a, bb, "s", kind="indicator", note="a chain started from rest: leave it out with a record window")
    d = _s7_derived_all(bld, b7)
    _attach(bld, d, "s7_waveform")
    return panels


_PANELS["s7_spectrum"] = (Panel("spectrum", "amplitude", "V"), Panel("response", "|H| (dB)", "dB"))


@_plot("s7_spectrum", "frequency", "Hz")
def s7_spectrum(bld: _Build, b7, results):
    """Plot 3 of scope 7: the amplitude (or PSD) spectra of the input and of the output with the analytic |H(f)| on the same axis and the theoretical / estimated beats."""
    st, o = bld.state, bld.o
    ch = _s7_chain(b7, bld)
    sig = _s7_signals(bld, b7)
    psd = o.s7_spectrum_normalization == "psd"
    unit = "V^2/Hz" if psd else "V"
    if o.s7_spectrum_source == "longest_run":
        sp = _ei.spectra_with_response(sig, ch, window=o.s7_spectrum_window, n_fft=o.s7_spectrum_n_fft, normalization=o.s7_spectrum_normalization)
        bld.call("ext_if.spectra_with_response -> ext_if.signal_spectra (dsp_spectrum.amplitude_spectrum / periodogram on the longest unmasked run)")
        f = np.asarray(sp.spectrum_in.freq_hz)
        a_in, a_out = np.asarray(sp.spectrum_in.values), np.asarray(sp.spectrum_out.values)
        mag = np.asarray(sp.transfer_mag_db)
        bld.note(f"spectra over the longest contiguous unmasked run: samples {sp.selection[0]} ... {sp.selection[1]} ({sp.selection[1] - sp.selection[0]} samples, {sp.n_excluded} excluded, never filled); "
                 f"resolution cell f_s/N = {sp.resolution_hz:.6g} Hz, zero padding never improves it")
        res_hz = float(sp.resolution_hz)
    else:
        fs = _dense_fs(st)
        iq = sig.architecture == "iq"
        xin = (np.asarray(sig.input_i_v) + 1j * np.asarray(sig.input_q_v)) if iq else np.asarray(sig.input_v)
        xout = np.asarray(sig.output_z_v) if iq else np.asarray(sig.output_v)
        xin, n1 = _fill_zero(xin)
        xout, n2 = _fill_zero(xout)
        w = _dw.make_window(o.s7_spectrum_window, xin.size)
        fn = _dsp.periodogram if psd else _dsp.amplitude_spectrum
        s_in = fn(xin, fs, w, n_fft=o.s7_spectrum_n_fft, onesided=not iq)
        s_out = fn(xout, fs, w, n_fft=o.s7_spectrum_n_fft, onesided=not iq)
        bld.call("dsp_spectrum.amplitude_spectrum / periodogram on the whole record (masked samples = explicit 0 V placeholder)")
        f = np.asarray(s_in.freq_hz)
        a_in, a_out = np.asarray(s_in.values), np.asarray(s_out.values)
        mag = _ei.chain_transfer_on(ch, f)[1]
        res_hz = float(s_in.resolution_hz)
        bld.warn(f"{max(n1, n2)} masked sample(s) enter the spectrum as the EXPLICIT placeholder 0 V (the ADC sees the same placeholder): the chirp-rate comb lines are the gating of the masks, not signal")
    bld.add("input", f, a_in, "Hz", unit, kind="representation", panel=0, note="spectrum of the chain input (simulation-side analog signal)")
    bld.add("output", f, a_out, "Hz", unit, kind="representation", panel=0, note="spectrum of the chain output")
    bld.add("analytic |H(f)|", f, mag, "Hz", "dB", role="model", panel=1, note="the accepted chain response on the spectrum axis (H(-f) = conj H(f))")
    bld.val("resolution_hz", res_hz, "Hz", note="f_s / N = 1/T_obs of the spectrum (zero padding never improves it)")
    for tg, fbn in zip(st.targets.enabled, _s7_nominal_beats(st)):
        bld.vline(f"theory beat {tg.id}", fbn if sig.architecture == "iq" else abs(fbn), "Hz", role="theory", panel=0, note="THEORY (truth side): the nominal theoretical beat of the target")
    est = _s7_estimate(sig)
    if isinstance(est, Exception):
        bld.reason("NOT_EVALUATED", getattr(est, "parameter", "beat"), str(est), "ext_if.estimate_beat")
    else:
        bld.call("ext_if.estimate_beat (dsp_tone.fit_tone on the filtered samples)")
        bld.vline(_est_label(st), est.f_hz if est.signed else abs(est.f_hz), "Hz", role="estimate", panel=0,
                  note=est.conditions + ("; several targets: ONE tone, the strongest line, not a per-target estimate" if len(st.targets.enabled) > 1 else ""))
    d = _s7_derived_all(bld, b7)
    _attach(bld, d, "s7_spectrum")
    return (Panel("spectrum", f"amplitude spectrum ({unit})" if not psd else "PSD (V^2/Hz)", unit), Panel("response", "|H| (dB)", "dB"))


_PANELS["s7_beat"] = (Panel("beat frequency", "Hz", "Hz"),)


@_plot("s7_beat", "time", "s")
def s7_beat(bld: _Build, b7, results):
    """Plot 4 of scope 7: the THEORETICAL beat of every target and the frequency ACTUALLY ESTIMATED from the filtered signal (a spectrogram ridge, and the window-averaged tone fit)."""
    st, o = bld.state, bld.o
    sig = _s7_signals(bld, b7)
    iq = sig.architecture == "iq"
    t = np.asarray(sig.t_s)
    fs = _dense_fs(st)
    tt = _s7_targets(bld, b7)
    if tt is not None:
        _theory_series(bld, tt, 0, real=not iq)
    rec, nfill = _s7_view_record(sig, "output", fs)
    seg, hop, win, nfft = _s7_stft_params(st, o, t.size)
    _s7_stft_guard(bld, t.size, seg, hop, nfft)
    with C._no_truth():
        ridge = _tf.track_ridge(rec, segment_length=seg, hop=hop, window=win, n_fft=nfft)
    bld.call("dsp_tf.track_ridge on the filtered output (masked samples = explicit 0 V placeholder)")
    ok = np.array([s == "EVALUATED" for s in ridge.status])
    bld.add("estimated ridge (strongest line)", ridge.time_s, np.where(ok, ridge.freq_hz, np.nan), "s", "Hz", role="estimate", kind="estimate", style="markers",
            note=f"spectrogram ridge of the filtered output: segment {seg}, hop {hop}, {win}; ONE line per segment (the strongest): a multicomponent scene is never one instantaneous frequency")
    est = _s7_estimate(sig)
    if isinstance(est, Exception):
        bld.reason("NOT_EVALUATED", getattr(est, "parameter", "beat"), str(est), "ext_if.estimate_beat")
    else:
        bld.call("ext_if.estimate_beat")
        f_est = est.f_hz if est.signed else abs(est.f_hz)
        bld.add(_est_label(st), np.array([est.window_s[0], est.window_s[1]]), np.array([f_est, f_est]), "s", "Hz", role="estimate", kind="estimate",
                note=est.conditions + ("; several targets: ONE tone, the strongest line, not a per-target estimate" if len(st.targets.enabled) > 1 else ""))
        bld.val("beat_estimate_window_s", tuple(est.window_s), "s", "EVALUATED", "estimate", "the longest unmasked run used by the single-tone fit")
    if nfill:
        bld.warn(f"{nfill} masked sample(s) enter the ridge as the explicit placeholder 0 V (the ridge of those segments is not a beat)")
    bld.val("stft_segment_length", seg, "1", kind="parameter")
    bld.val("stft_hop", hop, "1", kind="parameter")
    bld.val("stft_resolution_hz", float(ridge.resolution_hz), "Hz", note="frequency cell of one segment; zero padding does not narrow it")
    bld.val("stft_max_quasi_stationarity", float(np.nanmax(ridge.quasi_stationarity)) if ridge.quasi_stationarity.size else math.nan, "1", "MODEL", "model_prediction",
            f"q = |df/dt| T_seg^2 (limit {ridge.max_quasi_stationarity:g})")
    d = _s7_derived_all(bld, b7)
    _s7_beat_rows(bld, b7, d, est)
    _attach(bld, d, "s7_beat")
    return (Panel("beat frequency (theory and estimate)", "Hz", "Hz"),)


_PANELS["s7_spectrogram"] = (Panel("spectrogram", "Hz", "Hz"),)


@_plot("s7_spectrogram", "time", "s")
def s7_spectrogram(bld: _Build, b7, results):
    """Plot 5 of scope 7: the short-time amplitude spectrum of the filtered output (or of the input), with the estimated ridge and the theoretical beats on top."""
    st, o = bld.state, bld.o
    sig = _s7_signals(bld, b7)
    iq = sig.architecture == "iq"
    t = np.asarray(sig.t_s)
    rec, nfill = _s7_view_record(sig, o.s7_spectrogram_source, _dense_fs(st))
    seg, hop, win, nfft = _s7_stft_params(st, o, t.size)
    _s7_stft_guard(bld, t.size, seg, hop, nfft)
    with C._no_truth():
        S = _tf.stft(rec, segment_length=seg, hop=hop, window=win, n_fft=nfft)
        ridge = _tf.track_ridge(rec, segment_length=seg, hop=hop, window=win, n_fft=nfft)
    bld.call("dsp_tf.stft / dsp_tf.track_ridge (E8a) on the simulation-side analog signal of the chain (masked samples = explicit 0 V)")
    bld.image(f"STFT amplitude of the {o.s7_spectrogram_source}", S.values.T, S.time_s, S.freq_hz, "s", "Hz", "V", "STFT amplitude (V)", role="signal", kind="representation",
              note=f"segment {seg} samples, hop {hop}, window {win}, n_fft {S.n_fft}; the colour is the windowed amplitude (a bin-centred tone reads its peak amplitude)")
    ok = np.array([s == "EVALUATED" for s in ridge.status])
    bld.add("estimated ridge", ridge.time_s, np.where(ok, ridge.freq_hz, np.nan), "s", "Hz", role="estimate", kind="estimate", style="markers", note="strongest line of each segment")
    tt = _s7_targets(bld, b7)
    if tt is not None:
        _theory_series(bld, tt, 0, real=not iq)
    if nfill:
        bld.warn(f"{nfill} masked sample(s) enter the STFT as the explicit placeholder 0 V (the gating of the masks is a broadband artifact, not signal)")
    bld.val("stft_resolution_hz", float(S.resolution_hz), "Hz", note="the frequency cell of one segment: zero padding and overlap change the grid, not the cell")
    bld.val("stft_grid_spacing_hz", float(S.grid_spacing_hz), "Hz")
    bld.val("stft_segment_s", float(S.segment_s), "s")
    bld.val("stft_hop_s", float(S.hop_s), "s")
    bld.val("stft_max_quasi_stationarity", float(np.nanmax(ridge.quasi_stationarity)) if ridge.quasi_stationarity.size else math.nan, "1", "MODEL", "model_prediction",
            f"q = |df/dt| T_seg^2 (limit {ridge.max_quasi_stationarity:g})")
    d = _s7_derived_all(bld, b7)
    _attach(bld, d, "s7_spectrogram")
    return (Panel("spectrogram", "frequency (Hz)", "Hz"),)


_PANELS["s7_iq"] = (Panel("I/Q plane", "Q (V)", "V", equal_axis=True),)


@_plot("s7_iq", "I (V): the time axis of each series selects the visible samples and the cursor sample", "s")
def s7_iq(bld: _Build, b7, results):
    """Plot 6 of scope 7: the I/Q trajectory (Q versus I, equal scales) before and after the chain; the time axis of the series selects the visible samples and the cursor sample."""
    if bld.state.mixer.architecture != "iq":
        raise _Stop("NOT_APPLICABLE", "mixer.architecture", "a REAL channel has no quadrature pair: the I/Q plane needs the I/Q mixer architecture")
    w = _s7_wave(bld, b7)
    t = w["t"]
    zin = np.asarray(w["in_i"]) + 1j * np.asarray(w["in_q"])
    zout = w["out_z"]
    bld.add("before the chain (I + jQ)", t, zin, "s", "V", style="plane", note="complex input: x axis I, y axis Q (equal scales)")
    bld.add("after the chain (I + jQ)", t, zout, "s", "V", style="plane", note="complex output (masked samples NaN, never filled)")
    d = _s7_derived_all(bld, b7)
    _attach(bld, d, "s7_iq")
    return (Panel("I/Q plane", "Q (V)", "V", equal_axis=True),)


_PANELS["s7_phase_delay"] = (Panel("phase", "rad", "rad"), Panel("group delay", "s", "s"))


@_plot("s7_phase_delay", "frequency", "Hz")
def s7_phase_delay(bld: _Build, b7, results):
    """Additional view of scope 7: the phase response and the group delay of the chain and of its sections (the delay a radar measurement inherits)."""
    st, o = bld.state, bld.o
    ch = _s7_chain(b7, bld)
    f = _s7_f_grid(st, o)
    r = C.if_frequency_response(ch, f)
    bld.call("lab_chain.if_frequency_response -> ext_if.chain_transfer_on")
    bld.x_log = True
    bld.add("chain total phase", f, r["phase_rad"], "Hz", "rad", role="model", panel=0)
    bld.add("chain total group delay", f, r["group_delay_s"], "Hz", "s", role="model", panel=1)
    rl = _flt.response(ch.lpf, f)
    bld.call("if_filter.response (each section: phase, group delay)")
    bld.add("low-pass phase", f, rl.phase_rad, "Hz", "rad", role="model", panel=0)
    bld.add("low-pass group delay", f, rl.group_delay_s, "Hz", "s", role="model", panel=1)
    if ch.hpf is not None:
        rh = _flt.response(ch.hpf, f)
        bld.add("high-pass phase", f, rh.phase_rad, "Hz", "rad", role="model", panel=0)
        bld.add("high-pass group delay", f, rh.group_delay_s, "Hz", "s", role="model", panel=1)
    bld.vline("low-pass corner", ch.lpf.fc_hz, "Hz")
    if ch.hpf is not None:
        bld.vline("high-pass corner", ch.hpf.fc_hz, "Hz")
    d = _s7_derived_all(bld, b7)
    _attach(bld, d, "s7_phase_delay")
    return (Panel("phase", "phase (rad)", "rad"), Panel("group delay", "group delay (s)", "s"))


_PANELS["s7_impulse_step"] = (Panel("impulse response", "1/s", "1/s"), Panel("step response", "1", "1"))


@_plot("s7_impulse_step", "time", "s")
def s7_impulse_step(bld: _Build, b7, results):
    """Additional view of scope 7: the impulse response (strictly proper part; the Dirac weight at t = 0 is a derived quantity) and the unit-step response of the chain."""
    st, o = bld.state, bld.o
    ch = _s7_chain(b7, bld)
    # default span = the B7 window (lab_chain, C1 fix sci-C1-R07): (N + 1) x 8 / (2 pi f_c) with N post sections (N = 0: the pre-C2c span exactly); the durations of N + 1 convolved responses add
    n_post = len(tuple(getattr(ch, "post", ()) or ()))
    t_hor = 8.0 / (2.0 * math.pi * st.if_chain.lpf_fc_hz)
    t_end = float(o.s7_time_end_s) if o.s7_time_end_s is not None else ((1 + n_post) * t_hor if n_post else t_hor)
    tt = np.linspace(0.0, t_end, int(o.s7_time_points))
    tr = C.if_time_responses(ch, tt)
    bld.call("lab_chain.if_time_responses -> ext_if.impulse_response / if_iq.chain_step_response")
    bld.add("impulse response (strictly proper part)", tr["t_s"], tr["h_sp_per_s"], "s", "1/s", role="model", panel=0, note=f"Dirac weight at t = 0: {tr['dirac_weight']:.6g}")
    bld.add("step response of the chain", tr["t_s"], tr["step"], "s", "1", role="model", panel=1)
    bld.add("step response of the low-pass section", tt, _flt.step_response(ch.lpf, tt), "s", "1", role="model", panel=1, note="if_filter.step_response (no gain)")
    bld.call("if_filter.step_response / if_filter.settling")
    s = _flt.settling(ch.lpf)
    bld.vline("1 % settling of the low-pass", float(s.t_s_1pct_s), "s", note="descriptive metric (last violation of the 1 % band), never a warm-up mask")
    bld.val("dirac_weight", tr["dirac_weight"], "1", note="weight of the delta at t = 0")
    d = _s7_derived_all(bld, b7)
    _attach(bld, d, "s7_impulse_step")
    return (Panel("impulse response", "h (1/s)", "1/s"), Panel("step response", "s(t)", "1"))


# ====================================================================================================== SCOPE 8 - ADC (block B8)
ADC_EXAMPLES = MappingProxyType({
    "10 bit, 5 V reference, unipolar": MappingProxyType({"n_bits": 10, "v_ref_v": 5.0, "input_range": "unipolar"}),
    "10 bit, 1.1 V reference, unipolar": MappingProxyType({"n_bits": 10, "v_ref_v": 1.1, "input_range": "unipolar"}),
})


@dataclass(frozen=True)
class ADCExample:
    """A SYNTHETIC EDUCATIONAL ADC example (10 bits, 5 V or 1.1 V reference, unipolar): the configuration and the LSB / full scale / code count obtained from adc.ADCConfig. NOT a laboratory
    measurement and no calibration claim. `bias_v` is the DC bias that lifts a zero-mean beat into the unipolar range (Vref / 2, a DECLARED educational choice)."""
    name: str
    n_bits: int
    v_ref_v: float
    input_range: str
    full_scale_v: float
    lsb_v: float
    code_count: int
    bias_v: float
    note: str = "SYNTHETIC educational example, not a laboratory measurement"
    label: str = LABEL


def adc_examples() -> tuple:
    """The synthetic educational ADC examples (10 bits; 5 V and 1.1 V references), with the LSB / full scale / code count of adc.ADCConfig."""
    out = []
    for name, p in ADC_EXAMPLES.items():
        cfg = _adc.ADCConfig(p["n_bits"], p["v_ref_v"], p["input_range"])
        out.append(ADCExample(name, p["n_bits"], p["v_ref_v"], p["input_range"], float(cfg.full_scale_v), float(cfg.step_v), 2 ** int(cfg.n_bits), 0.5 * p["v_ref_v"]))
    return tuple(out)


def apply_adc_example(state: LabState, name: str, *, bias: bool = True) -> LabState:
    """The state with the ADC block set to a synthetic educational example (n_bits, v_ref_v, input_range). A unipolar example ALWAYS sets the DC offset: Vref / 2 with `bias` (a zero-mean beat
    would otherwise be clipped at code 0), 0 V without it (so an unchecked box really removes a bias applied earlier; fixed in the A1c fix pass, ui-A1c-F01). A bipolar example leaves the
    offset unchanged. Nothing else changes."""
    if name not in ADC_EXAMPLES:
        raise _refuse("example", f"unknown ADC example {name!r}; known: {tuple(ADC_EXAMPLES)}")
    p = ADC_EXAMPLES[name]
    items = [("adc.enabled", True), ("adc.n_bits", p["n_bits"]), ("adc.v_ref_v", p["v_ref_v"]), ("adc.input_range", p["input_range"])]
    if p["input_range"] == "unipolar":
        items.append(("adc.offset_v", 0.5 * p["v_ref_v"] if bias else 0.0))
    return L.set_fields(state, items)


def _s8_cfg(state: LabState):
    a = state.adc
    return _adc.ADCConfig(a.n_bits, a.v_ref_v, a.input_range)


def _s8_channels(b8) -> tuple:
    """[(label, prefix of the B8 arrays, name of the analog array)] of the converter channels: I and Q for an I/Q mixer, one real channel otherwise."""
    if "analog_i_v" in b8.arrays:
        return (("I", "i_", "analog_i_v"), ("Q", "q_", "analog_q_v"))
    if "analog_v" in b8.arrays:
        return (("real", "", "analog_v"),)
    raise _Stop("NOT_EVALUATED", "adc", "B8 holds no analog channel arrays")


def _s8_selected(bld: _Build, b8) -> tuple:
    """C2c: the converter channels a scope-8 plot draws (view option `s8_channel`): both (the default; the pre-C2c plots), or the I or the Q channel of an I/Q receiver ALONE (the arrays of
    adc_nonideal.convert_iq held by B8; no new converter model). A real receiver has ONE channel: selecting 'I' / 'Q' there is NOT_APPLICABLE, named 'options.s8_channel'."""
    chans = _s8_channels(b8)
    sel = bld.o.s8_channel
    if sel == "both":
        return chans
    if len(chans) == 1:
        raise _Stop("NOT_APPLICABLE", "options.s8_channel",
                    f"a REAL receiver has one converter channel: the {sel} channel exists only with the I/Q mixer architecture (select 'both' to draw the real channel)")
    out = tuple(c for c in chans if c[0] == sel)
    bld.val("channel_shown", sel, "1", "EVALUATED", "parameter",
            f"only the {sel} converter channel of the I/Q receiver is drawn (adc_nonideal.convert_iq: two identical converters on a shared or independent clock); the other channel is in the 'both' view")
    return out


def _s8_label(lab: str) -> str:
    """The suffix of a series name: ' I' / ' Q' for a channel of an I/Q receiver (also when it is drawn alone), '' for the single real channel."""
    return f" {lab}" if lab in ("I", "Q") else ""


def _s8_quantizer_view(b8, p: str) -> tuple:
    """(v_input, u, e_q, total) of the channel with array prefix `p`: the QUANTIZER INPUT (ideal sample after gain error / DC offset / dither, V), the same without the dither, the
    QUANTIZER error e_q = level - u (what the converter and its dither did to its own input: |e_q| <= LSB/2 for an unclipped input without dither; for subtractive dither level = code
    LSB - d, so e_q is the pure rounding error) and the TOTAL deviation level - ideal sample (B8 error_v). Display arithmetic on the B8 arrays; the reference of the engine's
    `adc_nonideal.dither_total_error_power_v2` is the same pre-dither input."""
    vin = np.asarray(b8.arrays[f"{p}v_input_v"])
    dv = b8.arrays.get(f"{p}dither_v")
    u = vin - np.asarray(dv) if dv is not None else vin
    lvl = np.asarray(b8.arrays[f"{p}level_v"])
    return vin, u, lvl - u, np.asarray(b8.arrays[f"{p}error_v"])


def _s8_derived_all(bld: _Build, b8) -> dict:
    st, o = bld.state, bld.o
    cfg = _s8_cfg(st)
    a, rec = st.adc, st.record
    fs = _nominal_fs(st)
    d = {}

    def put(name, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        d[name] = Derived(name, value, unit, status, kind, note)

    put("sampling_rate_hz", fs, "Hz", kind="parameter")
    put("sample_period_s", float(_dsp.observation_time_s(fs, 1)), "s", note="T_s = 1 / f_s (dsp_spectrum.observation_time_s)")
    put("nyquist_hz", 0.5 * fs, "Hz", note="f_N = f_s / 2 (display arithmetic)")
    put("sample_count", int(rec.n_samples), "1", kind="parameter")
    put("observation_time_s", float(_dsp.observation_time_s(fs, rec.n_samples)), "s", note="T_obs = N / f_s: the spectral resolution is 1 / T_obs")
    put("n_bits", int(cfg.n_bits), "1", kind="parameter")
    put("v_ref_v", float(cfg.v_ref_v), "V", kind="parameter")
    put("input_range", cfg.input_range, "1", kind="parameter")
    put("full_scale_v", float(cfg.full_scale_v), "V", note="FS = 2 Vref (bipolar) or Vref (unipolar)")
    put("lsb_v", float(cfg.step_v), "V", note="1 LSB = FS / 2^N")
    put("code_count", 2 ** int(cfg.n_bits), "1", note="2^N")
    put("code_min", int(cfg.code_min), "1")
    put("code_max", int(cfg.code_max), "1")
    put("no_overload_range_v", tuple(float(v) for v in cfg.no_overload_range_v), "V", note="samples inside this range are not clipped (error <= LSB/2)")
    put("quantization_noise_power_v2", float(_adc.uniform_noise_power_v2(cfg)), "V^2", "MODEL", "model_prediction",
        "Delta^2 / 12: a MODEL (uniform, uncorrelated, signal-independent error); fails for constant, very small or commensurate inputs and under saturation")
    put("quantization_noise_rms_v", math.sqrt(float(_adc.uniform_noise_power_v2(cfg))), "V", "MODEL", "model_prediction", "Delta / sqrt(12)")
    put("quantization_psd_model_v2_per_hz", float(_dsp.quantization_noise_psd_model(cfg.step_v, fs, True)), "V^2/Hz", "MODEL", "model_prediction",
        "one-sided flat floor of one real channel (dsp_spectrum.quantization_noise_psd_model)")
    put("sqnr_full_scale_db", float(_adc.full_scale_sine_sqnr_db(cfg.n_bits)), "dB", "MODEL", "model_prediction", "6.02 N + 1.76 dB for a FULL-SCALE sine (conditional on the uniform-error model)")
    if "doppler_max_hz" in b8.derived:                      # VAL fix sci-VAL-04: a CW line is the Doppler; its scene-side maximum against f_s / 2
        d["doppler_max_hz"] = b8.derived["doppler_max_hz"]
        fdm = float(b8.derived["doppler_max_hz"].value)
        put("alias_of_doppler_max_hz", float(_aaf.alias_frequency(fdm, fs).alias_hz), "Hz", "MODEL", "model_prediction",
            "where the largest |f_D| of the scene lands after the sampler (if_aaf.alias_frequency); equal to |f_D| while |f_D| <= f_s / 2")
        put("nyquist_ok", bool(fdm < 0.5 * fs), "1", "MODEL", "indicator",
            "max|f_D| < f_s / 2 (strict): the CW Doppler line is not folded (scene-side value, never an estimator input)")
    if "nominal_beat_max_hz" in b8.derived:
        d["nominal_beat_max_hz"] = b8.derived["nominal_beat_max_hz"]
        fb = float(b8.derived["nominal_beat_max_hz"].value)
        put("alias_of_fb_max_hz", float(_aaf.alias_frequency(fb, fs).alias_hz), "Hz", "MODEL", "model_prediction",
            "where the nominal largest beat lands after the sampler (if_aaf.alias_frequency); equal to the beat while f_b <= f_s / 2")
        put("nyquist_ok", bool(fb < 0.5 * fs), "1", "MODEL", "indicator",
            "f_b,max < f_s / 2 (strict: at exactly f_s / 2 a real tone's sampled amplitude depends on its phase): the deterministic beats are not folded (the nominal beat is a MODEL value)")
        if a.jitter_sigma_s > 0.0:
            put("jitter_snr_db", float(_ani.jitter_snr_db_first_order(fb, a.jitter_sigma_s)), "dB", "MODEL", "model_prediction", "first order, valid for 2 pi f sigma_t << 1")
        if a.aperture_t_a_s > 0.0:
            put("aperture_gain", float(_ani.aperture_gain(fb, a.aperture_t_a_s)), "1", "MODEL", "model_prediction", "sinc(f_b T_a) at the largest nominal beat")
    for k in ("clock", "input_certified", "nyquist_status", "validity_7_3", "masked_policy", "record_bin_spacing_hz", "n_saturated_record"):
        if k in b8.derived:
            d[k] = b8.derived[k]
    # per channel: range use, headroom, saturation, conditional SQNR / ENOB, measured values. The REFERENCE of every converter statistic is the QUANTIZER INPUT (the ideal sample after
    # the declared gain error and DC offset), NOT the sample before them: with the DC bias of the unipolar examples the pre-offset sample sits 2.5 V (or 0.55 V) below the converter range
    # while the converter sees it inside the range (A1c fix pass, sci-A1c-F1).
    for lab, p, akey in _s8_channels(b8):
        x = np.asarray(b8.arrays[f"{p}x_v"])
        vin, u, eq, tot = _s8_quantizer_view(b8, p)
        pre = f"{p}" if p else ""
        put(f"{pre}analog_min_v", float(np.min(x)), "V", note=f"{lab}: smallest ideal sample at the nominal instants, BEFORE the declared gain error / DC offset (the converter does not see this value)")
        put(f"{pre}analog_max_v", float(np.max(x)), "V")
        lo_in, hi_in = float(np.min(vin)), float(np.max(vin))
        put(f"{pre}quantizer_input_min_v", lo_in, "V", note=f"{lab}: smallest value at the quantizer input (after gain error / DC offset / dither): what the converter clips")
        put(f"{pre}quantizer_input_max_v", hi_in, "V")
        put(f"{pre}range_utilization", (hi_in - lo_in) / float(cfg.full_scale_v), "1", note=f"{lab}: (v_max - v_min) of the QUANTIZER INPUT / FS (display arithmetic)")
        m = _ar.saturation_margin(cfg, hi_in, lo_in)
        put(f"{pre}saturation_headroom_db", float(m.headroom_db), "dB", note=f"{lab}: headroom of the QUANTIZER INPUT on the {m.limiting_side} side (adc_range.saturation_margin); <= 0 means clipping")
        put(f"{pre}no_overload", bool(m.no_overload_nominal), "1", "EVALUATED", "indicator", f"{lab}: every QUANTIZER-INPUT sample inside the no-overload range")
        for k in ("n_saturated", "level_peak_v", "active_impairments", "aperture_status"):
            if f"{p}{k}" in b8.derived:
                d[f"{p}{k}"] = b8.derived[f"{p}{k}"]
        # measured SQNR / ENOB: AC power of the quantizer input over the power of the QUANTIZER error (level - input): adc.measured_sqnr_db on an ADCOutput that holds exactly these two series
        # (the B8 row is the DC-inclusive ratio of the pre-offset sample over the TOTAL deviation: with a DC bias it counts the bias as an error)
        lvl, codes, sat = np.asarray(b8.arrays[f"{p}level_v"]), np.asarray(b8.arrays[f"{p}codes"]), np.asarray(b8.arrays[f"{p}saturated"], dtype=bool)
        # VAL2 round 2 (ui-VAL2-N02): a quantizer input with no swing (a DC-only beat: CW + real mixer + a static target) has an AC power that is float round-off (~1e-16 V), so the measured SQNR /
        # ENOB would be a meaningless -250 dB / -42 bit presented as an estimate. 'No swing' = peak-to-peak within FLAT_SWING_ULPS units in the last place of the largest |value| (EMPIRICAL
        # policy: the chain's round-off is a few ulp; a swing of 1e3 ulp of 0.24 V is ~5e-14 V, ten orders of magnitude under any ADC step, so no real signal is ever classed as flat).
        flat = float(np.ptp(u)) <= FLAT_SWING_ULPS * float(np.spacing(float(np.max(np.abs(u)))))
        if flat:
            put(f"{pre}sqnr_measured_db", math.nan, "dB", "NOT_EVALUATED", "estimate", f"{lab}: needs a signal with a nonzero swing (the quantizer input is constant: only a DC level)")
            put(f"{pre}enob_from_measured_sqnr", math.nan, "bit", "NOT_EVALUATED", "model_prediction", f"{lab}: needs a signal with a nonzero swing (the quantizer input is constant: only a DC level)")
        elif float(np.max(np.abs(lvl))) > 0.0:
            try:
                record_t = _adc.ADCOutput                                  # the engine's record type (x_v = the AC input, error_v = the quantizer error), not a widget
                ms = float(_adc.measured_sqnr_db(record_t(cfg, u - float(np.mean(u)), codes, lvl, eq, sat)))
                put(f"{pre}sqnr_measured_db", ms, "dB", "EVALUATED", "estimate",
                    f"{lab}: 10 log10(AC power of the quantizer input / power of the quantizer error level - input) over the record (ESTIMATE; the DC level is not signal)")
                if math.isfinite(ms) and bool(np.any(sat)):          # VAL2 fix sci-VAL2-05: clipped samples break the 'unclipped' precondition of the ENOB form
                    put(f"{pre}enob_from_measured_sqnr", math.nan, "bit", "NOT_EVALUATED", "model_prediction",
                        f"{int(np.count_nonzero(sat))} sample(s) are saturated: (SQNR - 1.76) / 6.02 is conditional on an unclipped, sine-like input")
                elif math.isfinite(ms):
                    put(f"{pre}enob_from_measured_sqnr", float(_ani.enob_from_sinad_db(ms)), "bit", "MODEL", "model_prediction",
                        "(SQNR - 1.76) / 6.02: CONDITIONAL on a sine-like input and on the error being the quantizer's only; never a hardware property")
            except ValueError as exc:
                put(f"{pre}sqnr_measured_db", math.nan, "dB", "NOT_EVALUATED", "estimate", f"{lab}: {exc}")
        lo_v, hi_v = float(np.min(u)), float(np.max(u))
        amp = float(o.s8_amplitude_v) if o.s8_amplitude_v is not None else (0.0 if flat else 0.5 * (hi_v - lo_v))
        off = 0.5 * (hi_v + lo_v)
        if amp > 0.0:
            mod = _an.sine_sqnr_model(amp, cfg, offset_v=off)
            sq = float(_adc.sine_sqnr_db(amp, cfg))
            met = bool(mod.status == "VALID" and mod.regime == "no_overload")
            cond = (f"CONDITIONAL on a sine of amplitude {amp:.6g} V about {off:.6g} V that spans many LSB and is not clipped (regime {mod.regime}, model status {mod.status}); "
                    "the beat of this record is a sine-like signal only for a single target without impairments")
            put(f"{pre}sqnr_conditional_db", sq, "dB", "DERIVED_CONDITIONAL", "model_prediction", f"{lab}: {cond}")
            put(f"{pre}enob_conditional", float(_ani.enob_from_sinad_db(sq)), "bit", "DERIVED_CONDITIONAL", "model_prediction",
                f"{lab}: (SQNR - 1.76) / 6.02: a synthetic conditional characterization, never a hardware property; a small sine understates the converter")
            put(f"{pre}sqnr_conditions_met", met, "1", "EVALUATED", "indicator", f"{lab}: regime {mod.regime}, status {mod.status}")
        else:
            put(f"{pre}sqnr_conditional_db", math.nan, "dB", "NOT_EVALUATED", "model_prediction", f"{lab}: needs a signal with a nonzero swing (or a declared sine amplitude)")
        # error statistics of the record (ESTIMATE; the ideal sample x is simulation-side): the QUANTIZER error (level - quantizer input) and, separately, the TOTAL deviation
        put(f"{pre}error_rms_v", float(math.sqrt(float(np.mean(eq ** 2)))), "V", "EVALUATED", "estimate",
            f"{lab}: rms of the QUANTIZER error (level - quantizer input without the dither) over the record; Delta/sqrt(12) for an unclipped, non-trivial input (a MODEL)")
        put(f"{pre}error_mean_v", float(np.mean(eq)), "V", "EVALUATED", "estimate", f"{lab}: mean of the quantizer error")
        put(f"{pre}error_max_abs_v", float(np.max(np.abs(eq))), "V", "EVALUATED", "estimate", "<= LSB/2 inside the no-overload range without dither")
        put(f"{pre}total_deviation_rms_v", float(math.sqrt(float(np.mean(tot ** 2)))), "V", "EVALUATED", "estimate",
            f"{lab}: rms of level - ideal sample BEFORE the converter (TOTAL deviation: the declared gain error, DC offset, dither, jitter / aperture and clipping included; with a DC bias it is the bias)")
        put(f"{pre}total_deviation_mean_v", float(np.mean(tot)), "V", "EVALUATED", "estimate", f"{lab}: mean of level - ideal sample (the DC offset appears here)")
        put(f"{pre}total_deviation_max_abs_v", float(np.max(np.abs(tot))), "V", "EVALUATED", "estimate")
    if st.adc.input_range == "unipolar" and a.offset_v <= 0.0:
        put("unipolar_bias_warning", "a zero-mean beat enters a unipolar converter with no DC offset: the negative half is clipped at code 0", "1", "MODEL", "indicator")
    return d


_S8_DERIVED_NAMES = MappingProxyType({
    "s8_sampling": ("sampling_rate_hz", "sample_period_s", "nyquist_hz", "sample_count", "observation_time_s", "nominal_beat_max_hz", "alias_of_fb_max_hz", "doppler_max_hz", "alias_of_doppler_max_hz", "nyquist_ok", "jitter_snr_db",
                    "aperture_gain", "n_saturated", "i_n_saturated", "q_n_saturated", "clock"),
    "s8_quantized": ("n_bits", "v_ref_v", "input_range", "full_scale_v", "lsb_v", "code_count", "code_min", "code_max", "no_overload_range_v", "range_utilization", "i_range_utilization",
                     "q_range_utilization", "saturation_headroom_db", "i_saturation_headroom_db", "q_saturation_headroom_db", "no_overload", "i_no_overload", "q_no_overload",
                     "quantizer_input_min_v", "quantizer_input_max_v", "i_quantizer_input_min_v", "i_quantizer_input_max_v", "q_quantizer_input_min_v", "q_quantizer_input_max_v",
                     "unipolar_bias_warning"),
    "s8_spectra": ("sampling_rate_hz", "nyquist_hz", "observation_time_s", "record_bin_spacing_hz", "quantization_psd_model_v2_per_hz", "sqnr_full_scale_db", "sqnr_conditional_db",
                   "i_sqnr_conditional_db", "q_sqnr_conditional_db", "enob_conditional", "i_enob_conditional", "q_enob_conditional", "nominal_beat_max_hz", "alias_of_fb_max_hz", "doppler_max_hz", "alias_of_doppler_max_hz"),
    "s8_error": ("lsb_v", "quantization_noise_power_v2", "quantization_noise_rms_v", "error_rms_v", "i_error_rms_v", "q_error_rms_v", "error_mean_v", "i_error_mean_v", "q_error_mean_v",
                 "error_max_abs_v", "i_error_max_abs_v", "q_error_max_abs_v", "sqnr_full_scale_db", "sqnr_conditional_db", "i_sqnr_conditional_db", "q_sqnr_conditional_db",
                 "sqnr_measured_db", "i_sqnr_measured_db", "q_sqnr_measured_db", "enob_conditional", "i_enob_conditional", "q_enob_conditional", "i_enob_from_measured_sqnr",
                 "q_enob_from_measured_sqnr", "enob_from_measured_sqnr", "i_sqnr_conditions_met", "q_sqnr_conditions_met", "sqnr_conditions_met", "n_saturated", "i_n_saturated",
                 "q_n_saturated", "i_active_impairments", "q_active_impairments", "active_impairments",
                 "total_deviation_rms_v", "i_total_deviation_rms_v", "q_total_deviation_rms_v", "total_deviation_mean_v", "i_total_deviation_mean_v", "q_total_deviation_mean_v",
                 "total_deviation_max_abs_v", "i_total_deviation_max_abs_v", "q_total_deviation_max_abs_v"),
    "s8_transfer": ("lsb_v", "full_scale_v", "code_count", "code_min", "code_max", "no_overload_range_v"),
})


def _s8_attach(bld: _Build, d: dict, plot_id: str):
    hide = {"I": "q_", "Q": "i_"}.get(bld.o.s8_channel)            # C2c: a plot of ONE channel carries the rows of that channel only (the other channel's rows are in the 'both' view)
    for k, v in _pick(d, _S8_DERIVED_NAMES[plot_id]).items():
        if hide is None or not k.startswith(hide):
            bld.derived[k] = v


def _s8_hint(bld: _Build, b8):
    t = np.asarray(b8.arrays["t_nominal_s"])
    k = min(int(bld.o.s8_view_samples), t.size) - 1
    if k >= 1:
        bld.x_range_hint = (float(t[0]), float(t[k]))


_PANELS["s8_sampling"] = (Panel("analog and samples", "V", "V"),)


@_plot("s8_sampling", "time", "s")
def s8_sampling(bld: _Build, b8, results):
    """Plot 1 of scope 8: the analog waveform that reaches the ADC with the nominal sampling instants (and, with jitter, the instants actually used) and the input range of the converter."""
    st = bld.state
    chans = _s8_selected(bld, b8)
    t_d, t_n = b8.arrays["t_dense_s"], b8.arrays["t_nominal_s"]
    cfg = _s8_cfg(st)
    for k, (lab, p, akey) in enumerate(chans):
        sfx = _s8_label(lab)
        bld.add(f"analog{sfx}", t_d, b8.arrays[akey], "s", "V", panel=k, kind=b8.kinds.get(akey, "deterministic_value"), note="the analog channel at the converter input (masked samples = explicit 0 V placeholder)")
        bld.add(f"ideal sample{sfx}", t_n, b8.arrays[f"{p}x_v"], "s", "V", panel=k, style="markers", note="the analog value at each NOMINAL instant t0 + k / f_s")
        if st.adc.impairments_active:
            bld.add(f"quantizer input{sfx}", t_n, b8.arrays[f"{p}v_input_v"], "s", "V", panel=k, style="markers", kind="realization",
                    note="what the converter actually sees: the sample after the declared gain error / DC offset (and dither). The no-overload limits apply to THIS value, not to the ideal sample")
        if st.adc.sampling_impairments_active:
            bld.add(f"actual sample{sfx}", b8.arrays[f"{p}t_actual_s"], b8.arrays[f"{p}v_sampler_v"], "s", "V", panel=k, style="markers", kind="realization",
                    note="the instants the jittered / aperture-averaged sampler actually used and the value it took")
        lo, hi = b8.derived[f"{p}no_overload_range_v"].value
        bld.hline(f"upper no-overload limit{sfx}", hi, "V", panel=k)
        bld.hline(f"lower no-overload limit{sfx}", lo, "V", panel=k)
    bld.call("ext_chain._adc_stage -> adc_nonideal.convert / convert_iq (B8 arrays)")
    mi = np.asarray(b8.arrays["masked_indices"])
    if mi.size:
        mask = np.zeros(t_d.shape, dtype=bool)
        mask[mi] = True
        runs = _runs(t_d, mask)
        for a, bb in runs[:MAX_REGIONS]:
            bld.region("masked analog samples (0 V placeholder)", a, bb, "s", note="explicit placeholder, never an interpolation")
        if len(runs) > MAX_REGIONS:
            bld.note(f"{len(runs)} runs of masked analog samples; only the first {MAX_REGIONS} are shaded (display cap; the indices of ALL of them are in the B8 array masked_indices)")
    _s8_hint(bld, b8)
    d = _s8_derived_all(bld, b8)
    _s8_attach(bld, d, "s8_sampling")
    return tuple(Panel(f"analog waveform and sampling instants{' (' + c[0] + ')' if c[0] in ('I', 'Q') else ''}", "V", "V") for c in chans)


_PANELS["s8_quantized"] = (Panel("sampled and quantized", "V", "V"),)


@_plot("s8_quantized", "time", "s")
def s8_quantized(bld: _Build, b8, results):
    """Plot 2 of scope 8: the ideal samples, the quantizer input (after gain / offset / dither when active), the quantized levels and the integer codes."""
    st = bld.state
    chans = _s8_selected(bld, b8)
    t_n = b8.arrays["t_nominal_s"]
    panels = []
    for k, (lab, p, akey) in enumerate(chans):
        sfx = _s8_label(lab)
        pv, pc = 2 * k, 2 * k + 1
        bld.add(f"ideal sample{sfx}", t_n, b8.arrays[f"{p}x_v"], "s", "V", panel=pv, style="stem", note="before the converter")
        if st.adc.impairments_active:
            bld.add(f"quantizer input{sfx}", t_n, b8.arrays[f"{p}v_input_v"], "s", "V", panel=pv, kind="realization", note="after gain error / offset / dither")
        bld.add(f"quantized level{sfx}", t_n, b8.arrays[f"{p}level_v"], "s", "V", panel=pv, style="steps", note="code x LSB")
        bld.add(f"code{sfx}", t_n, b8.arrays[f"{p}codes"], "s", "1", panel=pc, style="steps", kind="indicator", note="the integer output code")
        lo, hi = b8.derived[f"{p}no_overload_range_v"].value
        bld.hline(f"upper no-overload limit{sfx}", hi, "V", panel=pv)
        bld.hline(f"lower no-overload limit{sfx}", lo, "V", panel=pv)
        sat = np.asarray(b8.arrays[f"{p}saturated"], dtype=bool)
        if sat.any():
            bld.mark(f"saturated samples{sfx}", t_n[sat], np.asarray(b8.arrays[f"{p}level_v"])[sat], "s", "V", role="estimate", panel=pv, note="clipped at the first / last code: the error exceeds LSB/2")
        panels += [Panel(f"sample and level{' (' + lab + ')' if sfx else ''}", "V", "V"), Panel(f"code{' (' + lab + ')' if sfx else ''}", "code", "1")]
    bld.call("adc_nonideal.convert / convert_iq (levels, codes), adc.ADCConfig (LSB, codes)")
    _s8_hint(bld, b8)
    d = _s8_derived_all(bld, b8)
    _s8_attach(bld, d, "s8_quantized")
    return tuple(panels)


_PANELS["s8_spectra"] = (Panel("spectra", "V", "V"), Panel("error PSD", "V^2/Hz", "V^2/Hz"))


@_plot("s8_spectra", "frequency", "Hz")
def s8_spectra(bld: _Build, b8, results):
    """Plot 3 of scope 8: the amplitude spectra before (analog, ideal samples) and after (quantized levels) digitization and the PSD of the quantization error against the flat MODEL floor."""
    st, o = bld.state, bld.o
    chans = _s8_selected(bld, b8)
    iq = len(chans) == 2
    one = "" if (iq or chans[0][0] not in ("I", "Q")) else f" {chans[0][0]}"      # C2c: ONE channel of an I/Q receiver: its REAL samples, one-sided spectrum (a real tone shows |f|)
    p1 = chans[0][1]
    fs = _nominal_fs(st)
    n = int(st.record.n_samples)
    w = _dw.make_window(o.s8_spectrum_window, n)
    x = (np.asarray(b8.arrays["i_x_v"]) + 1j * np.asarray(b8.arrays["q_x_v"])) if iq else np.asarray(b8.arrays[f"{p1}x_v"])
    q = (np.asarray(b8.arrays["i_level_v"]) + 1j * np.asarray(b8.arrays["q_level_v"])) if iq else np.asarray(b8.arrays[f"{p1}level_v"])
    kw = dict(n_fft=o.s8_spectrum_n_fft, onesided=not iq)
    sx = _dsp.amplitude_spectrum(x, fs, w, **kw)
    sq = _dsp.amplitude_spectrum(q, fs, w, **kw)
    bld.call("dsp_spectrum.amplitude_spectrum (ideal samples and quantized levels at the nominal instants)")
    if one:
        bld.note(f"only the{one} channel: the spectrum of ONE real channel is even in f, so it is drawn one-sided and cannot tell +f_b from -f_b (the I + jQ record of the 'both' view can)")
    M = int(L.dense_factor(st))
    guard = int(L.dense_guard_samples(st))
    if M > 1 or guard:
        akey = chans[0][2]
        ya = (np.asarray(b8.arrays["analog_i_v"]) + 1j * np.asarray(b8.arrays["analog_q_v"])) if iq else np.asarray(b8.arrays[akey])
        wa = _dw.make_window(o.s8_spectrum_window, ya.size)
        sa = _dsp.amplitude_spectrum(ya, fs * M, wa, n_fft=None, onesided=not iq)
        bld.add(f"analog (dense grid){one}", sa.freq_hz, sa.values, "Hz", "V", kind="representation", panel=0,
                note=f"spectrum of the analog waveform on the dense grid f = {M} f_s (components above f_s/2 are folded by the sampler)")
    bld.add(f"ideal samples (before quantization){one}", sx.freq_hz, sx.values, "Hz", "V", kind="representation", panel=0, note="spectrum of the unquantized samples at the nominal instants")
    if st.adc.impairments_active:
        vin = (np.asarray(b8.arrays["i_v_input_v"]) + 1j * np.asarray(b8.arrays["q_v_input_v"])) if iq else np.asarray(b8.arrays[f"{p1}v_input_v"])
        sv = _dsp.amplitude_spectrum(vin, fs, w, **kw)
        bld.add(f"quantizer input (after gain / offset / dither){one}", sv.freq_hz, sv.values, "Hz", "V", kind="realization", panel=0,
                note="spectrum of what the converter sees: the declared DC offset appears as the 0 Hz line")
    bld.add(f"quantized levels (after digitization){one}", sq.freq_hz, sq.values, "Hz", "V", kind="estimate", role="estimate", panel=0, note="spectrum of the record the estimators receive")
    res_hz = float(sx.resolution_hz)
    bld.val("resolution_hz", res_hz, "Hz", note="f_s / N = 1 / T_obs: zero padding does not improve it")
    # the QUANTIZER error (level - quantizer input): periodogram per real channel against the flat model floor
    for lab, p, akey in chans:
        e = _s8_quantizer_view(b8, p)[2]
        sp = _dsp.periodogram(e, fs, w, n_fft=o.s8_spectrum_n_fft, onesided=True)
        bld.add(f"quantization error PSD{_s8_label(lab)}", sp.freq_hz, sp.values, "Hz", "V^2/Hz", kind="estimate", role="estimate", panel=1,
                note="periodogram of the QUANTIZER error level - quantizer input (the declared DC offset / gain error are not part of it; the TOTAL deviation is a separate derived quantity)")
    bld.call("dsp_spectrum.periodogram (the quantization error)")
    cfg = _s8_cfg(st)
    bld.hline("MODEL floor Delta^2/(6 f_s)", float(_dsp.quantization_noise_psd_model(cfg.step_v, fs, True)), "V^2/Hz", role="reference", panel=1,
              note="flat floor of a uniform, white, signal-independent error (one real channel, one-sided): a MODEL that fails for a sparse / commensurate signal")
    bld.call("dsp_spectrum.quantization_noise_psd_model")
    bld.vline("Nyquist f_s/2", 0.5 * fs, "Hz")
    d = _s8_derived_all(bld, b8)
    _s8_attach(bld, d, "s8_spectra")
    return (Panel("amplitude spectra", "amplitude (V)", "V"), Panel("quantization error PSD", "PSD (V^2/Hz)", "V^2/Hz"))


_PANELS["s8_error"] = (Panel("quantization error", "V", "V"),)


@_plot("s8_error", "time", "s")
def s8_error(bld: _Build, b8, results):
    """Plot 4 of scope 8: the QUANTIZER error (level - quantizer input) versus time with the +-LSB/2 limits of the no-overload range and the saturated samples; when a gain error / DC offset /
    dither / jitter is active, the TOTAL deviation (level - ideal sample before the converter) is drawn in a panel of its own (a DC offset is not a quantization error)."""
    st = bld.state
    chans = _s8_selected(bld, b8)
    t_n = b8.arrays["t_nominal_s"]
    cfg = _s8_cfg(st)
    extra = bool(st.adc.impairments_active)
    panels = []
    for k, (lab, p, akey) in enumerate(chans):
        sfx = _s8_label(lab)
        tag = f" ({lab})" if sfx else ""
        pq = (2 * k) if extra else k
        e = _s8_quantizer_view(b8, p)[2]
        bld.add(f"quantization error{sfx}", t_n, e, "s", "V", panel=pq, style="stem",
                note="level - quantizer input: what the converter's rounding (and clipping) did to ITS OWN input; the declared gain error / DC offset are not part of it")
        bld.hline(f"+LSB/2{sfx}", 0.5 * float(cfg.step_v), "V", panel=pq, note="the bound inside the no-overload range without dither")
        bld.hline(f"-LSB/2{sfx}", -0.5 * float(cfg.step_v), "V", panel=pq)
        sat = np.asarray(b8.arrays[f"{p}saturated"], dtype=bool)
        if sat.any():
            bld.mark(f"saturated samples{sfx}", t_n[sat], np.asarray(e)[sat], "s", "V", role="estimate", panel=pq, note="clipped samples: |error| may exceed LSB/2")
        panels.append(Panel(f"quantization error{tag}", "V", "V"))
        if extra:
            bld.add(f"total deviation{sfx}", t_n, b8.arrays[f"{p}error_v"], "s", "V", panel=pq + 1, style="stem", kind="realization",
                    note="level - ideal sample BEFORE the converter: the quantization error PLUS the declared gain error, DC offset, dither, jitter / aperture")
            panels.append(Panel(f"total deviation (impairments included){tag}", "V", "V"))
    bld.call("adc_nonideal.convert / convert_iq (level_v, v_input_v, error_v), adc.ADCConfig.step_v")
    _s8_hint(bld, b8)
    d = _s8_derived_all(bld, b8)
    _s8_attach(bld, d, "s8_error")
    return tuple(panels)


_PANELS["s8_transfer"] = (Panel("transfer curve", "V", "V"), Panel("error", "V", "V"))


@_plot("s8_transfer", "input voltage", "V")
def s8_transfer(bld: _Build, b8, results):
    """Additional view of scope 8: the quantizer transfer curve (output level versus input voltage, from adc.quantize) with the ideal line, the error curve and the record samples on it."""
    st, o = bld.state, bld.o
    cfg = _s8_cfg(st)
    lo, hi = (float(v) for v in cfg.no_overload_range_v)
    fs_v = float(cfg.full_scale_v)
    xg = np.linspace(lo - 0.15 * fs_v, hi + 0.15 * fs_v, int(o.s8_transfer_points))
    out = _adc.quantize(xg, cfg)
    bld.call("adc.quantize (the quantizer transfer curve on a voltage grid)")
    bld.add("quantized level", xg, out.level_v, "V", "V", role="model", panel=0, style="steps", note="mid-tread quantizer with saturation")
    bld.add("ideal line (output = input)", xg, xg, "V", "V", role="reference", panel=0, note="the identity: the departure from it is the quantization error")
    bld.add("error (level - input)", xg, out.error_v, "V", "V", role="model", panel=1, note="sawtooth of amplitude LSB/2 inside the range, linear growth outside (clipping)")
    chans = _s8_selected(bld, b8)
    for lab, p, akey in chans:
        k = int(o.s8_transfer_scatter)
        if k > 0:
            xs = np.asarray(b8.arrays[f"{p}x_v"])[:k]
            ls = np.asarray(b8.arrays[f"{p}level_v"])[:k]
            bld.mark(f"record samples{_s8_label(lab)}", xs, ls, "V", "V", role="estimate", panel=0, note="the first record samples (ideal sample, level) on the curve")
    bld.hline("+LSB/2", 0.5 * float(cfg.step_v), "V", panel=1)
    bld.hline("-LSB/2", -0.5 * float(cfg.step_v), "V", panel=1)
    bld.vline("lower no-overload limit", lo, "V")
    bld.vline("upper no-overload limit", hi, "V")
    d = _s8_derived_all(bld, b8)
    _s8_attach(bld, d, "s8_transfer")
    return (Panel("transfer curve", "output level (V)", "V"), Panel("error", "error (V)", "V"))


# ====================================================================================================== SCOPE 9 - digital processing (block B9)
CHIRPS = ("sawtooth", "triangle")
ALL_WAVEFORMS = ("cw", "sawtooth", "triangle", "sfcw")
KEEP_ROUTES = ("fmcw_displacement", "range_time", "range_doppler")
DISPLACEMENT_ROUTES = ("cw_displacement", "fmcw_displacement", "sfcw_displacement")
ROUTES_BY_WAVEFORM = MappingProxyType({
    "cw": ("cw_displacement", "cw_sidebands", "stft_ridge", "iq_identifiability"),
    "sawtooth": ("fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "iq_identifiability"),
    "triangle": ("fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "iq_identifiability"),
    "sfcw": ("sfcw_profile", "sfcw_displacement", "stft_ridge", "iq_identifiability"),
})
S9_SUPPORT = MappingProxyType({
    "s9_matrix": (CHIRPS, KEEP_ROUTES),
    "s9_range_profile": (CHIRPS + ("sfcw",), KEEP_ROUTES + ("sfcw_profile", "sfcw_displacement")),
    "s9_doppler": (ALL_WAVEFORMS, ("cw_displacement", "fmcw_displacement", "range_doppler", "sfcw_displacement")),
    "s9_rd_map": (CHIRPS, ("range_doppler",)),
    "s9_range_time": (CHIRPS, ("range_time",)),
    "s9_position": (CHIRPS, ("range_time",)),
    "s9_displacement": (ALL_WAVEFORMS, DISPLACEMENT_ROUTES),
    "s9_spectrogram": (ALL_WAVEFORMS, ("stft_ridge",)),
    "s9_motion_spectrum": (ALL_WAVEFORMS, DISPLACEMENT_ROUTES + ("cw_sidebands",)),
    "s9_cfar": (CHIRPS, ("range_doppler",)),
})
# plot -> (waveforms that can produce it, routes that produce it): the compute layer's own static table (compared with lab_text_c.S9_PLOT_SUPPORT by a test). Whether the block can RUN (a real
# channel has no unique CW phase, a declared hypothesis is missing, an upstream block is refused ...) is the laboratory's own validation (`lab_core.validate`), read in `plot_availability`.
_WHY_CW = ("a CW record has no frequency sweep: its beat is not proportional to range, so there is no range profile, range-Doppler map or range-time map "
           "(a CW radar measures Doppler and displacement)")
_WHY_SFCW = ("the SFCW steps replace the fast time of a chirp: its range profile comes from the inverse DFT across the steps (route sfcw_profile); the chirp matrix, the range-Doppler map "
             "and the range-time map of the chirp processing are not provided for it")


def _s9_static_availability(plot_id: str, state: LabState):
    """The STATIC part of `plot_availability` for a scope-9 plot (the waveform and the route against `S9_SUPPORT`): None when the table lets the plot be produced, else the
    (False, status, parameter, reason) tuple. A function of the generator kind and the route only (no validation call): the tab offer of the view uses it on every edit."""
    wf, routes = S9_SUPPORT[plot_id]
    kind, route = state.generator.kind, state.dsp.route
    if kind not in wf:
        why = _WHY_CW if kind == "cw" else _WHY_SFCW
        return False, "NOT_APPLICABLE", "generator.kind", f"not available for the {kind} waveform: {why}"
    if route == "none":
        return False, "NOT_APPLICABLE", "dsp.route", f"select a processing route ({', '.join(r for r in routes if r in ROUTES_BY_WAVEFORM[kind])}) in the digital-processing block"
    if route not in ROUTES_BY_WAVEFORM[kind]:
        return False, "REFUSED", "dsp.route", f"route {route} is not defined for the {kind} waveform (REFUSED, parameter dsp.route)"
    if route not in routes:
        return False, "NOT_APPLICABLE", "dsp.route", f"route {route} does not produce this plot; use one of: " + ", ".join(r for r in routes if r in ROUTES_BY_WAVEFORM[kind])
    return None


_NO_ADC_WHY = "no ADC: there is no digitalized record, so nothing of this scope can be drawn (tick 'enabled' in the converter controls of scope 8)"
_NO_IF_WHY = "no IF chain: the mixer channels go to the ADC unchanged (tick 'enabled' in the controls of this scope to study the chain)"


def offered_plots(scope: str, state: LabState) -> dict:
    """{plot id: (offered, reason)} for every plot of a scope: whether the plot can be PRODUCED at all for the configuration (a function of the state only, no validation call, no run).
    A plot that cannot be produced (the waveform or the route does not define it, no IF chain, no ADC) is NOT offered as a tab (the view lists it with the reason instead of an empty
    tab); a plot that the configuration defines but the engine refuses (a refused block, a missing declared hypothesis, an upstream refusal) STAYS offered: its tab shows the named
    refusal. Scope 7 with the IF chain disabled offers only `S7_THEORY_PLOTS` (the analytic response of the designed filters, drawn as a labelled preview). `offered` is never empty:
    when nothing is producible the FIRST plot is offered, so that the scope shows its reason (the reason of that plot says so)."""
    sc = BLOCK_SCOPE.get(scope, scope)
    if sc not in SCOPES:
        raise _refuse("scope", f"unknown scope {scope!r} (known: {SCOPES})")
    out = {}
    for pid in PLOT_IDS[sc]:
        if sc == "S7":
            ok, why = (True, "") if (state.if_chain.enabled or pid in S7_THEORY_PLOTS) else (False, _NO_IF_WHY)
        elif not state.adc.enabled:
            ok, why = False, _NO_ADC_WHY
        elif sc == "S9":
            st = _s9_static_availability(pid, state)
            ok, why = (True, "") if (st is None or st[1] != "NOT_APPLICABLE") else (False, st[3])
        else:
            ok, why = True, ""
        out[pid] = (ok, why)
    if not any(ok for ok, _ in out.values()):
        first = PLOT_IDS[sc][0]
        out[first] = (True, out[first][1] + " (shown so that the scope explains why)")
    return out


def plot_availability(plot_id: str, state: LabState) -> tuple:
    """(available, status, parameter, reason) of a scope-9 plot for the waveform and the route of `state`: the static support table first (the waveform and the route must be able to produce the
    plot: NOT_APPLICABLE, or REFUSED parameter 'dsp.route' for a route the waveform does not define), then the laboratory validation of block B9 (`lab_core.validate`: a REAL CW channel has no
    unique phase, a declared hypothesis is missing, an upstream block is refused: REFUSED with the ENGINE's named parameter, or NOT_EVALUATED when only an upstream block blocks it). A plot that
    cannot be produced is never drawn empty or approximated. For the plots of scopes 7 and 8: (True, 'EVALUATED', None, 'available')."""
    if plot_id not in PLOT_SCOPE:
        raise _refuse("plot_id", f"unknown plot {plot_id!r}")
    if PLOT_SCOPE[plot_id] != "S9":
        return True, "EVALUATED", None, "available"
    static = _s9_static_availability(plot_id, state)
    if static is not None:
        return static
    b9 = L.validate(state).blocks["B9"]
    if not b9.runnable:
        refused = [f for f in b9.findings if f.status == "REFUSED" and not f.informational]
        why = "; ".join(f"{f.id}" + (f" [{f.parameter}]" if f.parameter else "") + f": {f.summary}" for f in (refused or [f for f in b9.findings if f.status == "NOT_EVALUATED" and not f.informational]))
        if refused:
            return False, "REFUSED", refused[0].parameter or "dsp.route", f"block B9 is {b9.status} and cannot run: {why}"
        return False, "NOT_EVALUATED", None, f"block B9 is {b9.status} and cannot run: " + (why or "upstream block refused") + (f" (blocked by {', '.join(b9.blocked_by)})" if b9.blocked_by else "")
    return True, "EVALUATED", None, "available"

def _s9_step(bld: _Build, b9):
    sc = b9.objects.get("scenario")
    if sc is None or not sc.dsp:
        raise _Stop("NOT_APPLICABLE", "dsp.route", "route 'none': the record is shown without an estimator")
    step = sc.dsp[0]
    dout = b9.objects.get("dsp", {}).get(step.name)
    if dout is None:
        p, txt = _first_refusal(b9)
        raise _Stop("REFUSED", p, txt)
    return step, dout


def _s9_params(step) -> dict:
    return {k: v for k, v in step.params.items() if k != "record_window_s"}


def _s9_record(bld: _Build, results, b9, step):
    """The digitalized record (the ONLY estimator input): B8's SampledRecord when B8 is the very ADC of this B9 (integrated mode), else rebuilt from B9's own record arrays
    (dsp_record.from_arrays); the declared `record_window_s` sub-record is taken like the route does."""
    b8 = _block(results, "B8")
    rs, ts = b9.arrays["record_samples"], b9.arrays["record_t_s"]
    if b8 is not None and b8.status == "EVALUATED" and b8.arrays.get("record_samples") is rs and "record" in b8.objects:
        rec = b8.objects["record"]
    else:
        rec = _rec.from_arrays(rs, float(bld.state.record.fs_hz), float(ts[0]), t_s=ts)
    win = step.params.get("record_window_s")
    return _ec._window_record(rec, win) if win is not None else rec


def _s9_lambda(bld: _Build, p: dict):
    """The wavelength the route declares (c / f of the route): from wavelength_m, or the carrier at the window centre, or None (a velocity axis is then NOT_EVALUATED)."""
    if p.get("wavelength_m") is not None:
        return float(p["wavelength_m"])
    if p.get("carrier_hz_at_window_centre") is not None:
        return float(_dr.wavelength(float(p["carrier_hz_at_window_centre"]), bld.state.propagation.c_mps))
    return None


def _truth_after(bld: _Build, t):
    """The simulated ground truth on the instants t (a GroundTruth), evaluated AFTER the estimates (the estimator calls run under C._no_truth); None with a reason when the scene is refused."""
    try:
        scene, _ = C.build_scene(bld.state, rx_factors=False)
        gt = _ms.ground_truth(scene, np.asarray(t, dtype=float))
    except ValueError as exc:
        bld.reason("NOT_EVALUATED", getattr(exc, "parameter", "truth"), f"the simulated truth is not available: {exc}", "motion_scene.ground_truth")
        return None
    bld.call("motion_scene.ground_truth (evaluated AFTER the estimates; never an estimator input)")
    bld.truth = True
    return gt


def _target_ids(bld: _Build) -> tuple:
    return tuple(t.id for t in bld.state.targets.enabled)


_CELL_NOTE = "resolution is a property of the data (bandwidth, T_obs, window); the grid spacing 1/N_FFT only interpolates: zero padding never improves the physical resolution"


def _s9_geometry(bld: _Build, b9, step, rec, matrix=None) -> dict:
    """Display-level geometry of the processing (numbers that explain the plots): everything through fmcwsim (dsp_radar, dsp_slowtime, dsp_spectrum, dsp_window)."""
    st = bld.state
    g, d = st.generator, st.dsp
    c = st.propagation.c_mps
    p = _s9_params(step)
    out = {}

    def put(name, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        out[name] = Derived(name, value, unit, status, kind, note)

    fs, n = float(rec.fs), int(rec.N)
    put("record_fs_hz", fs, "Hz")
    put("record_samples", n, "1")
    put("observation_time_s", float(_dsp.observation_time_s(fs, n)), "s", note="T_obs of the analysed record")
    put("record_bin_spacing_hz", float(_dsp.bin_spacing_hz(fs, n)), "Hz", note="1 / T_obs: the spectral cell of the whole record")
    wname = d.window
    put("window", wname, "1", kind="parameter")
    put("window_coherent_gain", float(_dw.coherent_gain_closed_form(wname)), "1", note="closed form of the periodic window")
    put("window_enbw_bins", float(_dw.enbw_bins_closed_form(wname)), "bins", note="equivalent noise bandwidth")
    put("window_loss_db", 10.0 * math.log10(float(_dw.enbw_bins_closed_form(wname))), "dB", note="10 log10 ENBW (processing loss relative to the rectangular window)")
    lam = _s9_lambda(bld, p)
    if lam is not None:
        put("wavelength_m", lam, "m", kind="parameter", note="declared by the route (c / f of the window centre or of the carrier), never read from the truth")
    if g.kind in CHIRPS and "slope_hz_per_s" in p:
        S = float(p["slope_hz_per_s"])
        t_rep = float(p["t_rep_s"])
        ks, ke = p.get("t_keep_start_s"), p.get("t_keep_stop_s")
        if ks is not None and ke is not None:
            n_kept = int(math.floor((ke - ks) * fs + 1e-9))
            t_keep = n_kept / fs
            put("samples_per_chirp", n_kept, "1", note="kept samples of each chirp (the declared window)")
            put("keep_duration_s", t_keep, "s")
            put("range_resolution_m", float(_dr.range_resolution(S, t_keep, c)), "m", note="c / (2 |S| T_keep) = c / (2 B_eff): a property of the swept bandwidth of the kept samples")
            put("bandwidth_effective_hz", abs(S) * t_keep, "Hz", note="|S| T_keep (display arithmetic)")
            nf = p.get("n_fft") or p.get("n_fft_range") or n_kept
            put("range_bin_spacing_m", float(_dr.range_resolution(S, nf / fs, c)), "m", note="the plotted grid spacing c / (2 |S| N_FFT / f_s): interpolation only. " + _CELL_NOTE)
            put("n_fft_range", int(nf), "1", kind="parameter")
            put("zero_padding_factor", float(nf) / n_kept, "1", note="N_FFT / N: it changes the grid, not the cell")
        put("range_max_m", float(_dr.max_range(fs, S, iq=(st.mixer.architecture == "iq"), c=c).range_m), "m", note="c f_s / (4 |S|): the beat of a farther target folds")
        put("slope_hz_per_s", S, "Hz/s", kind="parameter")
        put("t_rep_s", t_rep, "s", kind="parameter")
        M = int(matrix.n_chirps) if matrix is not None else 0
        if M:
            put("n_chirps", M, "1", note="complete repetitions in the analysed record")
            put("doppler_resolution_hz", float(_st.doppler_resolution_hz(M, t_rep)), "Hz", note="1 / (M T_rep)")
            if lam is not None:
                put("velocity_resolution_mps", float(_dr.velocity_resolution(lam, M, t_rep)), "m/s", note="lambda / (2 M T_rep), lambda = c / f at the kept-window centre (the carrier the route declares; the equation table of this scope uses c / f_max)")
        put("doppler_unambiguous_hz", float(_dr.max_unambiguous_doppler_hz(t_rep)), "Hz", note="1 / (2 T_rep)")
        if lam is not None:
            put("velocity_unambiguous_mps", float(_dr.doppler_nyquist_velocity(lam, t_rep)), "m/s", note="lambda / (4 T_rep), lambda at the kept-window centre carrier: speeds lambda / (2 T_rep) apart give identical slow-time samples")
    elif g.kind == "cw":
        put("doppler_resolution_hz", float(_dsp.bin_spacing_hz(fs, n)), "Hz", note="1 / T_obs")
        if lam is not None:
            put("velocity_resolution_mps", float(_dr.velocity_resolution(lam, 1, n / fs)), "m/s", note="lambda / (2 T_obs), lambda = c / f_0 of the CW carrier")
            put("velocity_unambiguous_mps", float(_dr.doppler_nyquist_velocity(lam, 1.0 / fs)), "m/s", note="lambda / (4 T_s), lambda = c / f_0 of the CW carrier: slow time = one sample")
        put("doppler_unambiguous_hz", 0.5 * fs, "Hz", note="f_s / 2 for a CW record")
        put("range_resolution_m", math.nan, "m", "NOT_EVALUATED", "deterministic_value", "a CW waveform has no sweep: no range cell, no range profile")
    elif g.kind == "sfcw":
        plan = p.get("plan")
        if plan is not None:
            put("sfcw_range_resolution_m", float(_dr.range_resolution_bandwidth(plan.n_steps * plan.df_hz, c)), "m", note="c / (2 N Delta f)")
            put("sfcw_unambiguous_range_m", float(_dr.range_resolution_bandwidth(plan.df_hz, c)), "m", note="c / (2 Delta f)")
            put("sfcw_n_steps", int(plan.n_steps), "1", kind="parameter")
            put("sfcw_step_hz", float(plan.df_hz), "Hz", kind="parameter")
    return out


def _s9_chirp_objects(bld: _Build, b9, rec, step, dout, need_profiles: bool = True) -> tuple:
    """(SlowTimeMatrix, RangeProfiles or None) of the declared kept-window processing: taken from the route's own result when it holds them (range_doppler: stage8; range_time: the
    range-time map), else built with the very dsp_slowtime functions the routes call and the DECLARED parameters of the step (t_rep, kept window, slope, window, FFT size)."""
    res = dout.results
    if "stage8" in res:
        s8 = res["stage8"]
        bld.call("stage8.process -> dsp_slowtime.build_slow_time_matrix / range_profiles (the route's own matrix and profiles)")
        return s8.matrix, s8.profiles
    if "range_time_map" in res:
        rt = res["range_time_map"]
        bld.call("dsp_tf.range_time_map -> dsp_slowtime.build_slow_time_matrix / range_profiles (the route's own matrix and profiles)")
        return rt.matrix, rt.profiles
    p = _s9_params(step)
    for k in ("t_rep_s", "t_keep_start_s", "t_keep_stop_s", "slope_hz_per_s"):
        if k not in p:
            raise _Stop("NOT_EVALUATED", {"t_keep_start_s": "dsp.keep_start_s", "t_keep_stop_s": "dsp.keep_stop_s"}.get(k, "dsp.route"), f"the repeated-chirp processing needs the declared {k}")
    with C._no_truth():
        m = _st.build_slow_time_matrix(rec, t_rep_s=p["t_rep_s"], t_keep_start_s=p["t_keep_start_s"], t_keep_stop_s=p["t_keep_stop_s"], t_anchor_s=p.get("t_anchor_s", 0.0),
                                       exclude_warm_up=p.get("exclude_warm_up", True), tau_max_s=p.get("tau_max_s"))
        bld.call("dsp_slowtime.build_slow_time_matrix (the declared kept window of every repetition)")
        pr = None
        if need_profiles:
            pr = _st.range_profiles(m, window=p.get("window", "hann"), n_fft=p.get("n_fft"), slope_hz_per_s=float(p["slope_hz_per_s"]), c_mps=float(p.get("c_mps", _dr.C0)))
            bld.call("dsp_slowtime.range_profiles (range FFT of every chirp)")
    return m, pr


def _s9_bin(bld: _Build, pr, dout) -> int:
    """The range bin that is followed: options.s9_range_bin, else the bin nearest to options.s9_range_m, else the route's own bin (the displacement estimator's declared bin), else the strongest."""
    o = bld.o
    n_bins = int(pr.values.shape[1])
    if o.s9_range_bin is not None:
        if not 0 <= int(o.s9_range_bin) < n_bins:
            raise _Stop("NOT_EVALUATED", "options.s9_range_bin", f"the bin must be in 0 ... {n_bins - 1}, got {o.s9_range_bin}")
        return int(o.s9_range_bin)
    if o.s9_range_m is not None and pr.range_m is not None:
        return int(np.argmin(np.abs(np.asarray(pr.range_m, dtype=float) - float(o.s9_range_m))))
    disp = dout.results.get("displacement")
    if disp is not None and getattr(disp, "indicators", None) is not None and getattr(disp.indicators, "bin_index", None) is not None:
        return int(disp.indicators.bin_index)
    return int(_st.peak_range_bin(pr))


def _s9_chirp_index(bld: _Build, n_chirps: int) -> int:
    k = bld.o.s9_chirp_index
    if k is None:
        return n_chirps // 2
    if not 0 <= int(k) < n_chirps:
        raise _Stop("NOT_EVALUATED", "options.s9_chirp_index", f"the chirp index must be in 0 ... {n_chirps - 1}, got {k}")
    return int(k)


def _sorted_range(range_m):
    r = np.asarray(range_m, dtype=float)
    order = np.argsort(r)
    return r[order], order


def _s9_attach(bld: _Build, geo: dict, names):
    for k in names:
        if k in geo:
            bld.derived[k] = geo[k]


def _s9_note_zero_padding(bld: _Build):
    bld.note(_CELL_NOTE)


_PANELS["s9_matrix"] = (Panel("fast time versus slow time", "fast time (s)", "s"),)


@_plot("s9_matrix", "slow time", "s")
def s9_matrix(bld: _Build, b9, results):
    """Plot 1 of scope 9: the digitalized record arranged by chirp (slow time, columns) and by sample inside the kept window (fast time, rows)."""
    step, dout = _s9_step(bld, b9)
    rec = _s9_record(bld, results, b9, step)
    m, _ = _s9_chirp_objects(bld, b9, rec, step, dout, need_profiles=False)
    fast = np.arange(m.n_fast, dtype=float) / float(m.fs_hz)
    bld.image("slow-time matrix", m.data.T, m.t_first_sample_s, fast, "s", "s", "V", "sample of the kept window (I + jQ)" if m.is_iq else "sample of the kept window", role="signal",
              kind="representation", note="rows: fast time (sample index / f_s inside the kept window), columns: chirp start (slow time); excluded samples are never interpolated")
    ex = m.exclusions
    for nm in ("n_chirps_dropped_edge_before", "n_chirps_dropped_edge_after", "n_excluded_before_per_rep", "n_excluded_after_per_rep", "samples_per_rep"):
        if hasattr(ex, nm):
            bld.val(nm, int(getattr(ex, nm)), "1")
    bld.val("n_chirps", int(m.n_chirps), "1")
    bld.val("n_fast", int(m.n_fast), "1", note="kept samples of each chirp")
    for w in m.warnings:
        bld.warn(w)
    geo = _s9_geometry(bld, b9, step, rec, m)
    _s9_attach(bld, geo, ("samples_per_chirp", "keep_duration_s", "t_rep_s", "n_chirps", "range_resolution_m", "observation_time_s"))
    return (Panel("fast time versus slow time", "fast time (s)", "s"),)


_PANELS["s9_range_profile"] = (Panel("range profile", "V", "V"),)


def _s9_triangle_pairing(bld: _Build, b9, rec, step, dout, pr):
    """Triangle: the signed beats of the strongest bin of the up ramp and of the down ramp give R = -c (f_up - f_down) / (4 S) and f_D = (f_up + f_down) / 2 (dsp_radar.triangle_signed). Valid for ONE
    target with signed beats (I/Q); with several targets the pairing is ambiguous (dsp_radar.triangle_pairings needs a declared rule): NOT_EVALUATED, never a guess."""
    st = bld.state
    dn = [s for s in b9.objects["scenario"].dsp if s.name == "disp_down"]
    why = None
    if not dn:
        why = "the down ramp is analysed only by the route fmcw_displacement (companion step disp_down)"
    elif len(st.targets.enabled) != 1:
        why = f"{len(st.targets.enabled)} enabled targets: the pairing of up and down lines is ambiguous and needs a declared rule (dsp_radar.triangle_pairings)"
    elif not rec.is_iq:
        why = "a real record gives beat magnitudes with several sign hypotheses (dsp_radar.triangle_magnitude_hypotheses), not a signed pairing"
    if why is not None:
        bld.val("triangle_range_m", math.nan, "m", "NOT_EVALUATED", "estimate", why)
        return
    dout_dn = b9.objects["dsp"].get("disp_down")
    if dout_dn is None:
        bld.val("triangle_range_m", math.nan, "m", "NOT_EVALUATED", "estimate", "the down-ramp step was refused")
        return
    try:
        _, pr_dn = _s9_chirp_objects(bld, b9, rec, dn[0], dout_dn)
        with C._no_truth():
            f_up = float(pr.freq_hz[int(_st.peak_range_bin(pr))])
            f_dn = float(pr_dn.freq_hz[int(_st.peak_range_bin(pr_dn))])
        p = _s9_params(step)
        lam = _s9_lambda(bld, p)
        te = _dr.triangle_signed(f_up, f_dn, abs(float(p["slope_hz_per_s"])), lam if lam is not None else float(_dr.wavelength(st.generator.f0_hz, st.propagation.c_mps)), st.propagation.c_mps)
    except ValueError as exc:
        bld.val("triangle_range_m", math.nan, "m", "NOT_EVALUATED", "estimate", f"{getattr(exc, 'parameter', type(exc).__name__)}: {exc}")
        return
    bld.call("dsp_radar.triangle_signed (the strongest bin of the up ramp and of the down ramp)")
    note = ("conditional on ONE target and signed beats; the Doppler is read from the grid of the range FFT (spacing "
            f"{float(pr.grid_spacing_hz):.4g} Hz), so a slow target's f_D is below that grid: the range is the useful output here")
    bld.val("triangle_up_beat_hz", f_up, "Hz", "EVALUATED", "estimate", "signed beat of the strongest up-ramp bin")
    bld.val("triangle_down_beat_hz", f_dn, "Hz", "EVALUATED", "estimate", "signed beat of the strongest down-ramp bin")
    bld.val("triangle_range_m", float(te.range_m), "m", "DERIVED_CONDITIONAL", "estimate", "R = -c (f_up - f_down) / (4 S); " + note)
    bld.val("triangle_doppler_hz", float(te.doppler_hz), "Hz", "DERIVED_CONDITIONAL", "estimate", "f_D = (f_up + f_down) / 2; " + note)
    bld.val("triangle_velocity_mps", float(te.velocity_mps), "m/s", "DERIVED_CONDITIONAL", "estimate", "v = -lambda f_D / 2 (> 0 receding)")


@_plot("s9_range_profile", "range", "m")
def s9_range_profile(bld: _Build, b9, results):
    """Plot 2 of scope 9: the range profile (the range FFT of the selected chirp and the incoherent mean of all chirps; SFCW: the inverse DFT across the steps), the strongest bins and the resolution cell."""
    st, o = bld.state, bld.o
    step, dout = _s9_step(bld, b9)
    rec = _s9_record(bld, results, b9, step)
    p = _s9_params(step)
    if st.generator.kind == "sfcw":
        plan = p.get("plan")
        if plan is None:
            raise _Stop("NOT_EVALUATED", "dsp.sfcw_settle_s", "the SFCW profile needs the declared plan (settle time and largest range)")
        prof = dout.results.get("profile")
        if prof is None:
            with C._no_truth():
                prof = _sf.range_profile(rec, plan, window=p.get("window", "hann"), n_fft=p.get("n_fft"))
            bld.call("dsp_sfcw.range_profile (inverse DFT across the steps, positive kernel)")
        peaks = dout.results.get("peaks")
        if peaks is None:
            with C._no_truth():
                peaks = _sf.profile_peaks(prof)
            bld.call("dsp_sfcw.profile_peaks")
        r = np.asarray(prof.range_axis_m, dtype=float)
        bld.add("SFCW range profile", r, np.abs(np.asarray(prof.profile)), "m", "V", kind="estimate", role="estimate", panel=0,
                note=f"|IDFT| across {prof.n_steps_used} steps, window {prof.window}, n_fft {prof.n_fft}")
        if peaks:
            bld.mark("profile peaks", [pk.range_m for pk in peaks], [pk.amplitude_v for pk in peaks], "m", "V", role="estimate", note="refined peaks (estimates); a ghost candidate is flagged by the engine")
        bld.vline("unambiguous range", float(prof.unambiguous_range_m), "m", note="c / (2 Delta f): a farther target reappears folded")
        bld.val("resolution_cell_m", float(prof.resolution_cell_m), "m", note="c / (2 N Delta f)")
        bld.val("bin_spacing_m", float(prof.bin_spacing_m), "m", note="the plotted grid spacing: interpolation only")
        bld.val("unambiguous_range_m", float(prof.unambiguous_range_m), "m")
        bld.val("zero_padding_improves_resolution", bool(prof.zero_padding_improves_resolution), "1", "EVALUATED", "indicator", _CELL_NOTE)
        bld.val("zero_padding_factor", float(prof.zero_padding_factor), "1")
        bld.val("mainlobe_width_3db_m", float(prof.mainlobe_width_3db_m), "m", note="width of the window main lobe: set by N Delta f and the window")
        if peaks:
            k = int(np.argmax([pk.amplitude_v for pk in peaks]))
            bld.region("resolution cell at the strongest peak", peaks[k].range_m - 0.5 * prof.resolution_cell_m, peaks[k].range_m + 0.5 * prof.resolution_cell_m, "m", kind="indicator")
        _s9_note_zero_padding(bld)
        for w in getattr(prof, "reasons_not_certified", ()) or ():
            bld.note(str(w))
        geo = _s9_geometry(bld, b9, step, rec, None)
        _s9_attach(bld, geo, ("sfcw_range_resolution_m", "sfcw_unambiguous_range_m", "sfcw_n_steps", "sfcw_step_hz", "window", "window_enbw_bins"))
        return (Panel("SFCW range profile", "amplitude (V)", "V"),)
    m, pr = _s9_chirp_objects(bld, b9, rec, step, dout)
    k = _s9_chirp_index(bld, m.n_chirps)
    rng, order = _sorted_range(pr.range_m)
    mag = np.abs(np.asarray(pr.values))
    bld.add("selected chirp", rng, mag[k][order], "m", "V", kind="estimate", role="estimate", panel=0,
            note=f"range FFT of chirp {k} (window {pr.window_name}, n_fft {pr.n_fft}): |X| / sum(w), a bin-centred tone reads its amplitude")
    bld.add("mean over chirps", rng, np.mean(mag, axis=0)[order], "m", "V", kind="estimate", role="estimate", panel=0, note="incoherent mean of |profile| over all chirps")
    kk = int(np.argmax(mag[k][order]))
    bld.mark("strongest bin (selected chirp)", [rng[kk]], [mag[k][order][kk]], "m", "V", role="estimate", note="argmax of the displayed profile (an estimate; not interpolated)")
    s8 = dout.results.get("stage8")
    if s8 is not None and s8.peaks:
        bld.mark("peaks (range-Doppler map)", [pk.range_m for pk in s8.peaks], [pk.amplitude_v for pk in s8.peaks], "m", "V", role="estimate",
                 note="the map peaks (apparent range of a moving target: R - c f_D / (2 S))")
    neg = rng < 0
    if neg.any():
        bld.region("negative range (non-physical for this sign convention)", float(rng[neg][0]), float(min(rng[neg][-1], 0.0)), "m", note="a beat of the opposite sign: not a target range")
    bld.region("resolution cell at the strongest bin", float(rng[kk] - 0.5 * pr.range_resolution_m), float(rng[kk] + 0.5 * pr.range_resolution_m), "m", note="Delta R = c / (2 |S| T_keep)")
    dr = p.get("range_m")
    if dr is not None:                                      # VAL fix sci-VAL-05: the displacement estimators read the bin at the DECLARED range; a record-only consistency check
        mean_prof = np.mean(mag, axis=0)[order]
        kmean = int(np.argmax(np.where(rng >= 0.0, mean_prof, -np.inf)))
        dist = float(dr) - float(rng[kmean])
        bld.vline("declared range (dsp.declared_range_m)", float(dr), "m", note="instrument knowledge: the displacement estimators read the bin at this range, never the simulated truth")
        bld.val("declared_range_m", float(dr), "m", "EVALUATED", "parameter", "the range of the followed bin (dsp.declared_range_m)")
        bld.val("strongest_line_range_m", float(rng[kmean]), "m", "EVALUATED", "estimate", "range of the strongest line of the mean profile over the chirps (record only, not interpolated)")
        bld.val("declared_minus_strongest_m", dist, "m", "EVALUATED", "indicator", "declared range minus the strongest line of the record; compare with the range cell")
        if abs(dist) > float(pr.range_resolution_m):
            bld.warn(f"the declared range {float(dr):.4g} m is {abs(dist):.3g} m from the strongest line of the record ({float(rng[kmean]):.4g} m), more than one range cell "
                     f"{float(pr.range_resolution_m):.3g} m: the displacement estimators follow the declared bin, so the amplitude is biased unless that bin holds the target; update dsp.declared_range_m")
    bld.val("selected_chirp", int(k), "1", kind="parameter")
    bld.val("range_resolution_m", float(pr.range_resolution_m), "m", note="the physical cell of this kept window and slope")
    bld.val("range_grid_spacing_hz", float(pr.grid_spacing_hz), "Hz")
    bld.val("n_fft", int(pr.n_fft), "1", kind="parameter")
    bld.val("zero_padding_improves_resolution", False, "1", "EVALUATED", "indicator", _CELL_NOTE)
    _s9_note_zero_padding(bld)
    for w in pr.warnings:
        bld.warn(w)
    if st.generator.kind == "triangle":
        _s9_triangle_pairing(bld, b9, rec, step, dout, pr)
    geo = _s9_geometry(bld, b9, step, rec, m)
    _s9_attach(bld, geo, ("samples_per_chirp", "range_bin_spacing_m", "zero_padding_factor", "bandwidth_effective_hz", "range_max_m", "window", "window_enbw_bins", "window_loss_db"))
    return (Panel("range profile", "amplitude (V)", "V"),)


_PANELS["s9_doppler"] = (Panel("Doppler spectrum", "V", "V"),)


@_plot("s9_doppler", "Doppler frequency", "Hz")
def s9_doppler(bld: _Build, b9, results):
    """Plot 3 of scope 9: the Doppler spectrum (chirps: slow-time spectrum of the followed range bin; CW: the spectrum of the record; SFCW: slow time = the sweeps) with the speed axis."""
    st, o = bld.state, bld.o
    step, dout = _s9_step(bld, b9)
    rec = _s9_record(bld, results, b9, step)
    p = _s9_params(step)
    kind = st.generator.kind
    win = st.dsp.window
    lam = _s9_lambda(bld, p)
    if kind == "cw":
        with C._no_truth():
            w = _dw.make_window(win, int(rec.N))
            sp = _dsp.amplitude_spectrum(rec.samples, rec.fs, w, n_fft=(o.s9_doppler_n_fft if o.s9_doppler_n_fft is not None else st.dsp.n_fft), onesided=not rec.is_iq)
            est = _st.cw_doppler(rec, win, wavelength_m=lam)
        bld.call("dsp_spectrum.amplitude_spectrum (the CW record), dsp_slowtime.cw_doppler")
        v = (-0.5 * lam) * np.asarray(sp.freq_hz) if lam else None
        bld.add("Doppler spectrum (CW record)", sp.freq_hz, sp.values, "Hz", "V", kind="estimate", role="estimate", panel=0, note=f"window {win}, n_fft {sp.n_fft}; the I/Q record keeps the sign",
                x2=v, x2_unit="m/s")
        bld.mark("estimated Doppler line", [est.f_hz], [est.amplitude_v], "Hz", "V", role="estimate", note="dsp_slowtime.cw_doppler")
        bld.val("doppler_estimate_hz", float(est.f_hz), "Hz", "EVALUATED", "estimate")
        bld.val("doppler_resolution_hz", float(sp.resolution_hz), "Hz", note="1 / T_obs")
        bld.val("grid_spacing_hz", float(sp.grid_spacing_hz), "Hz", note="interpolation only")
        t_for_truth = np.asarray(rec.t_s)
    elif kind == "sfcw":
        sd = dout.results.get("sfcw_displacement")
        if sd is None:
            raise _Stop("NOT_EVALUATED", "dsp.route", "the SFCW Doppler spectrum comes from the slow-time series of the followed profile bin (route sfcw_displacement)")
        z = np.asarray(sd.z_bin_v)
        fsw = 1.0 / float(sd.sweep_interval_s)
        with C._no_truth():
            w = _dw.make_window(win, z.size)
            sp = _dsp.amplitude_spectrum(z, fsw, w, n_fft=o.s9_doppler_n_fft, onesided=False)
        bld.call("dsp_spectrum.amplitude_spectrum on the slow-time series of the SFCW profile bin (one sample per sweep)")
        lam_s = float(sd.wavelength_m)
        bld.add("Doppler spectrum (SFCW sweeps)", sp.freq_hz, sp.values, "Hz", "V", kind="estimate", role="estimate", panel=0, note=f"slow time = one sample per sweep ({sd.sweep_interval_s:.6g} s)",
                x2=-0.5 * lam_s * np.asarray(sp.freq_hz), x2_unit="m/s")
        bld.val("doppler_resolution_hz", float(sp.resolution_hz), "Hz", note="1 / (M T_sweep)")
        bld.val("doppler_unambiguous_hz", 0.5 * fsw, "Hz", note="1 / (2 T_sweep)")
        t_for_truth = np.asarray(sd.t_s)
    else:
        m, pr = _s9_chirp_objects(bld, b9, rec, step, dout)
        kb = _s9_bin(bld, pr, dout)
        nfft = o.s9_doppler_n_fft if o.s9_doppler_n_fft is not None else p.get("n_fft_doppler")
        with C._no_truth():
            series = _st.slow_time_series(pr, bin_index=kb, beat_sign=p.get("beat_sign"))
            ds = _st.doppler_spectrum(series, window=win, n_fft=nfft, wavelength_m=lam)
            est = _st.estimate_doppler(series, win, wavelength_m=lam)
        bld.call("dsp_slowtime.slow_time_series / doppler_spectrum / estimate_doppler (the followed range bin)")
        bld.add("Doppler spectrum (selected range bin)", ds.freq_hz, ds.amplitude, "Hz", "V", kind="estimate", role="estimate", panel=0,
                note=f"slow-time spectrum of bin {kb} (range {float(pr.range_m[kb]):.6g} m): window {ds.window_name}, n_fft {ds.n_fft}, {ds.n_chirps} chirps",
                x2=None if ds.velocity_mps is None else np.asarray(ds.velocity_mps, dtype=float), x2_unit="m/s" if ds.velocity_mps is not None else "")
        bld.mark("estimated Doppler line", [est.f_hz], [est.amplitude_v], "Hz", "V", role="estimate", note="dsp_slowtime.estimate_doppler (interpolated peak)")
        bld.vline("slow-time Nyquist", float(ds.nyquist_hz), "Hz", note="1 / (2 T_rep): a faster Doppler wraps into the interval")
        bld.vline("-slow-time Nyquist", -float(ds.nyquist_hz), "Hz")
        bld.val("selected_bin", int(kb), "1", kind="parameter")
        bld.val("selected_bin_range_m", float(pr.range_m[kb]), "m", "EVALUATED", "estimate", "the apparent range of the followed bin")
        bld.val("doppler_estimate_hz", float(est.f_hz), "Hz", "EVALUATED", "estimate")
        if est.velocity_mps is not None:
            bld.val("velocity_estimate_mps", float(est.velocity_mps), "m/s", "EVALUATED", "estimate", "v = -lambda f_D / 2 (> 0 receding)")
        bld.val("doppler_resolution_hz", float(ds.resolution_hz), "Hz", note="1 / (M T_rep): the cell; zero padding changes only the grid")
        bld.val("grid_spacing_hz", float(ds.grid_spacing_hz), "Hz", note="interpolation only")
        bld.val("n_chirps", int(ds.n_chirps), "1")
        if ds.v_max_mps is not None:
            bld.val("velocity_unambiguous_mps", float(ds.v_max_mps), "m/s")
        rb = float(pr.range_m[kb])
        if lam is not None and rb >= 0.0 and "slope_hz_per_s" in p:
            # the slow-time phase of a window-centred range bin follows lambda_eff = c / (f_c - S tau) (dsp_motion.effective_wavelength_fmcw), NOT the nominal lambda of the window centre
            lam_eff = float(_dm.effective_wavelength_fmcw(float(st.propagation.c_mps) / lam, float(p["slope_hz_per_s"]), rb, c_mps=st.propagation.c_mps))
            bld.val("wavelength_effective_m", lam_eff, "m", "DERIVED_CONDITIONAL", "deterministic_value",
                    "c / (f_c - S tau) at the apparent range of the followed bin: conditional on a point target at that range; the speed axis of the plot uses the DECLARED nominal wavelength")
            if est.f_hz is not None:
                bld.val("velocity_estimate_effective_mps", float(-0.5 * lam_eff * est.f_hz), "m/s", "DERIVED_CONDITIONAL", "estimate", "v = -lambda_eff f_D / 2 (> 0 receding), with the effective wavelength of the bin")
        for w_ in ds.warnings:
            bld.warn(w_)
        t_for_truth = np.asarray(m.t_first_sample_s)
    # the truth, AFTER the estimates (separate series, never an estimator input)
    gt = _truth_after(bld, t_for_truth)
    if gt is not None:
        for tid, row in zip(_target_ids(bld), np.atleast_2d(gt.doppler_hz)):
            f_t = float(np.mean(row))
            bld.vline(f"mean simulated Doppler {tid}", f_t, "Hz", role="truth", panel=0, note="TRUTH: mean of the exact E3a Doppler over the record (an oscillating target has a time-varying Doppler with zero mean)")
    geo = _s9_geometry(bld, b9, step, rec, None)
    _s9_attach(bld, geo, ("observation_time_s", "record_bin_spacing_hz", "doppler_resolution_hz", "velocity_resolution_mps", "velocity_unambiguous_mps", "doppler_unambiguous_hz",
                          "wavelength_m", "window", "window_enbw_bins"))
    _s9_note_zero_padding(bld)
    return (Panel("Doppler spectrum", "amplitude (V)", "V"),)


_PANELS["s9_rd_map"] = (Panel("range-Doppler map", "range (m)", "m"),)


@_plot("s9_rd_map", "Doppler frequency", "Hz")
def s9_rd_map(bld: _Build, b9, results):
    """Plot 4 of scope 9: the range-Doppler map of the repeated chirps (stage8.process), its peaks and, apart, the simulated true position and the predicted apparent position."""
    step, dout = _s9_step(bld, b9)
    s8 = dout.results.get("stage8")
    if s8 is None:
        raise _Stop("NOT_APPLICABLE", "dsp.route", "the range-Doppler map needs the route range_doppler")
    rd = s8.rdmap
    phys = np.flatnonzero(np.asarray(rd.range_physical))
    order = phys[np.argsort(np.asarray(rd.range_m)[phys])]
    z = np.abs(np.asarray(rd.values)).T[order, :]                      # the engine map is (Doppler, range): the rows of the plot are the physical range bins
    mask = ~np.asarray(rd.valid).T[order, :]
    bld.image("range-Doppler map", z, np.asarray(rd.doppler_hz), np.asarray(rd.range_m)[order], "Hz", "m", "V", "amplitude |X| (V), window gains compensated", kind="estimate", role="estimate",
              mask=mask, note="rows: apparent range (physical rows only), columns: Doppler frequency; masked cells carry no physical meaning")
    bld.call("stage8.process -> dsp_rdmap.range_doppler_map (the route range_doppler on the digitalized record)")
    if s8.peaks:
        bld.mark("map peaks", [pk.doppler_hz for pk in s8.peaks], [pk.range_m for pk in s8.peaks], "Hz", "m", role="estimate", note="dsp_rdmap.find_peaks (apparent range, Doppler)")
        for k, pk in enumerate(s8.peaks):
            bld.val(f"peak{k}_range_m", float(pk.range_m), "m", "EVALUATED", "estimate", "apparent range")
            bld.val(f"peak{k}_velocity_mps", float(pk.velocity_mps), "m/s", "EVALUATED", "estimate", "v = -lambda f_D / 2 (> 0 receding)")
            bld.val(f"peak{k}_amplitude_v", float(pk.amplitude_v), "V", "EVALUATED", "estimate")
    amax = float(np.max(z)) if z.size else 0.0
    dr = float(bld.o.s9_map_dynamic_range_db)
    if amax > 0.0:
        bld.val("color_range_db", (20.0 * math.log10(amax) - dr, 20.0 * math.log10(amax)), "dB re 1 V", "EVALUATED", "indicator", f"the display dynamic range ({dr:g} dB below the strongest cell)")
    for nm in ("range_resolution_m", "velocity_resolution_mps", "doppler_resolution_hz", "range_grid_spacing_m", "velocity_grid_spacing_mps", "n_chirps", "n_fast", "n_fft_range", "n_fft_doppler"):
        if hasattr(rd, nm):
            bld.val(nm, getattr(rd, nm), C.suffix_unit(nm) if nm not in ("n_chirps", "n_fast", "n_fft_range", "n_fft_doppler") else "1")
    bld.val("doppler_ambiguity_interval_mps", float(rd.ambiguity.ambiguity_interval_mps), "m/s", note="speeds this far apart alias onto each other")
    if rd.dynamic_range.indicator_db is not None:
        bld.val("dynamic_range_indicator_db", float(rd.dynamic_range.indicator_db), "dB", "MODEL", "model_prediction", rd.dynamic_range.note)
    bld.val("zero_padding_improves_resolution", False, "1", "EVALUATED", "indicator", _CELL_NOTE)
    _s9_note_zero_padding(bld)
    for w in s8.warnings:
        bld.warn(w)
    # truth and theory AFTER the estimates
    t = np.asarray(s8.matrix.t_first_sample_s)
    gt = _truth_after(bld, t)
    if gt is not None:
        S = float(rd.slope_hz_per_s)
        lam = _s9_lambda(bld, _s9_params(step))
        for tid, pos, fd, vel in zip(_target_ids(bld), np.atleast_2d(gt.position_m), np.atleast_2d(gt.doppler_hz), np.atleast_2d(gt.radial_velocity_mps)):
            r_m = float(np.mean(pos))
            if lam is not None:
                # the Doppler coordinate of the markers is on the SAME basis as the map axis and the velocity cells: first order -2 v / lambda at the wavelength the route declares (the
                # carrier of the kept-window centre), NOT the exact Doppler at the sweep start f0 (it differs from the map's by f_c / f0: 12 % in the lab-class scene; sci-A1c-F4)
                f_m = float(_dr.doppler_from_velocity(float(np.mean(vel)), lam))
                basis = f"mean radial velocity over the record, Doppler -2 v / lambda at the route's declared wavelength {lam:.6g} m (carrier of the kept-window centre), the basis of the map axis"
            else:
                f_m = float(np.mean(fd))
                basis = "mean exact Doppler at the sweep start frequency f0 (the route declares no wavelength: NOT the basis of the map axis)"
            bld.mark(f"simulated true position {tid}", [f_m], [r_m], "Hz", "m", role="truth", note=f"TRUTH: mean range; {basis}")
            app = float(_dr.apparent_range_sawtooth(r_m, f_m, S, float(rd.c_mps)))
            bld.mark(f"predicted apparent position {tid}", [f_m], [app], "Hz", "m", role="theory", note="THEORY: R - c f_D / (2 S), the range-Doppler coupling of a single sawtooth ramp")
    return (Panel("range-Doppler map", "apparent range (m)", "m"),)


_PANELS["s9_range_time"] = (Panel("range-time map", "range (m)", "m"),)


@_plot("s9_range_time", "time", "s")
def s9_range_time(bld: _Build, b9, results):
    """Plot 5 of scope 9: the range profile of every chirp stacked along slow time (dsp_tf.range_time_map) with the refined peak track on top."""
    step, dout = _s9_step(bld, b9)
    rt = dout.results.get("range_time_map")
    if rt is None:
        raise _Stop("NOT_APPLICABLE", "dsp.route", "the range-time map needs the route range_time")
    sel = np.flatnonzero(np.asarray(rt.range_valid))
    order = sel[np.argsort(np.asarray(rt.range_m)[sel])]
    z = np.abs(np.asarray(rt.values))[:, order].T
    bld.image("range-time map", z, np.asarray(rt.time_s), np.asarray(rt.range_m)[order], "s", "m", "V", "amplitude |X| (V), window gain compensated", kind="estimate", role="estimate",
              note="columns: slow time (centre of the kept window of each chirp), rows: range; only the physical range bins are shown")
    bld.call("dsp_tf.range_time_map (the route range_time on the digitalized record)")
    trk = dout.results.get("range_peak_track")
    if trk is not None:
        ok = np.array([s == "EVALUATED" for s in trk.status])
        bld.add("estimated peak track", trk.time_s, np.where(ok, trk.range_m, np.nan), "s", "m", kind="estimate", role="estimate", style="markers", note="dsp_tf.range_peak_track: the refined strongest peak of each chirp")
        bld.call("dsp_tf.range_peak_track")
    bld.val("range_resolution_m", float(rt.range_resolution_m), "m", note="the physical cell (c / (2 |S| T_keep)); the refined track is finer than the cell only by interpolation, with a bias")
    bld.val("n_chirps", int(rt.n_chirps), "1")
    bld.val("n_range_bins", int(sel.size), "1")
    bld.val("t_rep_s", float(rt.t_rep_s), "s")
    bld.val("zero_padding_improves_resolution", False, "1", "EVALUATED", "indicator", _CELL_NOTE)
    _s9_note_zero_padding(bld)
    for w in rt.warnings:
        bld.warn(w)
    gt = _truth_after(bld, np.asarray(rt.time_s))
    if gt is not None:
        for tid, pos in zip(_target_ids(bld), np.atleast_2d(gt.position_m)):
            bld.add(f"simulated range {tid}", rt.time_s, pos, "s", "m", role="truth", kind="ground_truth", style="line", note="TRUTH: R(t) of the scene definition, drawn after the estimate")
    return (Panel("range-time map", "range (m)", "m"),)


_PANELS["s9_position"] = (Panel("position", "m", "m"),)


@_plot("s9_position", "time", "s")
def s9_position(bld: _Build, b9, results):
    """Plot 6 of scope 9: the position (range) the radar reports over time (the refined peak of the range-time map) next to the simulated range R(t)."""
    step, dout = _s9_step(bld, b9)
    trk = dout.results.get("range_peak_track")
    if trk is None:
        raise _Stop("NOT_APPLICABLE", "dsp.route", "the position track needs the route range_time")
    ok = np.array([s == "EVALUATED" for s in trk.status])
    est = np.where(ok, np.asarray(trk.range_m, dtype=float), np.nan)
    bld.add("estimated position (refined peak)", trk.time_s, est, "s", "m", kind="estimate", role="estimate", style="markers", note="dsp_tf.range_peak_track on the digitalized record")
    bld.call("dsp_tf.range_peak_track")
    bld.val("range_resolution_m", float(trk.resolution_m), "m", note="the track is quantized by the cell and refined by interpolation (a bias)")
    gt = _truth_after(bld, np.asarray(trk.time_s))
    if gt is not None:
        rows = np.atleast_2d(gt.position_m)
        errs = []
        for tid, pos in zip(_target_ids(bld), rows):
            bld.add(f"simulated range {tid}", trk.time_s, pos, "s", "m", role="truth", kind="ground_truth", note="TRUTH: R(t); drawn next to the estimate, never an estimator input")
            fin = np.isfinite(est)
            errs.append(float(np.sqrt(np.mean((est[fin] - pos[fin]) ** 2))) if fin.any() else math.nan)
        bld.val("position_rms_error_m", tuple(errs), "m", "EVALUATED", "indicator", "EVALUATION ONLY (after the estimate): rms of estimate - R(t) against each simulated target; includes the interpolation bias and the range-Doppler coupling")
        S = float(dout.results["range_time_map"].slope_hz_per_s) if "range_time_map" in dout.results else None
        if S:
            biases = [float(_dr.range_doppler_coupling_bias(float(np.mean(fd)), S, bld.state.propagation.c_mps)) for fd in np.atleast_2d(gt.doppler_hz)]
            bld.val("coupling_bias_m", tuple(biases), "m", "MODEL", "model_prediction", "-c f_D / (2 S) of the mean exact Doppler of each target: the apparent-range shift of a moving target on one ramp")
    return (Panel("position (range)", "range (m)", "m"),)


def _s9_disp_result(dout):
    res = dout.results
    if "displacement" in res:
        return res["displacement"]
    if "sfcw_displacement" in res:
        return res["sfcw_displacement"].displacement
    return None


_PANELS["s9_displacement"] = (Panel("displacement", "m", "m"), Panel("estimate minus simulated", "m", "m"))


@_plot("s9_displacement", "time", "s")
def s9_displacement(bld: _Build, b9, results):
    """Plot 7 of scope 9: the displacement recovered from the unwrapped phase next to the simulated displacement (mean removed) and their difference (evaluation only)."""
    step, dout = _s9_step(bld, b9)
    disp = _s9_disp_result(dout)
    if disp is None:
        raise _Stop("NOT_APPLICABLE", "dsp.route", "the displacement needs one of the routes cw_displacement, fmcw_displacement, sfcw_displacement")
    t = np.asarray(disp.t_s)
    bld.add("estimated displacement", t, disp.displacement_m, "s", "m", kind="estimate", role="estimate", panel=0,
            note=f"x = -lambda_eff (phi - phi_ref) / (4 pi) from the unwrapped phase ({disp.route}); the reference is the mean of the recovered series")
    bld.call(f"dsp_motion / dsp_sfcw_motion displacement estimator ({disp.route}) on the digitalized record")
    for nm, o_ in b9.objects["dsp"].items():
        if nm != step.name:
            dd = _s9_disp_result(o_)
            if dd is not None:
                bld.add(f"estimated displacement ({nm})", dd.t_s, dd.displacement_m, "s", "m", kind="estimate", role="estimate", panel=0, note="companion ramp of the triangle")
    for nm, v, unit in (("max_step_rad", disp.max_step_rad, "rad"), ("step_margin_rad", disp.step_margin_rad, "rad"), ("speed_limit_mps", disp.speed_limit_mps, "m/s"),
                        ("peak_speed_estimate_mps", disp.peak_speed_estimate_mps, "m/s"), ("wavelength_m", disp.wavelength_m, "m"), ("absolute_ambiguity_m", disp.absolute_ambiguity_m, "m"),
                        ("step_limit_displacement_m", disp.step_limit_displacement_m, "m")):
        bld.val(nm, float(v), unit, "EVALUATED", "estimate")
    bld.val("unwrap_condition", str(disp.ambiguity_status), "1", "EVALUATED", "indicator", "the data cannot prove the unwrap was right: a true step above pi per sample looks like a smaller one")
    bld.val("dc_mode", str(disp.dc_mode), "1", "EVALUATED", "parameter", "the static-component hypothesis")
    bld.val("noise_status", str(disp.noise_status), "1", "NOT_EVALUATED" if str(disp.noise_status).startswith("NOT_EVALUATED") else "EVALUATED", "indicator", str(disp.noise_reason))
    for w in disp.warnings:
        bld.warn(w)
    # the truth AFTER the estimates, at the reception instants of the estimate
    gt = _truth_after(bld, t)
    if gt is not None:
        rows = np.atleast_2d(gt.displacement_m)
        errs, best = [], None
        for tid, row in zip(_target_ids(bld), rows):
            tr0 = row - float(np.mean(row))
            bld.add(f"simulated displacement {tid} (mean removed)", t, tr0, "s", "m", role="truth", kind="ground_truth", panel=0, note="TRUTH at the reception instants, drawn after the estimate")
            cmp_ = _dm.compare_displacement(disp, row)
            errs.append((tid, float(cmp_.rms_m), float(cmp_.max_abs_m), cmp_))
        if errs:
            kbest = int(np.argmin([e[1] for e in errs]))
            bld.add(f"estimate minus simulated {errs[kbest][0]}", t, errs[kbest][3].error_m, "s", "m", role="reference", kind="indicator", panel=1,
                    note="EVALUATION ONLY: x_hat - (truth - mean truth) for the best-matching simulated target (dsp_motion.compare_displacement)")
            bld.call("dsp_motion.compare_displacement (evaluation only, after the estimate)")
            bld.val("error_rms_m", tuple(e[1] for e in errs), "m", "EVALUATED", "indicator", f"EVALUATION ONLY: rms of x_hat - truth per target {tuple(e[0] for e in errs)}; includes the echo delay R/c and the window time correction")
            bld.val("error_max_abs_m", tuple(e[2] for e in errs), "m", "EVALUATED", "indicator", "EVALUATION ONLY: maximum |x_hat - truth| per target")
            bld.val("best_matching_target", errs[kbest][0], "1", "EVALUATED", "indicator", "the simulated target with the smallest rms difference (evaluation only)")
    geo = _s9_geometry(bld, b9, step, _s9_record(bld, results, b9, step), None)
    _s9_attach(bld, geo, ("observation_time_s", "window"))                                  # wavelength_m is the ESTIMATOR's lambda_eff (above), not the declared nominal one
    return (Panel("displacement", "displacement (m)", "m"), Panel("estimate minus simulated", "difference (m)", "m"))


_PANELS["s9_spectrogram"] = (Panel("spectrogram", "Hz", "Hz"),)


@_plot("s9_spectrogram", "time", "s")
def s9_spectrogram(bld: _Build, b9, results):
    """Plot 8 of scope 9: the short-time spectrum of the digitalized record with the estimated ridge; the theoretical frequency of the scene is drawn after the estimate."""
    st, o = bld.state, bld.o
    step, dout = _s9_step(bld, b9)
    rec = _s9_record(bld, results, b9, step)
    p = _s9_params(step)
    ridge = dout.results.get("ridge")
    if ridge is None:
        raise _Stop("NOT_APPLICABLE", "dsp.route", "the spectrogram needs the route stft_ridge")
    with C._no_truth():
        S = C.stft_view(rec, int(p["segment_length"]), int(p["hop"]), p.get("window", "hann"), p.get("n_fft"))
    bld.call("lab_chain.stft_view -> dsp_tf.stft on the digitalized record")
    bld.image("STFT amplitude of the record", np.asarray(S.values).T, np.asarray(S.time_s), np.asarray(S.freq_hz), "s", "Hz", "V", "STFT amplitude (V)", role="estimate", kind="estimate",
              note=f"segment {S.segment_length}, hop {S.hop}, window {S.window_name}, n_fft {S.n_fft}: the colour is the windowed amplitude")
    ok = np.array([s == "EVALUATED" for s in ridge.status])
    bld.add("estimated ridge", ridge.time_s, np.where(ok, ridge.freq_hz, np.nan), "s", "Hz", kind="estimate", role="estimate", style="markers", note="dsp_tf.track_ridge (the route stft_ridge)")
    bld.call("dsp_tf.track_ridge (the route stft_ridge)")
    bld.val("stft_resolution_hz", float(S.resolution_hz), "Hz", note="the frequency cell of one segment: zero padding and overlap change the grid, not the cell")
    bld.val("stft_grid_spacing_hz", float(S.grid_spacing_hz), "Hz")
    bld.val("stft_segment_s", float(S.segment_s), "s")
    bld.val("stft_hop_s", float(S.hop_s), "s")
    bld.val("stft_max_quasi_stationarity", float(np.nanmax(ridge.quasi_stationarity)) if ridge.quasi_stationarity.size else math.nan, "1", "MODEL", "model_prediction",
            f"q = |df/dt| T_seg^2 (limit {ridge.max_quasi_stationarity:g})")
    for w in S.warnings:
        bld.warn(w)
    gt = _truth_after(bld, np.asarray(rec.t_s))
    if gt is not None:
        kind = st.generator.kind
        t = np.asarray(rec.t_s)
        if kind == "cw":
            for tid, fd in zip(_target_ids(bld), np.atleast_2d(gt.doppler_hz)):
                bld.add(f"theory Doppler {tid}", t, fd, "s", "Hz", role="theory", kind="ground_truth", note="THEORY: the exact E3a Doppler of the scene; drawn after the estimate")
        elif kind in CHIRPS:
            lam = _s9_lambda(bld, p)
            S_hz = float(p.get("chirp_rate_hz_per_s", st.generator.slope_hz_per_s))
            lam_b = lam if lam is not None else float(_dr.wavelength(st.generator.f0_hz, st.propagation.c_mps))
            for tid, pos, vel in zip(_target_ids(bld), np.atleast_2d(gt.position_m), np.atleast_2d(gt.radial_velocity_mps)):
                fb = _dr.beat_frequency(pos, vel, S_hz, lam_b, st.propagation.c_mps)
                bld.add(f"theory beat {tid}", t, fb, "s", "Hz", role="theory", kind="ground_truth",
                        note="THEORY: f_b = -2 S R / c + f_D (first order, project convention) of the simulated range and speed; drawn after the estimate")
        else:
            bld.note("no theoretical line is drawn for the SFCW waveform: its record holds one settled sample per dwell, not a beat")
    return (Panel("spectrogram", "frequency (Hz)", "Hz"),)


_PANELS["s9_motion_spectrum"] = (Panel("motion spectrum", "m", "m"),)


@_plot("s9_motion_spectrum", "frequency", "Hz")
def s9_motion_spectrum(bld: _Build, b9, results):
    """Plot 9 of scope 9: the spectrum of the estimated displacement (or the Bessel sideband lines of the CW route), the fitted oscillation and, apart, the simulated f_m and x_r."""
    st = bld.state
    step, dout = _s9_step(bld, b9)
    res = dout.results
    fit_f = fit_a = None
    if step.route == "cw_sidebands":
        sb = res.get("sidebands")
        if sb is None:
            raise _Stop("NOT_EVALUATED", "dsp.route", "the sideband route returned no fit")
        orders = np.asarray(sb.orders, dtype=float)
        f0 = float(sb.f_hz)
        bld.add("sideband lines |J_k| (V)", orders * f0, sb.line_magnitude_v, "Hz", "V", kind="estimate", role="estimate", style="stem", panel=0,
                note=f"line magnitudes at k f_m (k = {int(orders.min())} ... {int(orders.max())}) from the CW record (dsp_motion.sideband_fit); f_m = {f0:.6g} Hz")
        bld.call("dsp_motion.sideband_fit (Bessel lines of the CW record)")
        bld.val("sideband_f_hz", f0, "Hz", "EVALUATED", "estimate", "the MECHANICAL frequency f_m of the fit (not a Doppler frequency)")
        # VAL2 fix sci-VAL2-03: the constant-echo-amplitude hypothesis (and its bias scale) and the ADC-step advisory travel with the number
        review = C.sideband_review(sb, st, C._bracket(st.dsp))
        cond = [(c, t) for c, t in review if c != "constant_amplitude"]
        bld.val("sideband_x_r_m", float(sb.x_r_m), "m", "DERIVED_CONDITIONAL" if cond else "EVALUATED", "estimate",
                "displacement amplitude from beta = 4 pi x_r / lambda; assumes a constant echo amplitude (the 1/R^2 modulation biases it by about lambda / (2 pi R) |cot psi0|)"
                + "".join("; " + t for _, t in cond))
        for _, t in review:
            bld.warn(t)
        bld.val("sideband_beta_rad", float(sb.beta_rad), "rad", "EVALUATED", "estimate")
        bld.val("sideband_status", str(sb.status), "1", "EVALUATED", "indicator", "; ".join(str(r) for r in sb.reasons) if sb.reasons else "")
        bld.val("sideband_ambiguity_status", str(sb.ambiguity_status), "1", "EVALUATED", "indicator")
        fit_f, fit_a = f0, float(sb.x_r_m)
        panel_y = ("sideband lines", "line magnitude (V)", "V")
        for w in sb.warnings:
            bld.warn(w)
    else:
        disp = _s9_disp_result(dout)
        if disp is None:
            raise _Stop("NOT_APPLICABLE", "dsp.route", "the motion spectrum needs a displacement route or cw_sidebands")
        spec = res.get("spectrum")
        if spec is None and "oscillation" in res:
            spec = res["oscillation"].spectrum
        if spec is None:
            with C._no_truth():
                spec = _dm.motion_spectrum(disp, window=st.dsp.window, n_fft=st.dsp.n_fft)
            bld.call("dsp_motion.motion_spectrum (the spectrum of the estimated displacement)")
        else:
            bld.call("dsp_motion.motion_spectrum (the route's own spectrum)")
        bld.add("spectrum of the estimated displacement", spec.freq_hz, spec.amplitude_m, "Hz", "m", kind="estimate", role="estimate", panel=0,
                note=f"window {spec.window_name}, n_fft {spec.n_fft}, cell 1/T_obs = {spec.resolution_hz:.6g} Hz; the peak is read by interpolation (zero padding does not narrow the cell)")
        bld.mark("spectral peak", [spec.peak_hz], [spec.peak_amplitude_m], "Hz", "m", role="estimate", note="dsp_motion.motion_spectrum: interpolated peak (with its bias bound)")
        bld.val("spectrum_peak_hz", float(spec.peak_hz), "Hz", "EVALUATED", "estimate")
        bld.val("spectrum_peak_amplitude_m", float(spec.peak_amplitude_m), "m", "EVALUATED", "estimate")
        bld.val("frequency_resolution_hz", float(spec.resolution_hz), "Hz", note="1 / T_obs")
        bld.val("grid_spacing_hz", float(spec.grid_spacing_hz), "Hz", note="interpolation only")
        bld.val("zero_padding_statement", str(spec.zero_padding_statement), "1", "EVALUATED", "indicator")
        bld.val("peak_bias_bound_hz", float(spec.peak_bias_bound_hz), "Hz", "DERIVED_CONDITIONAL", "bound", "interpolation + leakage bias bound of the peak (DERIVED, never certified)")
        harm = [h for h in (spec.harmonics or ()) if getattr(h, "status", "") == "EVALUATED"]
        if harm:
            bld.mark("harmonics", [h.frequency_hz for h in harm], [h.amplitude_m for h in harm], "Hz", "m", role="estimate", note="dsp_motion harmonic lines (orders > 1)")
        fit = res.get("fit")
        if fit is None and "oscillation" in res:
            fit = res["oscillation"].fit
        if fit is not None:
            bld.mark("fitted oscillation", [fit.f_hz], [fit.amplitude_m], "Hz", "m", role="estimate", note="dsp_motion.fit_oscillation: x_r sin(2 pi f_m t + phi) + offset inside the declared bracket")
            # VAL2 fix sci-VAL2-04 / ui-VALF-01: the fit is searched inside the DECLARED bracket; a bracket that misses the oscillation gives a good-looking fit of the wrong line. The record-side
            # cross-check (the fit, the motion spectrum of the same record, the bracket: never the truth) turns such a fit DERIVED_CONDITIONAL and warns.
            found = C.fit_consistency(float(fit.f_hz), C._bracket(st.dsp), float(spec.peak_hz), float(spec.resolution_hz))
            fst = "DERIVED_CONDITIONAL" if found else "EVALUATED"
            fnote = "; ".join(t for _, t in found)
            bld.val("fit_f_hz", float(fit.f_hz), "Hz", fst, "estimate", fnote or "oscillation frequency (the MECHANICAL frequency)")
            bld.val("fit_amplitude_m", float(fit.amplitude_m), "m", fst, "estimate", fnote or "estimated displacement amplitude x_r")
            bld.val("fit_periods", float(fit.periods), "1", "EVALUATED", "estimate", "periods of the oscillation inside the record (>= 3 needed, >= 5 recommended)")
            bld.val("fit_status", str(fit.status), "1", fst, "indicator", fnote)
            bld.val("fit_consistency", "CONSISTENT" if not found else "FLAGGED: " + ", ".join(c for c, _ in found), "1", fst, "indicator",
                    fnote or "the fit agrees with the declared bracket and with the motion-spectrum peak of the same record")
            for _, w in found:
                bld.warn(w)
            fit_f, fit_a = float(fit.f_hz), float(fit.amplitude_m)
        else:
            bld.reason("NOT_EVALUATED", "dsp.f_bracket_lo_hz", "no oscillation fit: declare the frequency bracket (dsp.f_bracket_lo_hz / f_bracket_hi_hz) of the fit", "lab_compute_c")
        for w in spec.warnings:
            bld.warn(w)
        panel_y = ("motion spectrum", "displacement amplitude (m)", "m")
    # the simulated parameters, AFTER the estimates (separate marks, never an estimator input)
    for t in st.targets.enabled:
        if t.motion == "oscillating":
            bld.vline(f"simulated f_m {t.id}", t.osc_frequency_hz, "Hz", role="truth", panel=0, note="TRUTH: the simulated mechanical frequency (parameter of the scene), drawn after the estimate")
            if step.route != "cw_sidebands":
                bld.mark(f"simulated (f_m, x_r) {t.id}", [t.osc_frequency_hz], [t.osc_amplitude_m], "Hz", "m", role="truth", note="TRUTH: simulated f_m and x_r")
            if fit_f is not None:
                bld.val(f"frequency_error_hz {t.id}", fit_f - float(t.osc_frequency_hz), "Hz", "EVALUATED", "indicator", "EVALUATION ONLY: estimated f_m - simulated f_m")
            if fit_a is not None:
                bld.val(f"amplitude_error_m {t.id}", fit_a - float(t.osc_amplitude_m), "m", "EVALUATED", "indicator", "EVALUATION ONLY: estimated x_r - simulated x_r")
    return (Panel(*panel_y),)


_PANELS["s9_cfar"] = (Panel("range-Doppler power", "range (m)", "m"),)


@_plot("s9_cfar", "Doppler frequency", "Hz")
def s9_cfar(bld: _Build, b9, results):
    """Plot 10 of scope 9 (declared cost class 'run'): CA-CFAR on the range-Doppler map (dsp_detect.ca_cfar_map): the cell power, the adaptive threshold, the detections and a range cut."""
    o = bld.o
    step, dout = _s9_step(bld, b9)
    s8 = dout.results.get("stage8")
    if s8 is None:
        raise _Stop("NOT_APPLICABLE", "dsp.route", "CA-CFAR on the map needs the route range_doppler")
    rd = s8.rdmap
    det = C.cfar_view(b9, step.name, o.s9_cfar_n_train, o.s9_cfar_n_guard, float(o.s9_cfar_pfa), o.s9_cfar_edge, o.s9_cfar_sum_rtol)
    bld.call("lab_chain.cfar_view -> dsp_detect.ca_cfar_map (CA-CFAR on the range-Doppler power)")
    cf = det.cfar
    phys = np.flatnonzero(np.asarray(rd.range_physical))
    order = phys[np.argsort(np.asarray(rd.range_m)[phys])]
    power = (np.abs(np.asarray(rd.values)) ** 2).T                      # (range, Doppler): the engine map is (Doppler, range)
    thr = np.asarray(cf.threshold, dtype=float).T
    ev = np.asarray(cf.evaluated, dtype=bool).T
    valid = np.asarray(rd.valid).T
    detections = np.asarray(det.detections).T
    mask = ~(valid & ev)[order, :]
    x, y = np.asarray(rd.doppler_hz), np.asarray(rd.range_m)[order]
    bld.image("cell power", power[order, :], x, y, "Hz", "m", "V^2", "cell power |X|^2 (V^2)", role="estimate", kind="estimate", mask=np.zeros_like(mask),
              note="power of the range-Doppler map (the quantity CA-CFAR thresholds)")
    bld.image("CA-CFAR threshold", np.where(ev, thr, np.nan)[order, :], x, y, "Hz", "m", "V^2", "threshold alpha x mean(training cells) (V^2)", role="model", kind="model_prediction", mask=mask,
              note="NaN where the cell was not evaluated (edges, invalid cells)")
    det_idx = np.argwhere(detections[order, :])
    if det_idx.size:
        sel = det_idx[:5000]
        bld.mark("detected cells", x[sel[:, 1]], y[sel[:, 0]], "Hz", "m", role="estimate", note=f"{len(det_idx)} cell(s) above the threshold")
    phys_t = [t for t in det.targets if t.range_physical]
    if phys_t:
        bld.mark("detected targets (clusters)", [t.doppler_hz for t in phys_t], [t.range_m for t in phys_t], "Hz", "m", role="estimate", note="one entry per cluster of detected cells (physical range only)")
    if len(phys_t) < len(det.targets):
        bld.note(f"{len(det.targets) - len(phys_t)} detected cluster(s) lie at a NON-physical (negative) range: not a target, not drawn as one")
    # the one-dimensional cut at one Doppler column
    col = int(o.s9_cfar_doppler_index) if o.s9_cfar_doppler_index is not None else int(np.unravel_index(int(np.nanargmax(np.where(valid, power, -np.inf)[order, :])), power[order, :].shape)[1])
    if not 0 <= col < x.size:
        raise _Stop("NOT_EVALUATED", "options.s9_cfar_doppler_index", f"the Doppler column must be in 0 ... {x.size - 1}")
    child = _s9_cfar_cut(bld, power, thr, ev, order, y, x, col, detections)
    bld._children = (child,)
    n_cells = int(np.max(np.asarray(cf.n_train_nominal)))
    bld.val("training_cells", n_cells, "1", note="training cells per cell under test (the nominal count of the engine)")
    bld.val("pfa_design", float(det.pfa), "1", kind="parameter")
    bld.val("threshold_factor_alpha", float(_cf.ca_cfar_alpha(n_cells, float(det.pfa))), "1", "EVALUATED", "deterministic_value", "alpha = N (P_fa^(-1/N) - 1): exact for independent exponential noise cells")
    bld.val("threshold_excess_db", float(_cf.threshold_excess_db(n_cells, float(det.pfa))), "dB", "EVALUATED", "deterministic_value", "price of estimating the noise level from N cells, over the known-noise factor -ln P_fa")
    bld.val("n_detected_cells", int(np.count_nonzero(np.asarray(det.detections))), "1", "EVALUATED", "estimate")
    bld.val("n_detected_targets", int(len(det.targets)), "1", "EVALUATED", "estimate", "clusters reported by dsp_detect.ca_cfar_map (some may be at a non-physical range)")
    bld.val("n_detected_targets_physical", int(len(phys_t)), "1", "EVALUATED", "estimate")
    bld.val("pfa_design_status", str(det.pfa_design_status), "1", "NOT_EVALUATED" if str(det.pfa_design_status).startswith("NOT_EVALUATED") else "EVALUATED", "indicator",
            "; ".join(str(r) for r in det.pfa_design_reasons))
    bld.val("detection_status", str(det.status), "1", "EVALUATED", "indicator")
    bld.val("masking_risk", bool(np.any(np.asarray(det.masking_risk))), "1", "EVALUATED", "indicator", "True when some undetected cell may be masked: a strong neighbour inside the training window can hide a weaker target (masking)")
    _s9_cfar_guard_note(bld, rd, o)
    bld.note("CA-CFAR assumes independent exponential noise cells and a homogeneous background; the windowed, zero-padded map has correlated cells, so the design P_fa is NOT_EVALUATED here "
             "unless a noise-only region is declared; no probability of detection and no certified false-alarm rate; clutter is DEFERRED and REFUSED by name")
    for w in det.warnings:
        bld.warn(w)
    return (Panel("range-Doppler power", "apparent range (m)", "m"),)


def _s9_cfar_guard_note(bld: _Build, rd, o: ViewOptions):
    """The guard cells must cover the zero-padded main lobe of the window: otherwise the target's own lobe enters the training window, raises the threshold and the target is not detected
    (self-masking: the default guard of 2 cells looks like a failed detector on a zero-padded map; ui/sci-A1c-F6). The half-width is the first local minimum of the window (EMPIRICAL,
    dsp_window.mainlobe_edge_bins, in unpadded bins) times the zero-padding factor of each axis."""
    try:
        n_fast, n_ch = int(rd.n_fast), int(rd.n_chirps)
        zp_r, zp_d = int(rd.n_fft_range) / n_fast, int(rd.n_fft_doppler) / n_ch
        win = bld.state.dsp.window
        e_r = float(_dw.mainlobe_edge_bins(_dw.make_window(win, n_fast))) * zp_r
        e_d = float(_dw.mainlobe_edge_bins(_dw.make_window(win, n_ch))) * zp_d
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return
    g = o.s9_cfar_n_guard
    g_r, g_d = (int(g[0]), int(g[1])) if isinstance(g, (tuple, list)) else (int(g), int(g))
    bld.val("main_lobe_half_width_range_cells", e_r, "1", "EVALUATED", "estimate", f"first local minimum of the {win} window (EMPIRICAL) in range-grid cells: {e_r / zp_r:.3g} bins x zero padding {zp_r:g}")
    bld.val("main_lobe_half_width_doppler_cells", e_d, "1", "EVALUATED", "estimate", f"the same in Doppler-grid cells (zero padding {zp_d:g})")
    if g_r < e_r or g_d < e_d:
        bld.warn(f"CA-CFAR guard cells (range {g_r}, Doppler {g_d}) are narrower than the zero-padded main lobe of the window (about {e_r:.3g} range cells, {e_d:.3g} Doppler cells): the "
                 "target's own lobe falls inside the training window, raises the threshold and hides the target (self-masking). Zero padding spreads the same lobe over more cells: widen "
                 "s9_cfar_n_guard to at least the main-lobe half-width before reading 'no detection' as 'no target'")


def _s9_cfar_cut(bld: _Build, power, thr, ev, order, y, x, col, det) -> "PlotData":
    """The one-dimensional CFAR view: cell power and threshold versus range at one Doppler column (a child PlotData with its own axes)."""
    child = _Build("s9_cfar", bld.state, bld.o, bld.b)
    child.add("cell power", y, power[order, col], "m", "V^2", kind="estimate", role="estimate", panel=0, note=f"power along range at Doppler {x[col]:.6g} Hz")
    t_col = np.where(ev[order, col], thr[order, col], np.nan)
    child.add("CA-CFAR threshold", y, t_col, "m", "V^2", kind="model_prediction", role="model", panel=0, note="alpha x the mean of the training cells of each cell under test")
    hits = np.flatnonzero(np.asarray(det)[order, col])
    if hits.size:
        child.mark("detections", y[hits], power[order, col][hits], "m", "V^2", role="estimate")
    child.val("doppler_hz", float(x[col]), "Hz", kind="parameter")
    pd = child.finish((Panel("range cut", "power (V^2)", "V^2"),), "range", "m")
    return dataclasses.replace(pd, plot_id="s9_cfar.range_cut", title="CA-CFAR range cut")


# ====================================================================================================== scope-level derived quantities
def _s9_derived_all(bld: _Build, b9, results) -> dict:
    st = bld.state
    step, dout = _s9_step(bld, b9)
    rec = _s9_record(bld, results, b9, step)
    matrix = None
    if st.generator.kind in CHIRPS and step.route in KEEP_ROUTES:
        matrix, _ = _s9_chirp_objects(bld, b9, rec, step, dout, need_profiles=False)
    d = dict(_s9_geometry(bld, b9, step, rec, matrix))
    name = step.name

    def put(nm, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        d[nm] = Derived(nm, value, unit, status, kind, note)

    # the estimates of the route (copied from B9) next to the simulated parameters (kind 'ground_truth', for comparison only)
    for src, dst in ((f"{name}.fit_f_hz", "oscillation_frequency_hz"), (f"{name}.fit_amplitude_m", "displacement_amplitude_m"), (f"{name}.fit_periods", "periods_observed"),
                     (f"{name}.motion_spectrum_peak_hz", "motion_spectrum_peak_hz"), (f"{name}.motion_spectrum_peak_amplitude_m", "motion_spectrum_peak_amplitude_m")):
        if src in b9.derived:
            dv = b9.derived[src]
            d[dst] = Derived(dst, dv.value, dv.unit, dv.status, "estimate", dv.note)
    sb = dout.results.get("sidebands")
    if sb is not None:
        put("oscillation_frequency_hz", float(sb.f_hz), "Hz", "EVALUATED", "estimate", "sideband fit: the mechanical frequency f_m")
        put("displacement_amplitude_m", float(sb.x_r_m), "m", "EVALUATED", "estimate", "sideband fit: x_r = beta lambda / (4 pi)")
    osc = [t for t in st.targets.enabled if t.motion == "oscillating"]
    if osc:
        t0 = min(osc, key=lambda x: x.osc_frequency_hz)
        put("simulated_oscillation_frequency_hz", float(t0.osc_frequency_hz), "Hz", "EVALUATED", "ground_truth", "the simulated mechanical frequency f_m (the researcher's 0.2 Hz case in the lab-class scene); drawn next to the estimate, never an estimator input")
        put("simulated_oscillation_amplitude_m", float(t0.osc_amplitude_m), "m", "EVALUATED", "ground_truth", "the simulated x_r (an EXAMPLE value)")
        if "oscillation_frequency_hz" in d:
            put("oscillation_frequency_error_hz", float(d["oscillation_frequency_hz"].value) - float(t0.osc_frequency_hz), "Hz", "EVALUATED", "indicator", "EVALUATION ONLY: estimated - simulated f_m")
        if "displacement_amplitude_m" in d:
            put("displacement_amplitude_error_m", float(d["displacement_amplitude_m"].value) - float(t0.osc_amplitude_m), "m", "EVALUATED", "indicator", "EVALUATION ONLY: estimated - simulated x_r")
        if st.generator.kind != "cw" or step.route == "cw_displacement":
            lam = _s9_lambda(bld, _s9_params(step))
            if lam is not None and t0.osc_frequency_hz > 0:
                o_ = _dm.observation_conditions(float(rec.T_obs), float(1.0 / st.record.fs_hz if st.generator.kind == "cw" else _s9_params(step).get("t_rep_s", 1.0 / st.record.fs_hz)),
                                                float(t0.osc_frequency_hz), wavelength_m=lam, amplitude_m=float(t0.osc_amplitude_m))
                put("observation_periods", float(o_.periods), "1", "EVALUATED", "indicator", f"{o_.periods_status}: periods of f_m inside the record (>= {_dm.PERIODS_MIN:g} needed, >= {_dm.PERIODS_RECOMMENDED:g} recommended)")
                put("beta_rad", float(o_.beta_rad), "rad", "EVALUATED", "indicator", "4 pi x_r / lambda of the simulated oscillation, lambda at the route's declared carrier (kept-window centre for a swept record): the phase-modulation index. The equation table of this "
                                                               "scope states beta with lambda = c / f_max (the shortest wavelength: the largest index), so the two values differ for a swept carrier")
    put("zero_padding_statement", "zero padding evaluates the transform of the same data at more frequencies: it interpolates and never improves the physical resolution", "1", "EVALUATED", "indicator",
        "resolution = bandwidth (range), 1/T_obs (Doppler, frequency), window main lobe; the FFT length sets only the grid")
    put("plots_available", tuple(p for p in PLOT_IDS["S9"] if plot_availability(p, st)[0]), "1", "EVALUATED", "indicator", "the plots the selected waveform and route can produce")
    put("route", st.dsp.route, "1", "EVALUATED", "parameter")
    return d


def derived_quantities(scope: str, state: LabState, results, options=None, *, explicit: bool = False) -> MappingProxyType:
    """The derived quantities of a scope {name: lab_chain.Derived} (units, kind and status each):
    S7: chain description, gain, corners, noise bandwidth, settling, theoretical beats through the chain (THEORY), group delay, alias frequency, estimated beat and its comparison with the theory;
    S8: sample period, Nyquist frequency, code count, LSB, full scale, range utilization, saturation headroom, measured and CONDITIONAL SQNR / ENOB, MODEL noise floor;
    S9: physical range / Doppler resolution, bin spacing, unambiguous limits, velocity resolution, estimated oscillation frequency and displacement amplitude next to the simulated ones.
    A scope whose block is not available returns {'scope_status': Derived(...)} that says why (never a stale or placeholder number)."""
    sc = BLOCK_SCOPE.get(scope, scope)
    if sc not in SCOPES:
        raise _refuse("scope", f"unknown scope {scope!r} (known: {SCOPES})")
    if not isinstance(state, LabState):
        raise _refuse("state", f"must be a LabState, got {type(state).__name__}")
    o = _opts(options)
    B = SCOPE_BLOCK[sc]
    pid = PLOT_IDS[sc][0]
    b = _block(results, B)
    bld = _Build(pid, state, o, b)
    try:
        _gate(bld, b, True, results)
        if sc == "S7":
            d = _s7_derived_all(bld, b)
            _s7_beat_rows(bld, b, d)
        elif sc == "S8":
            d = _s8_derived_all(bld, b)
        else:
            d = _s9_derived_all(bld, b, results)
        n_ood = out_of_domain_count(b) if sc in ("S8", "S9") else None
        if n_ood is not None:                                # H1 (G-01 display part): the block's engine flag in the scope's derived quantities (read, never recomputed)
            d = dict(d)
            d[OUT_OF_DOMAIN_KEY] = Derived(OUT_OF_DOMAIN_KEY, n_ood, "1 (dense analog instants)", "EVALUATED", "indicator",
                                           f"lab_chain {B}: engine-flagged out-of-domain (near-field) instants left unmasked on the no-IF route; the values of this scope rest on an "
                                           "out-of-domain model (study only, not certified)")
        return MappingProxyType(dict(d))
    except _Stop as stop:
        return MappingProxyType({"scope_status": Derived("scope_status", f"{stop.status}: {stop.text}", "1", "NOT_EVALUATED", "indicator", str(stop.parameter))})
    except (ValueError, ArithmeticError) as exc:
        return MappingProxyType({"scope_status": Derived("scope_status", f"REFUSED ({getattr(exc, 'parameter', type(exc).__name__)}): {exc}", "1", "REFUSED", "indicator", type(exc).__name__)})


# ====================================================================================================== C2c: scope-9 acquisition editors and the acquisition / resolution separation
# CONVENIENCE EDITORS, NOT FIELDS (one authoritative value per physical parameter): the time base is record.fs_hz / record.n_samples. An editor SHOWS the value derived from those
# fields (lab_core.acquisition_view) and WRITES them through lab_core.set_acquisition (atomic, exact or refused by name: never rounded).
ACQUISITION_EDITORS = MappingProxyType({
    "samples_per_chirp": ("samples per chirp", "1", "N_c = f_s T_ramp; writing a whole N_c sets record.fs_hz = N_c / T_ramp and keeps record.n_samples (so the record duration n / f_s "
                                                    "changes); it is the way back to an f_s commensurate with the chirp period after a slider drag"),
    "n_chirps": ("number of chirps", "1", "K = n / (f_s T_chirp_period); writing K sets record.n_samples = K f_s T_chirp_period (f_s unchanged; a triangle repetition holds 2 chirps)"),
    "duration_s": ("acquisition duration", "s", "T_rec = n / f_s; writing T_rec sets record.n_samples = T_rec f_s (f_s unchanged)"),
})
ACQUISITION_GROUPS = ("1. physical acquisition (what is recorded)", "2. effective observation duration", "3. bin spacing (the FFT grid: interpolation)",
                      "4. physical resolution (what the data can separate)", "5. zero-padding interpolation (never improves resolution)")
_ZERO_PAD_STATEMENT = ("zero padding evaluates the transform of the SAME data on a finer grid (group 3): it interpolates between the cells and never changes the physical resolution "
                       "(group 4: c / 2B, 1 / T_obs, the window main lobe)")


def acquisition_editor_values(state: LabState) -> MappingProxyType:
    """{editor: (value, available, reason)} of the scope-9 acquisition editors for `state`: the values DERIVED from the authoritative record.fs_hz / record.n_samples and the generator
    (lab_core.acquisition_view; display only, never a field). A CW waveform has no chirp: samples per chirp and number of chirps are not available (reason names generator.kind)."""
    if not isinstance(state, LabState):
        raise _refuse("state", f"must be a LabState, got {type(state).__name__}")
    a = L.acquisition_view(state)
    cw = "the CW waveform has no chirp (generator.kind): only the acquisition duration applies"
    return MappingProxyType({"samples_per_chirp": (a["samples_per_chirp"], a["samples_per_chirp"] is not None, "" if a["samples_per_chirp"] is not None else cw),
                             "n_chirps": (a["chirps_in_record"], a["chirps_in_record"] is not None, "" if a["chirps_in_record"] is not None else cw),
                             "duration_s": (a["duration_s"], True, "")})


def apply_acquisition(state: LabState, editor: str, value) -> LabState:
    """The state with ONE acquisition editor applied (lab_core.set_acquisition: WRITES record.fs_hz / record.n_samples, exact or refused by name). A count editor (samples_per_chirp,
    n_chirps) takes a whole number: a float with an integral value (what a numeric text box returns) is that integer, anything else is a LabRefusal naming the editor (never rounded)."""
    if editor not in ACQUISITION_EDITORS:
        raise _refuse("editor", f"unknown acquisition editor {editor!r} (known: {tuple(ACQUISITION_EDITORS)})")
    if editor in ("samples_per_chirp", "n_chirps"):
        v = value
        if isinstance(v, (float, np.floating)) and math.isfinite(float(v)) and float(v).is_integer():
            v = int(v)
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise _refuse(editor, f"must be a whole number of samples / chirps, got {value!r} (the lab never rounds an acquisition request)")
        return L.set_acquisition(state, **{editor: int(v)})
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise _refuse(editor, f"must be a number of seconds, got {value!r}")
    return L.set_acquisition(state, duration_s=float(value))


def acquisition_commensurability(state: LabState) -> MappingProxyType:
    """C2c fix C2c-REV-01: is record.fs_hz COMMENSURATE with the chirp period, i.e. is f_s T_chirp_period a whole number of samples? Decided by the SAME exactness rule the editors apply
    (lab_core.set_acquisition with n_chirps = 1: refused by name 'n_chirps' <=> not whole; no second tolerance). A dragged logarithmic f_s slider generally lands on an f_s that is not
    commensurate: the 'number of chirps' editor then refuses (almost) every K, the 'acquisition duration' editor accepts a D only when D f_s is whole, and 'samples per chirp' shows a
    non-integer f_s T_ramp. Nothing is wrong or rounded; the note says so and names the way back. {'commensurate': bool | None (CW: no chirp), 'samples_per_chirp_period': float | None,
    'note': str ('' when commensurate or CW)}. Display logic only (no engine call)."""
    if not isinstance(state, LabState):
        raise _refuse("state", f"must be a LabState, got {type(state).__name__}")
    a = L.acquisition_view(state)
    x = a["samples_per_chirp_period"]
    if x is None or a["t_ramp_s"] is None:
        return MappingProxyType({"commensurate": None, "samples_per_chirp_period": None, "note": ""})
    try:
        L.set_acquisition(state, n_chirps=1)
        ok = True
    except LabRefusal as exc:
        ok = exc.parameter != "n_chirps"                 # another refusal (a domain bound of the record) is not about commensurability
    note = "" if ok else (
        f"f_s = {a['fs_hz']!r} Hz is not commensurate with the chirp period: f_s T_chirp_period = {x!r} samples is not a whole number (a dragged f_s slider generally lands on such a value). "
        f"The exact editors therefore refuse a number of chirps K unless K f_s T_chirp_period is whole, accept a duration D only when D f_s is whole, and 'samples per chirp' shows the "
        f"non-integer N_c = f_s T_ramp = {a['samples_per_chirp']!r}. Nothing is rounded. To restore a commensurate f_s, type a whole N_c into 'samples per chirp' (f_s = N_c / T_ramp, "
        f"commensurate when N_c T_chirp_period / T_ramp is whole: T_chirp_period / T_ramp = {a['t_chirp_period_s'] / a['t_ramp_s']!r} here) or type a round f_s.")
    return MappingProxyType({"commensurate": ok, "samples_per_chirp_period": float(x), "note": note})


@functools.lru_cache(maxsize=128)
def _mainlobe_bins(window: str, n: int) -> float:
    """-3 dB main-lobe width (bins of f_s / n) of the periodic window of length n: dsp_window.mainlobe_width_3db_bins with the exact-DTFT bisection (refine=True, NUMERICAL; independent of the
    padding of the search grid). Cached by (window, n): a pure function of its arguments."""
    return float(_dw.mainlobe_width_3db_bins(_dw.make_window(window, int(n)), pad_factor=4, refine=True))


def acquisition_table(state: LabState, results=None, options=None, *, derived=None) -> MappingProxyType:
    """The scope-9 table that SEPARATES five things a learner tends to mix (ACQUISITION_GROUPS -> {name: lab_chain.Derived}):
    (1) the physical acquisition (f_s, n: the authoritative fields; samples per chirp, chirps in the record: derived from them), (2) the effective observation duration (the whole record,
    the analysed record of the route, the kept window of a chirp, the slow-time span), (3) the bin spacing of the FFT grid (f_s / N_FFT and its range / Doppler image), (4) the physical
    resolution (c / 2B of the kept sweep, 1 / T_obs, 1 / (M T_rep), the -3 dB main lobe of the window) and (5) the zero-padding factor with the statement that it never improves (4).
    Groups 1 and the whole-record rows of 2 and 4 are functions of the STATE (lab_core.acquisition_view, dsp_radar); the rows of the analysed record are read from the CURRENT B9 result
    (`derived_quantities('S9', ...)`, or the `derived` mapping of it the view already holds): without one they are NOT_EVALUATED with the reason, never guessed. Display arithmetic only."""
    if not isinstance(state, LabState):
        raise _refuse("state", f"must be a LabState, got {type(state).__name__}")
    o = _opts(options)
    st = state
    a = L.acquisition_view(st)
    g, c = st.generator, st.propagation.c_mps
    G1, G2, G3, G4, G5 = ACQUISITION_GROUPS
    rows = {k: {} for k in ACQUISITION_GROUPS}

    def put(grp, name, value, unit="1", status="EVALUATED", kind="deterministic_value", note=""):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        rows[grp][name] = Derived(name, value, unit, status, kind, note)

    def missing(grp, name, unit, why):
        put(grp, name, math.nan, unit, "NOT_EVALUATED", "indicator", why)

    lab = a["labels"]
    chirped = a["samples_per_chirp"] is not None and g.kind in CHIRPS
    # ---- 1. physical acquisition (state only)
    put(G1, "fs_hz", float(a["fs_hz"]), "Hz", kind="parameter", note="record.fs_hz: the AUTHORITATIVE sampling rate (its numeric entry, its slider and the samples-per-chirp editor write this one field)")
    put(G1, "n_samples", int(a["n_samples"]), "1", kind="parameter", note="record.n_samples: the AUTHORITATIVE record length (the chirp-count and the duration editors write this field)")
    if a["samples_per_chirp"] is not None:
        put(G1, "samples_per_chirp", float(a["samples_per_chirp"]), "1", note=lab["samples_per_chirp"])
        put(G1, "t_chirp_period_s", float(a["t_chirp_period_s"]), "s", note=lab["t_chirp_period_s"])
        put(G1, "chirps_in_record", float(a["chirps_in_record"]), "1", note=lab["chirps_in_record"])
    else:
        missing(G1, "samples_per_chirp", "1", "the CW waveform has no chirp (generator.kind)")
    # ---- the B9 rows (analysed record): read from the current result, never recomputed here
    d9, why9 = derived, ""
    if d9 is None and results is not None:
        d9 = derived_quantities("S9", st, results, o)
    if d9 is None:
        why9 = "needs a current B9 result (press Run / Update of scope 9)"
    elif "scope_status" in d9:
        why9, d9 = f"no B9 result for this configuration: {d9['scope_status'].value}", None

    def from9(grp, name, key, unit, note):
        if d9 is not None and key in d9 and isinstance(d9[key].value, (int, float)) and not isinstance(d9[key].value, bool):
            put(grp, name, d9[key].value, unit, d9[key].status, d9[key].kind, note)
            return float(d9[key].value)
        missing(grp, name, unit, why9 or f"not produced by the {st.dsp.route} route of the {g.kind} waveform")
        return None

    # ---- 2. effective observation duration
    put(G2, "record_duration_s", float(a["duration_s"]), "s", note="T_rec = n / f_s of the WHOLE record (lab_core.acquisition_view)")
    t_obs = from9(G2, "analysed_duration_s", "observation_time_s", "s", "T_obs of the record the route ANALYSES (the declared record window dsp.record_start_s / stop_s, else the whole record)")
    n_rec = from9(G2, "analysed_samples", "record_samples", "1", "samples of the analysed record")
    if chirped:
        t_keep = from9(G2, "kept_window_s", "keep_duration_s", "s", "T_keep: the kept (declared) window of EACH chirp, the fast time the range FFT sees (dsp.keep_start_s / keep_stop_s)")
        n_kept = from9(G2, "kept_samples_per_chirp", "samples_per_chirp", "1", "kept samples of each chirp (the range FFT length before zero padding)")
        m_ch = from9(G2, "chirps_analysed", "n_chirps", "1", "repetitions T_rep in the analysed record = the slow-time length M (one kept window per repetition; a triangle "
                                                             "repetition holds 2 chirps, so this is NOT the number of chirps of group 1)")
        t_rep = from9(G2, "t_rep_s", "t_rep_s", "s", "T_rep: the slow-time sample interval")
        if m_ch is not None and t_rep is not None:
            put(G2, "slow_time_span_s", m_ch * t_rep, "s", note="M T_rep: the observation time of the Doppler FFT (display arithmetic)")
        else:
            missing(G2, "slow_time_span_s", "s", why9 or "needs the kept-window processing")
    # ---- 3. bin spacing (the FFT grid)
    if chirped:
        nf = from9(G3, "n_fft_range", "n_fft_range", "1", "N_FFT of the range transform (dsp.n_fft; None = the kept samples)")
        from9(G3, "range_bin_spacing_m", "range_bin_spacing_m", "m", "the plotted grid spacing c / (2 |S| N_FFT / f_s): interpolation only")
        if nf is not None and d9 is not None and "record_fs_hz" in d9:
            put(G3, "range_grid_hz", float(_dsp.bin_spacing_hz(float(d9["record_fs_hz"].value), int(nf))), "Hz", note="f_s / N_FFT of the range FFT (dsp_spectrum.bin_spacing_hz)")
    elif g.kind == "cw":
        if n_rec is not None and d9 is not None and "record_fs_hz" in d9:
            nfft = o.s9_doppler_n_fft if o.s9_doppler_n_fft is not None else (st.dsp.n_fft if st.dsp.n_fft is not None else int(n_rec))
            put(G3, "n_fft_record", int(nfft), "1", kind="parameter", note="N_FFT of the Doppler spectrum of the CW record (view option s9_doppler_n_fft, else dsp.n_fft, else the record length)")
            put(G3, "record_grid_hz", float(_dsp.bin_spacing_hz(float(d9["record_fs_hz"].value), int(nfft))), "Hz", note="f_s / N_FFT: the plotted grid spacing (interpolation only)")
        else:
            missing(G3, "record_grid_hz", "Hz", why9)
    else:
        missing(G3, "grid", "1", "the SFCW grid (bin_spacing_m) is a derived row of the range-profile plot (dsp_sfcw.range_profile)")
    # ---- 4. physical resolution
    put(G4, "record_resolution_hz", float(a["resolution_hz"]), "Hz", note="1 / T_rec of the WHOLE record (the finest frequency cell any analysis of it can have)")
    from9(G4, "analysed_resolution_hz", "record_bin_spacing_hz", "Hz", "1 / T_obs of the analysed record: the frequency cell of its spectrum")
    if chirped:
        put(G4, "sweep_range_resolution_m", float(_dr.range_resolution_bandwidth(float(g.bandwidth_hz), c)), "m",
            note="c / (2 B) of the WHOLE ramp (B = |S| T_c): the finest cell the waveform allows; the kept window is shorter, so its cell (next row) is wider")
        r_res = from9(G4, "range_resolution_m", "range_resolution_m", "m", "c / (2 B_eff), B_eff = |S| T_keep: the cell of the kept samples")
        d_res = from9(G4, "doppler_resolution_hz", "doppler_resolution_hz", "Hz", "1 / (M T_rep): the Doppler cell of the slow-time record")
        from9(G4, "velocity_resolution_mps", "velocity_resolution_mps", "m/s", "lambda / (2 M T_rep)")
        if r_res is not None and n_kept is not None and n_kept >= 2:
            mb = _mainlobe_bins(st.dsp.window, int(n_kept))
            put(G4, "range_mainlobe_3db_m", mb * r_res, "m", note=f"-3 dB main lobe of the {st.dsp.window} window over the kept samples: {mb:.4g} cells (dsp_window.mainlobe_width_3db_bins, exact-DTFT bisection)")
        if d_res is not None and m_ch is not None and m_ch >= 2:
            mb = _mainlobe_bins(st.dsp.window, int(m_ch))
            put(G4, "doppler_mainlobe_3db_hz", mb * d_res, "Hz", note=f"-3 dB main lobe of the {st.dsp.window} window over the M chirps: {mb:.4g} Doppler cells")
    elif g.kind == "cw":
        from9(G4, "doppler_resolution_hz", "doppler_resolution_hz", "Hz", "1 / T_obs: the Doppler cell of the CW record")
        if t_obs is not None and n_rec is not None and n_rec >= 2:
            mb = _mainlobe_bins(st.dsp.window, int(n_rec))
            put(G4, "frequency_mainlobe_3db_hz", mb / t_obs, "Hz", note=f"-3 dB main lobe of the {st.dsp.window} window over the analysed record: {mb:.4g} cells of 1 / T_obs")
    else:                                                     # SFCW: the range cell is set by the stepped bandwidth N Delta f, not by the record length
        from9(G4, "sfcw_range_resolution_m", "sfcw_range_resolution_m", "m", "c / (2 N Delta f): the range cell of the stepped bandwidth (dsp_radar.range_resolution_bandwidth)")
        from9(G4, "sfcw_unambiguous_range_m", "sfcw_unambiguous_range_m", "m", "c / (2 Delta f): beyond it the profile repeats (a limit, not a cell)")
    # ---- 5. zero-padding interpolation
    if chirped:
        from9(G5, "zero_padding_factor_range", "zero_padding_factor", "1", "N_FFT / N_kept of the range FFT: it changes the grid (group 3), not the cell (group 4)")
    elif g.kind == "cw" and "n_fft_record" in rows[G3] and n_rec:
        put(G5, "zero_padding_factor_record", float(rows[G3]["n_fft_record"].value) / float(n_rec), "1", note="N_FFT / N of the CW Doppler spectrum: it changes the grid, not the cell")
    put(G5, "zero_padding_improves_resolution", False, "1", "EVALUATED", "indicator", _ZERO_PAD_STATEMENT)
    return MappingProxyType({k: MappingProxyType(v) for k, v in rows.items()})


# ====================================================================================================== controls: every widget is a real parameter
_CONTROL_PATHS = MappingProxyType({
    "S7": ("if_chain.enabled", "if_chain.lpf_family", "if_chain.lpf_order", "if_chain.lpf_fc_hz", "if_chain.lpf_ripple_db", "if_chain.hpf_enabled", "if_chain.hpf_family", "if_chain.hpf_order",
           "if_chain.hpf_fc_hz", "if_chain.gain_v", "if_chain.post_sections", "if_chain.e_n_v_per_sqrt_hz", "if_chain.initial_state", "if_chain.period_s", "if_chain.noise", "if_chain.oscillating_swept",
           "if_chain.settling_policy", "if_chain.settling_ratio", "if_chain.output_tolerance_v", "if_chain.input_error_bound_v", "record.fs_hz", "record.oversample"),
    "S8": ("adc.enabled", "adc.n_bits", "adc.v_ref_v", "adc.input_range", "adc.clock", "adc.analog_noise_sigma_v", "adc.jitter_sigma_s", "adc.aperture_t_a_s", "adc.gain_error", "adc.offset_v",
           "adc.dither_amplitude_lsb", "adc.dither_subtractive", "adc.impairment_seed", "record.fs_hz", "record.n_samples", "record.oversample", "record.t0_s"),
    "S9": ("dsp.route", "dsp.window", "dsp.n_fft", "dsp.dc", "dsp.taper_correction", "dsp.beat_sign", "dsp.declared_range_m", "dsp.keep_start_s", "dsp.keep_stop_s", "dsp.record_start_s",
           "dsp.record_stop_s", "dsp.f_bracket_lo_hz", "dsp.f_bracket_hi_hz", "dsp.iq_imbalance_correction", "dsp.stft_segment_length", "dsp.stft_hop", "dsp.sfcw_settle_s", "dsp.sfcw_max_range_m",
           "record.fs_hz", "record.n_samples"),
})


def controls(scope: str, state: LabState | None = None) -> tuple:
    """The lab_ui.ControlSpec list of a scope: every control is bound to a LabState field (its path), with the unit, bounds, tooltip, the fmcwsim parameter it maps to and the blocks
    it invalidates (lab_core). No decorative control exists; the view-only settings are in `view_controls`."""
    sc = BLOCK_SCOPE.get(scope, scope)
    if sc not in SCOPES:
        raise _refuse("scope", f"unknown scope {scope!r} (known: {SCOPES})")
    st = state if state is not None else L.default_state()
    return tuple(U.control_spec(p, st) for p in _CONTROL_PATHS[sc])


# the view-only settings: (option name, scope, label, fmcw parameter it reaches, tooltip)
_VIEW_META = (
    ("max_points", "all", "Display points", "decimate_extrema (display only)", "Maximum number of points drawn per curve; the data and the readout keep full resolution"),
    ("s7_noise", "S7", "Noise in the view", "ExtendedIFResult.channels(noise=...)", "Show the signal only, or the signal plus the filtered E4 noise realization (when the mixer produced one)"),
    ("s7_spectrum_window", "S7", "Spectrum window", "dsp_window.make_window", "Window of the spectra; a lower-sidelobe window widens the main lobe"),
    ("s7_spectrum_n_fft", "S7", "Spectrum FFT length", "dsp_spectrum.amplitude_spectrum(n_fft)", "Zero padding: changes the grid, never the resolution 1/T_obs"),
    ("s7_spectrum_normalization", "S7", "Spectrum scaling", "ext_if.signal_spectra(normalization)", "Amplitude (V) or power spectral density (V^2/Hz)"),
    ("s7_spectrum_source", "S7", "Spectrum record", "ext_if.signal_spectra / dsp_spectrum", "The longest unmasked run (E6) or the whole record with the masked samples as explicit 0 V"),
    ("s7_stft_segment", "S7", "STFT segment", "dsp_tf.stft(segment_length)", "Samples per segment of the beat ridge and the spectrogram"),
    ("s7_stft_hop", "S7", "STFT hop", "dsp_tf.stft(hop)", "Samples between segments (changes the grid of columns, not the cell)"),
    ("s7_stft_window", "S7", "STFT window", "dsp_tf.stft(window)", "Window of each segment"),
    ("s7_stft_n_fft", "S7", "STFT FFT length", "dsp_tf.stft(n_fft)", "Zero padding of each segment"),
    ("s7_spectrogram_source", "S7", "Spectrogram of", "ExtendedIFResult.channels", "The chain output or the chain input"),
    ("s7_response_f_min_hz", "S7", "Response f min", "ext_if.chain_transfer_on", "Lowest frequency of the response grid"),
    ("s7_response_f_max_hz", "S7", "Response f max", "ext_if.chain_transfer_on", "Highest frequency of the response grid"),
    ("s7_response_points", "S7", "Response points", "ext_if.chain_transfer_on", "Number of logarithmically spaced frequencies"),
    ("s7_time_end_s", "S7", "Impulse / step span", "ext_if.impulse_response / if_iq.chain_step_response", "Time span of the impulse and step responses"),
    ("s7_time_points", "S7", "Impulse / step points", "ext_if.impulse_response", "Number of time samples"),
    ("s8_view_samples", "S8", "Samples in view", "(display window)", "Number of nominal samples of the initial time window; the data are the whole record"),
    ("s8_spectrum_window", "S8", "Spectrum window", "dsp_window.make_window", "Window of the spectra before / after digitization"),
    ("s8_spectrum_n_fft", "S8", "Spectrum FFT length", "dsp_spectrum.amplitude_spectrum(n_fft)", "Zero padding: changes the grid, never the resolution"),
    ("s8_amplitude_v", "S8", "Sine amplitude for SQNR", "adc_noise.sine_sqnr_model / adc.sine_sqnr_db", "Peak amplitude of the sine of the CONDITIONAL SQNR / ENOB (default: half the peak-to-peak of the samples)"),
    ("s8_transfer_points", "S8", "Transfer curve points", "adc.quantize", "Number of input voltages of the transfer curve"),
    ("s8_transfer_scatter", "S8", "Record samples on the curve", "(display)", "How many record samples are overlaid on the transfer curve"),
    ("s8_channel", "S8", "Converter channel", "adc_nonideal.convert_iq (the I and the Q converter of B8)",
     "Draw both converter channels, or the I or the Q channel ALONE (I/Q receiver only; a real receiver has one channel). Display only: the same B8 result"),
    ("s9_chirp_index", "S9", "Selected chirp", "dsp_slowtime.range_profiles (row)", "Chirp whose range profile is shown (default: the middle one)"),
    ("s9_range_bin", "S9", "Selected range bin", "dsp_slowtime.slow_time_series(bin_index)", "Range bin followed by the Doppler spectrum (default: the route's own bin, else the strongest)"),
    ("s9_range_m", "S9", "Selected range", "dsp_slowtime.slow_time_series(bin_index)", "Range [m] whose nearest bin is followed (used when no bin index is set)"),
    ("s9_doppler_n_fft", "S9", "Doppler FFT length", "dsp_slowtime.doppler_spectrum(n_fft)", "Zero padding of the slow-time spectrum: changes the grid, never the cell"),
    ("s9_cfar_n_train", "S9", "CFAR training cells", "dsp_detect.ca_cfar_map(n_train)", "Training cells per side (an integer or a (range, Doppler) pair)"),
    ("s9_cfar_n_guard", "S9", "CFAR guard cells", "dsp_detect.ca_cfar_map(n_guard)", "Guard cells per side around the cell under test"),
    ("s9_cfar_pfa", "S9", "CFAR design P_fa", "dsp_detect.ca_cfar_map(pfa)", "Design false-alarm probability (exact for independent exponential noise cells)"),
    ("s9_cfar_edge", "S9", "CFAR edge policy", "dsp_detect.ca_cfar_map(edge)", "Edge cells are not evaluated, or evaluated with a truncated training window"),
    ("s9_cfar_sum_rtol", "S9", "CFAR sum tolerance", "dsp_detect.ca_cfar_map(sum_rtol)", "Raise it only KNOWINGLY: the engine refuses a large power dynamic range by name"),
    ("s9_cfar_doppler_index", "S9", "CFAR cut Doppler column", "(display)", "Doppler column of the one-dimensional CFAR view (default: the strongest cell)"),
    ("s9_map_dynamic_range_db", "S9", "Map dynamic range", "(display)", "Display floor below the strongest cell of a map"),
    ("s9_stft_dynamic_range_db", "S9", "Spectrogram dynamic range", "(display)", "Display floor below the strongest cell of a spectrogram"),
)


def view_controls(scope: str) -> tuple:
    """The lab_ui.ControlSpec list of the VIEW-ONLY settings of a scope (path 'view.<option>', `meta=True`, `local=True`: they never reach a block and never invalidate a result; a change
    only re-renders / re-computes the plot). Each one is a ViewOptions field and says which fmcwsim parameter it reaches."""
    sc = BLOCK_SCOPE.get(scope, scope)
    if sc not in SCOPES:
        raise _refuse("scope", f"unknown scope {scope!r} (known: {SCOPES})")
    d0 = ViewOptions()
    out = []
    for name, owner, label, fmcw, tip in _VIEW_META:
        if owner not in ("all", sc):
            continue
        default = getattr(d0, name)
        choices = {"s7_noise": ("signal_only", "with_noise"), "s7_spectrum_normalization": ("amplitude", "psd"), "s7_spectrum_source": ("longest_run", "masked_zero"),
                   "s7_spectrogram_source": ("output", "input"), "s9_cfar_edge": ("not_evaluated", "truncate"), "s8_channel": S8_CHANNELS}.get(name)
        if name.endswith("window"):
            choices = _WINDOWS
        optional = default is None
        if choices:
            kind = "choice"
        elif name in ("s9_cfar_n_train", "s9_cfar_n_guard"):
            kind = "int"
        elif isinstance(default, int) or (default is None and not name.endswith(("_hz", "_s", "_v", "_m"))):
            kind = "int"
        else:
            kind = "float"
        lo = 1 if kind == "int" else None
        out.append(U.ControlSpec(path=f"view.{name}", label=label, kind=kind, unit="", display_unit="", scale=1.0, block=SCOPE_BLOCK.get(sc, ""), lo=lo, choices=choices, optional=optional,
                                 default=default, tooltip=tip, fmcw=fmcw, display_only=True, local=True, invalidates_integrated=(), invalidates_isolated=(), widget="auto", meta=True))
    return tuple(out)


def _inactive_by_context(state: LabState) -> dict:
    """{path: reason} of the scope 7-9 fields that have NO effect in this configuration because of ANOTHER block (a waveform without dwell steps, a real or I/Q record, no random impairment ...):
    the lab_core registry's `when` conditions look only inside the field's own block (ui-A1c-F11; the effect was measured: the plots do not change). Each field still marks its block
    obsolete and recomputes: the flag only says it cannot change the result."""
    out = {}
    g, a, m = state.generator, state.adc, state.mixer
    if g.kind != "sfcw":
        why = f"inactive: the SFCW dwell settling applies to the sfcw waveform only (now {g.kind})"
        out["if_chain.settling_policy"] = why
        out["if_chain.settling_ratio"] = why
        if not any(t.motion == "oscillating" for t in state.targets.enabled):
            out["if_chain.input_error_bound_v"] = (f"inactive: the assumed input error bound enters the SFCW dwell / oscillating-swept output bound only "
                                                   f"(now {g.kind} with no oscillating target)")
    if a.enabled:
        random_active = a.jitter_sigma_s > 0.0 or a.dither_amplitude_lsb > 0.0
        if not random_active:
            out["adc.impairment_seed"] = "inactive: no random impairment (sampling jitter or dither) is active, so the seed is not used"
        if a.dither_amplitude_lsb <= 0.0:
            out["adc.dither_subtractive"] = "inactive: the dither amplitude is 0 (no dither to subtract)"
        if m.architecture != "iq":
            out["adc.clock"] = "inactive: a real mixer has one converter channel; the I / Q sampling clock applies to the I/Q architecture"
        elif a.jitter_sigma_s <= 0.0 and a.aperture_t_a_s <= 0.0:
            out["adc.clock"] = "inactive: with no sampling jitter or aperture both channels sample the same ideal instants whatever the clock"
    if m.architecture == "iq":
        out["dsp.beat_sign"] = "inactive: a declared beat sign applies to a REAL record; an I/Q record is signed by its quadrature pair"
    return out


def control_states(scope: str, state: LabState) -> tuple:
    """(inactive, flagged): two {path: reason} dicts of the controls of a scope for this state. `inactive`: the engine ignores the field (its `when` condition fails, or another
    block makes it ineffective) and the view HIDES it with the reason; `flagged`: a REFUSED validation finding implicates the field (the engine's named parameter in the reason) and the
    view keeps it visible and flagged. A path implicated by a refusal is only in `flagged`. One validation call; never a silent fallback."""
    sc = BLOCK_SCOPE.get(scope, scope)
    if sc not in SCOPES:
        raise _refuse("scope", f"unknown scope {scope!r} (known: {SCOPES})")
    inactive = {}
    paths = _CONTROL_PATHS[sc]
    for p in paths:
        act, why = U._is_active(state, p)
        if not act:
            inactive[p] = why
    for p, why in _inactive_by_context(state).items():          # fields whose effect depends on ANOTHER block (the registry's `when` conditions are per block)
        if p in paths and p not in inactive:
            inactive[p] = why
    flagged = {p: why for p, why in L.validate(state).disabled_controls().items() if p in paths}
    return {p: w for p, w in inactive.items() if p not in flagged}, flagged


def disabled_controls(scope: str, state: LabState) -> dict:
    """{path: reason} of the controls of a scope that are DISABLED / flagged for this state: a field that is inactive (the engine ignores it: its `when` condition fails), and a field a
    REFUSED validation finding implicates (lab_core.validate; the engine's named parameter in the reason). Never a silent fallback."""
    inactive, flagged = control_states(scope, state)
    out = dict(inactive)
    out.update(flagged)
    return out


def inactive_controls(scope: str, state: LabState) -> dict:
    """{path: reason} of the controls of a scope that are INACTIVE by the current choices (see `control_states`): `disabled_controls` WITHOUT the controls a REFUSED finding
    implicates, which are refused, not inactive, and stay visible and flagged. The view hides the inactive ones (never greys them) and lists them with the reason."""
    return control_states(scope, state)[0]

def scope_status(scope: str, state: LabState, results) -> tuple:
    """(status, reason) of the BLOCK behind a scope for these results: EVALUATED / NOT_REQUESTED / REFUSED / NOT_EVALUATED / NEEDS_RUN / STALE."""
    sc = BLOCK_SCOPE.get(scope, scope)
    if sc not in SCOPES:
        raise _refuse("scope", f"unknown scope {scope!r}")
    bld = _Build(PLOT_IDS[sc][0], state, ViewOptions(), _block(results, SCOPE_BLOCK[sc]))
    try:
        _gate(bld, bld.b, True, results)
    except _Stop as stop:
        return stop.status, stop.text
    return "EVALUATED", ""


__all__ = ["SCOPES", "PLOT_IDS", "PRIMARY_IDS", "PLOT_STATUSES", "PLOT_COST", "PlotData", "Series", "Image2D", "Marker", "VLine", "HLine", "Region", "Panel", "Readout", "ViewOptions",
           "plot_ids", "plot_data", "scope_plots", "plot_cost", "plot_availability", "offered_plots", "derived_quantities", "controls", "view_controls", "disabled_controls", "inactive_controls", "control_states", "scope_status", "adc_examples",
           "apply_adc_example", "ADCExample", "decimate_extrema", "zoom", "readout", "to_figure_spec", "s7_response", "s7_waveform", "s7_spectrum", "s7_beat", "s7_spectrogram", "s7_iq", "s7_phase_delay",
           "s7_impulse_step", "s8_sampling", "s8_quantized", "s8_spectra", "s8_error", "s8_transfer", "s9_matrix", "s9_range_profile", "s9_doppler", "s9_rd_map", "s9_range_time",
           "s9_position", "s9_displacement", "s9_spectrogram", "s9_motion_spectrum", "s9_cfar",
           "S8_CHANNELS", "ACQUISITION_EDITORS", "ACQUISITION_GROUPS", "acquisition_editor_values", "apply_acquisition", "acquisition_commensurability", "acquisition_table"]
