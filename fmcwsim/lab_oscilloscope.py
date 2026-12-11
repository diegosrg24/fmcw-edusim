"""Phase A / A2a - the GLOBAL COMPARATIVE OSCILLOSCOPE of the FMCW EduSim laboratory (fmcwsim/lab_oscilloscope.py). SYNTHETIC.

NO scientific computation lives here. The oscilloscope reads the traces that the nine scope panels REGISTER when they draw a figure (`lab_ui.TraceRegistry`: every curve displayed by a
`FigureView` with its `lab_core.Trace`, SI base units, block, plot id and STALE flag), lets the learner select some of them from ANY block and draws them together:

* SAME DOMAIN ONLY: the x axes must have the same unit (time with time, frequency with frequency, range with range ...); the I/Q or position PLANES (complex traces drawn Q versus I)
  combine with planes only. A trace that does not fit is REFUSED with a named parameter (`LabRefusal.parameter` in x_unit / y_unit / mode / normalization / transform / channels /
  key) and a sentence that says why; the selection is never changed by a refused action.
* OVERLAY (one axes, one y unit) or STACK (one axes per trace, a shared x axis, any y units); NORMALISATION none / peak / range (display arithmetic on the DISPLAYED values: peak = y / max|y|,
  range = (y - min) / (max - min); the y unit becomes '1', dimensionless; a trace shown in dB is normalised to its peak as 'dB re peak', y - max(y), and keeps the unit dB); a per-trace view
  transform (as displayed, real, imag, abs, db20, phase). Nothing is resampled or interpolated: each curve is drawn on its OWN sample grid (the nearest-sample readout of
  lab_ui.FigureView reports each trace's own x).
* SAME UNIT IS NOT SAME QUANTITY: every registered trace carries its signal plane (generator / RF / baseband / IF / ADC / digital, from its block) and, on a frequency axis, the quantity the
  frequency means (RF, beat, Doppler, mechanical f_m); a selection that mixes planes or quantities is drawn, but a note says so.
* FRESHNESS: a registered trace is CURRENT only if its figure is not flagged STALE (the scope panels flag every figure, hidden tabs included, from their own plot hashes) and its
  block is CURRENT in the controller (`RegistryWatch`). Anything else draws with a STALE watermark and says which channel and why; a
  channel whose figure no longer exists (block refused / not computed) is listed as MISSING and not drawn. With a `puller` the oscilloscope asks the owning scope panel to redraw the
  plot of a selected trace whose block is current (a hidden, lazy scope does not redraw by itself) before it builds the figure.
* Selecting, removing or normalising a trace is a DISPLAY action: it never writes the LabState and never invalidates a block (a test compares the state and the block hashes).
* Zoom, pan, cursor and the signal-value readout (nearest sample of every visible trace with units) are those of `lab_ui.FigureView`; colours are `lab_ui.color_for(label)` (stable
  per trace name across every figure of the session).

Public API: Oscilloscope, OscilloscopePanel, RegistryWatch, ChannelInfo, build_overlay_spec, domain_of, signal_plane_of, quantity_of, displayed_trace, trace_name, MODES, NORMALIZATIONS,
VIEW_TRANSFORMS, MAX_CHANNELS, OSC_PLOT_TEXT, PREVIEW_SUFFIX, PREVIEW_NOTE (round 6: `RegistryWatch(preview_fn=)`, `ChannelInfo.preview`, `trace_name(e, t, preview=)`: the analytic THEORY PREVIEWS of
scope 7 are marked, never stored under the name of a chain result).
Notes: build_lab/A2a/IMPLEMENTATION_NOTES.md. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT TESTED here (PENDING).
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import lab_core as L
from . import lab_ui as U
from .lab_core import LabRefusal
from .lab_view_a import UI_LOCK

try:
    import ipywidgets as W
except ImportError:                                    # pragma: no cover
    W = None

LABEL = "SYNTHETIC"
OSC_VERSION = "lab-osc/1"
MODES = ("overlay", "stack")
NORMALIZATIONS = ("none", "peak", "range")
VIEW_TRANSFORMS = ("as_displayed", "real", "imag", "abs", "db20", "phase_rad")
MAX_CHANNELS = 8
PREVIEW_SUFFIX = " (theory preview)"                              # the name of a trace that is an analytic PREVIEW (scope 7 with the IF chain off), not an output of the chain (VAL ped-VAL-01)
PREVIEW_NOTE = ("theory preview: an analytic response of the designed filters computed from the IF controls alone; it is NOT the output of the chain (the IF chain has no current result), "
                "so do not compare it with the signals of scopes 6, 8 or 9 as if the filter were in the signal path")
DOMAIN_NAMES = MappingProxyType({"s": "time", "Hz": "frequency", "m": "distance / range", "m/s": "velocity", "V": "voltage", "rad": "phase", "1": "dimensionless", "": "dimensionless",
                                 "deg": "angle", "Hz/s": "chirp slope", "W": "power"})
SIGNAL_PLANES = MappingProxyType({"B1": "generator / VCO", "B2": "RF transmit", "B3": "RF propagation", "B4": "RF echoes", "B5": "RF receiver", "B6": "baseband (mixer)", "B7": "analog IF",
                                  "B8": "ADC samples", "B9": "digital processing"})
RF_BLOCKS = ("B1", "B2", "B3", "B4", "B5")
UNITS = MappingProxyType({"x": "SI base unit of the trace (labels carry the engineering prefix)", "y": "SI base unit of the trace, 'dB' / 'rad' after a transform, '1' after a normalisation (dB stays dB re peak)",
                          "cursor": "fraction (0 ... 1) of the visible x window"})
KINDS = MappingProxyType({"channel": "display copy of a registered trace (the data of the scope panel; nothing is computed here)", "normalisation": "display arithmetic only",
                          "status": "indicator (CURRENT / STALE / MISSING)", "png": "representation (no data of its own)"})
CONVENTIONS = MappingProxyType({
    "signs": L.CONVENTIONS["signs"], "oscillation": L.CONVENTIONS["oscillation"],
    "domains": "same x unit only; the I/Q and position planes (complex traces, Q versus I, equal scales) only with planes",
    "resampling": "none: every curve is drawn on its own sample grid; a difference of two grids is made only by lab_core.compare with an explicit allow_interpolation",
    "stale": "a channel is CURRENT only when its figure is not flagged STALE, its block hash equals the hash it was drawn for, and its block is CURRENT",
    "estimator rule": "an estimate and the simulated ground truth are separate registered traces with their own kind; the oscilloscope only DRAWS them next to each other"})
VALIDITY_NOTE = ("SYNTHETIC. The oscilloscope draws copies of the traces of the scope panels; it computes nothing scientific. Normalisation and view transforms are display arithmetic. "
                 "Time axes of different blocks share the second but may start at different origins: read the axis, not the alignment. Real Colab / ipywidgets 7.7.1: PENDING.")

OSC_PLOT_TEXT = U.PlotText(
    "osc.compare", "Comparative oscilloscope",
    question="How do signals from different blocks of the chain compare on a common axis, and what happens to them when I change a parameter upstream?",
    axes_units=("x: the common axis of the selected traces (all of the same unit: seconds, hertz, metres ...); the label carries the engineering prefix.",
                "y (overlay): the common unit of the traces after their view transform (V, Hz, dB, rad ...); after a normalisation the y unit is 1 (dimensionless: the trace divided by its own peak, or mapped onto 0 ... 1); a trace shown in dB is normalised as 'dB re peak' (its maximum is 0 dB) and keeps the unit dB.",
                "y (stack): one panel per trace, each with its own unit."),
    amplitude_color="Each curve keeps the colour of its trace name in every figure of the laboratory. The dotted vertical line is the cursor; the dots mark the nearest sample of each trace.",
    method=("Each trace is the registered copy of a curve drawn by one of the nine scope panels (SI base units); nothing is recomputed, resampled or interpolated here.",
            "A view transform (real, imaginary, magnitude, dB, phase) and a normalisation (peak or range) are display arithmetic applied to the displayed values."),
    patterns=("An upstream parameter change moves the traces of the blocks downstream of it and leaves the upstream ones unchanged in INTEGRATED mode; in ISOLATED mode only the block studied moves, because every other block keeps its canonical upstream.",
              "Stack mode shows signals of different units one under the other on a shared time or frequency axis, which is how to read cause and effect through the chain."),
    artifacts=("Time axes of different blocks may have different origins and lengths (a generator law, a record, a processing output): overlapping curves do not imply the same time instant.",
               "Normalisation hides amplitude and unit differences by construction (peak: y / max|y|, which keeps an offset; range: (y - min) / (max - min), the one for a trace with an offset such as a swept frequency); a decimated display (long records) keeps the extremes but the readout always uses the full data.",
               "The same unit is not the same quantity: a voltage at the RF port and a baseband voltage, or the beat frequency, the Doppler frequency and the mechanical frequency f_m of the displacement, can share an axis unit and still mean different things; a note names the signal plane and the frequency quantity of each trace when the selection mixes them. A trace marked '(theory preview)' (the analytic filter responses of scope 7 while the IF chain has no result) is a design curve, not a signal that passed through the chain."),
    conclusions=("Valid: the shape, timing and relative position of the displayed traces for the displayed configuration; the readout values for the nearest samples.",
                 "Unsupported: an amplitude comparison after normalisation; reading two traces of different signal planes or frequency quantities as the same physical quantity; any statement about a trace flagged STALE or MISSING; a hardware or laboratory claim (every number is SYNTHETIC)."))


# ====================================================================================================== pure helpers
def domain_of(entry) -> str:
    """The domain of a registry entry: 'plane' for an I/Q or position plane, else the name of its x unit ('time', 'frequency', 'distance / range', ...)."""
    if entry.plane:
        return "plane"
    u = entry.trace.x_unit
    return DOMAIN_NAMES.get(u, f"axis [{u}]")


def signal_plane_of(entry) -> str:
    """The signal plane of a registry entry (from its block): 'generator / VCO', 'RF transmit', ..., 'baseband (mixer)', 'analog IF', 'ADC samples', 'digital processing'; '' when it has no block."""
    return SIGNAL_PLANES.get(entry.block, "")


def quantity_of(entry) -> str:
    """What the x axis MEANS for a frequency axis (same unit, different quantity): 'RF / waveform frequency' (scopes 1-5), 'beat (IF) frequency' (scopes 6-8 and the unlabelled spectra of
    scope 9), 'Doppler frequency' (s9_doppler), 'mechanical frequency f_m' (s9_motion_spectrum). Other axes: the domain name ('time', 'distance / range', ...). Display classification only."""
    if entry.plane:
        return "plane"
    u = entry.trace.x_unit
    if u != "Hz":
        return DOMAIN_NAMES.get(u, f"axis [{u}]")
    pid = entry.plot_id or ""
    if entry.block in RF_BLOCKS:
        return "RF / waveform frequency"
    if entry.block == "B9":
        if "doppler" in pid:
            return "Doppler frequency"
        if "motion" in pid:
            return "mechanical frequency f_m"
    return "beat (IF) frequency"


def _norm_unit(unit: str, how: str) -> str:
    """The y unit after a normalisation: '1' (dimensionless), except a trace shown in dB, which is normalised to its peak as dB re peak and stays in dB."""
    if how == "none":
        return unit
    return "dB" if (how == "peak" and unit == "dB") else "1"


def _lines_y_unit(entry, transform: str) -> str:
    return U.LineSpec(entry.trace, transform=transform, plane=entry.plane).y_unit() if not entry.plane else entry.trace.y_unit


def displayed_trace(entry, name: str, transform: str = "as_displayed"):
    """The lab_core.Trace that holds what the figure DISPLAYS for a registry entry: the view transform (as displayed, real, imag, abs, db20, phase) is applied to the values and the unit
    follows ('dB', 'rad'); an I/Q or position plane keeps its complex samples (it is ONE trace, drawn Q versus I). A trace named 'I' and a trace named 'Q' are therefore different arrays.
    Normalisation is display-only and is NOT applied (a snapshot keeps the physical values)."""
    t = entry.trace
    if entry.plane:
        return L.Trace(name, t.x, t.y, t.x_unit, t.y_unit, t.block, t.kind)
    ln = U.LineSpec(t, label=entry.label, transform=_effective_transform(entry, transform), plane=False)
    return L.Trace(name, t.x, ln.values(), t.x_unit, ln.y_unit(), t.block, t.kind)


def _effective_transform(entry, requested: str) -> str:
    if requested == "as_displayed":
        return entry.transform
    return requested


def _check_transform(entry, requested: str):
    """(ok, reason) of a view transform for an entry."""
    if requested not in VIEW_TRANSFORMS:
        return False, f"unknown view transform {requested!r} (known: {VIEW_TRANSFORMS})"
    if requested == "as_displayed":
        return True, ""
    if entry.plane:
        return False, "an I/Q or position plane is drawn as drawn (Q versus I); a view transform is not defined for it"
    if requested in ("imag", "phase_rad") and not np.iscomplexobj(entry.trace.y):
        return False, f"the trace {entry.label!r} is real: its {'imaginary part' if requested == 'imag' else 'phase'} is not defined"
    return True, ""


def _normalise(values: np.ndarray, how: str, unit: str = ""):
    """(normalised values, note). Display arithmetic on the DISPLAYED values: peak = y / max|y|, range = (y - min) / (max - min); NaN stay NaN. A trace shown in dB (`unit` 'dB') is
    normalised to its peak as dB re peak, y - max(y), because a ratio of logarithmic values is not a normalisation to the peak."""
    v = np.asarray(values)
    fin = np.isfinite(v) if not np.iscomplexobj(v) else np.isfinite(v.real) & np.isfinite(v.imag)
    if not fin.any():
        return v.astype(float if not np.iscomplexobj(v) else complex), "no finite sample: not normalised"
    if how == "peak" and unit == "dB":
        return v - float(np.max(v[fin])), "dB re peak: the maximum of the trace is 0 dB (a ratio y / max|y| of logarithmic values would not be a peak normalisation)"
    if how == "peak":
        m = float(np.max(np.abs(v[fin])))
        if m == 0.0:
            return v, "all samples are zero: not normalised"
        return v / m, ""
    if how == "range":
        lo, hi = float(np.min(v[fin].real)), float(np.max(v[fin].real))
        if hi == lo:
            return v - lo, "constant trace: range normalisation gives zeros"
        return (v - lo) / (hi - lo), ""
    return v, ""


def _unique_labels(entries) -> list:
    """The label of each entry: its own label when unique within the selection, else 'label [plot_id]' (and the key as the last resort)."""
    labels = [e.label for e in entries]
    out = []
    for i, e in enumerate(entries):
        lab = e.label
        if labels.count(lab) > 1:
            lab = f"{e.label} [{e.plot_id}]"
            if [f"{x.label} [{x.plot_id}]" if labels.count(x.label) > 1 else x.label for x in entries].count(lab) > 1:
                lab = e.key
        out.append(lab)
    return out


@dataclass(frozen=True)
class ChannelInfo:
    """One registered trace as the oscilloscope lists it (and, for a selected trace, as it is drawn)."""
    key: str
    label: str
    source: str
    plot_id: str
    block: str
    x_unit: str
    y_unit: str                       # AFTER the view transform (and '1' after a normalisation when `normalized`)
    domain: str
    transform: str                    # the effective transform name
    status: str                       # 'CURRENT' | 'STALE' | 'MISSING'
    reason: str
    n: int
    x_min: float
    x_max: float
    is_complex: bool
    plane: bool
    selected: bool = False
    normalized: bool = False
    signal_plane: str = ""            # where in the chain the signal lives (from its block): 'RF receiver', 'baseband (mixer)', 'ADC samples' ...
    quantity: str = ""                # what the x axis means ('beat (IF) frequency', 'Doppler frequency', 'time' ...)
    preview: str = ""                 # the sentence PREVIEW_NOTE when the trace is an analytic THEORY PREVIEW and not an output of the chain, else ''

    @property
    def text(self) -> str:
        return f"{self.block} | {self.plot_id} | {self.label}  [{self.x_unit} -> {self.y_unit}]"


def build_overlay_spec(items, *, mode: str = "overlay", normalization: str = "none", title: str = "Comparative oscilloscope", plot_id: str = "osc.compare", xlabel: str = ""):
    """Pure: the `lab_ui.FigureSpec` of `items` = [(label, Trace, transform, plane)] (a list of already chosen curves of ONE domain). Raises LabRefusal (named parameter) when the curves
    cannot share the figure: different x units (x_unit), planes mixed with ordinary curves (plane), overlay with different y units and no normalisation (y_unit), stack of planes (mode).
    Returns (FigureSpec, notes tuple)."""
    if mode not in MODES:
        raise LabRefusal("mode", f"must be one of {MODES}, got {mode!r}")
    if normalization not in NORMALIZATIONS:
        raise LabRefusal("normalization", f"must be one of {NORMALIZATIONS}, got {normalization!r}")
    items = list(items)
    if not items:
        raise LabRefusal("channels", "nothing to draw: no trace selected")
    xu = {tr.x_unit for _, tr, _, _ in items}
    if len(xu) > 1:
        raise LabRefusal("x_unit", f"the x axes have different units {sorted(xu)}: only traces of the same domain share an axis (time with time, frequency with frequency)")
    planes = [p for _, _, _, p in items]
    if any(planes) and not all(planes):
        raise LabRefusal("plane", "an I/Q or position plane (Q versus I) cannot share a figure with ordinary traces")
    notes, lines = [], []
    for lab, tr, tf, pl in items:
        t2, tf2 = tr, tf
        if normalization != "none":
            probe = U.LineSpec(tr, label=lab, transform=("real" if pl else tf), plane=pl)
            vals = probe.values() if not pl else np.asarray(tr.y)
            unit = probe.y_unit() if not pl else tr.y_unit
            nv, note = _normalise(vals, normalization, unit)
            if note:
                notes.append(f"{lab}: {note}")
            t2 = L.Trace(tr.name, tr.x, nv, tr.x_unit, _norm_unit(unit, normalization), tr.block, tr.kind)
            tf2 = "real"
        lines.append(U.LineSpec(t2, label=lab, transform=("real" if pl else tf2), plane=pl))
    ys = {l.y_unit() for l in lines}
    if mode == "overlay" and len(ys) > 1 and not any(planes):
        raise LabRefusal("y_unit", f"overlay needs one y unit, got {sorted(ys)}: use stack, or a normalisation (peak / range)"
                                   + (" (a trace shown in dB stays in dB re peak under the peak normalisation: use range, or stack)" if normalization == "peak" else ""))
    if any(planes):
        if mode == "stack" and len(lines) > 1:
            raise LabRefusal("mode", "planes (I/Q, position) are drawn on ONE equal-scale plane: stack is not defined for them")
        if len(ys) > 1:
            raise LabRefusal("y_unit", f"planes with different units {sorted(ys)} cannot share one plane; normalise or select one unit")
        panels = (U.PanelSpec(tuple(lines), equal_axis=True),)
    elif mode == "overlay":
        panels = (U.PanelSpec(tuple(lines), ylabel=("normalised" if normalization != "none" and ys == {"1"} else "")),)
    else:
        panels = tuple(U.PanelSpec((l,), ylabel=l.label) for l in lines)
    spec = U.FigureSpec(plot_id, title, panels, xlabel=xlabel)
    return spec, tuple(notes)


# ====================================================================================================== freshness
class RegistryWatch:
    """Freshness of the registered traces. `lab_ui.TraceRegistry` carries a STALE flag per figure, which the scope panels maintain from THEIR plot hashes (a plot that does not depend on the
    parameter just changed is not flagged, a plot that does is flagged at once, hidden tabs included). A registered trace is CURRENT when its figure is not flagged STALE and its block is
    CURRENT in the controller (`status_fn(block)`: a block that is RUNNING, STALE, refused or not computed only has the previous result). `state_fn()` is the displayed LabState (kept for
    callers that want the configuration hash a publication belongs to: `published_for`)."""

    def __init__(self, registry, state_fn, status_fn=None, preview_fn=None):
        self.registry = registry
        self._state_fn = state_fn
        self._status_fn = status_fn
        self._preview_fn = preview_fn                   # entry -> True when the trace belongs to an analytic THEORY PREVIEW plot (scope 7, IF chain without a result)
        self._sig = {}                                  # source -> tuple of id(trace)
        self._hash = {}                                 # source -> {block: configuration hash at the moment of the publication}
        self.events = 0
        registry.subscribe(self._on_registry)
        self._on_registry(registry)

    def _block_hash(self, block):
        try:
            return L.block_hash(self._state_fn(), block)
        except Exception:                               # an unknown block name: not recorded
            return None

    def _on_registry(self, registry):
        self.events += 1
        by = {}
        for e in registry.entries():
            by.setdefault(e.source, []).append(e)
        for src in [s for s in self._sig if s not in by]:
            self._sig.pop(src, None)
            self._hash.pop(src, None)
        for src, ents in by.items():
            sig = tuple(id(e.trace) for e in ents)
            if self._sig.get(src) != sig:                # a NEW publication: remember the configuration it was drawn for (diagnostic; the decision is `entry_status`)
                self._sig[src] = sig
                self._hash[src] = {e.block: self._block_hash(e.block) for e in ents if e.block}

    def published_for(self, source: str) -> dict:
        """{block: block hash} of the configuration displayed when `source` last published new trace objects."""
        return dict(self._hash.get(source, {}))

    def preview_reason(self, e) -> str:
        """PREVIEW_NOTE when the entry belongs to a plot that is a THEORY PREVIEW (an analytic response drawn without a chain result), else ''. Never raises."""
        if self._preview_fn is None:
            return ""
        try:
            return PREVIEW_NOTE if self._preview_fn(e) else ""
        except Exception:
            return ""

    def entry_status(self, e) -> tuple:
        """('CURRENT' | 'STALE', reason) of one registry entry."""
        if e.stale:
            return "STALE", "the figure that drew this trace is flagged STALE (obsolete configuration)"
        if e.block and self._status_fn is not None:
            bs = self._status_fn(e.block)
            if bs != "CURRENT":
                return "STALE", f"block {e.block} is {bs.replace('_', ' ')}: this trace is the previous result"
        return "CURRENT", ""

# ====================================================================================================== the oscilloscope (pure model)
class Oscilloscope:
    """The model of the comparative oscilloscope: a selection of registered traces, a mode, a normalisation, and the figure they make. No widgets; thread-safe through UI_LOCK."""

    def __init__(self, registry, state_fn, status_fn=None, puller=None, watch=None, max_channels: int = MAX_CHANNELS):
        if not isinstance(max_channels, int) or max_channels < 1:
            raise LabRefusal("max_channels", "must be an integer >= 1")
        self.registry = registry
        self._state_fn = state_fn
        self._status_fn = status_fn
        self.puller = puller
        self.watch = watch if watch is not None else RegistryWatch(registry, state_fn, status_fn)
        self.max_channels = max_channels
        self._sel = []                                  # [(key, requested transform)]
        self._meta = {}                                 # key -> (block, plot_id) of a selected trace (needed to pull a trace whose figure was withdrawn)
        self.mode = "overlay"
        self.normalization = "none"
        self.version = 0
        self.notes = ()
        self.pull_log = []
        self._subs = []

    # ---------------------------------------------------------------- registry access
    def _entries(self) -> dict:
        return {e.key: e for e in self.registry.entries()}

    def entry(self, key: str):
        return self._entries().get(key)

    def _info(self, e, *, selected=False, transform="as_displayed", normalized=False) -> ChannelInfo:
        tf = _effective_transform(e, transform) if not e.plane else e.transform
        st, why = self.watch.entry_status(e)
        x = e.trace.x
        yu = _lines_y_unit(e, tf)
        if normalized:
            yu = _norm_unit(yu, self.normalization)
        return ChannelInfo(e.key, e.label, e.source, e.plot_id, e.block, e.trace.x_unit, yu, domain_of(e), tf, st, why, int(x.size),
                           float(np.min(x)) if x.size else math.nan, float(np.max(x)) if x.size else math.nan, bool(np.iscomplexobj(e.trace.y)), bool(e.plane), selected, normalized,
                           signal_plane_of(e), quantity_of(e), self.watch.preview_reason(e))

    def available(self, block=None) -> tuple:
        """ChannelInfo of every registered trace (optionally of one block), sorted by block, plot and label."""
        sel = {k for k, _ in self._sel}
        out = [self._info(e, selected=e.key in sel) for e in self._entries().values() if block is None or e.block == block]
        return tuple(sorted(out, key=lambda c: (c.block, c.plot_id, c.label)))

    @property
    def selection(self) -> tuple:
        return tuple(k for k, _ in self._sel)

    def transform_of(self, key: str) -> str:
        for k, t in self._sel:
            if k == key:
                return t
        raise LabRefusal("key", f"{key!r} is not selected")

    # ---------------------------------------------------------------- compatibility
    def _selected_entries(self, selection=None) -> list:
        ents = self._entries()
        out = []
        for k, t in (self._sel if selection is None else selection):
            if k in ents:
                out.append((ents[k], t))
        return out

    def _check(self, selection, mode: str, norm: str) -> tuple:
        """(ok, parameter, reason) of a whole selection [(entry, requested transform)] under (mode, normalisation): the same rules `build_overlay_spec` applies."""
        if not selection:
            return True, "", ""
        if len(selection) > self.max_channels:
            return False, "channels", f"at most {self.max_channels} traces can be shown together (remove one first)"
        first = selection[0][0]
        for e, t in selection:
            ok, why = _check_transform(e, t)
            if not ok:
                return False, "transform", why
            if domain_of(e) != domain_of(first):
                if e.plane != first.plane:
                    return False, "plane", (f"{e.label!r} is {'an I/Q or position plane' if e.plane else 'an ordinary trace'} and {first.label!r} is "
                                            f"{'an I/Q or position plane' if first.plane else 'an ordinary trace'}: a plane (Q versus I) cannot share a figure with ordinary traces")
                return False, "x_unit", (f"{e.label!r} has its x axis in [{e.trace.x_unit}] ({domain_of(e)}) and {first.label!r} in [{first.trace.x_unit}] ({domain_of(first)}): only traces "
                                         "of the same domain share an axis (time with time, frequency with frequency)")
            if e.trace.x_unit != first.trace.x_unit:
                return False, "x_unit", f"x units differ: [{e.trace.x_unit}] versus [{first.trace.x_unit}]"
        if any(e.plane for e, _ in selection):
            if mode == "stack" and len(selection) > 1:
                return False, "mode", "planes (I/Q, position) are drawn on one equal-scale plane: stack is not defined for them"
            ys = {_norm_unit(e.trace.y_unit, norm) for e, _ in selection}
            if len(ys) > 1:
                return False, "y_unit", f"planes with different units {sorted(ys)} cannot share one plane; select one unit or normalise"
            return True, "", ""
        if mode == "overlay":
            ys = {_norm_unit(_lines_y_unit(e, _effective_transform(e, t)), norm) for e, t in selection}
            if len(ys) > 1:
                return False, "y_unit", (f"overlay needs one y unit but the selection has {sorted(ys)}: switch to stack, or normalise (peak / range), or choose a view transform "
                                         "that gives the same unit" + (" (a trace shown in dB stays in dB re peak under the peak normalisation: use range, or stack)" if norm == "peak" else ""))
        return True, "", ""

    def compatibility(self, key: str, transform: str = "as_displayed") -> tuple:
        """(ok, parameter, reason): would `add(key, transform)` be accepted now? (Never changes anything.)"""
        with UI_LOCK:
            e = self.entry(key)
            if e is None:
                return False, "key", f"no registered trace {key!r} (a block that is refused or not computed registers nothing)"
            if key in self.selection:
                return False, "key", f"{key!r} is already selected"
            sel = self._selected_entries() + [(e, transform)]
            return self._check(sel, self.mode, self.normalization)

    # ---------------------------------------------------------------- selection actions (display only)
    def add(self, key: str, transform: str = "as_displayed"):
        """Select a registered trace. Raises LabRefusal (named parameter) and leaves the selection unchanged when the trace does not fit."""
        with UI_LOCK:
            ok, par, why = self.compatibility(key, transform)
            if not ok:
                raise LabRefusal(par, why)
            self._sel.append((key, transform))
            e = self.entry(key)
            self._meta[key] = (e.block, e.plot_id)
            self._changed()
            return self

    def remove(self, key: str):
        with UI_LOCK:
            if key not in self.selection:
                raise LabRefusal("key", f"{key!r} is not selected")
            self._sel = [(k, t) for k, t in self._sel if k != key]
            self._changed()
            return self

    def clear(self):
        with UI_LOCK:
            self._sel = []
            self._changed()
            return self

    def reset(self):
        """Empty selection, overlay, no normalisation (the defaults)."""
        with UI_LOCK:
            self._sel, self._meta = [], {}
            self.mode, self.normalization = "overlay", "none"
            self._changed()
            return self

    def set_mode(self, mode: str):
        with UI_LOCK:
            if mode not in MODES:
                raise LabRefusal("mode", f"must be one of {MODES}, got {mode!r}")
            ok, par, why = self._check(self._selected_entries(), mode, self.normalization)
            if not ok:
                raise LabRefusal(par, why)
            self.mode = mode
            self._changed()
            return self

    def set_normalization(self, how: str):
        with UI_LOCK:
            if how not in NORMALIZATIONS:
                raise LabRefusal("normalization", f"must be one of {NORMALIZATIONS}, got {how!r}")
            ok, par, why = self._check(self._selected_entries(), self.mode, how)
            if not ok:
                raise LabRefusal(par, why)
            self.normalization = how
            self._changed()
            return self

    def subscribe(self, fn):
        self._subs.append(fn)

    def _changed(self):
        self.version += 1
        for fn in list(self._subs):
            fn(self)

    # ---------------------------------------------------------------- what is drawn
    def channels(self) -> tuple:
        """ChannelInfo of the SELECTED traces in selection order (status 'MISSING' for a key the registry no longer holds)."""
        with UI_LOCK:
            ents = self._entries()
            out = []
            for k, t in self._sel:
                e = ents.get(k)
                if e is None:
                    out.append(ChannelInfo(k, k.split("/", 1)[-1], k.split("/", 1)[0], "", "", "", "", "", t, "MISSING",
                                           "the figure that registered this trace no longer exists (its block is refused, not computed, or the scope was reset)", 0, math.nan, math.nan,
                                           False, False, True, False))
                else:
                    out.append(self._info(e, selected=True, transform=t, normalized=self.normalization != "none"))
            return tuple(out)

    def overlay(self):
        """The watermark of the figure: 'STALE' when any drawn channel is not CURRENT, else None."""
        return "STALE" if any(c.status == "STALE" for c in self.channels()) else None

    def figure_spec(self):
        """(FigureSpec | None, notes): the figure of the PRESENT selected traces; None when nothing can be drawn."""
        with UI_LOCK:
            sel = self._selected_entries()
            if not sel:
                return None, ()
            ok, par, why = self._check(sel, self.mode, self.normalization)          # the registered data may have changed under the selection (a complex trace became real ...)
            if not ok:
                raise LabRefusal(par, why)
            ents = [e for e, _ in sel]
            labels = [lab + (PREVIEW_SUFFIX if self.watch.preview_reason(e) else "") for lab, e in zip(_unique_labels(ents), ents)]
            items = [(lab, e.trace, _effective_transform(e, t) if not e.plane else "real", e.plane) for lab, (e, t) in zip(labels, sel)]
            first = sel[0][0]
            spec, notes = build_overlay_spec(items, mode=self.mode, normalization=self.normalization,
                                             title=f"Comparative oscilloscope: {self.mode} of {len(items)} trace{'s' if len(items) != 1 else ''}"
                                                   + (f", normalised ({self.normalization})" if self.normalization != "none" else ""),
                                             xlabel=("time" if first.trace.x_unit == "s" else DOMAIN_NAMES.get(first.trace.x_unit, "x")) if not first.plane else "")
            extra = []
            rngs = [(e.label, float(np.min(e.trace.x)), float(np.max(e.trace.x))) for e in ents if e.trace.x.size and not e.plane]
            if len(rngs) > 1:
                lo, hi = max(r[1] for r in rngs), min(r[2] for r in rngs)
                if not lo < hi:
                    extra.append("the selected traces have NO common x range; zoom to each one's own range")
            if first.trace.x_unit == "s" and len({e.block for e in ents}) > 1:
                extra.append("time axes of different blocks may start at different origins: read the axis, not the alignment")
            extra.extend(same_unit_notes(ents))
            if any(self.watch.preview_reason(e) for e in ents):
                extra.append(PREVIEW_NOTE)
            extra.append("nothing is resampled or interpolated: every curve is drawn on its own sample grid")
            return spec, tuple(notes) + tuple(extra)

    def selected_traces(self) -> tuple:
        """The lab_core.Trace objects of the PRESENT selected traces: the DISPLAYED values (the view transform each channel was added with is applied, so a channel viewed as the real part and
        one viewed as the imaginary part are different arrays), named uniquely; normalisation is not applied (a snapshot keeps the physical values)."""
        with UI_LOCK:
            out, used = [], set()
            for e, t in self._selected_entries():
                n = unique_name(trace_name(e, t, preview=bool(self.watch.preview_reason(e))), used)
                out.append(displayed_trace(e, n, t))
            return tuple(out)

    # ---------------------------------------------------------------- refresh (pull + figure)
    def pull(self) -> tuple:
        """Ask the owning scope panels (through `puller(block, plot_id)`) to redraw the plot of every selected trace that is not CURRENT while its block IS current: a hidden lazy scope
        does not redraw by itself. Returns the (block, plot_id) pairs requested."""
        done = []
        if self.puller is None:
            return ()
        with UI_LOCK:
            seen = set()
            for k, _ in list(self._sel):
                e = self.entry(k)
                if e is None:                                   # MISSING: its figure was withdrawn (block refused); when the block is current again the plot is redrawn on request
                    block, plot_id = self._meta.get(k, ("", ""))
                else:
                    st, _ = self.watch.entry_status(e)
                    if st == "CURRENT":
                        continue
                    block, plot_id = e.block, e.plot_id
                if not block or (block, plot_id) in seen:
                    continue
                if self._status_fn is not None and self._status_fn(block) != "CURRENT":
                    continue                                    # the block itself is stale / refused / running: there is nothing newer to pull
                seen.add((block, plot_id))
                try:
                    if self.puller(block, plot_id):
                        done.append((block, plot_id))
                except Exception as exc:                        # a failing redraw is recorded, the trace stays flagged STALE
                    self.pull_log.append((block, plot_id, f"{type(exc).__name__}: {exc}"))
            self.pull_log.extend((b, p, "pulled") for b, p in done)
            del self.pull_log[:-200]
        return tuple(done)

    def refresh(self, pull: bool = True) -> dict:
        """Pull the redraws the selection needs, then rebuild the model state: returns {'spec', 'notes', 'overlay', 'channels', 'error'} (error = a LabRefusal sentence when the
        selection can no longer be drawn, e.g. a transform that the new data does not allow; never raised)."""
        with UI_LOCK:
            pulled = self.pull() if pull else ()
            err = ""
            spec, notes = None, ()
            try:
                spec, notes = self.figure_spec()
            except LabRefusal as exc:
                err = f"{exc.parameter}: {exc}"
            self.notes = notes
            return {"spec": spec, "notes": notes, "overlay": self.overlay(), "channels": self.channels(), "error": err, "pulled": pulled}


MAX_NAME = 80                                               # lab_core._check_result_name: 1 ... 80 characters


def same_unit_notes(entries) -> tuple:
    """The notes of a selection whose traces share an axis unit but not a physical meaning: different signal planes (an RF-port voltage next to a baseband voltage), different frequency
    quantities (beat, Doppler, mechanical f_m, RF). A note, not a refusal: the comparison of shapes is legitimate, the identification of the quantities is not."""
    ents = [e for e in entries if not e.plane]
    out = []
    planes = sorted({signal_plane_of(e) for e in ents if signal_plane_of(e)})
    if len(planes) > 1:
        out.append("same unit does not mean same quantity: the selection mixes signals of different planes of the chain (" + "; ".join(planes) + "); their amplitudes are not the same physical quantity")
    freq = [e for e in ents if e.trace.x_unit == "Hz"]
    qs = sorted({quantity_of(e) for e in freq})
    if len(qs) > 1:
        out.append("the frequency axes mean different quantities (" + "; ".join(qs) + "): a beat frequency is not a Doppler frequency, and the mechanical frequency f_m of the oscillation "
                   "is not the Doppler frequency (f_D(t) = -2 v(t) / lambda varies with time at f_m)")
    return tuple(out)


def _safe_name(s: str) -> str:
    """A lab_core result name from free text: characters outside the accepted set and every run of underscores become ONE underscore (lab_core refuses a double underscore, the npz key
    separator), at most MAX_NAME characters. Never empty."""
    ok = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-. ()[]+")
    s = "".join(c if c in ok else "_" for c in s)
    while "__" in s:
        s = s.replace("__", "_")
    s = s[:MAX_NAME]
    return "scalar_" if s == "scalar" else (s or "trace")             # lab_core reserves the word 'scalar'


def unique_name(name: str, used: set) -> str:
    """`name` made unique within `used` (it is added there) by a numeric suffix `_2`, `_3`, ... that keeps the result within MAX_NAME characters and without a double underscore."""
    n, i = name, 2
    while n in used:
        suf = f"_{i}"
        n = name[:MAX_NAME - len(suf)].rstrip("_") + suf
        i += 1
    used.add(n)
    return n


def display_suffix(entry, transform: str = "as_displayed", preview: bool = False) -> str:
    """What a stored name must say about the DISPLAYED values: ' [dB]' / ' [rad]' / ' [deg]' when the view transform changed the unit, ' (real)' / ' (imag)' / ' (abs)' for a complex trace,
    '' for a real trace shown as it is and for a plane. A snapshot taken with another display option then does not share a name (it is listed as 'only in A / B', never subtracted as if it
    were the same quantity). With `preview` PREVIEW_SUFFIX is appended: an analytic theory preview is never stored under the name of a chain result."""
    return _display_suffix(entry, transform) + (PREVIEW_SUFFIX if preview else "")


def _display_suffix(entry, transform: str) -> str:
    if entry.plane:
        return ""
    tf = _effective_transform(entry, transform)
    unit = U.LineSpec(entry.trace, transform=tf).y_unit()
    if unit != entry.trace.y_unit:
        return f" [{unit}]"
    if np.iscomplexobj(entry.trace.y):
        return f" ({tf})"
    return ""


def trace_name(e, transform: str = "as_displayed", preview: bool = False) -> str:
    """The lab_core result name of a registered trace as displayed: `<block>.<plot id>.<label>` + `display_suffix`, restricted to the characters lab_core accepts in a result name
    (`_safe_name`: no double underscore, at most MAX_NAME characters; the suffix is kept when the label is truncated)."""
    ds = display_suffix(e, transform, preview)
    suf = _safe_name(ds) if ds else ""
    return _safe_name(f"{e.block}.{e.plot_id}.{e.label}")[:MAX_NAME - len(suf)].rstrip("_") + suf


# ====================================================================================================== the figure of the oscilloscope / comparison
def _clean_empty_unit_labels(fig) -> int:
    """Remove the empty parentheses `lab_ui.build_figure` writes after a y label when the unit is dimensionless ('1' and '' have no axis unit: 'normalised ()'). Returns the number of
    labels changed. Cosmetic: only a label that ends with ' ()' is touched; no data, tick or limit is read or written."""
    n = 0
    for ax in fig.axes:
        t = ax.get_ylabel()
        if t.endswith(" ()"):
            ax.set_ylabel(t[:-3])
            n += 1
    return n


class DimensionlessFigureView(U.FigureView):
    """`lab_ui.FigureView` whose PNG has no '()' after the y label of a dimensionless trace (round-4 review ui-A2a-N01).
    CAUSE: `lab_ui.build_figure` writes `f"{label} ({unit})"` and the display unit of the dimensionless unit '1' is '' (lab_ui `_axis_factor`), so the single-panel overlay of normalised traces
    (`ylabel='normalised'`, `Oscilloscope` peak / range normalisation) and every panel of a normalised stack was drawn as 'normalised ()'. The lasting fix is one line in lab_ui (OPEN, not an A2a file,
    DECISIONS_PENDING); this subclass draws the same figure through `lab_ui.build_figure` and removes the empty parentheses before the PNG is saved. Everything else (window, cursor, overlay,
    hidden lines, size) is the parent's: the render only differs in that label. When lab_ui is fixed the cleaner finds nothing to change."""

    def _render(self):
        if self.spec is None:
            return
        if not self.active:
            self._dirty = True
            self._update_flag()
            return
        self._dirty = False
        x0, x1 = self.xlim()
        cx = self.cursor_x
        fig = U.build_figure(self.spec, xlim=(x0, x1), cursor_x=cx, overlay=self.overlay, hidden=self.hidden, size_px=self.size_px)
        _clean_empty_unit_labels(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=fig.dpi)
        self._png = buf.getvalue()
        self.renders += 1
        self.image.value = self._png
        self.window_label.value = f'<span style="font-size:90%">window: {U._esc(U.eng_format(x0, self.spec.x_unit))} &hellip; {U._esc(U.eng_format(x1, self.spec.x_unit))}</span>'
        self.readout_html.value = U.readout_html(self.readout_rows(), cx, self.spec.x_unit, self.overlay)


# ====================================================================================================== the widget panel
class OscilloscopePanel:
    """The widget of the oscilloscope: block filter, trace chooser (every registered trace with its compatibility), Add / Remove / Clear, mode (overlay / stack), normalisation, the
    channel table with each trace's status, and the FigureView (zoom, pan, cursor, readout). Tags: osc:block, osc:trace, osc:view-as, osc:add, osc:remove, osc:clear, osc:selected,
    osc:mode, osc:norm, osc:refresh, osc:load-plots, osc:message, osc:channels, osc:notes, osc:count, fig:osc:*, plot-text:osc.compare."""

    def __init__(self, osc: Oscilloscope, controller=None, *, size_px=(880, 0), loader=None, blocks=None):
        U._need_widgets()
        self.osc = osc
        self.controller = controller
        self.loader = loader
        self.blocks = tuple(blocks) if blocks is not None else L.BLOCKS
        self.size_px = size_px
        self._quiet = 0
        self._visible = True
        self._dirty = False
        self.errors = []
        self.last_refusal = None
        self.view = DimensionlessFigureView(name="osc", block="", controller=None, size_px=size_px, publish=False)
        self.view.set_overlay(None, render=False)
        self._to_empty()
        self.block_dd = U.tag(W.Dropdown(options=[("all blocks", "")] + [(f"{b} {L.BLOCK_TITLES[b]}", b) for b in self.blocks], value="", description="block", layout=U._layout(width="300px")),
                              "osc:block")
        self.trace_dd = U.tag(W.Dropdown(options=[("(no registered trace yet)", "")], value="", description="trace", layout=U._layout(width="760px"),
                                         style={"description_width": "60px"}), "osc:trace")
        self.view_as = U.tag(W.Dropdown(options=[(v.replace("_", " "), v) for v in VIEW_TRANSFORMS], value="as_displayed", description="view as", layout=U._layout(width="230px")), "osc:view-as")
        self.add_button = U.tag(W.Button(description="Add trace", button_style="primary", layout=U._layout(width="120px"),
                                         tooltip="select this registered trace for the oscilloscope (display only; the laboratory configuration is not changed)"), "osc:add")
        self.selected_dd = U.tag(W.Dropdown(options=[("(none selected)", "")], value="", description="selected", layout=U._layout(width="520px")), "osc:selected")
        self.remove_button = U.tag(W.Button(description="Remove", layout=U._layout(width="100px")), "osc:remove")
        self.clear_button = U.tag(W.Button(description="Clear", layout=U._layout(width="100px")), "osc:clear")
        self.refresh_button = U.tag(W.Button(description="Refresh", layout=U._layout(width="100px"),
                                             tooltip="ask the scope panels to redraw the selected traces and rebuild the figure"), "osc:refresh")
        self.load_button = U.tag(W.Button(description="Register all plots of the scopes", layout=U._layout(width="250px"), disabled=loader is None,
                                          tooltip="draw every plot of every scope once, so that all their traces can be chosen here (a scope draws only its open tab by itself)"),
                                 "osc:load-plots")
        self.mode_tb = U.tag(W.ToggleButtons(options=list(MODES), value="overlay", description="layout", layout=U._layout(width="400px"),
                                             tooltips=["one axes, one y unit", "one panel per trace, shared x axis, any y units"]), "osc:mode")
        self.norm_tb = U.tag(W.ToggleButtons(options=list(NORMALIZATIONS), value="none", description="normalise", layout=U._layout(width="620px"),
                                             tooltips=["as drawn by the scope", "y / max|y| (unit 1); a trace shown in dB becomes dB re peak (maximum 0 dB); an offset is kept",
                                                       "(y - min) / (max - min) (unit 1): the one for a trace with an offset, such as a swept frequency"]), "osc:norm")
        self.count = U._html("", "osc:count")
        self.message = U._html("", "osc:message")
        self.channels_html = U._html("", "osc:channels")
        self.notes_html = U._html("", "osc:notes")
        self.caption = U._html("", "osc:caption")
        self.explanation = U.plot_explanation(OSC_PLOT_TEXT)
        head = W.HTMLMath(value="<h3>Global comparative oscilloscope</h3><p><b>Objective.</b> Compare signals of any two blocks of the chain on one axis, see how a parameter change "
                                "moves them downstream, and read their values at a cursor.</p><p><b>Rules.</b> Same domain only (time with time, frequency with frequency); one y unit in "
                                "overlay (otherwise stack or normalise); nothing is resampled; a trace of an obsolete configuration is drawn with a STALE watermark and listed as such. "
                                "Selecting a trace never changes the radar configuration.</p>")
        U.tag(head, "osc:header")
        rows = [W.HBox([self.block_dd, self.trace_dd], layout=U._layout(flex_flow="row wrap", align_items="center")),
                W.HBox([self.view_as, self.add_button, self.load_button, self.count], layout=U._layout(flex_flow="row wrap", align_items="center")),
                W.HBox([self.selected_dd, self.remove_button, self.clear_button, self.refresh_button], layout=U._layout(flex_flow="row wrap", align_items="center")),
                W.HBox([self.mode_tb, self.norm_tb], layout=U._layout(flex_flow="row wrap", align_items="center"))]
        self.widget = U.tag(W.VBox([head] + rows + [self.message, self.channels_html, self.notes_html, self.caption, self.view.widget, self.explanation]), "osc:panel")
        self.block_dd.observe(lambda ch: self._rebuild_choices(), names="value")
        self.trace_dd.observe(lambda ch: None, names="value")
        self.add_button.on_click(lambda _b: self.add_current())
        self.remove_button.on_click(lambda _b: self.remove_current())
        self.clear_button.on_click(lambda _b: self.clear())
        self.refresh_button.on_click(lambda _b: self.refresh())
        self.load_button.on_click(lambda _b: self.load_all())
        self.mode_tb.observe(self._mode_changed, names="value")
        self.norm_tb.observe(self._norm_changed, names="value")
        self.view_as.observe(lambda ch: self._rebuild_choices(), names="value")
        osc.registry.subscribe(self._registry_changed)
        if controller is not None:
            controller.store.subscribe(self._store_changed)
            for w in U.walk(self.widget):
                t = getattr(w, "_lab_tag", None)
                if t:
                    controller._tags[t] = w
        self._rebuild_choices()
        self.refresh(pull=False)

    # ---------------------------------------------------------------- scheduling
    def _schedule(self):
        c = self.controller
        if c is None:
            return
        c.debouncer.call(("osc", "refresh"), self._scheduled)

    def _scheduled(self):
        self.refresh()

    def _registry_changed(self, _reg):
        if self.osc.selection or self._choices_stale():
            self._schedule()

    def _store_changed(self, _ch):
        # a configuration change makes the selected traces STALE at once (the watch compares the hash): flag the figure now, rebuild after the debounce
        if self.osc.selection:
            with UI_LOCK:
                try:
                    self._apply_overlay()
                except Exception as exc:                        # never abort the controller's state-change callback
                    self.errors.append(("store", f"{type(exc).__name__}: {exc}"))
            self._schedule()

    def _choices_stale(self) -> bool:
        return True

    def set_visible(self, on: bool):
        """The shell shows / hides the tab: a hidden oscilloscope is not repainted (the figure is drawn when shown)."""
        with UI_LOCK:
            self._visible = bool(on)
            self.view.suspend(not on)
            if on and self._dirty:
                self.refresh()

    # ---------------------------------------------------------------- widget -> model
    def _mode_changed(self, ch):
        if self._quiet:
            return
        self._act(lambda: self.osc.set_mode(ch["new"]), revert=(self.mode_tb, ch["old"]))

    def _norm_changed(self, ch):
        if self._quiet:
            return
        self._act(lambda: self.osc.set_normalization(ch["new"]), revert=(self.norm_tb, ch["old"]))

    def _act(self, fn, revert=None):
        with UI_LOCK:
            try:
                fn()
                self.last_refusal = None
                self.message.value = ""
                self.refresh()                                  # a user action redraws at once (registry / store events are debounced)
            except LabRefusal as exc:
                self.last_refusal = (exc.parameter, str(exc))
                txt = str(exc)
                self.message.value = U.chip_html("REFUSED", txt if txt.startswith(str(exc.parameter)) else f"{exc.parameter}: {txt}")      # LabRefusal.__str__ already names its parameter
                if revert is not None:
                    w, old = revert
                    self._quiet += 1
                    try:
                        w.value = old
                    finally:
                        self._quiet -= 1
                return False
            return True

    def add_current(self):
        key = self.trace_dd.value
        if not key:
            self.message.value = U.chip_html("REFUSED", "key: no trace is chosen")
            self.last_refusal = ("key", "no trace is chosen")
            return False
        return self._act(lambda: self.osc.add(key, self.view_as.value))

    def remove_current(self):
        key = self.selected_dd.value
        if not key:
            return False
        return self._act(lambda: self.osc.remove(key))

    def clear(self):
        return self._act(self.osc.clear)

    def load_all(self):
        """Draw every plot of the scopes once (the `loader` of the shell) so that all their traces are registered, then refresh the chooser."""
        if self.loader is None:
            self.message.value = U.chip_html("REFUSED", "loader: this oscilloscope has no scope panels to load")
            return 0
        with UI_LOCK:
            n = self.loader(self.blocks)
            self._rebuild_choices()
            self.message.value = U.chip_html("INFO", f"{n} scope plot(s) drawn; {len(self.osc.available())} traces are registered")
            return n

    # ---------------------------------------------------------------- model -> widget
    def _rebuild_choices(self):
        with UI_LOCK:
            blk = self.block_dd.value or None
            av = self.osc.available(blk)
            opts = []
            for c in av:
                ok, par, why = self.osc.compatibility(c.key, self.view_as.value) if not c.selected else (True, "", "")
                tag_txt = "  [selected]" if c.selected else ("" if ok else f"  [not compatible: {par}]")
                st = "" if c.status == "CURRENT" else "  (STALE)"
                opts.append((c.text + tag_txt + st + ("  [theory preview]" if c.preview else ""), c.key))
            self._quiet += 1
            try:
                cur = self.trace_dd.value
                self.trace_dd.options = opts or [("(no registered trace yet)", "")]
                keys = [k for _, k in opts]
                self.trace_dd.value = cur if cur in keys else (keys[0] if keys else "")
                self.count.value = f'<span style="font-size:90%">{len(av)} registered trace(s) {"of " + blk if blk else "in the laboratory"}; {len(self.osc.selection)} selected</span>'
                chans = self.osc.channels()
                sopts = [(f"{c.label}  [{c.block or '?'}]", c.key) for c in chans]
                cur2 = self.selected_dd.value
                self.selected_dd.options = sopts or [("(none selected)", "")]
                skeys = [k for _, k in sopts]
                self.selected_dd.value = cur2 if cur2 in skeys else (skeys[0] if skeys else "")
            finally:
                self._quiet -= 1

    def _apply_overlay(self):
        ov = self.osc.overlay()
        if self.view.spec is not None:
            self.view.set_overlay(ov)
        self._channels_table()
        self._update_message(self.osc.channels())

    def _update_message(self, chans):
        """The chips under the controls: traces that are MISSING (not drawn) or STALE (drawn from an obsolete configuration); a refusal text of the last action is kept until a trace status replaces it."""
        missing = [c for c in chans if c.status == "MISSING"]
        stale = [c for c in chans if c.status == "STALE"]
        msgs = []
        if missing:
            msgs.append(U.chip_html("REFUSED", "MISSING and not drawn: " + ", ".join(c.label for c in missing)))
        if stale:
            msgs.append(U.chip_html("STALE", "drawn from an obsolete configuration: " + ", ".join(c.label for c in stale)))
        if msgs:
            self.message.value = " ".join(msgs)
        elif self.last_refusal is None:
            self.message.value = ""

    def _channels_table(self):
        chans = self.osc.channels()
        if not chans:
            self.channels_html.value = '<div style="font-size:90%">no trace selected</div>'
            return
        rows = []
        for c in chans:
            col = U.color_for(c.label)
            st = U.chip_html(c.status if c.status != "MISSING" else "NOT_COMPUTED", "" if c.status == "CURRENT" else c.reason, title=c.reason) if c.status != "CURRENT" else U.chip_html("CURRENT")
            if c.status == "MISSING":
                st = U.chip_html("REFUSED", "MISSING: " + c.reason)
            if c.preview:
                st += f' <span data-role="preview" title="{U._esc(c.preview)}"><b>THEORY PREVIEW</b>: not a chain result</span>'
            cell = lambda s: f'<td style="padding:2px 14px 2px 0">{s}</td>'
            rows.append(f'<tr class="lab-osc-row" data-key="{U._esc(c.key)}" data-status="{c.status}">' + cell(f'<span style="color:{col}">&#9632;</span> <b>{U._esc(c.label)}</b>') + cell(U._esc(c.block or "?")) + cell(U._esc(c.signal_plane or "?")) + cell(U._esc(c.quantity or c.domain))
                        + cell(f'x [{U._esc(c.x_unit)}], y [{U._esc("norm" if c.normalized and c.y_unit == "1" else c.y_unit)}]') + cell(U._esc(c.transform)) + cell(st) + "</tr>")
        th = lambda s: f'<th align="left" style="padding:2px 14px 2px 0">{s}</th>'
        self.channels_html.value = ('<table class="lab-osc-table" style="font-size:90%;border-collapse:collapse"><tr>' + th("trace") + th("block") + th("signal plane") + th("x means") + th("units") + th("view") + th("status")
                                    + "</tr>" + "".join(rows) + "</table>")

    def _to_empty(self):
        v = self.view
        v.spec = None
        v.overlay = None
        v.hidden.clear()
        v.image.value = U.placeholder_png(self.size_px, "no trace selected")
        v.readout_html.value = ""
        v.checks_box.children = ()
        v.window_label.value = ""
        v._update_flag()
        if hasattr(self, "caption"):
            self.caption.value = ""

    def refresh(self, pull: bool = True) -> dict:
        """Pull the redraws the selected traces need, rebuild the model figure and draw it (a hidden panel only marks itself dirty)."""
        with UI_LOCK:
            self._rebuild_choices()
            res = self.osc.refresh(pull=pull)
            self._channels_table()
            notes = list(res["notes"])
            if res["error"]:
                self.message.value = U.chip_html("REFUSED", res["error"])
                self._to_empty()
                self.notes_html.value = ""
                return res
            spec = res["spec"]
            if spec is None:
                self._to_empty()
                self.notes_html.value = ""
                return res
            if not self._visible:
                self._dirty = True
            else:
                self._dirty = False
            ov = res["overlay"]
            try:
                self.view.set_spec(spec, overlay=ov)
            except LabRefusal as exc:
                self.errors.append(("figure", str(exc)))
                self.message.value = U.chip_html("REFUSED", f"{exc.parameter}: {exc}")
                self._to_empty()
                return res
            self.caption.value = f'<div class="lab-osc-caption" style="font-size:92%"><b>{U._esc(spec.title)}</b></div>'              # what the figure shows NOW (layout, normalisation), also in text
            self._update_message(res["channels"])
            self.notes_html.value = '<ul style="font-size:88%;margin:2px 0">' + "".join(f"<li>{U._esc(n)}</li>" for n in notes) + "</ul>" if notes else ""
            return res

    # ---------------------------------------------------------------- inspection helpers (tests, notebooks)
    def readout(self) -> list:
        """The cursor readout rows of the displayed figure (lab_ui.ReadoutRow, nearest sample of each visible trace)."""
        return self.view.readout_rows()


__all__ = ["LABEL", "OSC_VERSION", "MODES", "NORMALIZATIONS", "VIEW_TRANSFORMS", "MAX_CHANNELS", "Oscilloscope", "OscilloscopePanel", "RegistryWatch", "ChannelInfo", "build_overlay_spec",
           "domain_of", "signal_plane_of", "quantity_of", "displayed_trace", "display_suffix", "same_unit_notes", "unique_name", "trace_name", "OSC_PLOT_TEXT", "UNITS", "KINDS", "CONVENTIONS", "VALIDITY_NOTE",
           "DOMAIN_NAMES", "SIGNAL_PLANES", "MAX_NAME"]



