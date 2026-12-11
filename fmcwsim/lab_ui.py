"""Phase A / A0b - the reusable UI layer of the FMCW EduSim laboratory (fmcwsim/lab_ui.py). SYNTHETIC.

NO scientific computation lives here. This module turns the state / dependency / validation logic of `lab_core` into widgets and PNG figures:

1. CONTROL FACTORY: `ControlSpec` (built from `lab_core.field_registry`) -> ipywidgets control rows registered in a `LabController`; widget -> LabState field -> invalidated
   blocks; debounced automatic updates for the 'auto' cost class, an explicit Run button for the 'run' class, a STALE / CURRENT badge and a 'last computed for configuration
   hash ...' footer per block, status chips (REFUSED / NOT_EVALUATED / MODEL / DERIVED_CONDITIONAL / SUPPORTED), inactive fields disabled with the reason, a reset button.
2. `TargetTable`: add / remove / enable / edit target rows (the motion kind switches the visible fields) and the 0.2 Hz reference button.
3. FIGURES: `FigureSpec` / `PanelSpec` / `LineSpec` -> `render_png` (matplotlib Agg, no pyplot) -> `FigureView` (widgets.Image + x-zoom range slider, +/- and pan buttons,
   reset, a CURSOR slider with a nearest-sample readout of every visible trace with units, a STALE / REFUSED watermark) and the `TraceRegistry` that feeds the global oscilloscope.
4. EXPLANATION PANELS: `ScopeText` / `PlotText` (the seven-item explanation of every plot) rendered with HTMLMath and collapsed Accordions.
5. COLAB GUARD: `check_environment` / `guard_setup` (ipywidgets >= 7.7 supported, < 7.7 or missing -> explicit message, never a silent blank; ipywidgets >= 8 in Colab ->
   the guarded custom widget manager of NB-SIM, COLAB-04) and `show` (a widget display whose text/plain fallback is a message, not an empty cell).

ipywidgets API: only classes and traits that exist in 7.7 AND 8.x (WIDGET_CLASSES_USED); the 8-only `tooltip` trait is set through `_tip` only when the trait exists.
Compute layer: callbacks do (1) read the widget into the shared LabState (`LabStore.set`), (2) call the registered compute function, (3) render. Estimators consume only the
digitalized record: the ground truth is a separate object of the compute layer and never passes through this module.

SIGNED CONVENTIONS (project): R(t) radar-target range, v = dR/dt > 0 RECEDING; f_D = -2 v / lambda; f_b = -S tau + f_D; I/Q line at +f_b; echo phase = -4 pi R / lambda;
the oscillation frequency f_m is MECHANICAL, not Doppler. All data are SI base units; engineering prefixes only in labels and readouts. Notes: build_lab/A0b/IMPLEMENTATION_NOTES.md.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import html
import importlib.metadata
import io
import math
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from . import lab_core as L
from .lab_core import LabRefusal

try:                                                   # the pure functions (render_png, readouts, texts, guard) work without ipywidgets
    import ipywidgets as W
except ImportError:                                    # pragma: no cover - exercised through check_environment(versions=...)
    W = None

LABEL = "SYNTHETIC"
UI_VERSION = "lab-ui/1"
STATUS_ORDER = ("REFUSED", "NOT_EVALUATED", "DERIVED_CONDITIONAL", "MODEL", "SUPPORTED")
RUNTIME_STATUSES = ("CURRENT", "STALE", "NOT_COMPUTED", "RUNNING", "ERROR")
UNITS = MappingProxyType({"x": "SI base unit of the trace (labels carry the engineering prefix)", "y": "SI base unit of the trace", "debounce_s": "s",
                          "cursor": "fraction (0 ... 1) of the visible x window", "xrange": "fraction (0 ... 1) of the full x extent"})
KINDS = MappingProxyType({"widget_state": "parameter (mirrors a LabState field)", "readout": "nearest-sample value of the displayed trace (copy of the data)",
                          "png": "representation (no data of its own)", "status": "indicator"})
CONVENTIONS = MappingProxyType({
    "signs": L.CONVENTIONS["signs"], "oscillation": L.CONVENTIONS["oscillation"],
    "stale": "a result is CURRENT only if its block hash is the hash of the displayed configuration; otherwise the figure carries a STALE watermark and the badge says STALE",
    "refusals": "REFUSED / NOT_EVALUATED blocks are not run; their plots carry a REFUSED / NOT EVALUATED watermark; nothing is certified",
    "cursor": "the readout reports the NEAREST SAMPLE of each trace (no interpolation) with its own x value",
    "widgets": "ipywidgets >= 7.7 API subset (WIDGET_CLASSES_USED); real Colab / ipywidgets 7.7.1 is NOT TESTED here (PENDING)"})
VALIDITY_NOTE = ("SYNTHETIC. This module draws and routes; it computes nothing scientific. Readouts are nearest-sample copies of the data. Display scaling and decimation are "
                 "display arithmetic only. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT TESTED here (PENDING).")

WIDGET_CLASSES_USED = ("Accordion", "Button", "Checkbox", "Dropdown", "FloatLogSlider", "FloatSlider", "FloatText", "HBox", "HTML", "HTMLMath", "Image", "IntRangeSlider",
                       "IntSlider", "IntText", "Label", "Layout", "Tab", "Text", "ToggleButtons", "VBox")

# ====================================================================================================== formatting helpers (display arithmetic only)
_PREFIX = {-24: "y", -21: "z", -18: "a", -15: "f", -12: "p", -9: "n", -6: "µ", -3: "m", 0: "", 3: "k", 6: "M", 9: "G", 12: "T", 15: "P"}
NO_PREFIX_UNITS = frozenset({"", "1", "dB", "dBi", "dBm", "rad", "deg", "%", "ohm", "V/V", "counts", "LSB", "bit", "bits", "sample", "samples", "bin", "bins"})
NO_PREFIX_TOKENS = ("dB", "LSB", "counts", "bit")          # a unit that CONTAINS one of these is a ratio / a count: 'dBc/Hz', 'dBFS', 'counts/s' (a prefix would read 'mdBc/Hz', 'mLSB')


def prefix_for(value: float) -> tuple:
    """(factor, prefix): display value = SI value * factor, e.g. 2.1475e9 -> (1e-9, 'G')."""
    v = abs(float(value)) if value is not None else 0.0
    if not math.isfinite(v) or v == 0.0:
        return 1.0, ""
    e = int(math.floor(math.log10(v) / 3.0)) * 3
    e = max(-24, min(15, e))
    return (1.0 / 10.0 ** e if e >= 0 else 10.0 ** (-e)), _PREFIX[e]


def unit_takes_prefix(unit: str) -> bool:
    """True when an engineering prefix may be glued to the FRONT of `unit`. No prefix for: dimensionless / logarithmic / count units, powers ('m^2'), a unit that starts with a digit
    ('1/s', '1/V': 'k1/s' is malformed; the value is shown unscaled instead) and units that contain 'dB', 'LSB', 'counts' or 'bit' ('dBc/Hz', 'dBFS', 'counts/s')."""
    if unit in NO_PREFIX_UNITS or "^" in unit:
        return False
    if unit[:1].isdigit() or any(tok in unit for tok in NO_PREFIX_TOKENS):
        return False
    return True


def scaled_unit(unit: str, ref_value: float) -> tuple:
    """(factor, display unit): the engineering prefix for `ref_value` applied to the front of `unit` ('Hz' -> 'GHz'; 'Hz/V' -> 'MHz/V'; 'dB' unchanged)."""
    if not unit_takes_prefix(unit):
        return 1.0, ("" if unit == "1" else unit)
    f, p = prefix_for(ref_value)
    return f, p + unit


def eng_format(value, unit: str = "", sig: int = 4) -> str:
    """'1.5 GHz', '-3.2 mV', 'NaN'; complex values give 're +- j im'. Display only."""
    if isinstance(value, (complex, np.complexfloating)):
        return f"{eng_format(value.real, unit, sig)} {'+' if value.imag >= 0 else '-'} j{eng_format(abs(value.imag), unit, sig)}"
    v = float(value)
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return ("-" if v < 0 else "") + "inf" + (f" {unit}" if unit else "")
    if v == 0.0:
        return "0" + (f" {unit}" if unit and unit != "1" else "")
    if not unit_takes_prefix(unit):
        txt = f"{v:.{sig}g}"
        return txt + (f" {unit}" if unit and unit != "1" else "")
    e = max(-24, min(15, int(math.floor(math.log10(abs(v)) / 3.0)) * 3))
    txt = f"{v / 10.0 ** e:.{sig}g}"
    if abs(float(txt)) >= 1000.0 and e < 15:                         # rounding crossed the next prefix (999.96 m -> 1 km would otherwise print '1000 m')
        e += 3
        txt = f"{v / 10.0 ** e:.{sig}g}"
    return f"{txt} {_PREFIX[e]}{unit}"


def clean_float(x: float) -> float:
    """15-significant-digit representation of x (removes the round-trip error of display scaling, so an unchanged control never moves a hash)."""
    return float(f"{float(x):.15g}")


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _humanize(name: str) -> str:
    base = re.sub(r"_(hz|s|m|v|db|dbi|rad|deg|mps|ohm|m2|hz_per_v|v2_hz|hz_per_s)$", "", name)
    return base.replace("_", " ")


# ====================================================================================================== status chips
STATUS_STYLE = MappingProxyType({
    "REFUSED": ("#b3261e", "#ffffff"), "NOT_EVALUATED": ("#7a5200", "#fff3cd"), "DERIVED_CONDITIONAL": ("#5b3a8c", "#ece3f7"),
    "MODEL": ("#0b4f8a", "#dcecfa"), "SUPPORTED": ("#1e6b34", "#dff3e4"),
    "CURRENT": ("#1e6b34", "#dff3e4"), "STALE": ("#8a4b00", "#ffe3b8"), "NOT_COMPUTED": ("#555555", "#e6e6e6"), "RUNNING": ("#0b4f8a", "#dcecfa"),
    "ERROR": ("#ffffff", "#7a0000"), "INFO": ("#444444", "#eeeeee")})
STATUS_MEANING = MappingProxyType({
    "REFUSED": "the engine / the laboratory refuses this combination (the named parameter is shown); it is not run",
    "NOT_EVALUATED": "no evaluation is made (reason shown): an upstream block is refused, or the run decides",
    "DERIVED_CONDITIONAL": "valid only under the derived conditions of the scientific notebooks (oscillating rows); never a certified bound",
    "MODEL": "a modelled quantity (patterns, impairments, estimator uncertainties), not a measurement",
    "SUPPORTED": "supported by the validated chain; still SYNTHETIC",
    "CURRENT": "the displayed result was computed for exactly the displayed configuration",
    "STALE": "the displayed result belongs to an OBSOLETE configuration and must not be read as current",
    "NOT_COMPUTED": "no result yet for this block",
    "RUNNING": "a computation is in progress", "ERROR": "the computation failed (message shown); no result is displayed as current"})


RUNTIME_ONLY_NOTE = ("Pre-run validation predicts what the controls decide. Data-dependent refusals (the time-base guard of jitter / aperture samples, f_s against the noise bandwidth, "
                     "identifiability of a DC fit on a short arc) appear only when the block runs, with the engine's named parameter.")

# The verdicts of the VALIDITY CONDITIONS of the scopes (VAL fix ped-VAL-07): scopes 1-3 and 7-9 print SATISFIED / NOT_SATISFIED, scopes 4-6 the project vocabulary of ext_reference
# (OK / MARGINAL / VIOLATED). They are the same logic under two spellings; the severities and bases of scopes 7-9 qualify a condition, they are not verdicts.
VERDICT_MEANING = MappingProxyType({
    "SATISFIED (= OK)": "the condition holds for the displayed configuration, with margin",
    "MARGINAL": "the condition holds, but by less than the stated margin (scopes 4-6; for example within a factor 2 of its edge): a small change can violate it",
    "NOT_SATISFIED (= VIOLATED)": "the condition does not hold: a conclusion that relies on it is unsupported (the cell or the message says which)",
    "NOT_APPLICABLE": "the condition does not apply to this configuration (a disabled block, another waveform or route)",
    "NOT_EVALUATED": "the laboratory cannot evaluate it here: a needed quantity or an upstream result is missing (the reason is shown)",
    "hard / advisory": "scopes 7-9 severity: a hard condition makes the result wrong when violated; an advisory one limits how it may be interpreted",
    "EXACT / DERIVED / POLICY / EMPIRICAL": "scopes 7-9 basis: an exact relation, a derived (conditional) bound, a project policy, or a measured behaviour of this machine"})


def chip_html(status: str, text: str = "", *, title: str = "") -> str:
    bg, fg = STATUS_STYLE.get(status, STATUS_STYLE["INFO"])
    label = status.replace("_", " ")
    body = f"{label}" + (f": {_esc(text)}" if text else "")
    t = _esc(title or STATUS_MEANING.get(status, ""))
    return (f'<span class="lab-chip lab-chip-{_esc(status)}" title="{t}" style="background:{bg};color:{fg};border-radius:4px;padding:1px 6px;font-size:90%;'
            f'font-family:sans-serif;white-space:normal">{body}</span>')


# ====================================================================================================== widget helpers (7.7 / 8.x compatible)
def _need_widgets():
    if W is None:
        raise LabRefusal("ipywidgets", "ipywidgets is not installed: the widget layer is unavailable (pip install 'ipywidgets>=7.7')")


def tag_class(tag: str) -> str:
    """The DOM class of a tag (stable CSS selector for the browser tests)."""
    return "lab-tag-" + re.sub(r"[^A-Za-z0-9_-]", "_", tag)


def tag(widget, name: str):
    """Mark a widget with a stable tag (python attribute `_lab_tag` and a DOM class) so the kernel and browser harnesses can find it."""
    widget.add_class(tag_class(name))
    widget._lab_tag = name
    return widget


def walk(root):
    """Every widget below `root` (inclusive), depth first, through `.children`."""
    stack = [root]
    seen = set()
    while stack:
        w = stack.pop(0)
        if id(w) in seen:
            continue
        seen.add(id(w))
        yield w
        stack = list(getattr(w, "children", ()) or ()) + stack


def find_tagged(root, name: str):
    for w in walk(root):
        if getattr(w, "_lab_tag", None) == name:
            return w
    return None


def _tip(widget, text: str):
    """Tooltip: the 8.x `tooltip` trait, else the 7.x `description_tooltip`, else nothing (the unit label carries a title attribute)."""
    names = widget.trait_names()
    if "tooltip" in names:
        widget.tooltip = text
    elif "description_tooltip" in names:
        widget.description_tooltip = text


def _layout(**kw):
    return W.Layout(**kw)


def _html(value="", tag_name=None, **kw):
    _need_widgets()
    w = W.HTML(value=value, **kw)
    if tag_name:
        tag(w, tag_name)
    return w


# ====================================================================================================== debouncer
class Debouncer:
    """Coalescing delayed call. `call(key, fn)` (re)schedules `fn` after `delay_s`; a newer call with the same key replaces the pending one. backend: 'asyncio' (the running loop's
    call_later: the kernel's own loop, so widget updates stay on the main thread), 'thread' (threading.Timer) or 'manual' (only `flush`); 'auto' uses the running loop when there
    is one, else a Timer. `flush()` runs the pending calls now (tests, shutdown). Exceptions are recorded in `errors` AND passed to `on_error(exc)` when set (the
    `LabController` sets it to a user-visible error message); they are never swallowed."""

    def __init__(self, delay_s: float = 0.25, backend: str = "auto"):
        if backend not in ("auto", "asyncio", "thread", "manual"):
            raise LabRefusal("backend", f"must be one of auto/asyncio/thread/manual, got {backend!r}")
        if not (isinstance(delay_s, (int, float)) and delay_s >= 0.0):
            raise LabRefusal("delay_s", f"must be >= 0, got {delay_s!r}")
        self.delay_s = float(delay_s)
        self.backend = backend
        self._pending = {}
        self._handles = {}
        self._lock = threading.RLock()
        self.errors = []
        self.on_error = None               # callable(exc) -> None: the surface of a failed debounced call
        self.fired = 0

    def call(self, key, fn):
        with self._lock:
            self._cancel_handle(key)
            token = object()
            self._pending[key] = (fn, token)
            be = self.backend
            if be == "auto":
                try:
                    asyncio.get_running_loop()
                    be = "asyncio"
                except RuntimeError:
                    be = "thread"
            if be == "asyncio":
                loop = asyncio.get_running_loop()
                self._handles[key] = loop.call_later(self.delay_s, self._fire, key, token)
            elif be == "thread":
                t = threading.Timer(self.delay_s, self._fire, args=(key, token))
                t.daemon = True
                self._handles[key] = t
                t.start()

    def _cancel_handle(self, key):
        h = self._handles.pop(key, None)
        if h is not None:
            h.cancel()

    def _fire(self, key, token):
        with self._lock:
            ent = self._pending.get(key)
            if ent is None or ent[1] is not token:
                return
            del self._pending[key]
            self._handles.pop(key, None)
        self._run(ent[0])

    def _run(self, fn):
        try:
            fn()
            self.fired += 1
        except Exception as exc:                       # recorded and surfaced through `on_error`; never silent
            self.errors.append(exc)
            cb = self.on_error
            if cb is not None:
                try:
                    cb(exc)
                except Exception as exc2:              # the surface itself failed: keep both
                    self.errors.append(exc2)

    def pending(self) -> tuple:
        with self._lock:
            return tuple(self._pending)

    @property
    def idle(self) -> bool:
        return not self._pending

    def flush(self):
        with self._lock:
            items = list(self._pending.items())
            for k, _ in items:
                self._cancel_handle(k)
            self._pending.clear()
        for _, (fn, _) in items:
            self._run(fn)

    def cancel(self, key=None):
        with self._lock:
            for k in ([key] if key is not None else list(self._handles)):
                self._cancel_handle(k)
                self._pending.pop(k, None)
            if key is None:
                self._pending.clear()


# ====================================================================================================== ControlSpec
@dataclass(frozen=True)
class ControlSpec:
    """UI-agnostic description of one control (what a widget is built from). `path` is the LabState field; `unit` the SI unit of the state value; `display_unit` the unit the
    widget shows; state value = widget value * `scale` (scale = 1e9 for a GHz control, 1e-3 for ms). `block` the owning block (or
    'record' / 'meta'); `invalidates_*` the blocks a change makes obsolete (lab_core); `fmcw` the engine parameter; `widget` in {'auto','text','slider','logslider','dropdown',
    'toggle_buttons','checkbox'}; `slider` = (min, max, step) in DISPLAY units for 'slider' (the range widens, never clamps, when the state holds a value outside it)."""
    path: str
    label: str
    kind: str                                  # 'float' | 'int' | 'choice' | 'toggle' | 'text'
    unit: str = ""
    display_unit: str = ""
    scale: float = 1.0                         # state value = widget value * scale
    block: str = ""
    lo: object = None
    hi: object = None
    lo_open: bool = False
    hi_open: bool = False
    choices: object = None
    optional: bool = False
    default: object = None
    tooltip: str = ""
    fmcw: str = ""
    when: tuple = ()
    display_only: bool = False
    local: bool = False
    invalidates_integrated: tuple = ()
    invalidates_isolated: tuple = ()
    widget: str = "auto"
    slider: object = None
    width_px: int = 330
    meta: bool = False                         # mode / scale / name (not an engine field)
    label_px: int = 150                        # width of the description (label) column

    def invalidates(self, mode: str) -> tuple:
        return self.invalidates_integrated if mode == "integrated" else self.invalidates_isolated


_REGISTRY_CACHE = {}


def _registry_for(state):
    key = tuple(t.id for t in state.targets.targets)
    r = _REGISTRY_CACHE.get(key)
    if r is None:
        r = _REGISTRY_CACHE[key] = L.field_registry(state)
    return r


_META = {"mode": dict(kind="choice", choices=L.MODES, doc="isolated: a block is studied with the CANONICAL upstream blocks; integrated: every upstream block is yours"),
         "scale": dict(kind="choice", choices=L.SCALES, doc="Scene scale: lab-class example or the educationally scaled scene (c = 1000 m/s); changing it reloads the default scene of that scale"),
         "name": dict(kind="text", choices=None, doc="Display name of the configuration (never reaches the engine)")}


def control_spec(path: str, state=None, *, label=None, widget: str = "auto", display_unit=None, scale=None, slider=None, tooltip=None, width_px: int = 330, label_px: int = 150) -> ControlSpec:
    """Build the ControlSpec of a lab field path ('generator.f0_hz', 'targets[t1].range_m', 'record.fs_hz', 'mode', 'scale', 'name'). A field that does not exist is a
    LabRefusal naming the path. The display unit is the engineering prefix of the DEFAULT value (override with `display_unit` and `scale`)."""
    st = state if state is not None else L.default_state()
    if path in _META:
        m = _META[path]
        return ControlSpec(path=path, label=label or path, kind=m["kind"], choices=m["choices"], default=L.get_field(st, path), tooltip=tooltip or m["doc"], block="meta",
                           widget="toggle_buttons" if path == "mode" and widget == "auto" else widget, meta=True, width_px=width_px, label_px=label_px,
                           invalidates_integrated=L.invalidated_blocks(path, "integrated"), invalidates_isolated=L.invalidated_blocks(path, "isolated"))
    reg = _registry_for(st)
    info = reg.get(path)
    if info is None:
        L._parse_path(path)                                             # raises the precise LabRefusal for a malformed path
        raise LabRefusal(path, "no such field in this state (unknown target id?)")
    cur = L.get_field(st, path)
    if info.choices:                                                    # choice controls carry their raw choices; status labels are added by the controller
        kind = "choice"
    elif info.kind == "bool":
        kind = "toggle"
    elif info.kind == "int":
        kind = "int"
    elif info.kind == "float":
        kind = "float"
    else:
        kind = "text"
    factor, dunit = 1.0, ("" if info.unit == "1" else info.unit)
    if kind == "float":
        ref = cur if cur not in (None, 0.0) else (info.hi if isinstance(info.hi, (int, float)) and 0 < abs(info.hi) < 1e4 else 1.0)
        f, u = scaled_unit(info.unit, ref)
        factor, dunit = f, u
    if display_unit is not None:
        dunit = display_unit
    if scale is not None:
        factor = 1.0 / scale
    sc = clean_float(1.0 / factor) if kind == "float" else 1.0
    pk, _, pattr, pname, _t = L._parse_path(path)
    pm = (L.TargetSpec if pk == "targets" else L.RecordParams if pattr == "record" else L.BLOCK_CLASSES[pattr]).specs()[pname]
    return ControlSpec(path=path, label=label or _humanize(info.name) + (f" [{dunit}]" if dunit and kind in ("float", "int") else ""), kind=kind, unit=info.unit, display_unit=dunit,
                       scale=sc, block=info.block, lo=info.lo, hi=info.hi, lo_open=pm["lo_open"], hi_open=pm["hi_open"], choices=info.choices, optional=info.optional, default=cur, tooltip=tooltip or info.doc, fmcw=info.fmcw,
                       when=info.when, display_only=info.display_only, local=info.local, invalidates_integrated=info.invalidates_integrated,
                       invalidates_isolated=info.invalidates_isolated, widget=widget, slider=slider, width_px=width_px, label_px=label_px)


def _is_active(state, path: str) -> tuple:
    """(active, why) of a field path in `state`: an inactive field is ignored by the engine and by the hash."""
    kind, _, attr, fname, tid = L._parse_path(path)
    if kind in ("meta", "all"):
        return True, ""
    obj = None
    if kind == "targets":
        if fname is None:
            return True, ""
        obj = state.targets.by_id(tid)
    else:
        obj = getattr(state, attr)
    for a, vals in type(obj).specs()[fname]["when"]:
        if getattr(obj, a) not in vals:
            return False, f"inactive: needs {a} in {', '.join(map(str, vals))} (now {getattr(obj, a)})"
    return True, ""


ANGLE_NOTE = ("no effect on any block until tx.pattern or rx.pattern is selected: the angles enter the engine only through the antenna factor "
              "(they are still drawn where a scope shows the target geometry)")
ANGLE_NOTE_SHORT = "no effect until tx.pattern or rx.pattern is selected"          # the chip beside the control (the full ANGLE_NOTE is its tooltip)


def _angle_note(state, path: str) -> str:
    """The informational note of a target azimuth / elevation control while BOTH antenna patterns are 'none' (lab_core hashes the angles only where a pattern is in use), else ''."""
    kind, _, attr, fname, tid = L._parse_path(path)
    if kind == "targets" and fname in L.TARGET_ANGLE_FIELDS and state.tx.pattern == "none" and state.rx.pattern == "none":
        return ANGLE_NOTE
    return ""


# VAL2 fix ui-VALF-06: controls that are ACTIVE (their `when` holds) but act only under a further condition get the same short INFO chip as the target angles. Each rule is
# (predicate 'has no effect in this state', the note); verified against the engine (tests/test_lab_val2_fixes.py: the outputs do not change when the predicate holds and do change when it does not).
def _random_impairment_off(st) -> bool:
    return not (st.adc.dither_amplitude_lsb > 0.0 or st.adc.jitter_sigma_s > 0.0)


NO_EFFECT_RULES = MappingProxyType({
    "dsp.beat_sign": (lambda st: st.mixer.architecture == "iq", "no effect with an I/Q receiver: the beat-sign convention acts on a REAL record only"),
    "mixer.if_impedance_ohm": (lambda st: st.mixer.model != "conversion_gain", "no effect until mixer.model is conversion_gain (the multiplier has no IF port impedance)"),
    "adc.clock": (lambda st: st.adc.jitter_sigma_s <= 0.0, "no effect on the samples until the jitter is above 0 (it only gives Q an independent jitter stream)"),
    "adc.impairment_seed": (_random_impairment_off, "no effect until a random impairment is on (dither amplitude or jitter above 0)"),
    "adc.dither_subtractive": (lambda st: st.adc.dither_amplitude_lsb <= 0.0, "no effect until the dither amplitude is above 0"),
})


def _control_note(state, path: str) -> str:
    """The informational 'no effect until ...' note of an ACTIVE control (target angles, or a rule of NO_EFFECT_RULES), else ''."""
    note = _angle_note(state, path)
    if note:
        return note
    rule = NO_EFFECT_RULES.get(path)
    if rule is not None and rule[0](state):
        return rule[1]
    return ""


# ====================================================================================================== control rows
class ControlRow:
    """One control: widget + unit label (title = tooltip) + status chip, bound to a lab field path. Created by `LabController.make_control`."""

    def __init__(self, spec: ControlSpec, widget, unit_html, chip, box, to_state, to_widget, kind_widget: str):
        self.spec, self.widget, self.unit_html, self.chip, self.box = spec, widget, unit_html, chip, box
        self.to_state, self.to_widget, self.kind_widget = to_state, to_widget, kind_widget
        self.error = ""
        self.reason = ""                    # why the control is disabled / flagged ('' = nothing)
        self.flag_status = ""               # worst status of the findings that involve this control
        self.option_labels = None
        self.auto = None                    # Checkbox 'auto' of an OPTIONAL numeric field: checked = the state holds None (0 stays a legal value)
        self.hide_inactive = False          # True: the controller HIDES the row while the field is inactive (set by the panels of scopes 6-9) instead of leaving it grey
        self.hidden_by = {}                 # {key: reason}: why the row is NOT shown ('inactive': the engine ignores the field now; 'gate': behind its enabling box). Empty = shown
        self._visibility_listeners = []

    @property
    def path(self) -> str:
        return self.spec.path

    @property
    def hidden(self) -> bool:
        return bool(self.hidden_by)

    def set_hidden(self, key: str, reason=None) -> bool:
        """Hide the row under `key` (a non-empty `reason`) or release that key (None / ''); the row is shown only while NO key hides it. A hidden control is still a real field
        (its widget keeps its value and is disabled when inactive); only the layout changes. Returns True when the visibility of the row changed."""
        return _set_hidden(self, key, reason)

    def on_visibility(self, fn, owner=None):
        """Call `fn(row)` whenever the row is shown or hidden (the groups use it to hide themselves when every row is hidden). `owner` names who registered it, so that a panel that rebuilds
        its controls drops its own listeners (`drop_visibility_listeners`): the listeners of its old group boxes do not pile up on the rows that survive the rebuild."""
        _add_visibility_listener(self, fn, owner)

    def drop_visibility_listeners(self, owner):
        _drop_visibility_listeners(self, owner)

    @property
    def tag(self) -> str:
        return "ctl:" + self.spec.path

    def widget_value(self):
        return self.widget.value

    def state_value(self):
        """The state value the widgets currently express (None when the 'auto' box of an optional field is checked)."""
        if self.auto is not None and self.auto.value:
            return None
        return self.to_state(self.widget.value)

    def set_chip(self, status: str, text: str = "", title: str = ""):
        self.chip.value = chip_html(status, text, title=title) if status else ""

    def set_error_style(self, on: bool):
        try:
            self.widget.layout.border = "2px solid #b3261e" if on else ""
        except Exception:                                  # pragma: no cover - layout is always present
            pass


def _add_visibility_listener(row, fn, owner=None):
    fn._lab_owner = owner
    row._visibility_listeners.append(fn)


def _drop_visibility_listeners(row, owner):
    row._visibility_listeners[:] = [f for f in row._visibility_listeners if getattr(f, "_lab_owner", None) is not owner]


_VIS_BATCH = {"depth": 0, "pending": {}}


class visibility_batch:
    """Context manager: the visibility listeners that the `set_hidden` calls inside it would run are deferred and run ONCE each when the outermost batch ends. A synchronisation of every
    control of a scope toggles many rows; without it each group box and each list of hidden controls was rewritten once per toggled row (a burst of widget messages, review VAL3)."""

    def __enter__(self):
        _VIS_BATCH["depth"] += 1
        return self

    def __exit__(self, *exc):
        _VIS_BATCH["depth"] -= 1
        if _VIS_BATCH["depth"] == 0:
            pending, _VIS_BATCH["pending"] = _VIS_BATCH["pending"], {}
            if exc[0] is None:
                for fn, row in pending.values():
                    fn(row)
        return False


def _set_hidden(row, key: str, reason) -> bool:
    """The implementation of `ControlRow.set_hidden` (shared by every row-like object that has `.box`, `.hidden_by` and `._visibility_listeners`)."""
    was, before = bool(row.hidden_by), dict(row.hidden_by)
    if reason:
        row.hidden_by[key] = str(reason)
    else:
        row.hidden_by.pop(key, None)
    now = bool(row.hidden_by)
    if row.hidden_by == before:
        return False
    if now != was:
        row.box.layout.display = "none" if now else ""
    for fn in tuple(row._visibility_listeners):          # also when only the REASON of an already hidden row changed (the lists of hidden controls say it)
        if _VIS_BATCH["depth"]:
            _VIS_BATCH["pending"].setdefault(id(fn), (fn, row))        # inside a batch each listener runs ONCE at its end (a group or a list watching N rows is not rewritten N times)
        else:
            fn(row)
    return now != was


def bind_group_visibility(box, rows, extra=None, owner=None):
    """A group box (a VBox / HBox with a title) is hidden while EVERY one of its rows is hidden, shown again when one returns. `extra()` is called after each change (the Advanced
    accordion updates its title with it). Applied once now."""
    rows = tuple(rows)

    def _sync(_row=None):
        box.layout.display = "" if any(not r.hidden for r in rows) else "none"
        if extra is not None:
            extra()
    for r in rows:
        r.on_visibility(_sync, owner)
    _sync()


ESSENTIAL_MAX = 8                    # the most controls the always-open 'Essential' group of a scope may hold (a tested contract)


def advanced_title(title: str, rows) -> str:
    """The title of an 'Advanced parameters' accordion: how many of its rows are shown now and how many are hidden because they are inactive for the configuration (one wording for
    every scope: `advanced_accordion`, the scope-4 target editor of lab_view_b)."""
    rows = tuple(rows)
    shown = sum(1 for r in rows if not r.hidden)
    return f"{title} ({shown} shown" + (f", {len(rows) - shown} hidden: inactive for this configuration" if shown < len(rows) else "") + ")"


class PanelSlot:
    """B2a: the place of ONE control row in ONE panel (scopes 4 and 5). The row (`ControlRow`) may be shared with another scope (the rx.pol_* fields with scope 2, mixer.noise_seed
    with scope 6, the target angles with scopes 2 / 3); the slot is this panel's own container around it, so the panel HIDES the control (inactive for the configuration, or without
    effect yet) without changing how another scope shows the same widget: the row itself is never hidden here (it keeps its disabled state and INFO chip). The same row-like contract as
    `ControlRow` for `bind_group_visibility`, `advanced_accordion`, `hidden_controls_html`: `.box`, `.hidden`, `.hidden_by`, `set_hidden`, `on_visibility`,
    `drop_visibility_listeners`, `.spec`, `.row`."""

    def __init__(self, row, *, tag_name: str = ""):
        _need_widgets()
        self.row = row
        self.spec = row.spec
        self.box = W.HBox([row.box], layout=_layout(display=""))
        if tag_name:
            tag(self.box, tag_name)
        self.hidden_by = {}
        self._visibility_listeners = []

    @property
    def path(self) -> str:
        return self.spec.path

    @property
    def hidden(self) -> bool:
        return bool(self.hidden_by)

    def set_hidden(self, key: str, reason=None) -> bool:
        return _set_hidden(self, key, reason)

    def on_visibility(self, fn, owner=None):
        _add_visibility_listener(self, fn, owner)

    def drop_visibility_listeners(self, owner):
        _drop_visibility_listeners(self, owner)


def panel_hide_reason(state, row) -> str:
    """Why a panel hides the slot of `row` now ('' = shown): the registry's own `when` (`_is_active`: the engine ignores the field), or an ACTIVE field without effect yet (the target
    angles without any antenna pattern, a NO_EFFECT_RULES rule). A control a validation finding flags (`row.flag_status`) is never hidden. The same rule as scopes 1-3 (lab_view_a)."""
    path = row.spec.path
    try:
        active, why = _is_active(state, path)
    except (LabRefusal, KeyError, AttributeError):
        return ""
    if not active:
        return why
    if getattr(row, "flag_status", ""):
        return ""
    note = _angle_note(state, path)
    if note:
        return note
    rule = NO_EFFECT_RULES.get(path)
    if rule is not None and rule[0](state):
        return rule[1]
    return ""


def advanced_accordion(children, rows, *, title: str = "Advanced parameters", tag_name: str = "", owner=None):
    """The COLLAPSED accordion that holds the controls of a scope that are not essential. Its title counts what it holds now: the rows shown, and how many are hidden because they
    are inactive for the configuration (the reasons are listed by the scope). `rows` are every row of the accordion (ControlRow / MirrorRow)."""
    _need_widgets()
    rows = tuple(rows)
    acc = W.Accordion(children=[W.VBox(list(children))])
    acc.selected_index = None

    def _title(_row=None):
        text = advanced_title(title, rows)
        if acc.get_title(0) != text:
            acc.set_title(0, text)
    for r in rows:
        r.on_visibility(_title, owner)
    acc.set_title(0, title)
    _title()
    if tag_name:
        tag(acc, tag_name)
    return acc


HIDDEN_HERE_HEAD = "Hidden in this accordion"                       # B2a-REV-01: the count of this sub-list equals the hidden count of the accordion's title
HIDDEN_ESSENTIAL_HEAD = "Hidden in the essential group above"     # B2a-REV-01: essential controls hidden in the open group (not counted by the title)


def hidden_list_markup(items, essential=()) -> str:
    """The markup of a list of hidden controls `items` = [(path, reason)]. Without `essential` (or when none of the items is essential): ONE list 'Hidden (N): ...' (the wording of
    every scope since I1). With `essential` = the paths of the scope's OPEN essential group (B2a-REV-01): two sub-lists, the controls hidden in the collapsed accordion
    (HIDDEN_HERE_HEAD: their count is the hidden count of the accordion's title, `advanced_title`) and the essential controls hidden in the open group (HIDDEN_ESSENTIAL_HEAD), so
    the title and the list never disagree. Display only: no value, no row and no reason changes."""
    items = list(items)
    if not items:
        return ""

    def ul(xs):
        return "<ul>" + "".join(f"<li><code>{_esc(p)}</code>: {_esc(w)}</li>" for p, w in xs) + "</ul>"
    ess = frozenset(essential)
    up = [(p, w) for p, w in items if p in ess]
    if not up:
        return f'<div style="font-size:88%"><b>Hidden ({len(items)}): inactive for this configuration, each with the reason</b>' + ul(items) + "</div>"
    here = [(p, w) for p, w in items if p not in ess]
    out = ['<div style="font-size:88%">']
    if here:
        out.append(f"<b>{HIDDEN_HERE_HEAD} ({len(here)}): inactive for this configuration, each with the reason</b>" + ul(here))
    out.append(f"<b>{HIDDEN_ESSENTIAL_HEAD} ({len(up)}): inactive for this configuration, each with the reason</b>" + ul(up))
    return "".join(out) + "</div>"


def hidden_controls_html(rows, *, tag_name: str = "", skip=(), inline: bool = False, owner=None, essential=()):
    """An HTML widget that lists, with the reason, the controls of `rows` that are hidden now (inactive for the configuration), so that nothing disappears without a word. It updates
    itself when a row is shown or hidden and is itself hidden while the list is empty. `rows` is a dict {path: row} or an iterable of rows; `skip` = paths not listed. `inline=False`: a
    list with the reason of each control (put it inside a collapsed container); `inline=True`: ONE small line of names, the reason of each in its tooltip (a scope that has no collapsed container).
    `essential` (B2a-REV-01, optional): the paths of the scope's open essential group; the list is then split (`hidden_list_markup`) so that its 'here' part matches the title count."""
    _need_widgets()
    rows = tuple(rows.values() if isinstance(rows, dict) else rows)
    body = _html("", tag_name or None)

    def _sync(_row=None):
        items = [(r.spec.path, next(iter(r.hidden_by.values()))) for r in rows if r.hidden and r.spec.path not in skip]
        if not items:
            body.value = ""
        elif inline:
            body.value = ('<div style="font-size:85%;color:#444">Hidden because inactive for this configuration (hover for the reason): ' + ", ".join(f'<code title="{_esc(w)}">{_esc(p)}</code>' for p, w in items) + "</div>")
        else:
            body.value = hidden_list_markup(items, essential)
        body.layout.display = "" if items else "none"
    for r in rows:
        r.on_visibility(_sync, owner)
    _sync()
    return body

DROPDOWN_CHAR_PX = 8.0           # width of a character of a dropdown option (display arithmetic, same estimate as lab_view_a / lab_view_b)
DROPDOWN_TAG_CHARS = len("  [NOT_EVALUATED]")
DROPDOWN_ARROW_PX = 34
DROPDOWN_MAX_PX = 720


def _widget_label(spec: ControlSpec) -> str:
    """The description of a numeric widget: the compute layer's label 'f0 [GHz]' carries the display unit, and the unit label beside the widget says it again, so the bracket is
    dropped from the WIDGET's description (`spec.label` is unchanged). Review ui-A0b-R-07a."""
    lab = spec.label
    if spec.kind in ("float", "int") and spec.display_unit and lab.endswith(f" [{spec.display_unit}]"):
        return lab[: -len(f" [{spec.display_unit}]")]
    return lab


def display_refusal_text(spec: ControlSpec, state_value, msg: str) -> str:
    """The text of a refused typed number in the UNIT THE USER TYPED it in (review ui-A0b-R-07b: 'must be > 0.0, got -5000000000.0' for -5 in a GHz box). Only a bound violation of a
    float field whose display unit differs from SI is rewritten ('generator.f0_hz: must be > 0 GHz, got -5 GHz'); any other message is returned unchanged."""
    if spec.kind != "float" or spec.scale == 1.0:
        return msg
    try:
        v = float(state_value)
    except (ValueError, TypeError):
        return msg
    if not math.isfinite(v):
        return msg
    unit = (" " + spec.display_unit) if spec.display_unit else ""
    got = f"{clean_float(v / spec.scale):.6g}{unit}"
    if spec.lo is not None and (v < spec.lo or (spec.lo_open and v <= spec.lo)):
        return f"{spec.path}: must be {'>' if spec.lo_open else '>='} {clean_float(spec.lo / spec.scale):.6g}{unit}, got {got}"
    if spec.hi is not None and (v > spec.hi or (spec.hi_open and v >= spec.hi)):
        return f"{spec.path}: must be {'<' if spec.hi_open else '<='} {clean_float(spec.hi / spec.scale):.6g}{unit}, got {got}"
    return msg


def _make_widget(spec: ControlSpec, value):
    """(widget, to_state, to_widget, kind_widget). R02b (widget lifecycle): a Layout is a widget model of its own (one comm_open); each branch now creates ONLY the layout its widget
    uses (two unused layouts per control were opened before and never attached nor closed: 15 per target row). The widgets and their layouts are unchanged."""
    lay = lambda: _layout(width=f"{spec.width_px}px")                     # noqa: E731
    sty = {"description_width": f"{spec.label_px}px"}
    slay = lambda: _layout(width=f"{max(spec.width_px, 560)}px")          # noqa: E731  (a slider needs room for its rail next to the description and the readout)
    if spec.kind == "toggle":
        w = W.Checkbox(value=bool(value), description=spec.label, indent=False, layout=_layout(width=f"{spec.width_px}px"))
        return w, (lambda v: bool(v)), (lambda s: bool(s)), "checkbox"
    if spec.kind == "choice":
        opts = list(spec.choices)
        if spec.widget == "toggle_buttons":
            w = W.ToggleButtons(options=opts, value=value, description=spec.label if spec.label else "", style={"description_width": "60px"})
            return w, (lambda v: v), (lambda s: s), "toggle_buttons"
        # the option labels get a '  [STATUS]' tag (`_label_options`): the box must hold the longest tagged label (review ui-A0b-R-07c: 'fmcw_displacement  [MC...' was cut)
        need = spec.label_px + int(DROPDOWN_CHAR_PX * (max((len(str(c)) for c in opts), default=0) + DROPDOWN_TAG_CHARS)) + DROPDOWN_ARROW_PX
        dlay = _layout(width=f"{min(max(spec.width_px, need), DROPDOWN_MAX_PX)}px")
        w = W.Dropdown(options=opts, value=value, description=spec.label, layout=dlay, style=sty)
        return w, (lambda v: v), (lambda s: s), "dropdown"
    if spec.kind == "text":
        w = W.Text(value=str(value), description=spec.label, layout=lay(), style=sty, continuous_update=False)
        return w, (lambda v: str(v)), (lambda s: str(s)), "text"
    if spec.kind == "int":
        start = int(spec.lo) if spec.lo is not None else 0
        to_w = lambda s, start=start: start if s is None else int(s)
        w = W.IntText(value=to_w(value), description=_widget_label(spec), layout=lay(), style=sty)
        return w, (lambda v: int(v)), to_w, "int"
    # float
    sc = spec.scale
    start = _optional_start(spec)

    def to_state(v, sc=sc):
        return clean_float(float(v) * sc)

    def to_widget(s, sc=sc, start=start):
        return start if s is None else clean_float(float(s) / sc)

    label = _widget_label(spec)
    v0 = to_widget(value)                                   # `value` is the STATE value (SI); the widget shows it in the display unit
    if spec.widget in ("slider", "logslider"):
        lo, hi, step = spec.slider if spec.slider else _default_slider(spec, v0)
        lo, hi = min(lo, v0), max(hi, v0)
        if spec.widget == "logslider":
            if lo <= 0:
                raise LabRefusal(spec.path, "a logarithmic slider needs a positive range")
            w = W.FloatLogSlider(value=v0, base=10, min=math.log10(lo), max=math.log10(hi), step=0.01, description=label, continuous_update=False, layout=slay(), style=sty,
                                 readout_format=".4g")
            return w, to_state, to_widget, "logslider"
        w = W.FloatSlider(value=v0, min=lo, max=hi, step=step, description=label, continuous_update=False, layout=slay(), style=sty, readout_format=".5g")
        return w, to_state, to_widget, "slider"
    w = W.FloatText(value=v0, description=label, layout=lay(), style=sty)
    return w, to_state, to_widget, "float"


def _optional_start(spec: ControlSpec) -> float:
    """The number a numeric widget shows while an OPTIONAL field is None / auto (display units): the smallest legal value (0 when 0 is legal, else 1 display unit)."""
    if spec.lo is not None and not spec.lo_open:
        return clean_float(float(spec.lo) / spec.scale)
    start = 1.0
    if spec.hi is not None and start * spec.scale > spec.hi:
        start = clean_float(float(spec.hi) / spec.scale)
    return start


def _default_slider(spec: ControlSpec, v0: float) -> tuple:
    lo = v0 / 4.0 if v0 > 0 else (v0 * 4.0 if v0 < 0 else -1.0)
    hi = v0 * 4.0 if v0 > 0 else (v0 / 4.0 if v0 < 0 else 1.0)
    if spec.lo is not None:
        lo = max(lo, spec.lo / spec.scale)
    if spec.hi is not None:
        hi = min(hi, spec.hi / spec.scale)
    if not lo < hi:
        lo, hi = v0 - 1.0, v0 + 1.0
    return lo, hi, (hi - lo) / 200.0


# ====================================================================================================== block bar
class BlockBar:
    """Per-block status line: title, validation chip, STALE / CURRENT badge, declared cost class, Run button and the 'last computed for configuration hash' footer."""

    def __init__(self, block: str, controller):
        _need_widgets()
        self.block = block
        title = f"{block} {L.BLOCK_TITLES[block]}"
        self.title = _html(f"<b>{_esc(title)}</b>", f"bar-{block}-title")
        self.validation = _html("", f"bar-{block}-validation")
        self.badge = _html("", f"bar-{block}-badge")
        self.cost = _html("", f"bar-{block}-cost")
        self.run_button = tag(W.Button(description="Run", button_style="primary", layout=_layout(width="150px")), f"bar-{block}-run")
        self.footer = _html("", f"bar-{block}-footer")
        self.note = _html("", f"bar-{block}-note")
        top = W.HBox([self.title, self.badge, self.validation, self.cost, self.run_button], layout=_layout(flex_flow="row wrap", align_items="center"))
        self.widget = tag(W.VBox([top, self.footer, self.note]), f"bar-{block}")
        self.run_button.on_click(lambda _b, c=controller, b=block: c.run(b))


# ====================================================================================================== LabController
class _FailureView(Mapping):
    """Read-only live view `block -> message` of the failures (kind 'error' or 'refused') RECORDED FOR THE CONFIGURATION CURRENTLY DISPLAYED. The record is keyed by the
    configuration hash of the block (see `LabController._failed`), so it belongs to that configuration for good: an edit to another configuration hides it, a return to the
    failing one brings it back (ui-A0b-R2-F01b: a boolean 'this block failed' flag cleared by an unrelated successful compute used to let the obsolete figure read CURRENT)."""

    def __init__(self, controller, kind: str):
        self._c, self._kind = controller, kind

    def __getitem__(self, block):
        rec = self._c._failure(block) if block in L.BLOCKS else None
        if rec is None or rec[0] != self._kind:
            raise KeyError(block)
        return rec[1]

    def __iter__(self):
        return (b for b in L.BLOCKS if b in self)

    def __len__(self):
        return sum(1 for _ in self)

    def __repr__(self):
        return repr(dict(self))


def _set_scope_visibility(view, shown: bool) -> bool:
    """The shell's show / hide of the scope of `view`: `FigureView.suspend` (independent of the panel's own tab flag); an object that only has `activate` gets that. False if neither."""
    if hasattr(view, "suspend"):
        view.suspend(not shown)
        return True
    if hasattr(view, "activate"):
        view.activate(shown)
        return True
    return False


def panel_figure_views(panel) -> list:
    """The `FigureView`s a scope panel of lab_view_a / _b / _c owns now: for each value of `panel.plots` (or `panel.slots`) its `.view` (when built) and the members of `.views`."""
    out = []
    items = getattr(panel, "plots", None)
    if items is None:
        items = getattr(panel, "slots", None)
    if items is None:
        raise LabRefusal("panel", "a scope panel has `plots` or `slots`")
    for p in items.values():
        v = getattr(p, "view", None)
        if v is not None:
            out.append(v)
        vs = getattr(p, "views", None)
        if vs:
            out.extend(vs.values() if isinstance(vs, dict) else vs)
    return out


class LabController:
    """The hub between widgets, the shared LabStore and the compute layer.

    compute layer contract: `register_block(B, compute, render=None)`: `compute(state) -> result` is called with `lab_core.canonical_state(store.state, B)` (the state the block is
    studied on: the user's whole chain in integrated mode, the canonical upstream blocks in isolated mode); `render(result, state)` updates the figures. A compute that raises
    `LabRefusal` / a ValueError with `.parameter` makes the block REFUSED (message shown); any other exception is shown as ERROR and re-raised nowhere silently.
    cost classes come from `lab_core.cost_class` (override with `cost_class_fn`): 'auto' blocks are recomputed after `debounce_s` of quiet, 'run' blocks only when Run is pressed.
    refusal_mode: 'flag' (default: a refused combination is accepted into the state, flagged on the controls, the block is not run) or 'reject' (a value whose `option_status` is
    REFUSED is rolled back with the reason)."""
    _FAILED_KEPT = 32                                      # failed configurations remembered per block

    def __init__(self, store=None, *, cost_class_fn=None, cost_estimate_fn=None, debounce_s: float = 0.25, backend: str = "auto", refusal_mode: str = "flag", registry=None):
        _need_widgets()
        if refusal_mode not in ("flag", "reject"):
            raise LabRefusal("refusal_mode", f"must be 'flag' or 'reject', got {refusal_mode!r}")
        self.store = store if store is not None else L.LabStore(L.default_state())
        self.cost_class_fn = cost_class_fn or L.cost_class
        self.cost_estimate_fn = cost_estimate_fn or L.cost_estimate_s
        self.refusal_mode = refusal_mode
        self.debouncer = Debouncer(debounce_s, backend)
        self.registry = registry if registry is not None else TRACE_REGISTRY
        self.report = L.validate(self.store.state)
        self.rows = {}                     # path -> ControlRow
        self.bars = {}                     # block -> BlockBar
        self.views = {}                    # block -> [FigureView]
        self._computes = {}
        self._renders = {}
        self._lazy_flags = {}              # block -> [bool per render callback]: True = the callback only paints (see register_block)
        self._view_sources = {}            # block -> [callable returning the panel-owned FigureViews] (see adopt_views)
        self._deferred = {}                # block -> hash of the CURRENT configuration whose lazy draw waits for the block to become active
        self._stats = {}                   # block -> {'draws': callbacks rounds run, 'deferred': draws postponed}
        self._tags = {}
        self._failed = {}                  # block -> {configuration hash: (kind 'error'|'refused', message)}: a failed compute or draw belongs to THAT configuration
        self.errors = _FailureView(self, "error")                # block -> message, for the configuration displayed now (read-only live view of `_failed`)
        self.refused_runtime = _FailureView(self, "refused")     # block -> message (a REFUSED raised by the compute or a render), same
        self.running = set()
        self.timing = {}
        self.events = []
        self._quiet_depth = 0
        self._shown = {}                   # block -> hash of the configuration the figures currently show
        self._active_blocks = None         # None: every figure is drawn at once; a frozenset: only the figures of these blocks (see set_active_blocks)
        self._pending_blocks = set()
        self.message = _html("", "lab-message")
        self.debouncer.on_error = self._debounce_failed
        self.store.subscribe(self._on_change)

    def _debounce_failed(self, exc):
        """A debounced update raised (the exception is also kept in `debouncer.errors`): the user sees it in the message line, never a silent failure."""
        self.notify(f"a debounced update failed: {type(exc).__name__}: {exc}", "error")
        self.log("error", "debounce", type(exc).__name__)

    # ---------------------------------------------------------------- properties and logging
    @property
    def state(self):
        return self.store.state

    @property
    def cache(self):
        return self.store.cache

    def log(self, kind, *info):
        self.events.append((kind,) + info)
        del self.events[:-500]

    def count(self, kind, block=None) -> int:
        return sum(1 for e in self.events if e[0] == kind and (block is None or e[1] == block))

    def notify(self, text: str, level: str = "info"):
        status = {"info": "INFO", "refused": "REFUSED", "error": "ERROR"}.get(level, "INFO")
        self.message.value = chip_html(status, text, title="") if text else ""
        self.log("message", level, text)

    def idle(self) -> bool:
        return self.debouncer.idle and not self.running

    def quiet(self):
        """Context manager: widget -> state callbacks are ignored while the controller updates widgets from the state."""
        ctrl = self

        class _Q:
            def __enter__(self_):
                ctrl._quiet_depth += 1

            def __exit__(self_, *a):
                ctrl._quiet_depth -= 1
        return _Q()

    def widget_by_tag(self, name: str):
        return self._tags.get(name)

    def _reg(self, widget, name):
        tag(widget, name)
        self._tags[name] = widget
        return widget

    # ---------------------------------------------------------------- block registration
    def register_block(self, block: str, compute, render=None, *, lazy: bool = False):
        """Register the compute (and optionally a render callback) of `block`. lazy=True declares that the callback only PAINTS (a panel that owns its figures): once the shell has
        declared the visible scope (`set_active_blocks` / `bind_tabs` / `scope_tabs`) a block whose render callbacks are ALL lazy is not drawn while its scope is hidden; the draw of
        the CURRENT cached result runs when the block becomes active (one draw, with the newest data), and `render_stats()` counts it. lazy=False (default): the callback runs at
        every compute whatever is on screen (it may build the data of a FigureView, whose PNG is deferred by the view itself)."""
        if block not in L.BLOCKS:
            raise LabRefusal("block", f"unknown block {block!r}")
        if not callable(compute):
            raise LabRefusal("compute", "must be callable")
        if lazy and render is None:
            raise LabRefusal("lazy", "lazy=True needs a render callback")
        self._computes[block] = compute
        if render is not None:
            self._renders.setdefault(block, []).append(render)
            self._lazy_flags.setdefault(block, []).append(bool(lazy))

    def declare_lazy(self, blocks=None, lazy: bool = True) -> tuple:
        """The SHELL's declaration that the render callbacks already registered for `blocks` (None: every block that has one) only PAINT: the same as `register_block(..., lazy=True)`,
        for panels whose registration the shell does not write (the shell owns this declaration, the panel owns its painting). Applies to the callbacks registered NOW (call it after
        the panels are built). lazy=False withdraws the declaration. A block without a render callback is refused when named (never a silent no-op); returns the blocks changed."""
        if blocks is None:
            names = list(self._lazy_flags)
        else:
            names = list(dict.fromkeys(blocks))
            bad = sorted(b for b in names if b not in L.BLOCKS)
            if bad:
                raise LabRefusal("block", f"unknown block(s) {bad!r}")
            none = [b for b in names if b not in self._lazy_flags]
            if none:
                raise LabRefusal("block", f"no render callback is registered for {none!r}: nothing to declare lazy")
        for b in names:
            self._lazy_flags[b] = [bool(lazy)] * len(self._lazy_flags[b])
        if not lazy:                                       # a postponed draw whose block is no longer lazy runs now (nothing waits on a callback that is not lazy)
            for b in [b for b in names if b in self._deferred]:
                self._deferred.pop(b, None)
                self._rerender_cached(b)
                self._refresh_block(b)
        return tuple(names)

    def adopt_views(self, block: str, source):
        """The shell's declaration that the figures a panel OWNS (it paints them from its own store / debounce callbacks, which the controller does not see) belong to `block`:
        `source()` returns the panel's CURRENT `FigureView`s (it is called at every activation change and status update, so figures built later are covered). While the block is not
        active (`set_active_blocks` / `bind_tabs` / `scope_tabs`) they are `activate(False)`: neither the synchronous STALE watermark nor the debounced redraw of a hidden scope paints a
        PNG ('render pending'); `activate(True)` paints each one ONCE with the data and watermark in force. Unlike `attach_view` the controller never sets their overlays (the panel
        keeps owning them). Returns the number of figures covered now."""
        if block not in L.BLOCKS:
            raise LabRefusal("block", f"unknown block {block!r}")
        if not callable(source):
            raise LabRefusal("source", "must be a callable returning the figures")
        self._view_sources.setdefault(block, []).append(source)
        return self._apply_adopted(block)

    def adopt_panel(self, block: str, panel) -> int:
        """`adopt_views` for a scope panel of lab_view_a / _b / _c: its figures are those of `panel.plots` (or `panel.slots`) values, each with `.view` or `.views`."""
        return self.adopt_views(block, lambda p=panel: panel_figure_views(p))

    def _apply_adopted(self, block: str) -> int:
        on = self.is_block_active(block)
        n = 0
        for src in self._view_sources.get(block, ()):
            for v in src():
                if _set_scope_visibility(v, on):
                    n += 1
        return n

    def attach_view(self, block: str, view):
        """Register a figure (or any object with `set_overlay(text, render=True)`) of `block`. A `FigureView` that has no data yet shows a 'no data' chip (never a silent blank);
        `redraw(block)` draws the cached CURRENT result into the views (the app calls it after building its figures; not automatic here, because a render callback may itself
        create and attach views)."""
        self.views.setdefault(block, []).append(view)
        if self._active_blocks is not None:
            _set_scope_visibility(view, block in self._active_blocks)
        self._apply_views(block)

    def set_active_blocks(self, blocks=None):
        """Declare which blocks' figures are VISIBLE (the shown scope / tab): the figures of the other blocks are not repainted (PNG) when their status or data changes; they are
        marked 'render pending' and drawn when their block becomes active (`FigureView.activate`). blocks=None: every figure is active (the default). The cost of an edit then scales
        with the figures on screen, not with the figures of the whole laboratory."""
        if blocks is None:
            self._active_blocks = None
        else:
            blocks = frozenset(blocks)
            bad = sorted(b for b in blocks if b not in L.BLOCKS)
            if bad:
                raise LabRefusal("block", f"unknown block(s) {bad!r}")
            self._active_blocks = blocks
        for b in [b for b in self._deferred if self.is_block_active(b)]:      # lazy panels first: they build the data of the figures, then the figures paint ONCE (below)
            self._deferred.pop(b, None)
            self._rerender_cached(b)                                           # draws the CURRENT cached result (nothing if the block went stale meanwhile: it keeps its watermark)
            self._refresh_block(b)
        for b, vs in self.views.items():
            for v in vs:
                _set_scope_visibility(v, self._active_blocks is None or b in self._active_blocks)
        for b in list(self._view_sources):                                     # panel-owned figures (adopt_views): after the lazy draw, so each paints ONCE
            self._apply_adopted(b)

    def render_stats(self) -> dict:
        """block -> {'draws': rounds of render callbacks run, 'deferred': lazy draws postponed because the block was hidden, 'pending': a draw waits for activation}; the cost of an
        edit is declared and tested with these counts (deterministic) next to the seconds (EMPIRICAL)."""
        out = {}
        for b in L.BLOCKS:
            s = self._stats.get(b)
            if s is not None or b in self._deferred:
                out[b] = {"draws": (s or {}).get("draws", 0), "deferred": (s or {}).get("deferred", 0), "pending": b in self._deferred}
        return out

    def png_renders(self) -> int:
        """Total PNG renders of the attached FigureViews (a before / after difference measures what an edit painted)."""
        return sum(getattr(v, "renders", 0) for vs in self.views.values() for v in vs)

    def scope_tabs(self, scopes, *, lazy_paint: bool = False, panels=None):
        """The shell in ONE call: `scopes` = [(title, widget, blocks)]; returns an ipywidgets Tab whose children are the widgets, titled, already tied to the active blocks (the
        selected scope paints, the others wait). Building the scope container through this method makes the cost of an edit scale with the scope on screen by construction (the
        lazy tie cannot be forgotten). lazy_paint=True also declares (`declare_lazy`) the render callbacks of the blocks of every scope as paint-only: the shell asserts it for panels
        that registered without lazy=True (call it after the panels are built); a block of the scopes without a render callback is skipped here (it has nothing to defer).
        panels={block: scope panel} also adopts the figures each panel owns (`adopt_panel`), which is what stops a hidden scope from repainting through its own store / debounce
        callbacks; a block named in `panels` that no scope shows is refused."""
        _need_widgets()
        scopes = list(scopes)
        if not scopes:
            raise LabRefusal("scopes", "at least one scope is needed")
        for item in scopes:
            if len(item) != 3 or not isinstance(item[0], str) or not item[0]:
                raise LabRefusal("scopes", "each scope is (title, widget, blocks)")
        if lazy_paint:
            named = [b for s in scopes for b in s[2]]
            bad = sorted(b for b in named if b not in L.BLOCKS)
            if bad:
                raise LabRefusal("block", f"unknown block(s) {bad!r}")
            self.declare_lazy([b for b in dict.fromkeys(named) if b in self._lazy_flags])
        if panels:
            shown = {b for s in scopes for b in s[2]}
            stray = sorted(b for b in panels if b not in shown)
            if stray:
                raise LabRefusal("panels", f"block(s) {stray!r} are not shown by any scope")
            for b, panel in panels.items():
                self.adopt_panel(b, panel)
        tabs = W.Tab(children=[s[1] for s in scopes])
        for i, s in enumerate(scopes):
            tabs.set_title(i, s[0])
        tabs.selected_index = 0
        self.bind_tabs(tabs, [s[2] for s in scopes])
        return tabs

    def is_block_active(self, block: str) -> bool:
        """True if the figures of `block` are drawn at once (every block when no `set_active_blocks` declaration is in force). A lazy panel that owns its own figures can ask this
        before painting a hidden scope."""
        if block not in L.BLOCKS:
            raise LabRefusal("block", f"unknown block {block!r}")
        return self._active_blocks is None or block in self._active_blocks

    def bind_tabs(self, tabs, blocks_by_tab):
        """Tie the visible tab of an ipywidgets Tab / Accordion to the active blocks: `blocks_by_tab[i]` is the iterable of blocks whose figures are on screen when tab i is
        selected (e.g. one scope = its blocks). Applied now and at every change of `selected_index`; the figures of the other tabs wait ('render pending') and are drawn when their
        tab is shown. Returns the observer (`tabs.unobserve(observer, names='selected_index')` undoes the binding). An index without an entry, or none selected, makes no block active."""
        table = [frozenset(b) for b in blocks_by_tab]
        for blocks in table:
            bad = sorted(b for b in blocks if b not in L.BLOCKS)
            if bad:
                raise LabRefusal("block", f"unknown block(s) {bad!r}")

        def _selected(change=None):
            i = tabs.selected_index
            self.set_active_blocks(table[i] if i is not None and 0 <= i < len(table) else ())
        tabs.observe(_selected, names="selected_index")
        _selected()
        return _selected

    def redraw(self, block: str | None = None):
        """Draw the cached CURRENT result of `block` (None: every block) through the render callbacks, even if the figures already show it (an app that built its figures
        after the first compute). Blocks without a CURRENT cached result, running, or whose draw failed for this configuration are skipped; returns the redrawn blocks."""
        out = []
        for b in ([block] if block is not None else list(L.BLOCKS)):
            if b not in L.BLOCKS:
                raise LabRefusal("block", f"unknown block {b!r}")
            self._shown.pop(b, None)
            if b in self._renders and b not in self.running and self.cache.get(b, self.state) is not None:
                self._rerender_cached(b)
                if b in self._shown:
                    out.append(b)
            if b in self.bars or b in self.views:
                self._refresh_block(b)
        return out

    def block_bar(self, block: str) -> BlockBar:
        if block not in self.bars:
            bar = BlockBar(block, self)
            self.bars[block] = bar
            self._reg(bar.badge, f"bar-{block}-badge")
            self._reg(bar.run_button, f"bar-{block}-run")
            self._reg(bar.footer, f"bar-{block}-footer")
            self._reg(bar.validation, f"bar-{block}-validation")
            self._reg(bar.cost, f"bar-{block}-cost")
            self._refresh_block(block)
        return self.bars[block]

    # ---------------------------------------------------------------- controls
    def make_control(self, path_or_spec, **kw) -> ControlRow:
        spec = path_or_spec if isinstance(path_or_spec, ControlSpec) else control_spec(path_or_spec, self.state, **kw)
        if spec.path in self.rows:
            self.unbind(spec.path, exact=True)
        cur = L.get_field(self.state, spec.path)
        widget, to_state, to_widget, kw_name = _make_widget(spec, cur)
        unit_html = _html(f'<span title="{_esc(spec.tooltip)}" style="color:#555;font-size:90%">{_esc(spec.display_unit)}</span>' if spec.display_unit else "", None)
        chip = _html("", None)
        _tip(widget, spec.tooltip + (f"  [fmcw: {spec.fmcw}]" if spec.fmcw else ""))
        tip_html = _html(f'<span title="{_esc(spec.tooltip)}" style="color:#888;cursor:help">&#9432;</span>', None)
        parts = [widget, unit_html, tip_html, chip]
        auto = None
        if spec.optional and spec.kind in ("float", "int"):          # None is a state value of its own: a checkbox, so that 0 stays an ordinary legal number
            auto = W.Checkbox(value=cur is None, description="auto (None)", indent=False, layout=_layout(width="110px"))
            _tip(auto, "checked: the field is None (unset; the compute layer chooses). Unchecked: the number is used")
            parts.insert(1, auto)
        box = W.HBox(parts, layout=_layout(flex_flow="row wrap", align_items="center"))
        row = ControlRow(spec, widget, unit_html, chip, box, to_state, to_widget, kw_name)
        row.auto = auto
        self._reg(widget, row.tag)
        tag(box, "row:" + spec.path)
        self.rows[spec.path] = row
        widget.observe(lambda ch, r=row: self._widget_changed(r, ch["new"]), names="value")
        if auto is not None:
            self._reg(auto, row.tag + ":auto")
            auto.observe(lambda ch, r=row: self._auto_changed(r, ch["new"]), names="value")
        self._refresh_control(row)
        return row

    def unbind(self, path_prefix: str, exact: bool = False):
        """Forget the controls whose path equals / starts with `path_prefix` (used when a target row is removed). `exact=True` forgets ONLY the control whose path IS `path_prefix`
        (re-making 'tx.pattern' must not drop the live rows 'tx.pattern_width_m' ..., whose names start with it: review sci-A0b-R-01)."""
        for p in [p for p in self.rows if p == path_prefix or (not exact and p.startswith(path_prefix))]:
            self._tags.pop(self.rows[p].tag, None)
            del self.rows[p]

    def control_panel(self, paths, **kw):
        """A VBox of control rows (kw is passed to every ControlSpec)."""
        return W.VBox([self.make_control(p, **kw).box for p in paths])

    def _auto_changed(self, row: ControlRow, on: bool):
        """The 'auto (None)' box of an optional numeric field: checked -> the state holds None; unchecked -> the number shown is used (a refused number keeps None)."""
        if self._quiet_depth:
            return
        if on:
            self._apply(row, None)
            return
        self._widget_changed(row, row.widget.value, force=True)

    def _widget_changed(self, row: ControlRow, wvalue, force: bool = False):
        if self._quiet_depth:
            return
        if row.auto is not None and row.auto.value and not force:
            return                                         # the number is not in use while 'auto' is checked
        path = row.spec.path
        try:
            new = row.to_state(wvalue)
        except (ValueError, TypeError, LabRefusal) as exc:
            self._reject(row, f"{exc}")
            return
        self._apply(row, new, wvalue)

    def _apply(self, row: ControlRow, new, wvalue=None):
        path = row.spec.path
        if path == "scale":
            self._change_scale(row, new)
            return
        try:
            cur = L.get_field(self.state, path)
        except LabRefusal:
            self._reject(row, f"{path}: no such field any more")
            return
        if cur == new or (wvalue is not None and cur is not None and row.to_widget(cur) == wvalue):     # the widget shows what the state holds (15-digit clean display): nothing to set
            self._clear_error(row)
            return
        if self.refusal_mode == "reject" and not row.spec.meta:
            st, why = L.option_status(self.state, path, new)
            if st == "REFUSED":
                self._reject(row, why, revert=True)
                return
        try:
            self.store.set(path, new)
        except LabRefusal as exc:
            self._reject(row, display_refusal_text(row.spec, new, str(exc)))        # in the unit the user typed (ui-A0b-R-07b)
            return
        self._clear_error(row)
        self.log("set", path, new)

    def _reject(self, row, msg, revert=False):
        row.error = msg
        row.set_error_style(True)
        row.set_chip("REFUSED", msg)
        self.notify(msg, "refused")
        self.log("rejected", row.spec.path, msg)
        if revert or (row.auto is not None and not row.auto.value and L.get_field(self.state, row.spec.path) is None):
            row.error = "" if revert else row.error
            self._set_widget(row, L.get_field(self.state, row.spec.path))

    def _clear_error(self, row):
        row.error = ""
        row.set_error_style(False)

    def _set_widget(self, row: ControlRow, state_value):
        w = row.widget
        if row.auto is not None:
            with self.quiet():
                row.auto.value = state_value is None
            if state_value is None:
                return
        want = row.to_widget(state_value)
        if w.value == want:
            return
        with self.quiet():
            if row.kind_widget in ("slider",):
                w.min = min(w.min, want)
                w.max = max(w.max, want)
            if row.kind_widget == "logslider" and want > 0:
                w.min = min(w.min, math.log10(want))
                w.max = max(w.max, math.log10(want))
            w.value = want

    def _change_scale(self, row, new):
        # H2: the mode kept is the mode of the state the new one is COMMITTED over (atomic `update`; a mode switch committed meanwhile by another thread is not undone)
        self.store.update(lambda base: dataclasses_replace_mode(L.default_state(new), base.mode))
        self.notify(f"scale changed to {new}: the default scene of that scale was loaded", "info")

    # ---------------------------------------------------------------- reset / presets / mode
    def reset(self, preset=None):
        ch = self.store.reset(preset)
        self.notify("configuration reset" + (f" to preset {preset}" if preset else ""), "info")
        return ch

    def reset_button(self):
        b = self._reg(W.Button(description="Reset", button_style="warning", layout=_layout(width="110px")), "reset-button")
        b.on_click(lambda _b: self.reset())
        return b

    def preset_selector(self, names=None):
        names = tuple(names) if names else L.preset_names()
        dd = self._reg(W.Dropdown(options=list(names), value=names[0], description="preset", layout=_layout(width="520px")), "preset-dropdown")
        btn = self._reg(W.Button(description="Load preset", layout=_layout(width="120px")), "preset-load")
        btn.on_click(lambda _b: self._load_preset(dd.value))
        return W.HBox([dd, btn])

    def _load_preset(self, name):
        self.store.update(lambda base: dataclasses_replace_mode(L.preset_state(name), base.mode))     # H2: the mode of the state committed over (atomic)
        self.notify(f"preset {name} loaded", "info")

    # ---------------------------------------------------------------- reaction to a state change
    def _on_change(self, ch):
        self.report = L.validate(ch.new)
        self.log("change", ch.paths, ch.changed)
        if ch.paths == ("state",):                                   # a reset / preset / scale change: typed-but-refused values are discarded
            for r in self.rows.values():
                self._clear_error(r)
                if r.auto is not None:                                # an OPTIONAL field that is None in the new state: its number box returns to the neutral start value, so that
                    try:                                              # un-checking 'auto' later cannot re-submit a refused number typed before the reset
                        none_now = L.get_field(ch.new, r.spec.path) is None
                    except LabRefusal:
                        continue
                    want = r.to_widget(None)
                    if none_now and r.widget.value != want:
                        with self.quiet():
                            r.widget.value = want
        self._sync_controls()
        for b in L.BLOCKS:
            if b in self.bars or b in self.views:
                self._refresh_block(b)
        self._schedule_auto(ch.changed)

    def _sync_controls(self):
        with visibility_batch():
            for row in list(self.rows.values()):
                self._refresh_control(row)

    def _refresh_control(self, row: ControlRow):
        st = self.state
        path = row.spec.path
        try:
            cur = L.get_field(st, path)
        except LabRefusal:
            row.reason = "no longer in the scene"
            row.widget.disabled = True
            return
        if row.error:                       # the user's typed (refused) value stays visible until corrected
            return
        self._set_widget(row, cur)
        active, why = _is_active(st, path)
        flag, why_flag = "", ""
        if active:
            worst = None
            for f in self.report.findings:
                if f.informational or path not in f.controls or f.status == "SUPPORTED":
                    continue
                if worst is None or STATUS_ORDER.index(f.status) < STATUS_ORDER.index(worst.status):
                    worst = f
            if worst is not None:
                flag, why_flag = worst.status, f"{worst.parameter or worst.id}: {worst.summary}"
        row.flag_status = flag
        row.reason = why if not active else why_flag
        note = _control_note(st, path) if (active and not flag) else ""
        # review ped-recheck-F06: in the scopes whose panel OPTS IN (`row.hide_inactive`: scopes 6-9) an inactive control is HIDDEN, not greyed: the engine ignores it now, so it takes no room and
        # the scope lists it with the reason. A control that is active but has no effect yet (NO_EFFECT_RULES) is hidden likewise; a control a finding flags (REFUSED / NOT_EVALUATED ...) always
        # stays visible. Every other row keeps the grey-and-visible treatment of the earlier rounds.
        if row.hide_inactive:
            rule = NO_EFFECT_RULES.get(path)
            row.set_hidden("inactive", None if active else why)
            row.set_hidden("no_effect", rule[1] if (active and not flag and rule is not None and rule[0](st)) else None)
        with self.quiet():
            row.widget.disabled = (not active) or (row.auto is not None and cur is None)
            if row.auto is not None:
                row.auto.disabled = not active
        if active and note:
            row.set_chip("INFO", ANGLE_NOTE_SHORT if note == ANGLE_NOTE else note, title=note)       # a short chip; the full note is its title and the widget's tooltip (ui-A0b-R-07d)
        elif active:
            row.set_chip(flag, why_flag)
        else:
            row.set_chip("INFO", why)
        if row.kind_widget == "dropdown" and row.spec.choices:
            self._label_options(row)
        base_tip = row.spec.tooltip
        extra = row.reason or note
        _tip(row.widget, (base_tip + "  |  " + extra) if extra else base_tip)

    def _label_options(self, row: ControlRow):
        """Annotate the options of a choice control with their option_status ('requested  [REFUSED]'); the values stay the raw choices."""
        st = self.state
        labels = []
        for c in row.spec.choices:
            s, _ = L.option_status(st, row.spec.path, c)
            labels.append(c if s in ("SUPPORTED",) else f"{c}  [{s}]")
        if labels == row.option_labels:
            return
        row.option_labels = labels
        cur = row.widget.value
        with self.quiet():
            row.widget.options = list(zip(labels, row.spec.choices))
            row.widget.value = cur

    # ---------------------------------------------------------------- block status / badges
    def block_status(self, block: str) -> str:
        """'REFUSED' | 'NOT_EVALUATED' (not runnable) | 'ERROR' | 'RUNNING' | 'STALE' | 'NOT_COMPUTED' | 'CURRENT'."""
        bs = self.report.blocks[block]
        if block in self.running:
            return "RUNNING"
        if not bs.runnable:
            return bs.status if bs.status in ("REFUSED", "NOT_EVALUATED") else "NOT_EVALUATED"
        rec = self._failure(block)                         # a configuration whose compute / draw failed is never CURRENT, whatever happened to other configurations meanwhile
        if rec is not None:
            return "REFUSED" if rec[0] == "refused" else "ERROR"
        return {"current": "CURRENT", "stale": "STALE", "missing": "NOT_COMPUTED"}[self.cache.status(block, self.state)]

    def _failure(self, block: str, h: str | None = None):
        """(kind, message) recorded for configuration `h` (default: the one displayed now) of `block`, or None."""
        d = self._failed.get(block)
        if not d:
            return None
        return d.get(h if h is not None else L.block_hash(self.state, block))

    def block_cost(self, block: str) -> tuple:
        return self.cost_class_fn(block, self.state), self.cost_estimate_fn(block, self.state)

    def footer_text(self, block: str) -> str:
        cur = L.block_hash(self.state, block)
        hit = self.cache.get(block, self.state)           # the entry of THIS configuration (a cache hit after A -> B -> A / Reset is current although `latest` is the entry of B)
        if hit is not None:
            return f"last computed for configuration hash {hit.hash[:12]} (current)"
        e = self.cache.latest(block)
        if e is None:
            return f"not computed yet; configuration hash {cur[:12]}"
        return f"last computed for configuration hash {e.hash[:12]}; the displayed configuration is {cur[:12]} (OBSOLETE result)"

    def _rerender_cached(self, block: str):
        """A cache HIT (the configuration returned to one computed earlier, e.g. after Reset) is CURRENT, but the figures still show the result of another configuration: redraw
        them from the cached result, so a current badge never sits on a plot of a different configuration."""
        if block not in self._renders or block in self.running:
            return
        h = L.block_hash(self.state, block)
        if self._failure(block, h) is not None:
            return                                       # the draw of this very configuration failed: flagged, not retried at every refresh
        e = self.cache.get(block, self.state)
        if e is not None and self._deferred.get(block) == h and not self.is_block_active(block):
            return                                       # already waiting for its scope to be shown
        if e is not None and self._shown.get(block) != h:
            self._draw(block, e.result, h)
            self.log("rerender", block, h)

    def _draw(self, block: str, result, h: str) -> bool:
        """Run the render callbacks of `block` with `result` (the result of configuration `h`). A callback that raises does NOT leave the badge on RUNNING or the figures as
        CURRENT: the failure is recorded as REFUSED (named parameter) or ERROR for this configuration, the user is told, the figures get the matching watermark. Returns success."""
        renders = self._renders.get(block, ())
        st = self._stats.setdefault(block, {"draws": 0, "deferred": 0}) if renders else {"draws": 0, "deferred": 0}
        if renders and not self.is_block_active(block) and all(self._lazy_flags.get(block, ())):
            self._shown.pop(block, None)                   # nothing is on screen for this configuration: the draw waits for the block to become active
            self._deferred[block] = h
            st["deferred"] += 1
            self.log("defer", block, h)
            return True
        self._deferred.pop(block, None)
        st["draws"] += 1
        self._shown[block] = h
        if renders:                                        # the callbacks draw the new data: draw it once, with no obsolete watermark
            for v in self.views.get(block, ()):
                v.set_overlay(None, render=False)
        try:
            for r in renders:
                r(result, self.state)
        except Exception as exc:                           # classified like a compute failure; never silent
            self._shown.pop(block, None)
            self._record_failure(block, exc, h, "render")
            return False
        return True

    def _record_failure(self, block: str, exc: Exception, h: str, where: str):
        """Record an exception of the compute (`where`='run') or of a render callback (`where`='render') for configuration `h`: a ValueError with a named `.parameter` is a
        REFUSED block, anything else an ERROR; the message line and the event log say which."""
        param = getattr(exc, "parameter", None)
        d = self._failed.setdefault(block, {})
        d.pop(h, None)                                     # re-insert last: the dict is the least-recently-failed first
        while len(d) >= self._FAILED_KEPT:                 # bounded: an evicted configuration is simply retried (redrawn from the cache) when it is shown again
            d.pop(next(iter(d)))
        if isinstance(exc, ValueError) and param is not None:
            msg = str(exc)
            d[h] = ("refused", msg if msg.startswith(str(param)) else f"{param}: {msg}")     # LabRefusal.__str__ already names its parameter: no 'p: p: ...'
            self.notify(f"{block} REFUSED at {where} ({param}): {exc}", "refused")
            self.log("refused", block, str(param))
        else:
            d[h] = ("error", f"{type(exc).__name__}: {exc}")
            self.notify(f"{block} ERROR at {where}: {type(exc).__name__}: {exc}", "error")
            self.log("error", block, type(exc).__name__)

    def _refresh_block(self, block: str):
        bar = self.bars.get(block)
        self._rerender_cached(block)
        status = self.block_status(block)
        if bar is not None:
            bs = self.report.blocks[block]
            bar.badge.value = chip_html(status, self._status_text(block, status))
            top = max((f.status for f in bs.findings if not f.informational), key=lambda s: -STATUS_ORDER.index(s), default="SUPPORTED")
            vstat = bs.status if not bs.runnable else top
            bar.validation.value = '<span style="font-size:85%">validation:</span> ' + chip_html(vstat, "", title=f"{STATUS_MEANING.get(vstat, '')}. {RUNTIME_ONLY_NOTE}")
            cls, est = self.block_cost(block)
            bar.cost.value = f'<span style="font-size:90%;color:#444">cost class: <b>{cls}</b> (~{est:.2f} s, EMPIRICAL)</span>'
            registered = block in self._computes
            bar.run_button.disabled = (not registered) or (not bs.runnable) or (block in self.running)
            bar.run_button.description = "Run" if cls == "run" else "Update"
            _tip(bar.run_button, ("blocked: " + self._status_text(block, status)) if not bs.runnable else
                 ("explicit Run: this recomputation is expensive" if cls == "run" else "recompute now (automatic updates are debounced)"))
            bar.footer.value = f'<span style="font-size:85%;color:#555">{_esc(self.footer_text(block))}</span>'
            blocked = [f for f in bs.findings if f.status in ("REFUSED", "NOT_EVALUATED") and not f.informational]
            bar.note.value = "".join(f'<div style="font-size:90%">{chip_html(f.status, f"{f.parameter or f.id}: {f.summary}", title=f.reason)}</div>' for f in blocked)
        self._apply_views(block)

    def _status_text(self, block, status) -> str:
        if status in ("REFUSED", "NOT_EVALUATED"):
            if block in self.refused_runtime and status == "REFUSED" and self.report.blocks[block].runnable:
                return self.refused_runtime[block]
            bs = self.report.blocks[block]
            if bs.blocked_by:
                return f"upstream {bs.blocked_by} is REFUSED"
            f = next((f for f in bs.findings if f.status == status and not f.informational), None)
            return f"{f.parameter or f.id}: {f.summary}" if f else ""
        if status == "ERROR":
            return self.errors.get(block, "")
        return ""

    def _apply_views(self, block: str):
        if block in self._view_sources:
            self._apply_adopted(block)                    # a figure the panel built since the last declaration follows the visible scope too
        status = self.block_status(block)
        if status == "CURRENT" and block in self._deferred:
            status = "STALE"                              # the CURRENT result has not been drawn yet (hidden scope): what the figures hold is obsolete, never shown as current
        for v in self.views.get(block, ()):
            if status == "CURRENT":
                v.set_overlay(None)
            elif status == "STALE":
                v.set_overlay("STALE")
            elif status == "NOT_COMPUTED":
                v.set_overlay("NOT COMPUTED")
            elif status == "RUNNING":
                v.set_overlay("RUNNING")
            else:
                v.set_overlay(status.replace("_", " "))

    # ---------------------------------------------------------------- computation
    def _runnable(self, block) -> bool:
        return block in self._computes and self.report.blocks[block].runnable

    def _schedule_auto(self, changed):
        todo = [b for b in changed if self._runnable(b) and self.cost_class_fn(b, self.state) == "auto"]
        if todo:
            self._pending_blocks.update(todo)
            self.debouncer.call("auto", self._flush_auto)

    def _flush_auto(self):
        pend, self._pending_blocks = self._pending_blocks, set()
        for b in L.BLOCKS:
            if b in pend and self._runnable(b) and self.cost_class_fn(b, self.state) == "auto" and self.block_status(b) != "CURRENT":
                self._compute(b)

    def start(self):
        """Compute every registered 'auto' block once (the initial display); 'run' blocks stay NOT_COMPUTED until Run."""
        self.debouncer.cancel()
        self._pending_blocks.update(self._computes)
        self._flush_auto()

    def run(self, block: str | None = None):
        """The explicit Run: compute `block` (and the stale registered blocks upstream of it, in order). block=None: every registered block in chain order."""
        if block is not None and block not in L.BLOCKS:
            raise LabRefusal("block", f"unknown block {block!r}")
        upto = L.BLOCKS.index(block) if block is not None else len(L.BLOCKS) - 1
        out = []
        for b in L.BLOCKS[:upto + 1]:
            if b in self._computes and self.block_status(b) != "CURRENT" and self._runnable(b):
                out.append(self._compute(b))
        return out

    def _compute(self, block: str):
        fn = self._computes[block]
        st0 = self.state                                  # the configuration this compute starts from (a thread-backend edit may replace self.state while it runs)
        state = L.canonical_state(st0, block)
        h = L.block_hash(st0, block)
        self.running.add(block)
        self._failed.get(block, {}).pop(h, None)            # this configuration is being recomputed now: its earlier failure (if any) is superseded; the other configurations keep theirs
        try:
            self._refresh_block(block)
        except Exception as exc:                          # VAL fix ui-VAL-F01: a failing status refresh must not leave the block RUNNING for good, nor raise out of a Run button
            self.running.discard(block)
            self._record_failure(block, exc, h, "render")
            return None
        t0 = time.perf_counter()
        result, ok = None, False
        try:
            result = fn(state)
            ok = True
        except Exception as exc:                          # classified by _record_failure; never silent
            self._record_failure(block, exc, h, "run")
        finally:
            self.running.discard(block)
        self.timing[block] = time.perf_counter() - t0
        if ok and L.block_hash(self.state, block) != h:
            # the configuration of this block changed while it was computing (only possible with the thread backend; in a kernel the loop thread cannot interleave): the result
            # belongs to an OBSOLETE configuration. It is discarded (never stored under the new hash, never drawn) and the block is rescheduled.
            self.log("discard", block, h)
            ok, result = False, None
            if self._runnable(block) and self.cost_class_fn(block, self.state) == "auto":
                self._pending_blocks.add(block)
                self.debouncer.call("auto", self._flush_auto)
        if ok:
            cls = self.cost_class_fn(block, st0)
            self.cache.put(block, st0, result, cost_class=cls, meta={"seconds": self.timing[block]})
            self.log("compute", block, h)
            self._draw(block, result, h)
        try:
            self._refresh_block(block)
        except Exception as exc:                          # recorded and shown (message line, ERROR / REFUSED status), never raised out of a callback
            self._record_failure(block, exc, h, "render")
        return result

    def result(self, block: str):
        """The CURRENT cached result of `block`, or None (a stale result is never returned here)."""
        e = self.cache.get(block, self.state)
        return None if e is None else e.result


def dataclasses_replace_mode(state, mode):
    return dataclasses.replace(state, mode=mode)


# ====================================================================================================== widget lifecycle (R02b)
# Review ui-A2b-R02 / R02b: an 'Add target' rebuilt EVERY target row (about 206 comm_open + 80 updates per row, never closed), a burst of thousands of widget messages that the Jupyter
# transport lost in part ('widget model not found'). The target rows are now reconciled: only the row of a target that appears is created, only the row of a target that disappears is
# closed, and a widget is closed only AFTER it is detached and only when no DISPLAYED container still reaches it (`close_detached`). These helpers hold no physics and no state.
def _is_model(x) -> bool:
    """A widget model (it has a comm and a synchronised state); duck-typed, so that only the ipywidgets classes of WIDGET_CLASSES_USED are named in this module."""
    return x is not None and hasattr(x, "comm") and hasattr(x, "get_state")


def widget_parts(w) -> tuple:
    """The sub-models a widget owns besides its children: its Layout and its Style (each a widget model of its own, with its own comm)."""
    return tuple(x for x in (getattr(w, "layout", None), getattr(w, "style", None)) if _is_model(x))


def widget_tree(roots, *, parts: bool = True, descend: bool = True) -> dict:
    """{id: widget} of every widget model reachable from 
oots (one widget or an iterable) through .children (descend=True) and, with parts=True, the Layout / Style models
    (widget_parts). Iterative (no recursion limit); each model once."""
    if _is_model(roots):
        roots = (roots,)
    seen = {}
    stack = [r for r in roots if r is not None]
    while stack:
        w = stack.pop()
        if id(w) in seen:
            continue
        seen[id(w)] = w
        if parts:
            stack.extend(widget_parts(w))
        if descend:
            stack.extend(getattr(w, "children", ()) or ())
    return seen


def display_roots(controller) -> tuple:
    """The containers through which a widget of controller can be on screen: the laboratory application's root (the widget tagged 'app:root', the one LabApp.show displays).
    Empty when there is none (a table or a panel used on its own): nothing then tells which widget was displayed, and the caller closes NOTHING (a detached row is only dropped, as
    before R02b) - closing is done only where the displayed tree is known."""
    root = controller._tags.get("app:root") if controller is not None else None
    return (root,) if root is not None and getattr(root, "comm", None) is not None else ()


def close_detached(widgets, roots, *, descend: bool = True) -> tuple:
    """Close the widget models of `widgets` (with their children when descend=True, and their Layout / Style models) that NO widget of `roots` reaches any more: the caller has
    already detached them from the containers it owns (a closed model that a displayed container still lists is what the frontend reports as 'widget model not found'). A model
    still reachable from a root (a control another scope shows too) is KEPT open. Returns (closed, kept): the lists of the models closed and of those kept because displayed."""
    cand = widget_tree(widgets, parts=True, descend=descend)
    shown = widget_tree(roots, parts=True, descend=True)
    closed, kept = [], []
    for k, w in cand.items():
        if k in shown:
            kept.append(w)
            continue
        if getattr(w, "comm", None) is not None:
            w.close()
            closed.append(w)
    return closed, kept


# ====================================================================================================== target table
def _spec_signature(spec: ControlSpec) -> ControlSpec:
    """A ControlSpec without its `default` (the current value): two specs with the same signature build the same widget, so a row built from one is reused for the other."""
    return dataclasses.replace(spec, default=None)


class TargetTable:
    """Editor of the target list (B4). One row per target: enable, name, motion kind, and the numeric fields that are ACTIVE for that motion (the inactive ones are hidden).
    Buttons: Add target, Remove (per row, the last target cannot be removed), '0.2 Hz reference' (replaces the list by the reference scene of the current scale).

    R02b: the rows are RECONCILED with the state (`rebuild`), never all re-created: a target that appears gets a new row, a target that disappears loses its row (detached first,
    then closed by `close_detached`), a row whose controls would be built differently (another scale: other display units / rails) is replaced, every other row is kept as it is
    (its widgets follow the state through the controller). An edit never rebuilds a row."""
    FIELDS = ("range_m", "velocity_mps", "osc_amplitude_m", "osc_frequency_hz", "osc_phase_rad", "reflection_mag", "reflection_phase_rad", "rcs_m2", "azimuth_deg", "elevation_deg")
    HEAD = ("enabled", "name", "motion")

    def __init__(self, controller: LabController, *, width_px: int = 300):
        _need_widgets()
        self.c = controller
        self.width_px = width_px
        self.message = _html("", "targets-message")
        self.add_button = controller._reg(W.Button(description="Add target", layout=_layout(width="120px")), "targets-add")
        self.ref_button = controller._reg(W.Button(description="0.2 Hz reference", button_style="info", layout=_layout(width="150px"),
                                                   tooltip="replace the scene by the reference scene of the current scale (the researcher's 0.2 Hz oscillation case)"),
                                          "targets-reference")
        self.add_button.on_click(lambda _b: self.add())
        self.ref_button.on_click(lambda _b: self.reference())
        self.rows_box = W.VBox([])
        self.widget = controller._reg(W.VBox([W.HBox([self.add_button, self.ref_button, self.message], layout=_layout(flex_flow="row wrap")), self.rows_box]), "targets-table")
        self._ids = None
        self._rows = {}
        self.lifecycle = dict(rows_built=0, rows_kept=0, rows_closed=0, widgets_closed=0, widgets_kept_displayed=0)     # counters of the reconciliation (tests and the R02b measurement)
        self.errors = []                                        # (operation, exception) of every editor operation that failed for a reason other than a named refusal (`_failed`)
        controller.store.subscribe(self._on_change)
        self.rebuild()

    def _on_change(self, ch):
        ids = tuple(t.id for t in ch.new.targets.targets)
        if ids != self._ids or ch.paths == ("state",):          # a new target list, or a replaced configuration (reset / preset / scale: the specs may differ); an edit never rebuilds
            self.rebuild()
        else:
            self._update_visibility()
        self._sync_orphans()

    # ---------------------------------------------------------------- the specs of the rows (a subclass supplies its own presentation)
    def _target_specs(self, state) -> dict:
        """{target id: {key: ControlSpec}} of the rows of `state` (keys: HEAD + the FIELDS the row shows)."""
        out = {}
        for t in state.targets.targets:
            p = f"targets[{t.id}]"
            d = {"enabled": control_spec(f"{p}.enabled", state, label=f"{t.id} enabled", width_px=130),
                 "name": control_spec(f"{p}.name", state, label="name", width_px=300, label_px=60),
                 "motion": control_spec(f"{p}.motion", state, label="motion", width_px=300, label_px=70)}
            for f in self.FIELDS:
                d[f] = control_spec(f"{p}.{f}", state, width_px=self.width_px)
            out[t.id] = d
        return out

    # ---------------------------------------------------------------- reconciliation
    @staticmethod
    def _row_controls(r: dict) -> list:
        return [r["enabled"], r["name"], r["motion"]] + list(r["fields"].values())

    def controls(self) -> dict:
        """{path: ControlRow} of every control of every row (the scope-4 controls)."""
        return {row.spec.path: row for r in self._rows.values() for row in self._row_controls(r)}

    def _row_matches(self, r: dict, specs: dict) -> bool:
        have = {k: row.spec for k, row in [(k, r[k]) for k in self.HEAD] + list(r["fields"].items())}
        return set(have) == set(specs) and all(_spec_signature(have[k]) == _spec_signature(specs[k]) for k in specs)

    def _build_row(self, tid: str, specs: dict) -> dict:
        c = self.c
        en, nm, mo = (c.make_control(specs[k]) for k in self.HEAD)
        rm = c._reg(W.Button(description="Remove", layout=_layout(width="90px")), f"target-remove:{tid}")
        rm.on_click(lambda _b, tid=tid: self.remove(tid))
        head = W.HBox([en.box, nm.box, mo.box, rm], layout=_layout(flex_flow="row wrap", align_items="center"))
        fields = {f: c.make_control(specs[f]) for f in self.FIELDS if f in specs}
        body = W.HBox([fields[f].box for f in self.FIELDS if f in fields], layout=_layout(flex_flow="row wrap"))
        box = tag(W.VBox([head, body], layout=_layout(border="1px solid #ccc", padding="4px", margin="3px 0")), f"target-row:{tid}")
        self.lifecycle["rows_built"] += 1
        return dict(enabled=en, name=nm, motion=mo, remove=rm, fields=fields, body=body, box=box)

    def rebuild(self):
        """Reconcile the rows with the targets of the state: keep every row whose controls are still built the same way, build the rows of new targets (and of a target whose
        controls changed), detach and then close the rows that are no longer wanted. Row order follows the target list."""
        c = self.c
        st = c.state
        want = self._target_specs(st)
        ids = tuple(t.id for t in st.targets.targets)
        old = self._rows
        new, dropped = {}, []
        for tid in ids:
            r = old.get(tid)
            if r is not None and self._row_matches(r, want[tid]):
                new[tid] = r
                self.lifecycle["rows_kept"] += 1
            else:
                if r is not None:
                    dropped.append((tid, r))
                new[tid] = self._build_row(tid, want[tid])
        dropped += [(tid, r) for tid, r in old.items() if tid not in new]
        for tid, r in dropped:                                   # the controller forgets the removed rows' controls (a REPLACED row's paths were re-bound by make_control)
            if tid not in new:
                c.unbind(f"targets[{tid}]")
                if c._tags.get(f"target-remove:{tid}") is r["remove"]:
                    c._tags.pop(f"target-remove:{tid}", None)
            else:
                for row in self._row_controls(r):
                    if c.rows.get(row.spec.path) is row:
                        c.unbind(row.spec.path, exact=True)
        self._rows = new
        self._ids = ids
        boxes = tuple(new[tid]["box"] for tid in ids)
        if tuple(self.rows_box.children) != boxes:
            self.rows_box.children = boxes                       # the dropped rows are detached HERE, before anything is closed
        self._place_rows(new, ids)                               # B2a: a subclass that shows a part of each row elsewhere (lab_view_b's Advanced accordion) detaches it here too
        self._update_visibility()
        if dropped:
            self._dispose([r for _tid, r in dropped])

    def _place_rows(self, rows: dict, ids: tuple):
        """B2a hook, called by `rebuild` after `rows_box` holds exactly the wanted rows and BEFORE the dropped rows are disposed: a subclass that displays a part of each row in
        another container of its own (lab_view_b.TargetEditor: the per-target group of the ONE 'Advanced parameters' accordion) assigns that container here, so a dropped row is
        detached from EVERY displayed container before `_dispose` closes it. The base table shows each row in `rows_box` only: nothing to do."""
        return None

    def _dispose(self, rows):
        """Close the widgets of detached rows that no displayed container reaches (`close_detached`); the controller's tags of closed widgets are dropped. Without a known displayed
        root (`display_roots` empty: a table used outside the application) nothing is closed (the rows are only detached, the behaviour before R02b)."""
        c = self.c
        self.lifecycle["rows_detached"] = self.lifecycle.get("rows_detached", 0) + len(rows)
        roots = display_roots(c)
        if not roots:
            return
        closed, kept = close_detached([r["box"] for r in rows], roots)
        gone = {id(w) for w in closed}
        for k in [k for k, w in c._tags.items() if id(w) in gone]:
            del c._tags[k]
        self.lifecycle["rows_closed"] += len(rows)
        self.lifecycle["widgets_closed"] += len(closed)
        self.lifecycle["widgets_kept_displayed"] += len(kept)

    def _sync_orphans(self):
        """The rows of this table are THE controls of the target fields (scope 4 owns them; another scope shows the same row or a mirror). When another panel re-created a control
        for one of these fields, the controller's registry points to that one and this row would no longer be refreshed: the registry is handed back to this row (the other panel
        keeps its widget in step itself, as before the reconciliation, when every rebuild of this table re-created and re-registered every row) and the row is refreshed."""
        c = self.c
        for r in self._rows.values():
            for row in self._row_controls(r):
                if c.rows.get(row.spec.path) is not row:
                    c.rows[row.spec.path] = row
                    c._tags[row.tag] = row.widget
                    if row.auto is not None:
                        c._tags[row.tag + ":auto"] = row.auto
                    c._refresh_control(row)

    def _update_visibility(self):
        st = self.c.state
        for tid, r in self._rows.items():
            try:
                st.targets.by_id(tid)
            except LabRefusal:
                continue
            for f, row in r["fields"].items():
                active, _ = _is_active(st, f"targets[{tid}].{f}")
                row.box.layout.display = "" if active else "none"
            r["remove"].disabled = len(st.targets.targets) <= 1

    def _new_id(self, state=None) -> str:
        used = {t.id for t in (self.c.state if state is None else state).targets.targets}
        n = 1
        while f"t{n}" in used:
            n += 1
        return f"t{n}"

    def _failed(self, what: str, exc: Exception, before) -> None:
        """R02bV-01: an editor operation that failed for a reason OTHER than a named refusal (a defect, or a store listener that raised after the commit: `lab_core.LabListenerError`)
        is RECORDED (`errors`, the controller's event log) and DISPLAYED (this editor's message line and the controller's message, level 'error'), with whether the configuration
        changed. It is never left to ipywidgets' callback dispatcher, which hands the traceback to IPython's `showtraceback` on a comm-parented stream that no notebook cell shows:
        the button would look dead (nothing changes, no message). It is not re-raised out of the button callback, where nobody would see it."""
        self.errors.append((what, exc))
        del self.errors[:-50]
        changed = isinstance(exc, L.LabListenerError) or self.c.state is not before
        text = (f"{what} failed: {type(exc).__name__}: {exc}"
                + ("; the configuration WAS changed, a display update failed" if changed else "; the configuration is unchanged"))
        self.message.value = chip_html("ERROR", text)
        self.c.notify(text, "error")
        self.c.log("target_error", what, type(exc).__name__)

    # H2 (R02c / F3 residual): every operation below COMPUTES its new state from the state it is committed over, through `LabStore.update(fn)` (read -> pure compute -> commit,
    # recomputed on the current state when another thread committed in between). Before H2 each one read `self.c.state` first and `store.replace`d the result afterwards: an edit
    # committed meanwhile by another kernel thread (outside LabApp, which also serialises these operations under UI_LOCK) was silently undone. `fn` is pure; the id / target list it
    # built last (the one committed) is kept for the log.
    def add(self):
        st = self.c.state
        try:
            made = []

            def fn(base):
                tid = self._new_id(base)
                last = base.targets.targets[-1]
                spec = dataclasses.replace(L.TargetSpec(), id=tid, name=f"target {tid[1:]}", motion="static", range_m=round(last.range_m + 0.5, 6), osc_amplitude_m=0.0)
                new = L.add_target(base, spec)
                made[:] = [tid]
                return new
            self.c.store.update(fn)
            tid = made[0]
            self.message.value = ""
            self.c.log("target_add", tid)
        except LabRefusal as exc:
            self.message.value = chip_html("REFUSED", str(exc))
            self.c.notify(str(exc), "refused")
        except Exception as exc:                                 # R02bV-01: recorded and shown, never a silent dead button (`_failed`)
            self._failed("add target", exc, st)

    def remove(self, tid: str):
        st = self.c.state
        try:
            self.c.store.update(lambda base: L.remove_target(base, tid))
            self.message.value = ""
            self.c.log("target_remove", tid)
        except LabRefusal as exc:
            self.message.value = chip_html("REFUSED", str(exc))
            self.c.notify(str(exc), "refused")
        except Exception as exc:                                 # R02bV-01 (`_failed`)
            self._failed(f"remove {tid}", exc, st)

    def reference(self):
        st = self.c.state
        try:
            made = []

            def fn(base):
                tgts = L.default_state(base.scale).targets.targets
                new = L.set_field(base, "targets", tgts)
                made[:] = [tgts]
                return new
            self.c.store.update(fn)
            ref = made[0]
            self.message.value = chip_html("INFO", "reference scene loaded (0.2 Hz oscillation case)")
            self.c.log("target_reference", tuple(t.id for t in ref))
        except LabRefusal as exc:
            self.message.value = chip_html("REFUSED", str(exc))
            self.c.notify(str(exc), "refused")
        except Exception as exc:                                 # R02bV-01 (`_failed`)
            self._failed("reference scene", exc, st)

    def row(self, tid: str) -> dict:
        return self._rows[tid]


# ====================================================================================================== figures: specs
_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22")
_KIND_STYLE = MappingProxyType({"ground_truth": dict(linestyle="--", linewidth=1.4), "estimate": dict(linestyle="-", linewidth=1.0, marker="o", markersize=3.0),
                                "realization": dict(linestyle="-", linewidth=0.9), "deterministic_value": dict(linestyle="-", linewidth=1.3),
                                "bound": dict(linestyle=":", linewidth=1.3)})
TRANSFORMS = MappingProxyType({"real": "re", "imag": "im", "abs": "abs", "db20": "20 log10 |y|", "db10": "10 log10 |y|", "phase_rad": "arg", "phase_deg": "arg"})
_COLOR_MAP = {}
_COLOR_LOCK = threading.Lock()


def color_for(name: str) -> str:
    """A stable colour per trace NAME across every figure of the session (first use order)."""
    with _COLOR_LOCK:
        if name not in _COLOR_MAP:
            _COLOR_MAP[name] = _PALETTE[len(_COLOR_MAP) % len(_PALETTE)]
        return _COLOR_MAP[name]


@dataclass(frozen=True, eq=False)
class LineSpec:
    """One displayed curve: a `lab_core.Trace` (SI base units), the label, the transform of complex data and the style. `plane=True` draws a complex trace as Q (y) versus I (x)
    on an equal-scale plane; the trace x (time) then selects the visible samples and the cursor sample."""
    trace: object
    label: str = ""
    transform: str = "real"
    color: str = ""
    linestyle: str = ""
    marker: str = ""
    linewidth: float = 0.0
    plane: bool = False

    def __post_init__(self):
        if not isinstance(self.trace, L.Trace):
            raise LabRefusal("line.trace", "must be a lab_core.Trace")
        if self.transform not in TRANSFORMS:
            raise LabRefusal("line.transform", f"must be one of {tuple(TRANSFORMS)}, got {self.transform!r}")
        if self.plane and not np.iscomplexobj(self.trace.y):
            raise LabRefusal("line.plane", "a plane (I/Q) line needs a complex trace")
        if not self.label:
            object.__setattr__(self, "label", self.trace.name)

    def values(self) -> np.ndarray:
        """The displayed y (transformed). Display arithmetic only."""
        y = np.asarray(self.trace.y)
        t = self.transform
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

    def y_unit(self) -> str:
        u = self.trace.y_unit
        t = self.transform
        if t in ("db20", "db10"):
            return "dB"
        if t == "phase_rad":
            return "rad"
        if t == "phase_deg":
            return "deg"
        return u

    def style(self) -> dict:
        kw = dict(_KIND_STYLE.get(self.trace.kind, _KIND_STYLE["deterministic_value"]))
        if self.linestyle:
            kw["linestyle"] = self.linestyle
        if self.marker:
            kw["marker"] = self.marker
        if self.linewidth:
            kw["linewidth"] = self.linewidth
        kw["color"] = self.color or color_for(self.label)
        return kw


@dataclass(frozen=True, eq=False)
class PanelSpec:
    """One axes of a figure. `lines`: the curves; `ylabel` / `title` optional; `y_log`; `equal_axis` (equal scales: the I/Q plane); `ylim` in the transformed SI unit."""
    lines: tuple
    title: str = ""
    ylabel: str = ""
    y_log: bool = False
    equal_axis: bool = False
    ylim: object = None
    height: float = 1.0

    def __post_init__(self):
        lines = tuple(self.lines)
        if not lines or not all(isinstance(x, LineSpec) for x in lines):
            raise LabRefusal("panel.lines", "must be a non-empty tuple of LineSpec")
        object.__setattr__(self, "lines", lines)
        if self.equal_axis and not all(x.plane for x in lines):
            raise LabRefusal("panel.equal_axis", "equal axes are defined for plane (I/Q) lines")
        if any(x.plane for x in lines) and not all(x.plane for x in lines):
            raise LabRefusal("panel.lines", "plane (I/Q) and ordinary lines cannot share a panel")


@dataclass(frozen=True, eq=False)
class FigureSpec:
    """A figure: panels that share ONE x axis (same quantity and unit; two domains = two figures; a plane panel stands alone). `plot_id` links the figure to its PlotText."""
    plot_id: str
    title: str
    panels: tuple
    xlabel: str = ""
    x_log: bool = False
    block: str = ""

    def __post_init__(self):
        ps = tuple(self.panels)
        if not ps or not all(isinstance(p, PanelSpec) for p in ps):
            raise LabRefusal("figure.panels", "must be a non-empty tuple of PanelSpec")
        object.__setattr__(self, "panels", ps)
        planes = [any(l.plane for l in p.lines) for p in ps]
        if any(planes) and len(ps) != 1:
            raise LabRefusal("figure.panels", "a plane (I/Q) panel must be the only panel of its figure")
        units = {l.trace.x_unit for p in ps for l in p.lines}
        if len(units) > 1:
            raise LabRefusal("figure.x_unit", f"every trace of a figure must share the x unit, got {sorted(units)}")
        if self.block and self.block not in L.BLOCKS:
            raise LabRefusal("figure.block", f"unknown block {self.block!r}")

    @property
    def is_plane(self) -> bool:
        return any(l.plane for p in self.panels for l in p.lines)

    @property
    def x_unit(self) -> str:
        return next(iter({l.trace.x_unit for p in self.panels for l in p.lines}))

    def lines(self) -> tuple:
        return tuple(l for p in self.panels for l in p.lines)

    def labels(self) -> tuple:
        out = []
        for l in self.lines():
            if l.label not in out:
                out.append(l.label)
        return tuple(out)

    def x_extent(self) -> tuple:
        if not any(l.trace.x.size for l in self.lines()):
            raise LabRefusal("figure.x", "no samples to display: every trace of the figure is empty")
        lo = min(float(np.min(l.trace.x)) for l in self.lines() if l.trace.x.size)
        hi = max(float(np.max(l.trace.x)) for l in self.lines() if l.trace.x.size)
        if self.x_log:
            pos = [float(np.min(l.trace.x[l.trace.x > 0])) for l in self.lines() if np.any(l.trace.x > 0)]
            if not pos:
                raise LabRefusal("figure.x_log", "a logarithmic x axis needs positive x values")
            lo = max(lo, min(pos)) if lo <= 0 else lo
        if not hi > lo:
            hi = lo + (abs(lo) * 1e-3 if lo else 1.0)
        return lo, hi


# ====================================================================================================== figures: rendering and readout (pure)
MAX_POINTS = 6000


def _window_mask(x: np.ndarray, x0: float, x1: float) -> np.ndarray:
    return (x >= x0) & (x <= x1)


def _decimate(x, y, max_points=MAX_POINTS):
    """Min/max envelope decimation for DISPLAY (keeps the extremes of each bucket, in x order). The data and the readout are never decimated."""
    n = x.size
    if n <= max_points:
        return x, y
    nb = max_points // 2
    edges = np.linspace(0, n, nb + 1).astype(int)
    idx = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = y[a:b]
        if np.all(np.isnan(seg)):
            idx.append(a)
            continue
        i0, i1 = a + int(np.nanargmin(seg)), a + int(np.nanargmax(seg))
        idx.extend(sorted({i0, i1}))
    idx = np.asarray(idx, dtype=int)
    return x[idx], y[idx]


def _frac_to_x(spec: FigureSpec, frac: float, lo: float, hi: float) -> float:
    if spec.x_log:
        return 10.0 ** (math.log10(lo) + frac * (math.log10(hi) - math.log10(lo)))
    return lo + frac * (hi - lo)


ZOOM_FLOOR_MARGIN = 1.001        # a closed window of exactly one spacing can miss its sample by one rounding error (its edge falls on a sample): 0.1 % of margin, far above 1e-12


def _finest_spacing_fraction(spec) -> float:
    """The smallest positive spacing between consecutive samples of any line of `spec`, as a fraction of the x extent (in log10 x for a log axis), times ZOOM_FLOOR_MARGIN; 1e-9
    when it cannot be told (a spec without lines, one-sample traces). A window of that width holds at least one sample of the finest UNIFORMLY spaced trace."""
    floor = 1e-9
    try:
        lines = spec.lines()
        lo, hi = spec.x_extent()
        log = bool(spec.x_log)
    except (AttributeError, LabRefusal):
        return floor
    if log:
        if not (lo > 0 and hi > lo):
            return floor
        width = math.log10(hi) - math.log10(lo)
    else:
        width = hi - lo
    if not width > 0:
        return floor
    best = math.inf
    for l in lines:
        x = np.asarray(l.trace.x, dtype=float)
        if log:
            x = np.log10(x[x > 0])
        x = x[np.isfinite(x)]
        if x.size < 2:
            continue
        d = np.diff(x) if bool(np.all(x[1:] >= x[:-1])) else np.diff(np.sort(x))
        d = d[d > 0]
        if d.size:
            best = min(best, float(d.min()))
    return max(floor, best / width * ZOOM_FLOOR_MARGIN) if math.isfinite(best) else floor


def _nearest(x: np.ndarray, x0: float) -> int:
    """Index of the sample nearest to x0 (x need not be sorted)."""
    if x.size == 0:
        return -1
    if x.size > 1 and np.all(x[1:] >= x[:-1]):
        j = int(np.searchsorted(x, x0))
        if j <= 0:
            return 0
        if j >= x.size:
            return x.size - 1
        return j if abs(x[j] - x0) < abs(x[j - 1] - x0) else j - 1
    return int(np.argmin(np.abs(x - x0)))


@dataclass(frozen=True)
class ReadoutRow:
    """Cursor readout of one visible trace: the NEAREST sample (no interpolation)."""
    label: str
    panel: int
    index: int
    x: float
    x_unit: str
    value: object                  # the displayed (transformed) value
    y_unit: str
    raw: object                    # the sample of the trace (complex for an I/Q trace)
    text: str


def _is_vertical_marker(l) -> bool:
    """A LineSpec that is a VERTICAL marker (an annotation drawn as a 2-3 point line at one x, e.g. the nominal band edges): its y values are the ends of the marker, not a level. A one-sample
    trace is a value and keeps its readout."""
    if l.plane:
        return False
    x = np.asarray(l.trace.x, dtype=float)
    return 2 <= x.size <= 3 and bool(np.all(x == x[0]))


def _has_no_finite_sample(l) -> bool:
    """A trace with NO finite sample at all (e.g. a hardware-phase difference when both delays are zero): nothing to read, so it is not listed in the readout (VAL2 fix ped-F03)."""
    y = np.asarray(l.trace.y)
    return y.size > 0 and not bool(np.any(np.isfinite(y)))


def readout(spec: FigureSpec, cursor_x: float, hidden=frozenset()) -> list:
    """Nearest-sample readout of every VISIBLE line at `cursor_x` (SI): label, sample index, the sample's own x, the displayed value with units. A vertical marker line is listed as a
    marker without a level (VAL2 fix ped-F04); a trace with no finite sample at all is not listed (VAL2 fix ped-F03)."""
    rows = []
    for pi, p in enumerate(spec.panels):
        for l in p.lines:
            if l.label in hidden:
                continue
            x = l.trace.x
            j = _nearest(x, cursor_x)
            if j < 0:
                continue
            if _is_vertical_marker(l):
                rows.append(ReadoutRow(l.label, pi, j, float(x[j]), l.trace.x_unit, float("nan"), l.y_unit(), float("nan"), f"vertical marker at x = {eng_format(float(x[j]), l.trace.x_unit)} (no level)"))
                continue
            if _has_no_finite_sample(l):
                continue
            raw = l.trace.y[j]
            if l.plane:
                val = complex(raw)
                txt = f"I = {eng_format(val.real, l.trace.y_unit)}, Q = {eng_format(val.imag, l.trace.y_unit)}"
            else:
                val = float(l.values()[j])
                txt = eng_format(val, l.y_unit()) if math.isfinite(val) else ("NaN (masked / undefined)" if math.isnan(val) else eng_format(val, l.y_unit()))
                if np.iscomplexobj(l.trace.y) and l.transform in ("real", "imag"):
                    txt += f"   [{TRANSFORMS[l.transform]} of {eng_format(complex(raw), l.trace.y_unit)}]"
            rows.append(ReadoutRow(l.label, pi, j, float(x[j]), l.trace.x_unit, val, l.y_unit(), raw, txt))
    return rows


OVERLAY_NOTE = MappingProxyType({"STALE": "this plot belongs to an obsolete configuration", "NOT COMPUTED": "no result yet", "RUNNING": "computing; the plot is the previous result",
                                 "REFUSED": "this block is refused: no result is displayed as current", "NOT EVALUATED": "an upstream block is refused: no evaluation", "ERROR": "the computation failed"})


def overlay_chip(overlay) -> str:
    """The chip that names a watermark (STALE / NOT COMPUTED / RUNNING / REFUSED / NOT EVALUATED / ERROR) with its meaning; ' for None."""
    if not overlay:
        return ""
    st = overlay.replace(" ", "_")
    return chip_html(st if st in STATUS_STYLE else "INFO", OVERLAY_NOTE.get(overlay, ""))


def x_digits(x: float, span: float, base: int = 4) -> int:
    """Significant digits that tell positions `span` apart at |x| (review ui-A0b-R-04: 4 digits cannot tell samples 0.5 us apart at 1.06 ms). `base` for an ordinary window; at most 15."""
    try:
        x, span = abs(float(x)), abs(float(span))
    except (TypeError, ValueError):
        return base
    if not (math.isfinite(x) and math.isfinite(span)) or span <= 0.0 or x == 0.0:
        return base
    return int(min(15, max(base, math.ceil(math.log10(x / span)) + 3)))


def window_digits(window) -> int:
    """`x_digits` for a window (x0, x1) (None -> 4)."""
    if window is None:
        return 4
    x0, x1 = float(window[0]), float(window[1])
    return x_digits(max(abs(x0), abs(x1)), x1 - x0)


def readout_html(rows, cursor_x: float, x_unit: str, overlay=None, window=None) -> str:
    """The readout block. `window` = (x0, x1) (SI): the x values are printed with the digits that resolve the window, and a trace whose NEAREST sample lies outside it says so."""
    sig = window_digits(window)
    head = f"cursor at x = {eng_format(cursor_x, x_unit, sig)}"
    if overlay:
        head += f"  &mdash; {overlay_chip(overlay)} (values belong to the displayed, obsolete or blocked data)"

    def xcell(r):
        t = f"x = {_esc(eng_format(r.x, r.x_unit, sig))} (sample {r.index})"
        if window is not None and not (float(window[0]) <= r.x <= float(window[1])):
            t += ' <i style="color:#8a4b00">[this sample lies outside the window]</i>'
        return t
    body = "".join(f'<tr><td style="padding:0 8px"><span style="color:{color_for(r.label)}">&#9632;</span> {_esc(r.label)}</td>'
                   f'<td style="padding:0 8px">{xcell(r)}</td><td style="padding:0 8px"><b>{_esc(r.text)}</b></td></tr>' for r in rows)
    return f'<div style="font-size:90%;font-family:monospace">{head}<table class="lab-readout">{body}</table></div>'


def _axis_factor(vals, unit):
    if not unit_takes_prefix(unit):
        return 1.0, ("" if unit == "1" else unit)
    return scaled_unit(unit, float(np.nanmax(np.abs(vals))) if vals.size and np.any(np.isfinite(vals)) else 1.0)


def render_png(spec: FigureSpec, *, dpi: int = 100, **kw) -> bytes:
    """Render a FigureSpec to PNG bytes with matplotlib's Agg canvas (no pyplot, no global state); see `build_figure` for the keywords. Deterministic for equal inputs."""
    fig = build_figure(spec, dpi=dpi, **kw)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()


_PLACEHOLDERS = {}


def placeholder_png(size_px=(900, 0), text: str = "no data yet") -> bytes:
    """A small grey PNG with `text`, shown by a `FigureView` that has no data (instead of a broken-image glyph). Cached per (size, text); deterministic."""
    key = (int(size_px[0] or 900), int(size_px[1] or 300), str(text))
    png = _PLACEHOLDERS.get(key)
    if png is None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(key[0] / 100.0, key[1] / 100.0), dpi=100)
        FigureCanvasAgg(fig)
        fig.patch.set_facecolor("#f4f4f4")
        fig.text(0.5, 0.5, key[2], ha="center", va="center", fontsize=16, color="#777777")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        png = _PLACEHOLDERS[key] = buf.getvalue()
    return png


def build_figure(spec: FigureSpec, *, xlim=None, cursor_x=None, overlay=None, hidden=frozenset(), size_px=(900, 0), dpi: int = 100, show_cursor_markers: bool = True):
    """The matplotlib Figure (Agg canvas, not pyplot) of a FigureSpec. `xlim` = (x0, x1) in SI (default: the full extent); `overlay` a watermark ('STALE', 'REFUSED', ...) that also
    fades the curves; `cursor_x` draws the cursor and marks the nearest sample of each visible line; `hidden`: labels of the lines not drawn."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    n = len(spec.panels)
    w_px = int(size_px[0] or 900)
    h_px = int(size_px[1] or (max(300, 230 * n + 40) if not spec.is_plane else 520))
    fig = Figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("white")
    ratios = [p.height for p in spec.panels]
    axes = fig.subplots(n, 1, sharex=not spec.is_plane, gridspec_kw={"height_ratios": ratios}) if n > 1 else [fig.subplots(1, 1)]
    axes = list(np.atleast_1d(axes))
    full = spec.x_extent()
    x0, x1 = (float(xlim[0]), float(xlim[1])) if xlim is not None else full
    if not x1 > x0:
        raise LabRefusal("xlim", f"x0 < x1 required, got {xlim!r}")
    alpha = 0.35 if overlay else 1.0
    if spec.x_log:
        xf, xunit_lbl = 1.0, ("" if spec.x_unit == "1" else spec.x_unit)
    else:
        xf, xunit_lbl = scaled_unit(spec.x_unit, max(abs(x0), abs(x1)))
    for pi, (ax, p) in enumerate(zip(axes, spec.panels)):
        vis = [l for l in p.lines if l.label not in hidden]
        allv = []
        if spec.is_plane:
            _render_plane(ax, p, vis, x0, x1, alpha, cursor_x, show_cursor_markers)
        else:
            units = {l.y_unit() for l in vis} or {p.lines[0].y_unit()}
            wins = []
            for l in vis:
                m = _window_mask(l.trace.x, x0, x1)
                wins.append((l, m))
                vv = l.values()[m]
                allv.append(vv[np.isfinite(vv)])
            cat = np.concatenate(allv) if allv else np.array([])
            yf, yunit = (_axis_factor(cat, next(iter(units))) if len(units) == 1 else (1.0, "mixed units"))
            for l, m in wins:
                xs, ys = _decimate(l.trace.x[m], l.values()[m])
                ax.plot(xs * xf, ys * yf, label=l.label, alpha=alpha, **l.style())
            if cursor_x is not None and show_cursor_markers and vis:
                for r in readout(FigureSpec(spec.plot_id, spec.title, (PanelSpec(tuple(vis)),), spec.xlabel, spec.x_log), cursor_x):
                    if np.isfinite(r.value):
                        ax.plot([r.x * xf], [r.value * yf], marker="o", markersize=5, color=color_for(r.label), markeredgecolor="k", alpha=alpha)
            if p.ylim is not None:
                ax.set_ylim(p.ylim[0] * yf, p.ylim[1] * yf)
            elif cat.size:
                lo, hi = float(np.min(cat)) * yf, float(np.max(cat)) * yf
                pad = 0.06 * (hi - lo) if hi > lo else (0.06 * abs(hi) if hi else 1.0)
                ax.set_ylim(lo - pad, hi + pad)
            lbl = p.ylabel or (vis[0].trace.name if len(vis) == 1 else "")
            ax.set_ylabel(f"{lbl} [{yunit}]" if yunit and yunit != "mixed units" else (f"{lbl} ({yunit})" if lbl else yunit))
            if p.y_log:
                ax.set_yscale("log")
            if spec.x_log:
                ax.set_xscale("log")
            ax.set_xlim(x0 * xf, x1 * xf)
            if not spec.x_log:
                ax.ticklabel_format(axis="x", useOffset=False)                 # a narrow window at a large x reads '1.0620 ... 1.0625', not '0.0004 ... + 1.062' (ui-A0b-R-04)
            if vis and not any(bool(m.any()) for _l, m in wins):
                ax.text(0.5, 0.5, "no sample in this window", transform=ax.transAxes, ha="center", va="center", fontsize=12, color="#8a4b00")
            if cursor_x is not None and x0 <= cursor_x <= x1:
                ax.axvline(cursor_x * xf, color="0.25", linewidth=0.8, linestyle=":")
        ax.grid(True, alpha=0.3)
        ttl = p.title or (spec.title if pi == 0 else "")
        if ttl:
            ax.set_title(ttl + ("   [" + overlay + "]" if overlay and pi == 0 else ""), fontsize=10, color="#b3261e" if overlay and pi == 0 else "black")
        if vis:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    if not spec.is_plane:
        base = spec.xlabel or "x"
        axes[-1].set_xlabel(f"{base} [{xunit_lbl}]" if xunit_lbl else base)
    if overlay:
        fig.text(0.5, 0.5, overlay, rotation=25, fontsize=44, color="#b3261e", alpha=0.22, ha="center", va="center", fontweight="bold")
        for ax in axes:
            for s in ax.spines.values():
                s.set_edgecolor("#b3261e")
    fig.tight_layout()
    return fig


PLANE_MAX_POINTS = 20000
_PLANE_ULPS = 64.0          # a plane whose extent is below 64 ulps of its centre is a point for the display (float noise, not a shape)


def _render_plane(ax, p: PanelSpec, vis, x0, x1, alpha, cursor_x, markers):
    """I/Q plane: Q versus I with EQUAL scales; the trace x (time) selects the displayed samples."""
    ext = []
    thinned = 0
    n_in = 0
    for l in vis:
        m = _window_mask(l.trace.x, x0, x1)
        y = np.asarray(l.trace.y)[m]
        n_in += int(y.size)
        fi = np.isfinite(y)
        ext.append(y[fi])                                              # the axis limits use EVERY finite sample of the window (a stride would hide an outlier the readout reports)
        if y.size > PLANE_MAX_POINTS:
            stride = int(math.ceil(y.size / PLANE_MAX_POINTS))
            keep = np.zeros(y.size, dtype=bool)
            keep[::stride] = True
            if fi.any():                                               # the extreme samples are always drawn, in path order (ui sci-A0b-R-02)
                yf, ix = y[fi], np.flatnonzero(fi)
                keep[ix[[int(np.argmin(yf.real)), int(np.argmax(yf.real)), int(np.argmin(yf.imag)), int(np.argmax(yf.imag))]]] = True
            thinned = max(thinned, stride)
            y = y[keep]
        st = l.style()
        st.pop("marker", None)
        ax.plot(np.real(y), np.imag(y), label=l.label, alpha=alpha, **st)
    if vis and n_in == 0:
        ax.text(0.5, 0.5, "no sample in this window", transform=ax.transAxes, ha="center", va="center", fontsize=12, color="#8a4b00")
    if thinned:
        ax.text(0.01, 0.01, f"more than {PLANE_MAX_POINTS} samples: one in {thinned} drawn (+ the extremes); limits use all", transform=ax.transAxes, fontsize=7, color="#555555", va="bottom")
    cat = np.concatenate(ext) if ext else np.array([], dtype=complex)
    unit = next(iter({l.trace.y_unit for l in vis}), "")
    if cursor_x is not None and markers:
        for l in vis:
            j = _nearest(l.trace.x, cursor_x)
            if j >= 0 and np.isfinite(l.trace.y[j]):
                ax.plot([l.trace.y[j].real], [l.trace.y[j].imag], marker="o", markersize=7, color=color_for(l.label), markeredgecolor="k", alpha=alpha)
    ax.axhline(0, color="0.6", linewidth=0.6)
    ax.axvline(0, color="0.6", linewidth=0.6)
    if cat.size:
        cx, cy = 0.5 * (cat.real.min() + cat.real.max()), 0.5 * (cat.imag.min() + cat.imag.max())
        span = max(cat.real.max() - cat.real.min(), cat.imag.max() - cat.imag.min())
        scale = max(abs(cx), abs(cy))
        if span > _PLANE_ULPS * np.finfo(float).eps * scale and span > 0.0:
            half = 0.55 * span
        else:                                                          # one point / a constant phasor: an explicit symmetric span (identical limits make matplotlib warn on every repaint)
            half = 0.05 * scale if scale > 0.0 else 1.0
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")
    f, pre = _axis_factor(np.abs(cat), unit) if cat.size else (1.0, unit)
    ax.set_xlabel(f"I [{pre}]" if pre else "I")
    ax.set_ylabel(f"Q [{pre}]" if pre else "Q")
    if f != 1.0:
        from matplotlib.ticker import FuncFormatter
        fm = FuncFormatter(lambda v, _p, f=f: f"{v * f:.4g}")
        ax.xaxis.set_major_formatter(fm)
        ax.yaxis.set_major_formatter(fm)


# ====================================================================================================== trace registry (global oscilloscope feed)
@dataclass(frozen=True, eq=False)
class RegistryEntry:
    source: str
    label: str
    trace: object
    transform: str
    plane: bool
    panel_title: str
    plot_id: str
    block: str
    stale: bool

    @property
    def key(self) -> str:
        return f"{self.source}/{self.label}"


class TraceRegistry:
    """Every trace currently displayed by a FigureView (the feed of the global oscilloscope, scope-independent). `publish(source, spec, stale)` replaces the entries of `source`;
    `set_stale(source, flag)` flags them; `entries()` lists them; `subscribe(fn)` is called with the registry after every change."""

    def __init__(self):
        self._by_source = {}
        self._lock = threading.RLock()
        self._subs = []
        self.version = 0

    def publish(self, source: str, spec: FigureSpec, stale: bool = False):
        ents = []
        for p in spec.panels:
            for l in p.lines:
                ents.append(RegistryEntry(source, l.label, l.trace, l.transform, l.plane, p.title or spec.title, spec.plot_id, spec.block or l.trace.block, stale))
        with self._lock:
            self._by_source[source] = tuple(ents)
            self.version += 1
        self._notify()

    def set_stale(self, source: str, stale: bool):
        with self._lock:
            old = self._by_source.get(source)
            if old is None or (old and old[0].stale == stale):
                return
            self._by_source[source] = tuple(dataclasses.replace(e, stale=stale) for e in old)
            self.version += 1
        self._notify()

    def withdraw(self, source: str):
        with self._lock:
            if self._by_source.pop(source, None) is not None:
                self.version += 1
        self._notify()

    def entries(self) -> tuple:
        with self._lock:
            return tuple(e for ents in self._by_source.values() for e in ents)

    def sources(self) -> tuple:
        with self._lock:
            return tuple(self._by_source)

    def find(self, key: str):
        for e in self.entries():
            if e.key == key or e.label == key:
                return e
        return None

    def subscribe(self, fn):
        self._subs.append(fn)

    def clear(self):
        with self._lock:
            self._by_source.clear()
            self.version += 1
        self._notify()

    def _notify(self):
        for fn in list(self._subs):
            fn(self)


TRACE_REGISTRY = TraceRegistry()


# ====================================================================================================== FigureView
class FigureView:
    """Figure widget: Image + x-range slider, zoom +/- / pan / reset buttons, cursor slider with the nearest-sample readout and per-trace visibility checkboxes. The zoom acts on
    the x axis shared by the panels; the y limits follow the visible window. A watermark (`set_overlay`) marks STALE / REFUSED / NOT COMPUTED data; the displayed numbers stay
    those of the displayed data (the readout says so)."""
    SLIDER_MAX = 1000

    def __init__(self, spec: FigureSpec | None = None, *, name: str, block: str = "", controller: LabController | None = None, registry=None, size_px=(900, 0), publish: bool = True,
                 tag_registry=None):
        _need_widgets()
        self.name = name
        self._checks = {}                  # B2a: {trace label: its visibility Checkbox} (reused across set_spec; `_build_checks`)
        self._checks_quiet = 0
        # the tag registry the checkboxes' tags may be registered in (the controller's): a closed checkbox's tag is forgotten there (`_close_checks`)
        self._tag_registry = tag_registry if tag_registry is not None else (controller._tags if controller is not None else None)
        self.block = block
        self.size_px = size_px
        self.registry = registry if registry is not None else (controller.registry if controller is not None else TRACE_REGISTRY)
        self.publish = publish
        self.spec = None
        self.overlay = "NOT COMPUTED"
        self.hidden = set()
        self._f0, self._f1 = 0.0, 1.0
        self._cursor = 0.5
        self._minfrac_spec, self._minfrac = None, 1e-9
        self._png = b""
        self._quiet = 0
        self._n_renders = 0
        self._suspended = False            # set by the SHELL (`suspend`): the whole scope is hidden. Independent of the panel's own tab flag, which `activate` / `active =` set
        self.active = True                # False: a hidden tab; the PNG is not repainted (the figure is marked 'render pending') until `activate(True)`
        self._dirty = False
        self._painted_overlay = "NOT COMPUTED"      # the watermark drawn in the PNG on screen (the placeholder says 'not computed'); see `painted_overlay`
        self.image = W.Image(value=placeholder_png(size_px), format="png", width=size_px[0] or 900, layout=_layout(max_width="100%", height="auto"))      # shrinks on a narrow screen, keeps the aspect
        sm = self.SLIDER_MAX
        self.xrange = W.IntRangeSlider(value=(0, sm), min=0, max=sm, step=1, description="x range", continuous_update=False, layout=_layout(width="520px"),
                                       readout=False, style={"description_width": "70px"})
        self.cursor = W.IntSlider(value=sm // 2, min=0, max=sm, step=1, description="cursor", continuous_update=False, layout=_layout(width="520px"), readout=False,
                                  style={"description_width": "70px"})
        mk = lambda d, t, w="80px": W.Button(description=d, tooltip=t, layout=_layout(width=w))
        self.b_zoom_in, self.b_zoom_out = mk("Zoom +", "zoom in x2 about the window centre (stops at one sample spacing of the finest trace); the cursor keeps its x"), mk("Zoom -", "zoom out x2 about the window centre")
        self.b_pan_l, self.b_pan_r, self.b_reset = mk("< Pan", "pan left by 25 % of the window"), mk("Pan >", "pan right by 25 % of the window"), mk("Reset", "full x extent")
        _tip(self.cursor, "cursor position as a fraction of the visible window; Zoom +/-, Pan and Reset keep the cursor at the x it marks (it moves to the window edge when the window no "
                          "longer holds that x)")
        _tip(self.xrange, f"visible x window in steps of 1/{sm} of the extent; a window narrower than a few steps is set with Zoom +/- (the label shows the exact window)")
        self.window_label = W.HTML(value="")
        self.readout_html = W.HTML(value="")
        self.checks_box = W.HBox([], layout=_layout(flex_flow="row wrap"))
        self.flag = W.HTML(value="")
        self._update_flag()                # never a silent blank: 'NOT COMPUTED' (or 'no data') is written from the start
        ctl = W.HBox([self.b_zoom_out, self.b_zoom_in, self.b_pan_l, self.b_pan_r, self.b_reset, self.window_label], layout=_layout(flex_flow="row wrap", align_items="center"))
        self.widget = W.VBox([self.flag, self.image, ctl, self.xrange, self.cursor, self.checks_box, self.readout_html])
        for w, t in ((self.image, "image"), (self.xrange, "xrange"), (self.cursor, "cursor"), (self.b_zoom_in, "zoom-in"), (self.b_zoom_out, "zoom-out"), (self.b_pan_l, "pan-left"),
                     (self.b_pan_r, "pan-right"), (self.b_reset, "reset"), (self.window_label, "window"), (self.readout_html, "readout"), (self.checks_box, "checks"),
                     (self.flag, "flag")):
            tag(w, f"fig:{name}:{t}")
        tag(self.widget, f"fig:{name}")
        self.xrange.observe(self._xrange_changed, names="value")
        self.cursor.observe(self._cursor_changed, names="value")
        self.b_zoom_in.on_click(lambda _b: self.zoom(2.0))
        self.b_zoom_out.on_click(lambda _b: self.zoom(0.5))
        self.b_pan_l.on_click(lambda _b: self.pan(-0.25))
        self.b_pan_r.on_click(lambda _b: self.pan(0.25))
        self.b_reset.on_click(lambda _b: self.reset())
        if controller is not None:
            controller.attach_view(block, self) if block else None
            for w in walk(self.widget):
                if getattr(w, "_lab_tag", None):
                    controller._tags[w._lab_tag] = w
        if spec is not None:
            self.set_spec(spec)

    # ---------------------------------------------------------------- spec / state
    def set_spec(self, spec: FigureSpec, overlay="__keep__"):
        """Display new data. The x window and the cursor are kept when the extent is unchanged, else reset. A new spec does NOT clear the overlay by itself unless `overlay` is given
        (the controller sets it from the block status)."""
        if not isinstance(spec, FigureSpec):
            raise LabRefusal("figure", "must be a FigureSpec")
        new_ext = spec.x_extent()                       # may refuse (no samples): BEFORE anything is replaced, so a refused spec leaves the previous figure intact
        old_ext = self.spec.x_extent() if self.spec is not None else None
        self.spec = spec
        if old_ext is None or old_ext != new_ext:
            self._f0, self._f1 = 0.0, 1.0
            self._sync_slider()
            self._cursor = 0.5                                      # the documented rule: the cursor is reset with the window (VAL fix ped-VAL-06: a deterministic function of the spec, so that
            self._quiet += 1                                        # returning to the former data gives the identical figure), then moved off a masked sample
            try:
                self.cursor.value = int(round(0.5 * self.SLIDER_MAX))
            finally:
                self._quiet -= 1
            self._snap_cursor_to_valid()
        if overlay != "__keep__":
            self.overlay = overlay
        labels = spec.labels()
        self.hidden &= set(labels)
        self._build_checks(labels)
        if self.publish:
            self.registry.publish(self.name, spec, stale=self.stale)
        self._render()
        self._update_flag()

    def _snap_cursor_to_valid(self):
        """VAL fix ped-VAL-06: a figure opens with its cursor at the middle of the window; when that sample is masked / undefined (NaN) for a visible trace, the cursor moves to the
        NEAREST sample where every visible trace of the main grid is finite, so the first readout is a value and not 'NaN (masked / undefined)'. A cursor that already reads values
        stays where it is. Nothing is interpolated; the readout is still the nearest sample."""
        spec = self.spec
        lines = [l for p in spec.panels for l in p.lines if l.label not in self.hidden and not _is_vertical_marker(l) and not _has_no_finite_sample(l)]
        if not lines:
            return
        names = {l.label for l in lines}
        rows = [r for r in readout(spec, self.cursor_x, self.hidden) if r.label in names]
        if all(np.all(np.isfinite(np.asarray(r.raw))) for r in rows):
            return
        main = max(lines, key=lambda l: np.asarray(l.trace.x).size)
        x = np.asarray(main.trace.x, dtype=float)
        mask = np.isfinite(x)
        for l in lines:
            if np.asarray(l.trace.x).size == x.size:
                v = np.asarray(l.trace.y) if l.plane else np.asarray(l.values())
                mask &= np.all(np.isfinite(v.reshape(v.shape[0], -1)), axis=1) if v.ndim > 1 else np.isfinite(v)
        if not mask.any():
            return
        cand = x[mask]
        xc = float(cand[int(np.argmin(np.abs(cand - self.cursor_x)))])
        x0, x1 = self.xlim()
        if spec.x_log:
            if not (x0 > 0 and xc > 0):
                return
            frac = (math.log10(xc) - math.log10(x0)) / (math.log10(x1) - math.log10(x0))
        else:
            frac = (xc - x0) / (x1 - x0)
        self._cursor = float(min(max(frac, 0.0), 1.0))
        self._quiet += 1
        try:
            self.cursor.value = int(round(self._cursor * self.SLIDER_MAX))
        finally:
            self._quiet -= 1

    @property
    def stale(self) -> bool:
        return self.overlay == "STALE"

    def set_stale(self, flag: bool):
        self.set_overlay("STALE" if flag else None)

    def set_overlay(self, text, render: bool = True):
        """Set the watermark (None = current) and the flag chip. render=False only records it (the caller is about to draw new data with `set_spec`, which draws once with the right
        watermark). 'RUNNING' never repaints the PNG (the figure already carries the STALE / NOT COMPUTED watermark, or is current data): only the chip and the readout header change.
        An inactive figure (hidden tab) is not repainted either: it is marked 'render pending'.
        The watermark RECORDED (`overlay`) and the watermark PAINTED in the PNG (`painted_overlay`) are tracked apart: a call with the recorded value but a different painted one
        (an earlier render=False, or a repaint that happened while the overlay was 'RUNNING') repaints, so the PNG never keeps a watermark the flag no longer states."""
        changed = text != self.overlay
        self.overlay = text
        if changed and self.publish and self.spec is not None:
            self.registry.set_stale(self.name, text is not None)
        if self.spec is not None and render:
            if text == "RUNNING":
                if changed:
                    self._refresh_html()
            elif self._painted_overlay != text or self._dirty:
                self._render()
            elif changed:
                self._refresh_html()                       # the PNG already carries this watermark (e.g. RUNNING -> back to STALE): only the readout header follows
        if changed or render:
            self._update_flag()

    @property
    def renders(self) -> int:
        """PNG repaints of this figure. Every subclass that repaints counts it with `self.renders += 1` right after drawing: the setter records the watermark that repaint drew
        (`painted_overlay`), so a subclass with its own `_render` is tracked too."""
        return self._n_renders

    @renders.setter
    def renders(self, value: int):
        self._n_renders = int(value)
        self._painted_overlay = self.overlay

    @property
    def painted_overlay(self):
        """The watermark of the PNG on screen (what the last repaint drew), which `overlay` (the watermark recorded) equals once the figure is up to date."""
        return self._painted_overlay

    def _update_flag(self):
        """The chip above the image: the watermark in force; a figure without data says so (never a silent blank); an inactive figure with a pending repaint says so."""
        if self.spec is None:
            self.flag.value = overlay_chip(self.overlay) if self.overlay else chip_html("INFO", "no data drawn in this figure yet")
            return
        self.flag.value = (overlay_chip(self.overlay) + (chip_html("INFO", "render pending: the figure is drawn when its tab is shown") if self._dirty else "")
                           + (chip_html("INFO", "no sample in this window: zoom out or pan") if self.empty_window() else ""))

    @property
    def active(self) -> bool:
        """True when the PNG is repainted at once: the figure's tab is open (`activate`, set by the panel) AND its scope is not suspended (`suspend`, set by the shell). The two
        flags are independent, so a panel that re-activates its open tab at every refresh cannot undo the shell's hiding of the whole scope. Assigning sets the tab flag."""
        return self._tab_on and not self._suspended

    @active.setter
    def active(self, value: bool):
        self._tab_on = bool(value)

    def activate(self, on: bool = True):
        """Show / hide the figure logically (its TAB): an inactive figure is not repainted (cost control); activating it draws it if a repaint is pending and its scope is shown."""
        self._tab_on = bool(on)
        if self.active and self._dirty:
            self._render()
            self._update_flag()

    def suspend(self, on: bool = True):
        """The shell hides (on=True) or shows the scope that owns this figure: while suspended it is not repainted whatever its tab flag says ('render pending'); resuming draws it
        ONCE if a repaint is pending and its tab is open. `LabController.set_active_blocks` / `adopt_views` call this."""
        self._suspended = bool(on)
        if self.active and self._dirty:
            self._render()
            self._update_flag()

    def _refresh_html(self):
        """Readout header + window label from the current data and watermark, without a PNG repaint."""
        if self.spec is None:
            return
        self.readout_html.value = readout_html(self.readout_rows(), self.cursor_x, self.spec.x_unit, self.overlay, window=self.xlim())

    def window_text(self) -> str:
        """The window label: its ends with the digits that resolve it, and the notes about a window the controls cannot express or that holds no sample."""
        x0, x1 = self.xlim()
        sig = window_digits((x0, x1))
        txt = f"window: {eng_format(x0, self.spec.x_unit, sig)} &hellip; {eng_format(x1, self.spec.x_unit, sig)}"
        notes = []
        if self._f1 - self._f0 < 10.0 / self.SLIDER_MAX:
            notes.append("narrower than the x-range slider can show (its step is 1/%d of the extent): use Zoom / Pan; touching the slider widens the window" % self.SLIDER_MAX)
        if self.empty_window():
            notes.append("no sample in this window")
        return f'<span style="font-size:90%">{txt}</span>' + "".join(f' <span style="font-size:85%;color:#8a4b00">({_esc(n)})</span>' for n in notes)

    def empty_window(self) -> bool:
        """True when no VISIBLE trace has a sample inside the window (the plot is then empty: `window_text`, the flag and the figure say so, never a silent blank)."""
        spec = self.spec
        if spec is None:
            return False
        try:
            lines = [l for l in spec.lines() if l.label not in self.hidden]
        except AttributeError:                                  # a duck-typed spec without lines (lab_view_c.PlotView draws its own figure)
            return False
        if not lines:
            return False
        x0, x1 = self.xlim()
        return not any(bool(np.any(_window_mask(np.asarray(l.trace.x, dtype=float), x0, x1))) for l in lines)

    def _build_checks(self, labels):
        """The trace-visibility checkboxes of the figure, one per trace label, each showing `label not in self.hidden`.
        B2a (R02bV-03): they were RE-CREATED at every `set_spec` (a Checkbox + its Layout + its Style per trace: three widget models per trace and per redraw, never closed; about
        270 messages of an 8-target 'Add target' and a dozen models nobody could reach after each action). Now a checkbox is REUSED for a label it already shows (same model, same
        observer, its value set to the visibility in force); only a label that is new gets a checkbox, and a checkbox whose trace is gone is closed AFTER `checks_box` no longer lists
        it (it is this view's own widget: no other container holds it). Same labels in the same order: no widget message at all."""
        labels = tuple(labels)
        mine = getattr(self, "_checks", None)
        if mine is None:
            mine = self._checks = {}
        seen = {}
        keys = []
        for lab in labels:                                                 # (label, occurrence): a label listed twice keeps two checkboxes, as before
            keys.append((lab, seen.get(lab, 0)))
            seen[lab] = seen.get(lab, 0) + 1
        shown = tuple(self.checks_box.children)
        if tuple(getattr(cb, "_lab_trace", None) for cb in shown) != labels or any(mine.get(k) is not cb for k, cb in zip(keys, shown)):
            cbs, keep = [], set()
            for key in keys:
                lab = key[0]
                cb = mine.get(key)
                if cb is None or getattr(cb, "comm", "absent") is None:          # a new trace (or a checkbox somebody closed): a new widget
                    cb = W.Checkbox(value=lab not in self.hidden, description=lab, indent=False, layout=_layout(width="auto"))
                    tag(cb, f"fig:{self.name}:show:{lab}")
                    cb._lab_trace = lab
                    cb.observe(lambda ch, lab=lab: self._toggle(lab, ch["new"]), names="value")
                    mine[key] = cb
                cbs.append(cb)
                keep.add(id(cb))
            self.checks_box.children = tuple(cbs)                          # detached HERE, before anything is closed
            gone = [cb for cb in mine.values() if id(cb) not in keep]
            for key in [key for key, cb in mine.items() if id(cb) not in keep]:
                del mine[key]
            self._close_checks(gone)
        self._sync_checks()

    def _sync_checks(self):
        """Each checkbox shows the visibility in force (`hidden` is the truth: a caller may have changed it, e.g. an empty oscilloscope clears it); a value written here is not a
        user toggle (no repaint, `hidden` unchanged)."""
        self._checks_quiet = getattr(self, "_checks_quiet", 0) + 1
        try:
            for cb in self.checks_box.children:
                want = getattr(cb, "_lab_trace", cb.description) not in self.hidden
                if cb.value != want:
                    cb.value = want
        finally:
            self._checks_quiet -= 1

    def _close_checks(self, gone):
        """Close the checkboxes of traces that are gone (already detached from `checks_box`, the only container that ever held them) with their Layout / Style models, and forget the
        tags that pointed to them (the controller's registry, when this view has one)."""
        if not gone:
            return
        ids = {id(cb) for cb in gone}
        reg = getattr(self, "_tag_registry", None)
        if reg is not None:
            for k in [k for k, w in reg.items() if id(w) in ids]:
                del reg[k]
        for cb in gone:
            for w in (cb,) + widget_parts(cb):
                if getattr(w, "comm", None) is not None:
                    w.close()

    def _toggle(self, label, on):
        if getattr(self, "_checks_quiet", 0):
            return
        if on:
            self.hidden.discard(label)
        else:
            self.hidden.add(label)
        self._render()

    def set_visible(self, label: str, on: bool):
        for cb in self.checks_box.children:
            if cb.description == label:
                cb.value = bool(on)
                return
        raise LabRefusal("label", f"no trace {label!r} in the figure (known: {self.spec.labels() if self.spec else ()})")

    # ---------------------------------------------------------------- window
    def full_extent(self) -> tuple:
        return self.spec.x_extent()

    def xlim(self) -> tuple:
        lo, hi = self.full_extent()
        return _frac_to_x(self.spec, self._f0, lo, hi), _frac_to_x(self.spec, self._f1, lo, hi)

    @property
    def cursor_x(self) -> float:
        x0, x1 = self.xlim()
        return _frac_to_x(self.spec, self._cursor, x0, x1)

    def _sync_slider(self):
        sm = self.SLIDER_MAX
        a, b = int(round(self._f0 * sm)), int(round(self._f1 * sm))
        if b <= a:
            a, b = (a, a + 1) if a < sm else (sm - 1, sm)
        self._quiet += 1
        try:
            self.xrange.value = (a, b)
        finally:
            self._quiet -= 1

    def _sync_cursor_slider(self):
        self._quiet += 1
        try:
            self.cursor.value = int(round(min(max(self._cursor, 0.0), 1.0) * self.SLIDER_MAX))
        finally:
            self._quiet -= 1

    def _move_window(self, f0: float, f1: float):
        """Set the window (fractions of the extent) and keep the CURSOR at the x it marks (review ui-A0b-R-03: the cursor is stored as a fraction of the window, so a bare change of the
        window moved it to another x). When the new window no longer holds that x the cursor sits at the nearest window edge. The cursor slider follows."""
        w0 = self._f1 - self._f0
        cf = self._f0 + self._cursor * w0                      # the cursor as a fraction of the full extent (linear in x, or in log x for a log axis)
        self._f0, self._f1 = f0, f1
        w = f1 - f0
        self._cursor = float(min(max((cf - f0) / w, 0.0), 1.0)) if w > 0 else 0.5
        self._sync_cursor_slider()

    def _xrange_changed(self, ch):
        if self._quiet:
            return
        a, b = ch["new"]
        a = min(a, self.SLIDER_MAX - 1)                        # a window of at least one slider step, always inside the extent ((1000, 1000) is the last step)
        b = max(b, a + 1)
        self._move_window(a / self.SLIDER_MAX, b / self.SLIDER_MAX)
        if (a, b) != tuple(ch["new"]):
            self._sync_slider()                                # the slider shows the window actually used
        self._render()

    def _cursor_changed(self, ch):
        if self._quiet:
            return
        self._cursor = ch["new"] / self.SLIDER_MAX
        self._render()

    def set_xrange(self, x0: float, x1: float):
        """Zoom to the SI window (x0, x1) (inside the full extent; outside is a LabRefusal, never clamped silently)."""
        lo, hi = self.full_extent()
        if not (lo <= x0 < x1 <= hi):
            raise LabRefusal("xrange", f"must satisfy {lo} <= x0 < x1 <= {hi}, got ({x0}, {x1})")
        if self.spec.x_log:
            a, b = (math.log10(x0) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)), (math.log10(x1) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        else:
            a, b = (x0 - lo) / (hi - lo), (x1 - lo) / (hi - lo)
        self._move_window(a, b)
        self._sync_slider()
        self._render()

    def min_window_fraction(self) -> float:
        """The narrowest window Zoom + will produce, as a fraction of the extent: ONE sample spacing of the finest trace of the figure (review ui-A0b-R-02: zooming past the sample
        spacing left a blank plot). Computed once per spec; a spec without lines (a duck-typed one) keeps the old floor 1e-9. Display arithmetic only."""
        spec = self.spec
        if spec is None:
            return 1e-9
        if self._minfrac_spec is not spec:
            self._minfrac_spec, self._minfrac = spec, _finest_spacing_fraction(spec)
        return self._minfrac

    def zoom(self, factor: float):
        """factor > 1 zooms in, < 1 out, about the window centre. Zooming in stops at one sample spacing of the finest visible trace (`min_window_fraction`). The cursor keeps its x."""
        if not factor > 0:
            raise LabRefusal("factor", "must be > 0")
        cur = self._f1 - self._f0
        c, w = 0.5 * (self._f0 + self._f1), cur / factor
        floor = min(self.min_window_fraction(), cur)             # a window already narrower than the floor (set by the slider / set_xrange) is not widened by Zoom +
        w = min(max(w, floor, 1e-9), 1.0)
        a = min(max(c - 0.5 * w, 0.0), 1.0 - w)
        self._move_window(a, a + w)
        self._sync_slider()
        self._render()

    def pan(self, frac_of_window: float):
        w = self._f1 - self._f0
        a = min(max(self._f0 + frac_of_window * w, 0.0), 1.0 - w)
        self._move_window(a, a + w)
        self._sync_slider()
        self._render()

    def reset(self):
        self._move_window(0.0, 1.0)
        self._sync_slider()
        self._render()

    def set_cursor(self, frac: float):
        if not 0.0 <= frac <= 1.0:
            raise LabRefusal("cursor", f"must be in [0, 1], got {frac}")
        self._cursor = float(frac)
        self._quiet += 1
        try:
            self.cursor.value = int(round(frac * self.SLIDER_MAX))
        finally:
            self._quiet -= 1
        self._render()

    # ---------------------------------------------------------------- output
    def readout_rows(self) -> list:
        return readout(self.spec, self.cursor_x, self.hidden) if self.spec is not None else []

    @property
    def png(self) -> bytes:
        return self._png

    @property
    def png_sha256(self) -> str:
        return hashlib.sha256(self._png).hexdigest()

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
        self._png = render_png(self.spec, xlim=(x0, x1), cursor_x=cx, overlay=self.overlay, hidden=self.hidden, size_px=self.size_px)
        self.renders += 1
        self.image.value = self._png
        self.window_label.value = self.window_text()
        self.readout_html.value = readout_html(self.readout_rows(), cx, self.spec.x_unit, self.overlay, window=(x0, x1))
        self._update_flag()


# ====================================================================================================== explanation panels (data structures + renderers)
PLOT_ITEMS = (("question", "1. Scientific question"), ("axes_units", "2. Axes and units"), ("amplitude_color", "3. Amplitude / colour meaning"),
              ("method", "4. Calculation method and assumptions"), ("patterns", "5. Physical patterns and their interpretation"),
              ("artifacts", "6. Numerical or physical artifacts"), ("conclusions", "7. Valid and unsupported conclusions"))


@dataclass(frozen=True)
class Equation:
    """A displayed equation: `latex` is the body (no delimiters; rendered with $$ ... $$ in HTMLMath). The body is HTML-escaped on the way into the page (so '<', '>' and '&' are
    safe: the browser restores the characters before MathJax reads them); `\\lt` is no longer needed."""
    label: str
    latex: str
    note: str = ""


@dataclass(frozen=True)
class Derivation:
    """A collapsed derivation: `body` is text that may contain inline $...$ / $$...$$ LaTeX."""
    title: str
    body: str


@dataclass(frozen=True)
class UnitRow:
    symbol: str
    meaning: str
    unit: str


@dataclass(frozen=True)
class Correspondence:
    """Where the same mathematics lives in the scientific notebooks and in fmcwsim."""
    notebook: str
    section: str
    functions: tuple = ()


@dataclass(frozen=True)
class Reference:
    """Paraphrase + source + page numbers ONLY (never copied text, pages or figures). `paraphrase` is a short own-words statement of what the source supports."""
    authors: str
    title: str
    source: str
    pages: str
    paraphrase: str


@dataclass(frozen=True)
class PlotText:
    """The SEVEN-item explanation of one plot. Every item is a non-empty string or a tuple of strings (rendered as a list); inline LaTeX with $...$ is allowed."""
    plot_id: str
    title: str
    question: object
    axes_units: object
    amplitude_color: object
    method: object
    patterns: object
    artifacts: object
    conclusions: object            # valid AND unsupported conclusions


@dataclass(frozen=True)
class ScopeText:
    """The pedagogical content of one scope (data; the view modules render it with `scope_header` / `plot_explanation`)."""
    scope_id: str
    block: str
    title: str
    objective: object
    question: object
    equations: tuple = ()
    derivations: tuple = ()
    units: tuple = ()
    assumptions: tuple = ()
    validity: tuple = ()
    correspondence: tuple = ()
    interpretation: tuple = ()
    limitations: tuple = ()
    references: tuple = ()
    plots: tuple = ()

    def plot(self, plot_id: str) -> PlotText:
        for p in self.plots:
            if p.plot_id == plot_id:
                return p
        raise LabRefusal("plot_id", f"scope {self.scope_id} has no plot {plot_id!r} (known: {[p.plot_id for p in self.plots]})")


MAX_PARAPHRASE = 320
MIN_PLOT_ITEM_CHARS = 8                 # 'x: time [s].' (12) passes, 'none' / 'n/a' / 'x' do not
SCOPE_REQUIRED_FIELDS = ("equations", "units", "assumptions", "validity", "correspondence", "interpretation", "limitations", "references", "plots")


def _text_items(x) -> tuple:
    return (x,) if isinstance(x, str) else tuple(x)


def check_plot_text(pt: PlotText) -> list:
    """Problems of a PlotText (empty list = the seven items are present, non-empty and each text has at least MIN_PLOT_ITEM_CHARS characters: 'none' is a placeholder, not an explanation)."""
    out = []
    if not pt.plot_id:
        out.append("plot_id is empty")
    for attr, lab in PLOT_ITEMS:
        v = getattr(pt, attr, None)
        items = _text_items(v) if v is not None else ()
        if not items or not all(isinstance(s, str) and s.strip() for s in items):
            out.append(f"{pt.plot_id}: item '{lab}' is empty")
        elif not all(len(s.strip()) >= MIN_PLOT_ITEM_CHARS for s in items):
            out.append(f"{pt.plot_id}: item '{lab}' has a text shorter than {MIN_PLOT_ITEM_CHARS} characters (a placeholder such as 'none' explains nothing: say what is, or is not, to be expected)")
    return out


def check_scope_text(t: ScopeText) -> list:
    """Problems of a ScopeText: a missing objective / question or an empty field among SCOPE_REQUIRED_FIELDS (equations, units, assumptions, validity, correspondence, interpretation,
    limitations, references, plots), a plot without its seven items, a reference without pages or with a long paraphrase (copying guard). `derivations` are optional (a scope
    may have none worth collapsing)."""
    out = []
    if t.block not in L.BLOCKS:
        out.append(f"unknown block {t.block!r}")
    for attr in ("objective", "question"):
        if not all(isinstance(s, str) and s.strip() for s in _text_items(getattr(t, attr))):
            out.append(f"{attr} is empty")
    for attr in SCOPE_REQUIRED_FIELDS:
        if not getattr(t, attr):
            out.append(f"{attr} is empty")
    for r in t.references:
        if not (r.pages or "").strip():
            out.append(f"reference '{r.title}' has no page numbers")
        if len(r.paraphrase) > MAX_PARAPHRASE:
            out.append(f"reference '{r.title}': paraphrase longer than {MAX_PARAPHRASE} characters (paraphrase, never copy)")
    for p in t.plots:
        out.extend(check_plot_text(p))
    ids = [p.plot_id for p in t.plots]
    if len(set(ids)) != len(ids):
        out.append("duplicate plot ids")
    return out


def validate_scope_text(t: ScopeText) -> ScopeText:
    problems = check_scope_text(t)
    if problems:
        raise LabRefusal(f"scope_text[{t.scope_id}]", "; ".join(problems))
    return t


def _para(x) -> str:
    items = _text_items(x)
    if len(items) == 1:
        return f"<p>{_text(items[0])}</p>"
    return "<ul>" + "".join(f"<li>{_text(s)}</li>" for s in items) + "</ul>"


def _text(s: str) -> str:
    """Escape text but keep $...$ LaTeX delimiters intact (html.escape does not touch '$' or backslashes)."""
    return html.escape(s, quote=False)


_AMP_ENTITY_START = re.compile(r"&(?=[A-Za-z0-9#])")


def _latex_html(latex: str) -> str:
    """The LaTeX body of an equation as HTML text: '<' and '>' are escaped (a raw '<f_s' would open a tag and swallow the formula), and so is a '&' that could start a character
    reference ('&amp' / '&lt' / '&#38'). A '&' followed by anything else (a space, '=', '\\' as in an aligned / cases environment) is literal text for the HTML5 tokenizer and is
    left as written. innerHTML decodes the escapes, so MathJax reads exactly the original LaTeX."""
    return _AMP_ENTITY_START.sub("&amp;", latex).replace("<", "&lt;").replace(">", "&gt;")


def plot_text_html(pt: PlotText) -> str:
    rows = "".join(f"<h4 style='margin:6px 0 2px'>{_esc(lab)}</h4>{_para(getattr(pt, attr))}" for attr, lab in PLOT_ITEMS)
    return f'<div class="lab-plot-text" data-plot="{_esc(pt.plot_id)}"><b>{_esc(pt.title)}</b>{rows}</div>'


def scope_section_html(t: ScopeText) -> dict:
    """{section title: html} of the scope header (pure; the widget builder wraps them)."""
    eq = "".join(f"<p><b>{_esc(e.label)}</b></p><p>$${_latex_html(e.latex)}$$</p>" + (f"<p><i>{_text(e.note)}</i></p>" if e.note else "") for e in t.equations)
    units = ("<table><tr><th>symbol</th><th>meaning</th><th>unit</th></tr>" +
             "".join(f"<tr><td>${_text(u.symbol)}$</td><td>{_text(u.meaning)}</td><td>{_esc(u.unit)}</td></tr>" for u in t.units) + "</table>") if t.units else ""
    corr = "<ul>" + "".join(f"<li>{_esc(c.notebook)} &mdash; {_esc(c.section)}" + (": <code>" + _esc(", ".join(c.functions)) + "</code>" if c.functions else "") + "</li>"
                            for c in t.correspondence) + "</ul>"
    refs = "<ul>" + "".join(f"<li>{_esc(r.authors)}, <i>{_esc(r.title)}</i>, {_esc(r.source)}, pp. {_esc(r.pages)}. {_text(r.paraphrase)}</li>" for r in t.references) + "</ul>"
    lst = lambda xs: "<ul>" + "".join(f"<li>{_text(s)}</li>" for s in xs) + "</ul>"
    return {"Equations": eq, "Units and parameters": units, "Physical assumptions": lst(t.assumptions), "Validity conditions": lst(t.validity),
            "Correspondence with the scientific notebooks and fmcwsim": corr, "How to read the changes": lst(t.interpretation), "Limitations": lst(t.limitations),
            "References (paraphrase, source, pages)": refs}


def scope_header(t: ScopeText):
    """The scope header widget: objective and question (HTMLMath), then collapsed Accordions: equations, derivations, units, assumptions, validity, correspondence, limitations,
    references. All collapsed (`selected_index=None`) so the teaching interface is not overloaded."""
    _need_widgets()
    top = W.HTMLMath(value=f"<h3>{_esc(t.title)}</h3><p><b>Objective.</b> {_text(' '.join(_text_items(t.objective)))}</p><p><b>Scientific question.</b> "
                           f"{_text(' '.join(_text_items(t.question)))}</p>")
    tag(top, f"scope:{t.scope_id}:top")
    secs = scope_section_html(t)
    children, titles = [], []
    for title, body in secs.items():
        if not body or body in ("<ul></ul>",):
            continue
        children.append(W.HTMLMath(value=body))
        titles.append(title)
    for d in t.derivations:
        children.append(W.HTMLMath(value=f"<div>{_text(d.body)}</div>"))
        titles.append("Derivation: " + d.title)
    acc = W.Accordion(children=children)
    for i, ti in enumerate(titles):
        acc.set_title(i, ti)
    acc.selected_index = None
    tag(acc, f"scope:{t.scope_id}:sections")
    return tag(W.VBox([top, acc]), f"scope:{t.scope_id}")


def plot_explanation(pt: PlotText):
    """The seven-item explanation of a plot as a collapsed Accordion with one HTMLMath."""
    _need_widgets()
    body = W.HTMLMath(value=plot_text_html(pt))
    acc = W.Accordion(children=[body])
    acc.set_title(0, f"About this plot: {pt.title} (7 items)")
    acc.selected_index = None
    return tag(acc, f"plot-text:{pt.plot_id}")


# ====================================================================================================== Colab guard (COLAB-02 / 04 / 06 / 07 logic, ipywidgets >= 7.7 policy)
FLOORS = MappingProxyType({"numpy": "2.0", "scipy": "1.13", "matplotlib": "3.8"})          # the declared minimums of requirements.txt (a test compares them)
WIDGET_FLOOR = "7.7"
WIDGET_FULL = "8.1"
PENDING = ("real Google Colab and the Colab-provided ipywidgets 7.7.1 are NOT TESTED here (PENDING); only the kernel and the headless-browser stack of the local venv are exercised",)


def version_tuple(text) -> tuple:
    """Leading integer components: '2.5.4' -> (2, 5, 4), '8.1.0rc1' -> (8, 1, 0)."""
    out = []
    for piece in str(text).split("."):
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        out.append(int(digits))
        if len(digits) < len(piece):
            break
    return tuple(out)


def _loaded_version(name):
    mod = sys.modules.get(name.lower())
    if mod is not None and getattr(mod, "__version__", None):
        return str(mod.__version__)
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class EnvReport:
    """Result of the environment check. level: 'FULL' (ipywidgets >= 8.1), 'COMPAT_8' (8.0.x, not validated), 'COMPAT_7' (7.7 <= v < 8: supported API subset, Colab NOT TESTED),
    'DISABLED' (ipywidgets missing or < 7.7: the panels are not built, the message says why). `usable` is False when the panels cannot be shown or a numeric library is below
    its floor."""
    python: str
    in_colab: bool
    versions: MappingProxyType
    level: str
    messages: tuple
    problems: tuple
    pending: tuple = PENDING
    label: str = LABEL

    @property
    def usable(self) -> bool:
        return self.level != "DISABLED" and not self.problems

    @property
    def widgets_version(self):
        return self.versions.get("ipywidgets")

    def text(self) -> str:
        return "\n".join(self.messages + tuple("PROBLEM: " + p for p in self.problems))


def check_environment(*, in_colab=None, versions=None, python=None) -> EnvReport:
    """Pure check (no printing, no side effects). `versions` overrides the detected library versions (tests simulate Colab with ipywidgets 7.7.1 or a missing manager)."""
    colab = ("google.colab" in sys.modules) if in_colab is None else bool(in_colab)
    have = {n: _loaded_version(n) for n in list(FLOORS) + ["ipywidgets"]} if versions is None else dict(versions)
    for n in list(FLOORS) + ["ipywidgets"]:
        have.setdefault(n, None)
    msgs, problems = [], []
    for n, floor in FLOORS.items():
        v = have[n]
        if v is None or version_tuple(v) < version_tuple(floor):
            problems.append(f"{n} {v or 'not installed'} < required {floor}: pip install -U \"{n}>={floor}\", then restart the kernel / session")
    wv = have["ipywidgets"]
    if wv is None:
        level = "DISABLED"
        msgs.append(f"ipywidgets is not installed: the interactive panels are DISABLED (pip install \"ipywidgets>={WIDGET_FLOOR}\", then restart the session)")
    elif version_tuple(wv) < version_tuple(WIDGET_FLOOR):
        level = "DISABLED"
        msgs.append(f"ipywidgets {wv} < {WIDGET_FLOOR}: the interactive panels are DISABLED (Colab: !pip install -U \"ipywidgets>={WIDGET_FLOOR}\", Runtime > Restart session)")
    elif version_tuple(wv) < version_tuple("8.0"):
        level = "COMPAT_7"
        msgs.append(f"ipywidgets {wv}: the laboratory uses only the 7.7 / 8.x API subset; panels enabled. Real Colab with this version is NOT TESTED here (PENDING)")
    elif version_tuple(wv) < version_tuple(WIDGET_FULL):
        level = "COMPAT_8"
        msgs.append(f"ipywidgets {wv}: panels enabled but NOT VALIDATED below {WIDGET_FULL}")
    else:
        level = "FULL"
        msgs.append(f"ipywidgets {wv}: panels enabled (the version of the validated build environment is >= {WIDGET_FULL})")
    if colab and level in ("FULL", "COMPAT_8"):
        msgs.append("Colab detected: the custom widget manager is required for ipywidgets 8 (guard_setup tries to enable it)")
    return EnvReport(python or ".".join(map(str, sys.version_info[:3])), colab, MappingProxyType(have), level, tuple(msgs), tuple(problems))


def enable_colab_widget_manager(report: EnvReport, *, colab_output=None) -> tuple:
    """(enabled, message). In Colab with ipywidgets >= 8 the custom widget manager must be enabled (NB-SIM COLAB-04); a failure is reported, never swallowed silently. With
    ipywidgets 7.x the native Colab manager is used (nothing to enable)."""
    if not report.in_colab:
        return False, "not in Colab: nothing to enable"
    if report.level == "DISABLED":
        return False, "widgets disabled: not enabling the manager"
    if report.level == "COMPAT_7":
        return False, "ipywidgets 7.x: Colab's native widget manager is used (nothing to enable)"
    try:
        out = colab_output
        if out is None:
            from google.colab import output as out                       # noqa: PLC0415 - only exists in Colab
        out.enable_custom_widget_manager()
        return True, "Colab custom widget manager enabled"
    except Exception as exc:
        return False, (f"Colab custom widget manager NOT enabled ({exc}): the control panels may not render; install ipywidgets 7.7 (!pip install \"ipywidgets==7.7.1\", "
                       "restart the session) or retry; static figures are unaffected")


def degraded_html(report: EnvReport) -> str:
    return ('<div style="border:2px solid #b3261e;padding:8px;font-family:sans-serif"><b>The interactive laboratory panels cannot be shown.</b><br>'
            + "<br>".join(_esc(m) for m in report.messages + tuple("PROBLEM: " + p for p in report.problems)) + "</div>")


def guard_setup(*, print_fn=print, in_colab=None, versions=None, colab_output=None, strict: bool = False) -> EnvReport:
    """The setup-cell guard: check, print the version report (like NB-SIM), enable the Colab manager when needed, and return the report. strict=True raises RuntimeError when the
    panels cannot be built (otherwise the caller checks `.usable` and shows `degraded_html`)."""
    rep = check_environment(in_colab=in_colab, versions=versions)
    print_fn(f"runtime: {'Google Colab' if rep.in_colab else 'local'} | python {rep.python}")
    print_fn("versions: " + ", ".join(f"{k} {v or 'NOT INSTALLED'}" for k, v in rep.versions.items()))
    for m in rep.messages:
        print_fn(m)
    for p in rep.problems:
        print_fn("ACTION NEEDED: " + p)
    if rep.in_colab:
        ok, msg = enable_colab_widget_manager(rep, colab_output=colab_output)
        print_fn(msg)
    for p in rep.pending:
        print_fn("PENDING: " + p)
    if strict and not rep.usable:
        raise RuntimeError(rep.text())
    return rep


def show(widget, fallback: str | None = None, *, report: EnvReport | None = None):
    """Display a widget with a text/plain FALLBACK in the same output: a frontend without a widget manager shows the message instead of an empty cell; a frontend with one shows the
    widget. Without IPython (plain Python) the fallback is printed. An environment that is not `usable` (ipywidgets missing / < 7.7, or numpy / scipy / matplotlib below the
    declared floor) shows the degraded message and no widget. Returns None ALWAYS: a cell whose last expression is `show(ROOT)` would otherwise display the widget a second time
    through the repr of the returned object (two synchronised copies of every control)."""
    msg = fallback or ("The interactive widgets are not displayed by this frontend: ipywidgets needs a widget manager (JupyterLab / Notebook 7 / Colab with the custom manager "
                       "enabled). Run guard_setup() and read its messages; static figures are unaffected.")
    if report is not None and not report.usable:
        try:
            from IPython.display import HTML, display
            display(HTML(degraded_html(report)))
        except ImportError:
            print(report.text())
        return None
    try:
        from IPython.display import display
        data = {"text/plain": msg, "application/vnd.jupyter.widget-view+json": {"version_major": 2, "version_minor": 0, "model_id": widget.model_id}}
        display(data, raw=True)
    except ImportError:
        print(msg)
    return None


def widget_classes_used() -> tuple:
    """The ipywidgets classes referenced as `W.<Name>` in this module (introspection for the 7.7-compatibility test)."""
    src = open(__file__, encoding="utf-8").read()
    return tuple(sorted(set(re.findall(r"\bW\.([A-Z][A-Za-z0-9]+)\b", src))))
