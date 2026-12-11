"""Phase A / A1a_view - the VIEW layer of scopes 1-3 of the FMCW EduSim laboratory (fmcwsim/lab_view_a.py). SYNTHETIC.

NO scientific computation lives here. One `ScopePanel` per scope (B1 signal generation / VCO, B2 transmission, B3 propagation) is built on the SHARED `lab_ui.LabController` (the shared
LabStore -> LabState and ResultCache) and the SHARED `lab_chain.ChainRunner`:

* the controls are the `lab_compute_a.controls(...)` ControlSpecs built by `lab_ui.LabController.make_control` (widget -> LabState field -> fmcwsim parameter; units, bounds, the
  blocks a change invalidates); their tooltips are the `lab_text_a.CONTROL_EFFECTS` sentences (what the control changes here and downstream);
* the block compute registered with the controller calls `lab_chain.ChainRunner` (B3 through the shared runner, B1 / B2 on a fresh runner: the dependency graph of lab_core misses
  couplings of B2, finding G1 of A1a_compute, so a cached B2 of the same block hash may belong to another scene); the render callbacks call `lab_compute_a.plot_data` and hand the
  result to `lab_ui.FigureView` (zoom, pan, cursor readout of every visible trace, STALE / REFUSED watermark, trace registration for the global oscilloscope);
* a callback (1) reads a widget into the shared state (`LabStore.set`), (2) calls the compute layer, (3) renders. Display options of one plot (`lab_compute_a.option_specs`) are
  validated by `lab_compute_a.resolve_options`: an invalid value is a named LabRefusal ('options.<name>'), never clamped;
* the caches the scopes consult (the runner's, its isolated cache, the controller's) are guarded (`guard_cache`, `guard_runner`): lab_core's block hash misses couplings of B1 / B2 / B3
  (finding G1 of A1a_compute), so an entry stored under another `lab_compute_a.coupling_key` is a MISS and scopes 4-9 never receive an obsolete B1 / B2 / B3;
* an obsolete result is never shown as current: a figure is CURRENT only when `PlotData.state_hash == lab_compute_a.plot_hash(plot, displayed state)` and the compute layer says it
  is not stale; otherwise it carries the STALE watermark at once (synchronously, in the store callback) and is redrawn after the debounce (cost class auto) or after Run (cost class
  run). The scope-3 plots are view evaluations on their own short grid (cost class auto, `PlotData.source == 'view_evaluation'`): they follow every edit without the Run button; the
  record-length block B3 that the later scopes consume keeps its own cost class, status and Run button, shown separately;
* a REFUSED / NOT_EVALUATED / NEEDS_RUN plot has no figure: its named reasons (the ENGINE's parameter) are shown instead;
* the derived-quantity table, the validity conditions of the displayed configuration and the generator representation banner are display copies of
  `lab_compute_a.derived_quantities` and `lab_text_a.evaluate_validity`.

C2a (campaign C, 2026-11-30; build_lab/C2a/IMPLEMENTATION_NOTES.md): scope 1 lists its essential experiment controls first; scope 2 adds the feed-line loss, the boresight and the polarization
model / transmit state; scope 3 shows the target distance (and, with a transmit pattern, the angles) as scope 4's OWN control (the identical ControlSpec presented by
lab_view_b.present_spec, so ONE widget is shared) and the other target fields as read-only 'linked from scope 4' rows (`view:B3:linked:<id>`); a rebuild never unbinds the shared
control of a target that still exists.

I1 (campaign C, 2026-11-30; build_lab/I1/IMPLEMENTATION_NOTES.md): ONE presentation policy with scopes 6-9. Each scope shows an always-open 'Essential parameters' group
(ESSENTIAL_CONTROLS, never more than lab_ui.ESSENTIAL_MAX shown at once: `essential_capacity`), every other scientific control under ONE collapsed 'Advanced parameters' accordion whose
title counts the rows shown / hidden, and (scope 1) the view-window fields - a VIEW setting, lab_core `local` - in their own collapsed accordion. An inactive control is HIDDEN in the
panel (its `_Slot`, never the shared row: scopes 4 / 5 keep their presentation of the same widget) and listed with its reason. Scope 3 shows the target distances read-only in its
essential group (the unit of scope 4's control). A change of the target list rebuilds only the group of the changed target (`_reconcile_controls`; a new target's group is built in a
deferred call so that scope 4's rows are shared, not duplicated); the containers of a removed group are closed only once detached from every displayed container.

ipywidgets API: only classes of the 7.7 / 8.x subset (Accordion, Button, Checkbox, Dropdown, FloatText, HBox, HTML, HTMLMath, IntText, Tab, VBox, through `lab_ui` / this module);
real Google Colab and the Colab-provided ipywidgets 7.7.1 are NOT TESTED here (PENDING). Notes: build_lab/A1a_view/IMPLEMENTATION_NOTES.md.
"""
from __future__ import annotations

import dataclasses
import functools
import html
import itertools
import re
import threading
import time
from types import MappingProxyType

import numpy as np

from . import lab_chain as C
from . import lab_compute_a as CA
from . import lab_core as L
from . import lab_text_a as T
from . import lab_ui as U
from .lab_core import LabRefusal

W = U.W

LABEL = "SYNTHETIC"
VIEW_VERSION = "lab-view-a/1"
BLOCKS_A = ("B1", "B2", "B3")
SCOPE_OF_BLOCK = MappingProxyType({"B1": "scope1_generation", "B2": "scope2_tx", "B3": "scope3_propagation"})
SCOPE_TITLES = MappingProxyType({"B1": "Scope 1 - Signal generation and VCO", "B2": "Scope 2 - Transmission (TX)", "B3": "Scope 3 - Propagation"})
TAB_TITLES = MappingProxyType({
    "b1.inst_frequency": "Instantaneous frequency", "b1.signal": "Generated signal", "b1.spectrum": "Spectrum",
    "b2.signals": "Signal before / after TX", "b2.spectra": "Spectra before / after TX", "b2.pattern": "Antenna pattern",
    "b3.signals": "Original / delayed signals", "b3.power_distance": "Power vs distance", "b3.frequencies": "TX and echo frequencies"})
_VIEW = tuple(f"generator.{n}" for n in ("spectrum_representation", "spectrum_fs_hz", "spectrum_n_samples", "spectrum_window", "spectrum_f_c_hz"))
CONTROL_GROUPS = MappingProxyType({
    # C2a: the essential experiment controls of scope 1 come first (waveform, f0, B, Tc, amplitude, phase), the stepped-frequency step controls right after them (active when the waveform
    # is SFCW; greyed with the reason otherwise), then the ramp timing / VCO law and the view window. Same controls as before: only the order of the groups changed (no layout redesign).
    # C2a fix pass 1 (review C2a-REV-03): A_in is NOT among the essentials: by default the scope-1 plots show the unit-amplitude generator (b1.signal option 'multiply by A_in' False), so
    # in its own scope it moves the 'Generated signal' plot only with that option; it is the amplifier input of scope 2 (the same control). Its own group says so.
    "B1": (("Essential: waveform, carrier / start frequency f0, bandwidth B, chirp duration Tc, phase phi0",
            ("generator.kind", "generator.f0_hz", "generator.bandwidth_hz", "generator.chirp_s", "generator.phi0_rad")),
           ("Stepped frequency (SFCW, active when the waveform is SFCW): number of steps, step spacing, dwell per step", ("generator.sfcw_n_steps", "generator.sfcw_step_hz", "generator.sfcw_t_step_s")),
           ("Amplitude A_in at the amplifier input (the TX input of scope 2, the same control). In this scope it scales the 'Generated signal' plot only with its option "
            "'multiply by A_in'; by default the scope-1 plots show the unit-amplitude generator", ("tx.a_in_v",)),
           ("Ramp timing, VCO law and phase model", ("generator.idle_s", "generator.k_v_hz_per_v", "generator.v0_v", "generator.phase_model")),
           ("Generator view window (what the signal and spectrum plots show: RF or equivalent baseband representation)", _VIEW)),
    "B2": (("Power amplifier (amplification), feed line to the antenna and reference impedance", ("tx.chain_declared", "tx.gain_db", "tx.line_loss_db", "tx.phase_rad", "tx.r_load_ohm", "tx.a_in_v")),
           ("Antenna: directivity, efficiency (the dissipated fraction 1 - eta is the antenna loss) and the idealized pattern (checked against closed forms, not a hardware model)",
            ("tx.antenna_directivity_dbi", "tx.antenna_efficiency", "tx.pattern", "tx.pattern_width_m", "tx.pattern_height_m", "tx.pattern_diameter_m")),
           ("Antenna orientation: boresight azimuth and elevation in the radar frame (active with a pattern; roll fixed at 0)",
            ("tx.boresight_azimuth_deg", "tx.boresight_elevation_deg")),
           ("Polarization of the link: model and transmit state (fields of the receiver block, shared with scope 5; the receive state is set in scope 5)",
            ("rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg"))),
    "B3": (("Propagation model (free space, retarded time; clutter DEFERRED: REFUSED by name; no atmospheric loss model)", ("propagation.c_mps", "propagation.delay_model", "propagation.clutter")),)})
# I1 (researcher P2, ONE presentation policy with scopes 6-9): the controls each scope shows OPEN, in the researcher's approved scope definitions (2026-11-30). Every other scientific control
# is under ONE collapsed 'Advanced parameters' accordion; an inactive control is HIDDEN (in this panel only) with its reason listed, never greyed; the view-window fields (a view setting,
# lab_core `local`) are a separate collapsed 'View window' accordion. The essential group never SHOWS more than lab_ui.ESSENTIAL_MAX controls in any configuration (`essential_capacity`:
# the SFCW fields of scope 1 replace B and Tc, which are inactive for SFCW; scope 2 shows at most 8). Scope 1's order keeps the five C2a essentials first; tx.chain_declared joins scope 2's
# set because it gates four of the researcher's essentials (build_lab/I1/DECISIONS_PENDING.md).
ESSENTIAL_CONTROLS = MappingProxyType({
    "B1": ("generator.kind", "generator.f0_hz", "generator.bandwidth_hz", "generator.chirp_s", "generator.phi0_rad", "tx.a_in_v",
           "generator.sfcw_n_steps", "generator.sfcw_step_hz", "generator.sfcw_t_step_s"),
    "B2": ("tx.chain_declared", "tx.gain_db", "tx.line_loss_db", "tx.antenna_directivity_dbi", "tx.antenna_efficiency", "tx.pattern", "tx.boresight_azimuth_deg",
           "tx.boresight_elevation_deg"),
    "B3": ("propagation.c_mps", "propagation.delay_model")})
ESSENTIAL_TITLES = MappingProxyType({
    "B1": ("Essential parameters: waveform, carrier / start frequency f0, bandwidth B, chirp duration Tc, phase phi0, amplitude A_in and, for SFCW, the number of steps N, the step "
           "spacing and the dwell per step (B and Tc are inactive for SFCW). A_in is the amplifier input of scope 2 (the same control): in this scope it scales the 'Generated signal' plot "
           "only with that plot's option 'multiply by A_in'; by default the scope-1 plots show the unit-amplitude generator. The other controls are under 'Advanced parameters'."),
    "B2": ("Essential parameters: transmit chain declared, amplifier gain G_PA, feed-line loss L, directivity D, efficiency eta, pattern and boresight azimuth / elevation (active with a "
           "pattern). The other controls (aperture sizes, insertion phase, reference impedance, A_in, polarization, target directions) are under 'Advanced parameters'."),
    "B3": ("Essential parameters: propagation speed c and delay model; the distance of every target is scope 4's field, linked read-only below (edit it in scope 4, or with the same "
           "control under 'Advanced parameters').")})
ADVANCED_TITLE = "Advanced parameters"
VIEW_WINDOW_TITLE = ("Display options: the generator view window (a VIEW setting: what the scope-1 / 2 plots sample and show; blocks B3 ... B9 never read it; same role as the "
                     "'Display options' of scopes 7-9)")
SCOPE_TAB_TITLES = MappingProxyType({"B1": "1 Generation / VCO", "B2": "2 Transmission", "B3": "3 Propagation"})     # short enough for a tab label (the panel header carries the full title)
LABEL_PX = 235                                     # width of the description column of a control (px)
UNIT_OVERRIDES = MappingProxyType({"generator.v0_v": "V"})        # fields whose default value 0 would otherwise be shown in kV (the engine unit is V, scale 1)
TARGET_GROUP_TITLE = MappingProxyType({"B2": "Direction of target {tid} in the RADAR frame (azimuth, elevation of the scene target; they are the angles relative to the antenna boresight only "
                                             "while the boresight is 0 / 0; scope 4's field, the same control)",
                                       "B3": "Target {tid}: distance (scope 4's field, the same control) and, with a transmit pattern, its direction; the other target fields are linked from scope 4"})
UNITS = MappingProxyType({"debounce_s": "s", "x": "SI base unit of the trace (labels carry the engineering prefix)", "options": "display options of one plot (never reach the engine)"})
KINDS = MappingProxyType({"widget_state": "parameter (mirrors a LabState field)", "option": "display option of one plot (validated by lab_compute_a.resolve_options)",
                          "table": "display copy of a compute-layer result", "png": "representation (no data of its own)"})
CONVENTIONS = MappingProxyType({
    "signs": U.CONVENTIONS["signs"], "oscillation": U.CONVENTIONS["oscillation"],
    "stale": "a figure is CURRENT only if PlotData.state_hash equals lab_compute_a.plot_hash of the displayed configuration and the compute layer does not flag it stale; otherwise it "
             "carries the STALE watermark; a refused / not evaluated / not computed plot shows its named reasons and no figure",
    "scope3": "the scope-3 plots are view evaluations on their own short grid (cost class auto); the record-length block B3 (cost class run in the lab-class scene) is computed with Run and "
              "is what the later scopes consume; the two statuses are shown separately",
    "options": "display options of a plot are validated (LabRefusal 'options.<name>'), never clamped; they do not enter the LabState or the block hashes",
    "widgets": "ipywidgets >= 7.7 API subset; real Colab / ipywidgets 7.7.1 are NOT TESTED here (PENDING)"})
VALIDITY_NOTE = ("SYNTHETIC. This module draws and routes; every number it shows is a copy of the compute layer (lab_compute_a / lab_text_a / fmcwsim). Validity conditions are CONDITIONS, "
                 "never certificates; laboratory values are EXAMPLES or UNKNOWN. Real Colab and ipywidgets 7.7.1 are NOT TESTED (PENDING).")

_CHIP_FOR_PLOT = MappingProxyType({"EVALUATED": ("CURRENT", "evaluated for this configuration"), "REFUSED": ("REFUSED", ""), "NOT_EVALUATED": ("NOT_EVALUATED", ""),
                                   "NEEDS_RUN": ("NOT_COMPUTED", "needs the Run button of the block bar")})
_DATA_STATUSES = ("CURRENT", "STALE", "RUNNING")


UI_LOCK = threading.RLock()
"""ONE re-entrant lock for every display update of the scope panels. MEASURED in the real frontend (JupyterLab 4.6, ipykernel 7): the callbacks of a widget edited in the browser run on a
'subshell-*' thread while the debounced updates run on the kernel's main thread, so the two interleave (a figure hidden by one thread while the other redraws it raised AttributeError in
`FigureView._render`, which aborted the controller's `_on_change` and left the badge obsolete). Every entry point of this module that touches a figure, a status line or a table takes this lock."""


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        with UI_LOCK:
            return fn(*a, **k)
    return wrapper


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _need():
    if W is None:
        raise LabRefusal("ipywidgets", "ipywidgets is not installed: the widget layer is unavailable (pip install 'ipywidgets>=7.7')")


def guard_cache(cache):
    """Make a `lab_core.ResultCache` honour the couplings that lab_core's block hash misses (A1a_compute finding G1, `lab_compute_a.coupling_key`): an entry of B1 / B2 / B3 is served as
    CURRENT only if the key it was stored under equals the key of the state asked for; otherwise `get` reports a MISS (so `status` says 'stale' and a runner recomputes the block
    instead of handing an obsolete one to the later scopes). The guard is installed on the INSTANCE (idempotent), records the key at every `put`, and an entry that was stored before the
    guard existed is treated as unknown (a miss). Returns the cache."""
    if cache is None or getattr(cache, "_coupling_guard", None) is not None:
        return cache
    orig_get, orig_put = cache.get, cache.put
    keys = {}

    def get(block, state):
        e = orig_get(block, state)
        if e is None or block not in CA.GUARDED_BLOCKS:
            return e
        if keys.get((block, e.hash)) != CA.coupling_key(block, state):
            return None
        return e

    def put(block, state, result, *, cost_class=None, meta=None):
        e = orig_put(block, state, result, cost_class=cost_class, meta=meta)
        if block in CA.GUARDED_BLOCKS:
            keys[(block, e.hash)] = CA.coupling_key(block, state)
        return e

    cache.get, cache.put, cache._coupling_guard = get, put, keys
    return cache


def guard_runner(runner, controller=None):
    """`guard_cache` on every cache the scopes consult: the runner's own, its isolated-mode cache and the controller's."""
    for ch in (getattr(runner, "cache", None), getattr(runner, "_iso", None), getattr(controller, "cache", None)):
        guard_cache(ch)
    return runner


class _Refused(ValueError):
    """A refusal that the controller shows as `parameter: message` (`.parameter` names the engine's parameter; the message is bare because the controller adds the prefix)."""

    def __init__(self, parameter: str, message: str):
        super().__init__(message)
        self.parameter = parameter


def _math_safe(s) -> str:
    """Escaped text that cannot open a LaTeX span in an HTMLMath ('$' becomes the character reference)."""
    return _esc(s).replace("$", "&#36;")


# ====================================================================================================== formatting of derived quantities (display arithmetic only)
def format_value(value, unit: str = "") -> str:
    """Text of a derived value: numbers through `lab_ui.eng_format` (engineering prefix), booleans / strings as text, None as 'n/a' (the status and the note say why)."""
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (list, tuple)):
        return ", ".join(format_value(v, unit) for v in value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        u = "" if unit == "1" else unit
        return U.eng_format(float(value), u)
    return str(value)


def derived_chip(status: str) -> str:
    """The status chip of a derived quantity (EVALUATED / MODEL / DERIVED_CONDITIONAL / NOT_EVALUATED / REFUSED / NEEDS_RUN): the lab_ui chip colours, the project vocabulary text."""
    key = {"EVALUATED": "SUPPORTED", "NEEDS_RUN": "NOT_COMPUTED"}.get(status, status)
    bg, fg = U.STATUS_STYLE.get(key, U.STATUS_STYLE["INFO"])
    return (f'<span class="lab-chip lab-chip-{_esc(status)}" title="{_esc(U.STATUS_MEANING.get(key, ""))}" style="background:{bg};color:{fg};border-radius:4px;padding:1px 6px;'
            f'font-size:90%;font-family:sans-serif;white-space:nowrap">{_esc(status.replace("_", " "))}</span>')


def derived_rows(scope_id: str, derived) -> list:
    """[dict(key, name, symbol, value, status, note, unit, kind)] of a {name: lab_chain.Derived} mapping: the quantities of `lab_text_a.DERIVED` first (their names and LaTeX symbols), the
    extras of the compute layer after them, the per-target quantities last (in the order of the compute layer)."""
    specs = {d.key: d for d in T.DERIVED[scope_id]}
    order = [k for k in specs if k in derived] + [k for k in derived if k not in specs and "." not in k] + [k for k in derived if k not in specs and "." in k]
    rows = []
    for k in order:
        d = derived[k]
        sp = specs.get(k)
        rows.append(dict(key=k, name=sp.name if sp else k.replace("_", " "), symbol=sp.latex if sp else "", value=format_value(d.value, d.unit), status=d.status, note=d.note, unit=d.unit,
                         kind=d.kind, raw=d.value))
    return rows


def derived_table_html(scope_id: str, derived, *, empty: str = "no derived quantity") -> str:
    """The HTML table of derived quantities with their status chips (values are copies of the compute layer)."""
    rows = derived_rows(scope_id, derived)
    if not rows:
        return f"<i>{_esc(empty)}</i>"
    body = "".join(f'<tr class="lab-derived-row" data-name="{_esc(r["key"])}"><td style="padding:1px 8px">{_math_safe(r["name"])}</td>'
                   f'<td style="padding:1px 8px">{("$" + r["symbol"] + "$") if r["symbol"] else ""}</td><td style="padding:1px 8px"><b>{_esc(r["value"])}</b></td>'
                   f'<td style="padding:1px 8px">{derived_chip(r["status"])}</td><td style="padding:1px 8px;font-size:85%;color:#555">{_math_safe(r["note"])}</td></tr>' for r in rows)
    return ('<table class="lab-derived" style="border-collapse:collapse;font-size:90%"><tr><th align="left">quantity</th><th align="left">symbol</th><th align="left">value</th>'
            f'<th align="left">status</th><th align="left">note</th></tr>{body}</table>')


def table_values(html_text: str) -> dict:
    """{key: displayed value text} read back from `derived_table_html` (the inverse used by the tests: what the learner reads)."""
    out = {}
    for m in re.finditer(r'<tr class="lab-derived-row" data-name="([^"]*)">.*?<b>(.*?)</b></td>', html_text, re.S):
        out[html.unescape(m.group(1))] = html.unescape(m.group(2))
    return out


def validity_summary(results) -> tuple:
    """(worst chip status, sentence) of evaluated validity conditions (`lab_text_a.ConditionResult`): the vocabulary of lab_text_a (HARD failure REFUSED, MODEL failure NOT_EVALUATED,
    ADVISORY DERIVED_CONDITIONAL); nothing is SUPPORTED on a policy threshold. 'OK' is never a certificate."""
    chips = [T.condition_chip_status(r) for r in results]
    real = [c for c in chips if c in U.STATUS_ORDER]
    worst = min(real, key=U.STATUS_ORDER.index) if real else "INFO"
    n = {k: sum(1 for r in results if r.status == k) for k in ("SATISFIED", "NOT_SATISFIED", "NOT_APPLICABLE", "NOT_EVALUATED")}
    return worst, (f"{len(results)} conditions: {n['SATISFIED']} satisfied, {n['NOT_SATISFIED']} not satisfied, {n['NOT_APPLICABLE']} not applicable, {n['NOT_EVALUATED']} not evaluated; "
                   "a satisfied condition is not a certificate of the model")


def control_tooltip(spec: U.ControlSpec) -> str:
    """The tooltip of a control: what `lab_text_a.CONTROL_EFFECTS` says it changes here and downstream, plus the blocks the lab_core registry invalidates in each mode (exact)."""
    inv = f" Makes obsolete: integrated {', '.join(spec.invalidates_integrated) or 'nothing'}; isolated {', '.join(spec.invalidates_isolated) or 'nothing'}."
    try:
        e = T.control_effect(spec.path)
    except LabRefusal:
        return spec.tooltip + inv
    return f"{e.here} Downstream: {e.downstream}" + (f" Unchanged: {e.unchanged}." if e.unchanged else "") + inv


# ====================================================================================================== display options of one plot
class OptionRow:
    """One display option of a plot (a `lab_compute_a.OptionSpec`): a widget that holds the value; a change is validated by `resolve_options` (a LabRefusal is shown and the widget
    reverts). An optional number has an 'auto' box (None = the compute layer chooses)."""

    def __init__(self, plot: "PlotPanel", spec: CA.OptionSpec):
        _need()
        self.plot, self.spec = plot, spec
        pid, name = plot.pid, spec.name
        desc = spec.label + (f" [{spec.unit}]" if spec.unit else "")
        lay = U._layout(width="400px")
        sty = {"description_width": "170px"}
        self.auto = None
        default = spec.default
        if spec.kind == "choice":
            self.widget = W.Dropdown(options=list(spec.choices), value=default, description=desc, layout=lay, style=sty)
        elif spec.kind == "bool":
            self.widget = W.Checkbox(value=bool(default), description=desc, indent=False, layout=U._layout(width="400px"))
        elif spec.kind == "int":
            start = default if default is not None else (spec.lo if spec.lo is not None else 0)
            self.widget = W.IntText(value=int(start), description=desc, layout=lay, style=sty)
        else:
            start = default if default is not None else (spec.lo if (spec.lo is not None and spec.lo > 0) else 1.0)
            self.widget = W.FloatText(value=float(start), description=desc, layout=lay, style=sty)
        U._tip(self.widget, spec.tooltip)
        U.tag(self.widget, f"opt:{pid}:{name}")
        parts = [self.widget]
        if spec.optional and spec.kind in ("int", "float"):
            self.auto = W.Checkbox(value=default is None, description="auto", indent=False, layout=U._layout(width="80px"))
            U._tip(self.auto, "checked: the option is None (automatic: the compute layer chooses). Unchecked: the number is used")
            U.tag(self.auto, f"opt:{pid}:{name}:auto")
            self.widget.disabled = default is None
            parts.append(self.auto)
        self.chip = U._html("", f"opt:{pid}:{name}:chip")
        parts.append(self.chip)
        self.box = W.HBox(parts, layout=U._layout(flex_flow="row wrap", align_items="center"))
        self.widget.observe(self._changed, names="value")
        if self.auto is not None:
            self.auto.observe(self._changed, names="value")

    @property
    def name(self) -> str:
        return self.spec.name

    def value(self):
        """The option value the widgets express (None while the 'auto' box of an optional number is checked)."""
        if self.auto is not None and self.auto.value:
            return None
        return self.widget.value

    def set_quiet(self, value):
        """Show `value` (an option value) without triggering the callbacks."""
        with self.plot.scope._quiet():
            if self.auto is not None:
                self.auto.value = value is None
                self.widget.disabled = value is None
                if value is None:
                    return
            if value is None:
                return
            self.widget.value = value

    def _changed(self, _ch):
        if self.plot.scope._quiet_depth:
            return
        if self.auto is not None:
            self.widget.disabled = bool(self.auto.value)
        self.plot.option_changed(self)


# ====================================================================================================== one plot of a scope
class PlotPanel:
    """The widgets of ONE plot: the question line, display options, status chips and named reasons, the figure, the calculation record and the collapsed seven-item explanation.
    `scope` is the owning ScopePanel."""

    def __init__(self, scope: "ScopePanel", plot_id: str):
        _need()
        self.scope, self.pid = scope, plot_id
        self.block = scope.block
        self.text = T.plot_text(plot_id)
        self.options = CA.resolve_options(plot_id, None)
        self.pd = None                                              # the last PlotData shown (None: nothing computed yet)
        self.overlay = "NOT COMPUTED"
        self.shown_key = None
        self.view = None
        self.message = ""
        self.version = 0
        self.errors = []
        q = " ".join(U._text_items(self.text.question))
        self.question = W.HTMLMath(value=f'<div style="margin:2px 0"><b>Question.</b> {U._text(q)}</div>')
        U.tag(self.question, f"view:{plot_id}:question")
        self.option_rows = {s.name: OptionRow(self, s) for s in CA.option_specs(plot_id)}
        self.opt_box = W.VBox([r.box for r in self.option_rows.values()])
        self.status = U._html("", f"view:{plot_id}:status")
        self.reasons = U._html("", f"view:{plot_id}:reasons")
        self.note = U._html("", f"view:{plot_id}:note")
        self.figs_box = W.VBox([])
        self.record = U._html("", f"view:{plot_id}:record")
        self.record_acc = W.Accordion(children=[self.record])
        self.record_acc.set_title(0, "How this plot was computed (formulation, fmcwsim calls, window, notes)")
        self.record_acc.selected_index = None
        U.tag(self.record_acc, f"view:{plot_id}:record-acc")
        self.explanation = U.plot_explanation(self.text)
        parts = [self.question]
        if self.option_rows:
            self.opt_acc = W.Accordion(children=[self.opt_box])
            self.opt_acc.set_title(0, f"Display options of this plot ({len(self.option_rows)}): windows, grids, representation (they never change the radar)")
            self.opt_acc.selected_index = None
            U.tag(self.opt_acc, f"view:{plot_id}:options")
            parts.append(self.opt_acc)
        parts += [self.status, self.reasons, self.figs_box, self.note, self.record_acc, self.explanation]
        self.widget = U.tag(W.VBox(parts), f"view:{plot_id}")
        self.update_status()

    # ---------------------------------------------------------------- options
    @_locked
    def option_changed(self, row: OptionRow):
        sc = self.scope
        if sc._quiet_depth:
            return
        cand = dict(self.options)
        cand[row.name] = row.value()
        try:
            valid = CA.resolve_options(self.pid, cand)
        except LabRefusal as exc:
            row.chip.value = U.chip_html("REFUSED", str(exc))
            self.message = str(exc)
            sc.controller.log("option_rejected", self.pid, row.name, str(exc))
            row.set_quiet(self.options[row.name])
            return
        row.chip.value = ""
        if valid == self.options:
            return
        self.options = valid
        self.version += 1
        self.message = ""
        sc.controller.log("option", self.pid, row.name, valid[row.name])
        sc._schedule_plot(self.pid)

    def set_option(self, name: str, value):
        """Set one display option through its widget (the observers run exactly as for a frontend change)."""
        row = self.option_rows.get(name)
        if row is None:
            raise LabRefusal(f"options.{name}", f"unknown option of {self.pid} (known: {sorted(self.option_rows)})")
        if value is None and row.auto is not None:
            row.auto.value = True
            return
        if row.auto is not None and row.auto.value:
            row.auto.value = False
        row.widget.value = value

    def reset_options(self):
        for name, spec in ((r.name, r.spec) for r in self.option_rows.values()):
            if self.options[name] != spec.default:
                self.set_option(name, spec.default)

    # ---------------------------------------------------------------- display
    def _view(self) -> U.FigureView:
        if self.view is None:
            sc = self.scope
            self.view = U.FigureView(None, name=self.pid, block="", controller=None, registry=sc.controller.registry, size_px=sc.size_px)
            self.figs_box.children = (self.view.widget,)
            sc._register_tags(self.view.widget)
        return self.view

    @_locked
    def hide_figure(self):
        v = self.view
        if v is not None:
            v.widget.layout.display = "none"
            v.registry.withdraw(v.name)
            v.spec = None                                           # a hidden figure holds no data (a later show sets a spec again)

    @property
    def status_name(self) -> str:
        """CURRENT | STALE | RUNNING | REFUSED | NOT_EVALUATED | NOT_COMPUTED | ERROR: what the plot shows now."""
        pd = self.pd
        if pd is None:
            return "NOT_COMPUTED"
        if pd.status != "EVALUATED":
            return _CHIP_FOR_PLOT[pd.status][0]
        if self.errors:
            return "ERROR"
        return {None: "CURRENT", "STALE": "STALE", "RUNNING": "RUNNING"}.get(self.overlay, "CURRENT")

    @_locked
    def show(self, pd, overlay, extra_reasons=()):
        """Display `pd` (a PlotData, or None = not computed): status chips, named reasons, the figure (when it has data) and the record."""
        self.pd = pd
        self.overlay = overlay
        self.errors = []
        spec = None
        if pd is not None and pd.status == "EVALUATED" and pd.series:
            try:
                spec = CA.figure_spec(pd)
            except LabRefusal as exc:
                self.errors.append(str(exc))
                self.scope.errors.append((self.pid, str(exc)))
        if spec is not None:
            v = self._view()
            v.widget.layout.display = ""
            v.set_overlay(overlay, render=False)
            v.set_spec(spec)
        else:
            self.hide_figure()
        self.update_status()
        rows, seen = [], set()
        for r in (tuple(pd.reasons) if pd is not None else ()) + tuple(extra_reasons):
            k = (r.status, str(r.parameter), r.text)
            if k not in seen:
                seen.add(k)
                rows.append(r)
        out = "".join(f'<div style="margin:2px 0">{U.chip_html(r.status, L.reason_text(r.parameter, r.text), title=r.source)}</div>' for r in rows)
        out += "".join(f'<div style="margin:2px 0">{U.chip_html("ERROR", f"figure specification: {e}")}</div>' for e in self.errors)
        if self.message:
            out += f'<div>{U.chip_html("REFUSED", self.message)}</div>'
        self.reasons.value = out
        if pd is None:
            self.note.value = ""
            self.record.value = ""
            return
        warn = "".join(f"<li>{_esc(w)}</li>" for w in pd.warnings)
        notes = "".join(f"<li>{_esc(n)}</li>" for n in pd.notes)
        src = (f"Source: view evaluation on its own short grid with the engine functions of the block (cost class {_esc(pd.cost_class)}). " if pd.source == "view_evaluation" else "")
        iso = _esc(pd.standard_upstream) if pd.standard_upstream else ""
        self.note.value = ((f'<div style="font-size:88%;color:#444">{src}{iso}</div>' if (src or iso) else "") + (f'<ul style="font-size:88%;color:#7a5200">{warn}</ul>' if warn else "") +
                           (f'<ul class="lab-plot-notes" style="font-size:86%;color:#444;margin:2px 0">{notes}</ul>' if notes else ""))
        self.record.value = self._record_html(pd)

    @_locked
    def set_overlay(self, overlay, render: bool = True):
        """Re-flag the displayed figure (STALE / RUNNING / None) without recomputing (`render=False`: record the flag only; the figure is redrawn when its tab is shown)."""
        self.overlay = overlay
        if self.view is not None and self.pd is not None and self.pd.status == "EVALUATED" and self.view.spec is not None:
            self.view.set_overlay(overlay, render=render)
        self.update_status()

    def update_status(self):
        pd = self.pd
        if pd is None:
            self.status.value = f'<span style="font-size:90%">{_esc(self.text.title)}: </span>' + U.chip_html("NOT_COMPUTED", "no result yet (the debounced update or the Run button computes it)")
            return
        name = self.status_name
        txt = {"CURRENT": "evaluated for this configuration", "STALE": "obsolete: it belongs to another configuration (the update is pending or needs Run)",
               "RUNNING": "computing; the plot is the previous result", "ERROR": "the figure could not be built"}.get(name, _CHIP_FOR_PLOT.get(pd.status, ("", ""))[1])
        self.status.value = (f'<span style="font-size:90%">{_esc(self.text.title)}: </span>' + U.chip_html(name, txt) +
                             (f' <span style="font-size:85%;color:#555">mode: {_esc(pd.mode)}; scale: {_esc(pd.scale)}; cost class: {_esc(pd.cost_class)}; source: {_esc(pd.source)}</span>'
                              if pd.status == "EVALUATED" else ""))

    @staticmethod
    def _record_html(pd) -> str:
        calls = "".join(f"<li><code>{_esc(c)}</code></li>" for c in pd.engine_calls)
        notes = "".join(f"<li>{_esc(n)}</li>" for n in pd.notes)
        win = ", ".join(f"{_esc(k)} = {_esc(v)}" for k, v in pd.window.items())
        opts = ", ".join(f"{_esc(k)} = {_esc(v)}" for k, v in pd.options.items())
        return (f'<div style="font-size:88%"><p><b>formulation</b>: {_esc(pd.formulation)}</p><p><b>window</b>: {win or "none"}</p><p><b>options</b>: {opts or "none"}</p>'
                f'<p><b>fmcwsim calls</b></p><ul>{calls or "<li>none</li>"}</ul><p><b>notes</b></p><ul>{notes or "<li>none</li>"}</ul>'
                f'<p><b>plot hash</b>: {_esc((pd.state_hash or "none")[:16])}; label {_esc(pd.label)}. {_esc(pd.validity_note)}</p></div>')

    def readout(self) -> list:
        """The cursor readout rows of the figure (copies of the data)."""
        return self.view.readout_rows() if self.view is not None and self.view.spec is not None else []


# ====================================================================================================== I1: panel-local presence of a control (essential / advanced, hidden not greyed)
class _Slot:
    """The place of ONE control row in ONE scope panel. The row (widget + unit + chip, `lab_ui.ControlRow`) may be shared with another scope (tx.a_in_v with scope 1 / 2, the target
    fields with scope 4, the polarization fields with scope 5); the slot is this panel's own container around it, so this panel can HIDE the control (inactive for the configuration)
    without changing how the other scope shows the same widget (scopes 4 / 5 keep their greyed rows). Same row-like contract as lab_ui.ControlRow / lab_view_c.MirrorRow for
    `lab_ui.bind_group_visibility`: `.box`, `.hidden`, `.hidden_by`, `set_hidden`, `on_visibility`, `drop_visibility_listeners`, `.spec`."""

    def __init__(self, row):
        _need()
        self.row = row
        self.spec = row.spec
        self.box = W.HBox([row.box], layout=U._layout(display=""))
        self.hidden_by = {}
        self._visibility_listeners = []

    @property
    def path(self) -> str:
        return self.spec.path

    @property
    def hidden(self) -> bool:
        return bool(self.hidden_by)

    def set_hidden(self, key: str, reason=None) -> bool:
        return U._set_hidden(self, key, reason)

    def on_visibility(self, fn, owner=None):
        U._add_visibility_listener(self, fn, owner)

    def drop_visibility_listeners(self, owner):
        U._drop_visibility_listeners(self, owner)


def _visibility_listener(panel):
    """ONE function object per build (a lab_ui visibility batch runs each distinct listener once): the Advanced title and the hidden list follow the slots."""
    def _fn(_slot=None):
        panel._refresh_advanced()
    return _fn


def _hide_reason(state, path: str, row) -> str:
    """Why `path` is hidden in a scope-1 ... 3 panel now ('' / None = shown): the registry's own `when` condition (lab_ui._is_active: the engine ignores the field), or an active field
    that has no effect on any block yet (the target angles without a pattern, lab_ui._angle_note; a lab_ui.NO_EFFECT_RULES rule). A control a validation finding flags is never hidden."""
    active, why = U._is_active(state, path)
    if not active:
        return why
    if getattr(row, "flag_status", ""):
        return None
    note = U._angle_note(state, path)
    if note:
        return note
    rule = U.NO_EFFECT_RULES.get(path)
    if rule is not None and rule[0](state):
        return rule[1]
    return None


def essential_capacity(block: str) -> int:
    """The largest number of controls of ESSENTIAL_CONTROLS[block] that can be ACTIVE at once (closed form over the registry: every combination of the values that their `when`
    conditions read - the choices of a choice field, True / False of a boolean). Target fields are not essentials of scopes 1-3 (refused by name)."""
    if block not in ESSENTIAL_CONTROLS:
        raise LabRefusal("block", f"scopes 1-3 only: {tuple(ESSENTIAL_CONTROLS)}, got {block!r}")
    reg = L.field_registry()
    paths = ESSENTIAL_CONTROLS[block]
    conds, domains = {}, {}
    for p in paths:
        if p.startswith("targets["):
            raise LabRefusal("essential", f"{p}: a target field is scope 4's control, never an essential of {block}")
        obj = p.rsplit(".", 1)[0]
        conds[p] = tuple((f"{obj}.{a}", tuple(v)) for a, v in reg[p].when)
        for key, _ in conds[p]:
            info = reg[key]
            domains[key] = tuple(info.choices) if info.choices else (True, False) if info.kind in ("bool", "toggle") else None
            if domains[key] is None:
                raise LabRefusal("essential", f"{key}: a `when` condition on a field without a finite domain (kind {info.kind}); essential_capacity cannot enumerate it")
    keys = sorted(domains)
    best = 0
    for combo in itertools.product(*(domains[k] for k in keys)):
        val = dict(zip(keys, combo))
        best = max(best, sum(1 for p in paths if all(val[k] in vs for k, vs in conds[p])))
    return best


# ====================================================================================================== the status probe (the controller's own hook)
class _StatusProbe:
    """Registered with `LabController.attach_view`: the controller calls `set_overlay` at every status update of the block (every state change, every compute), which is the hook that
    keeps the status line, the staleness flags of the figures and the 'no figure for a refused block' rule in step with the block status."""

    def __init__(self, scope: "ScopePanel"):
        self.scope = scope
        self.overlay = None

    def set_overlay(self, text, render: bool = True):
        self.overlay = text
        self.scope._on_status()


# ====================================================================================================== the scope panel
class ScopePanel:
    """The view of ONE scope (block B1, B2 or B3) on the shared controller and chain runner. Public: `widget`, `plots` {plot_id: PlotPanel}, `rows` {path: ControlRow}, `select_plot`,
    `render_all`, `run`, `derived`, `validity`, `set_option`, `options`, `plot_data`, `load_experiment`, `fit_view` (scope 1). `include_mode` adds the isolated / integrated toggle (the shell
    normally owns it); `lazy` renders only the plot of the selected tab (the others when selected); `size_px` the figure width."""

    def __init__(self, controller, block: str, *, runner=None, include_mode: bool = False, lazy: bool = True, size_px=(880, 0)):
        _need()
        if block not in BLOCKS_A:
            raise LabRefusal("block", f"scopes 1-3 only: {BLOCKS_A}, got {block!r}")
        self.controller, self.block, self.lazy, self.size_px = controller, block, lazy, size_px
        self.scope_id = SCOPE_OF_BLOCK[block]
        self.runner = runner if runner is not None else shared_runner(controller)
        guard_runner(self.runner, controller)             # finding G1: lab_core's block hash misses couplings of B1 / B2 / B3; the caches the scopes consult must not serve such an entry as current
        self.errors = []
        self._quiet_depth = 0
        self._busy = False
        self._status_cat = None
        self._info_key = None
        self._g1_memo = None
        self._g1_refusal = ""
        self.last_change = None
        self._t_edit = None                               # perf_counter stamp of the last edit, until its displays are up to date
        self.last_update_s = None                         # MEASURED wall time of the last edit -> tables up to date (debounce + compute + drawing)
        self.derived_shown = {}
        self.validity_shown = ()
        self.status_text = ""
        self.mode_row = None
        if include_mode and "mode" not in controller.rows:
            self.mode_row = controller.make_control("mode")
        self.text = T.get_scope_text(self.scope_id)
        self.header = U.scope_header(self.text)
        self.experiments_box, self.experiment_select, self.experiment_load, self.experiment_text = self._build_experiments()
        self.bar = controller.block_bar(block)
        self.change_html = U._html("", f"view:{block}:change")
        self.status_html = U._html("", f"view:{block}:status")
        self.plot_status_html = U._html("", f"view:{block}:plots-status") if block == "B3" else None
        self.rows = {}
        self.controls_box = W.VBox([])
        U.tag(self.controls_box, f"view:{block}:controls")
        self.fit_button = self.fit_message = None
        self._build_controls()
        self.plots = {pid: PlotPanel(self, pid) for pid in CA.PLOT_IDS[self.scope_id]}
        self.tabs = W.Tab(children=[p.widget for p in self.plots.values()])
        for i, pid in enumerate(self.plots):
            self.tabs.set_title(i, TAB_TITLES[pid])
        U.tag(self.tabs, f"view:{block}:tabs")
        self.banner = U._html("", f"view:{block}:banner") if block == "B1" else None
        self.info_flag = U._html("", f"view:{block}:info-flag")
        self.derived_widget = W.HTMLMath(value="")
        U.tag(self.derived_widget, f"view:{block}:derived")
        self.derived_acc = W.Accordion(children=[W.VBox([self.info_flag, self.derived_widget], layout=U._layout(max_height="420px", overflow="auto"))])
        self.derived_acc.set_title(0, "Derived quantities (status of each: EVALUATED / MODEL / DERIVED_CONDITIONAL / NOT_EVALUATED / REFUSED)")
        self.derived_acc.selected_index = 0
        U.tag(self.derived_acc, f"view:{block}:derived-acc")
        self.validity_widget = U._html("", f"view:{block}:validity")
        self.validity_chip = U._html("", f"view:{block}:validity-chip")
        self.validity_acc = W.Accordion(children=[W.VBox([self.validity_chip, self.validity_widget])])
        self.validity_acc.set_title(0, "Validity conditions of the displayed configuration (conditions, never certificates)")
        self.validity_acc.selected_index = 0
        U.tag(self.validity_acc, f"view:{block}:validity-acc")
        parts = [self.header, self.experiments_box]
        if self.mode_row is not None:
            parts.append(self.mode_row.box)
        parts += [self.bar.widget, self.change_html, self.status_html]
        if self.plot_status_html is not None:
            parts.append(self.plot_status_html)
        parts.append(self.controls_box)
        if self.banner is not None:
            parts.append(self.banner)
        parts += [self.tabs, self.derived_acc, self.validity_acc]
        self.widget = U.tag(W.VBox(parts), f"view:{block}")
        self._register_tags(self.widget)
        self.tabs.observe(self._tab_changed, names="selected_index")
        controller.register_block(block, self._compute, self._on_result)
        controller.store.subscribe(self._on_store)
        self._probe = _StatusProbe(self)
        controller.attach_view(block, self._probe)                  # the first call of the hook builds the displays
        self._sync_display()
        self.refresh_info()

    # ---------------------------------------------------------------- state access
    @property
    def state(self):
        return self.controller.state

    def _quiet(self):
        sc = self

        class _Q:
            def __enter__(self_):
                sc._quiet_depth += 1

            def __exit__(self_, *a):
                sc._quiet_depth -= 1
        return _Q()

    def _register_tags(self, root):
        for w in U.walk(root):
            t = getattr(w, "_lab_tag", None)
            if t:
                self.controller._tags[t] = w

    # ---------------------------------------------------------------- experiments (lab_text_a.EXPERIMENTS)
    def _build_experiments(self):
        exps = T.EXPERIMENTS[self.scope_id]
        sel = W.Dropdown(options=[(f"{e.title}", e.key) for e in exps], value=exps[0].key, description="experiment", layout=U._layout(width="560px"), style={"description_width": "90px"})
        btn = W.Button(description="Load experiment", button_style="info", layout=U._layout(width="150px"),
                       tooltip="replace the configuration by the one of this experiment (like a preset; the operating mode is kept)")
        txt = U._html("", f"view:{self.block}:experiment-text")
        U.tag(sel, f"view:{self.block}:experiment-select")
        U.tag(btn, f"view:{self.block}:experiment-load")
        sel.observe(lambda ch: self._show_experiment(ch["new"]), names="value")
        btn.on_click(lambda _b: self.load_experiment(sel.value))
        self._show_experiment_into(txt, exps[0].key)
        body = W.VBox([W.HBox([sel, btn], layout=U._layout(flex_flow="row wrap", align_items="center")), txt])
        acc = W.Accordion(children=[body])
        acc.set_title(0, f"Experiments to try ({len(exps)}): each sets a documented configuration and says what to observe")
        acc.selected_index = None
        U.tag(acc, f"view:{self.block}:experiments")
        return acc, sel, btn, txt

    def _experiment(self, key: str):
        for e in T.EXPERIMENTS[self.scope_id]:
            if e.key == key:
                return e
        raise LabRefusal("experiment", f"scope {self.scope_id} has no experiment {key!r} (known: {[e.key for e in T.EXPERIMENTS[self.scope_id]]})")

    def _show_experiment_into(self, widget, key: str):
        e = self._experiment(key)
        sets = ", ".join(f"{p} = {v}" for p, v in e.set) or "(the default scene of the scale)"
        ref = (f'<p>{U.chip_html("REFUSED", f"the engine refuses this on purpose: parameter {e.expect_refused}")}</p>' if e.expect_refused else "")
        widget.value = (f'<div style="font-size:90%"><p><b>{_esc(e.title)}</b> (base: {_esc(e.base)}; sets: {_esc(sets)})</p><p><b>Observe.</b> {_esc(e.observe)}</p>'
                        f'<p><b>Expected.</b> {_esc(e.expected)}</p>{ref}</div>')

    def _show_experiment(self, key):
        self._show_experiment_into(self.experiment_text, key)

    @_locked
    def load_experiment(self, key: str):
        """Replace the configuration by the experiment's (`lab_text_a.experiment_state`); the operating mode is kept."""
        self._experiment(key)
        exp = T.experiment_state(self.scope_id, key)
        if self.experiment_select.value != key:
            self.experiment_select.value = key
        # H2 (R02c / F3 residual): the mode kept is that of the state the experiment is COMMITTED over (`LabStore.update`: read -> pure compute -> commit, recomputed on a
        # concurrent commit). UI_LOCK (above) serialises this with every LabApp commit, but a store used without LabApp is written by other threads without UI_LOCK: before H2 a
        # mode switch committed between the read of `self.state.mode` and the `replace` was silently undone.
        self.controller.store.update(lambda base: U.dataclasses_replace_mode(exp, base.mode))
        self.controller.notify(f"experiment {key!r} loaded", "info")

    # ---------------------------------------------------------------- controls
    def _specs(self) -> dict:
        """The compute layer's ControlSpecs with the effect text as tooltip, a label column wide enough for the labels, and the display unit of the fields whose natural unit the
        automatic prefix chooses badly (a control voltage of 0 V would be offered in kV)."""
        out = {}
        for s in CA.controls(self.scope_id, self.state):
            if s.path.startswith("targets["):
                # C2a: a target field is scope 4's control. Its widget is presented EXACTLY as scope 4 presents it (lab_view_b.present_spec: the unit pinned to the slider rail's unit, a
                # slider for a rail hint), so that _ensure_control shares the ONE widget of the field (same unit, legal range, rail) instead of creating a second, differently scaled one
                from . import lab_view_b as _vb          # imported here: only the target mirrors need it
                s = dataclasses.replace(_vb.present_spec(s), label=s.label)
            kw = dict(tooltip=control_tooltip(s), label_px=LABEL_PX)
            if s.path in UNIT_OVERRIDES and s.kind == "float":
                kw.update(display_unit=UNIT_OVERRIDES[s.path], scale=1.0)
            out[s.path] = dataclasses.replace(s, **kw)
        return out

    def _ensure_control(self, spec: U.ControlSpec):
        row = self.controller.rows.get(spec.path)
        if row is not None and (row.spec.kind, row.spec.display_unit, row.spec.scale, row.spec.slider, row.spec.choices) == (spec.kind, spec.display_unit, spec.scale, spec.slider, spec.choices):
            return row                                   # a field two scopes share (tx.a_in_v, the target angles): ONE widget, shown in both
        return self.controller.make_control(spec)

    # ---------------------------------------------------------------- I1: essential / advanced layout, panel-local hiding, incremental target groups
    def _slot(self, spec) -> "_Slot":
        """The ControlRow of `spec` (shared through `_ensure_control`) wrapped in a slot of THIS panel (the panel hides the slot, never the shared row)."""
        row = self._ensure_control(spec)
        self.rows[spec.path] = row
        s = _Slot(row)
        self.slots[spec.path] = s
        s.on_visibility(self._vis_fn, self)
        return s

    def _group(self, title: str, slots, built: list):
        """(box, slots) of a titled group of slots; the box hides itself while every slot is hidden (lab_ui.bind_group_visibility)."""
        slots = [s for s in slots if s is not None]
        if not slots:
            return None
        head = W.HTML(value=f'<div style="margin:6px 0 2px"><b>{_esc(title)}</b></div>')
        inner = W.HBox([s.box for s in slots], layout=U._layout(flex_flow="row wrap"))
        box = W.VBox([head, inner])
        built += [head, inner, box]
        U.bind_group_visibility(box, slots, owner=self)
        return box

    @staticmethod
    def _signature(spec) -> tuple:
        """What decides how a control is BUILT (not its current value): two equal signatures give the same widget."""
        return (spec.path, spec.kind, spec.display_unit, spec.scale, spec.slider, spec.choices, spec.widget, spec.label, spec.optional)

    def _nontarget_signature(self, specs) -> tuple:
        return (self.state.scale,) + tuple(self._signature(s) for p, s in specs.items() if not p.startswith("targets["))

    def _target_signature(self, specs, tid: str) -> tuple:
        prefix = f"targets[{tid}]."
        return tuple(self._signature(s) for p, s in specs.items() if p.startswith(prefix))

    def _check_essential(self, specs):
        essential = tuple(p for p in ESSENTIAL_CONTROLS[self.block] if p in specs)
        cap = essential_capacity(self.block)
        if cap > U.ESSENTIAL_MAX:
            raise LabRefusal("essential", f"the essential group of {self.block} can show {cap} controls at once (at most {U.ESSENTIAL_MAX})")
        return essential

    def _build_target_group(self, t, specs) -> dict:
        """The Advanced-accordion group of ONE target (scopes 2 and 3): its shared scope-4 controls and, in scope 3, the read-only linked row of the other fields. Returns the record
        {sig, box, slots, built, linked, head} of `_tgroups`."""
        b = self.block
        built = []
        prefix = f"targets[{t.id}]."
        slots = [self._slot(specs[p]) for p in specs if p.startswith(prefix)]
        head = W.HTML(value=self._target_head_html(t))
        parts = [head]
        built.append(head)
        if slots:
            inner = W.HBox([s.box for s in slots], layout=U._layout(flex_flow="row wrap"))
            built.append(inner)
            parts.append(inner)
        linked = None
        if b == "B3":                                     # C2a: the target fields scope 4 owns, READ-ONLY here (one authoritative value per field), with where to edit them
            linked = self.linked_html.get(t.id) or U._html("", f"view:B3:linked:{t.id}")      # R02b item (4): an existing target keeps its linked widget
            self.linked_html[t.id] = linked
            parts.append(linked)
        box = W.VBox(parts)
        built.append(box)
        if slots and b != "B3":                           # scope 2: the group is only the angle controls; it hides with them. Scope 3: the linked row stays visible
            U.bind_group_visibility(box, slots, owner=self)
        return dict(sig=self._target_signature(specs, t.id), box=box, slots={s.path: s for s in slots}, built=built, linked=linked, head=head, name=t.name)

    def _target_head_html(self, t) -> str:
        return f'<div style="margin:6px 0 2px"><b>{_esc(TARGET_GROUP_TITLE[self.block].format(tid=f"{t.id} ({t.name})"))}</b></div>'

    def _forget_target_paths(self, paths):
        """Drop this panel's rows / slots of `paths` (a removed target, or a field scope 3 stops showing). A row is unbound from the controller only when its target no longer exists and the
        controller still maps the path to it (a row another panel took over, or a field of a living target, stays bound: it is scope 4's ONE control)."""
        c = self.controller
        ids = {t.id for t in self.state.targets.targets}
        for p in paths:
            row = self.rows.pop(p, None)
            s = self.slots.pop(p, None)
            if s is not None:
                s.drop_visibility_listeners(self)
            if row is not None and c.rows.get(p) is row and L._parse_path(p)[4] not in ids:
                c.unbind(p, exact=True)

    def _build_controls(self):
        """FULL build of the control area (first build, scale change, a changed set of non-target controls): Essential group (open), Advanced accordion (collapsed; one group per
        CONTROL_GROUPS entry, then one group per target in scopes 2 / 3, then the list of hidden controls), View window accordion (scope 1), the fit button (scope 1), the losses note
        (scope 2). The containers of the previous build are closed once detached, only where the displayed tree is known (lab_ui.close_detached / display_roots, R02b); the control rows
        themselves are never closed here."""
        c, b = self.controller, self.block
        old_built = list(getattr(self, "_built", ()))
        for tg in getattr(self, "_tgroups", {}).values():
            old_built += tg["built"]
        for s in getattr(self, "slots", {}).values():
            s.drop_visibility_listeners(self)
            old_built.append(s.box)
        ids = {t.id for t in self.state.targets.targets}
        for p, row in list(getattr(self, "rows", {}).items()):    # rows of targets that no longer exist: forgotten (scope 4's editor closes its own)
            if p.startswith("targets[") and L._parse_path(p)[4] not in ids and c.rows.get(p) is row:
                c.unbind(p, exact=True)
        self.rows, self.slots, self._tgroups = {}, {}, {}
        self.linked_html = {k: v for k, v in getattr(self, "linked_html", {}).items() if k in ids}
        self._vis_fn = _visibility_listener(self)
        specs = self._specs()
        essential = self._check_essential(specs)
        built = []
        self._built = built
        # ---- the essential group (open)
        ess_slots = [self._slot(specs[p]) for p in essential]
        ess_head = U._html(f'<div style="margin:6px 0 2px"><b>{_esc(ESSENTIAL_TITLES[b])}</b></div>', f"view:{b}:essential-title")
        ess_box = U.tag(W.HBox([s.box for s in ess_slots], layout=U._layout(flex_flow="row wrap")), f"view:{b}:essential")
        built += [ess_head, ess_box]
        children = [ess_head, ess_box]
        if b == "B3":
            self.distance_html = U._html("", "view:B3:linked-distance")
            built.append(self.distance_html)
            children.append(self.distance_html)
        # ---- display-only view setting (lab_core `local`): its own collapsed accordion, never mixed with the scientific configuration
        view_paths = [p for p, s in specs.items() if s.local and p not in essential and not p.startswith("targets[")]
        done = set(essential) | set(view_paths)
        adv_boxes, adv_slots = [], []
        for title, paths in CONTROL_GROUPS[b]:
            sl = [self._slot(specs[p]) for p in paths if p in specs and p not in done]
            done |= {s.path for s in sl}
            box = self._group(title, sl, built)
            if box is not None:
                adv_boxes.append(box)
                adv_slots += sl
        rest = [p for p in specs if p not in done and not p.startswith("targets[")]
        if rest:                                         # a control of the compute layer that no group names is still shown (never a hidden parameter)
            sl = [self._slot(specs[p]) for p in rest]
            adv_boxes.append(self._group("Other", sl, built))
            adv_slots += sl
        self._adv_slots_fixed = adv_slots
        self._adv_boxes = adv_boxes
        if b in TARGET_GROUP_TITLE:
            for t in self.state.targets.targets:
                self._tgroups[t.id] = self._build_target_group(t, specs)
        self.hidden_html = U._html("", f"view:{b}:hidden-controls")
        self._adv_inner = W.VBox(self._adv_children())
        self.advanced_acc = W.Accordion(children=[self._adv_inner])
        self.advanced_acc.set_title(0, ADVANCED_TITLE)
        self.advanced_acc.selected_index = None
        U.tag(self.advanced_acc, f"view:{b}:advanced")
        built += [self.hidden_html, self._adv_inner, self.advanced_acc]
        children.append(self.advanced_acc)
        self.view_acc = None
        if view_paths:
            vs = [self._slot(specs[p]) for p in view_paths]
            vbox = W.HBox([s.box for s in vs], layout=U._layout(flex_flow="row wrap"))
            self.view_acc = W.Accordion(children=[vbox])
            self.view_acc.set_title(0, VIEW_WINDOW_TITLE)
            self.view_acc.selected_index = None
            U.tag(self.view_acc, f"view:{b}:view-window")
            built += [vbox, self.view_acc]
            children.append(self.view_acc)
        if b == "B1":
            self.fit_button = W.Button(description="Fit the view window to the scene", layout=U._layout(width="250px"),
                                       tooltip="generator.spectrum_fs_hz and spectrum_n_samples from lab_compute_a.suggest_view: whole repetitions where they fit, else a snapshot")
            self.fit_message = U._html("", "view:B1:fit-message")
            U.tag(self.fit_button, "view:B1:fit-view")
            self.fit_button.on_click(lambda _b: self.fit_view())
            fit_row = W.HBox([self.fit_button, self.fit_message], layout=U._layout(flex_flow="row wrap", align_items="center"))
            built += [self.fit_button, self.fit_message, fit_row]
            children.append(fit_row)
            self._hook_kind_row()
        if b == "B2":
            note = W.HTML(value='<div style="font-size:88%;color:#444">Losses of the transmit side: the feed line (<code>tx.line_loss_db</code>, evaluated as the equivalent amplifier '
                                'G_PA - L) and the antenna efficiency; the table lists P_PA, the line loss, P_t at the antenna, D, eta, G_t, P_rad, P_loss (line + antenna) and the EIRP, and the '
                                'validity panel checks the EIRP against G_t G_p P_in / L. Polarization: ONE loss factor of the link, either the scalar <code>rx.pol_factor</code> (scope 5) or derived '
                                'from the transmit state set here and the receive state of scope 5 (never both). The receive cable loss is a scope-5 control; the gain models are linear '
                                '(no compression).</div>')
            built.append(note)
            children.append(note)
        self._built_sig = self._nontarget_signature(specs)
        self._fit_choice_widths()
        self.controls_box.children = tuple(children)
        self._register_tags(self.controls_box)
        if b == "B3":
            self._refresh_linked()
        self._sync_visibility()
        self._close_detached(old_built)

    def _adv_children(self) -> list:
        """The children of the Advanced accordion's box: the fixed groups, one group per target (scene order), the list of hidden controls last."""
        return list(self._adv_boxes) + [self._tgroups[t.id]["box"] for t in self.state.targets.targets if t.id in self._tgroups] + [self.hidden_html]

    def _all_adv_slots(self) -> list:
        return list(self._adv_slots_fixed) + [s for tg in self._tgroups.values() for s in tg["slots"].values()]

    def _close_detached(self, widgets):
        """Close the containers of an earlier build / of a removed target group once NOTHING displayed reaches them (never a displayed widget, never a control row: descend=False).
        Without a known displayed root (a panel used on its own) nothing is closed (lab_ui.display_roots)."""
        roots = U.display_roots(self.controller)
        if widgets and roots:
            U.close_detached(widgets, roots, descend=False)

    def _reconcile_controls(self, build_new: bool = True):
        """I1: the control area after a change of the target list or of the control set. A changed set of NON-target controls (or a scale change) is a full build; otherwise only the group
        of a target that appeared, disappeared or whose controls are built differently (scope 3: the angles appear with a transmit pattern) is created / removed. The other groups, rows and
        widgets are kept as they are (review R02 / R02b: an 'Add target' rebuilt every row of scopes 1-3)."""
        specs = self._specs()
        if getattr(self, "_built_sig", None) != self._nontarget_signature(specs):
            self._build_controls()
            return "full"
        if self.block not in TARGET_GROUP_TITLE:
            return "none"
        targets = self.state.targets.targets
        ids = [t.id for t in targets]
        detached, touched = [], False
        for tid in [k for k in self._tgroups if k not in ids]:
            tg = self._tgroups.pop(tid)
            self._forget_target_paths(list(tg["slots"]))
            self.linked_html.pop(tid, None)
            self.controller._tags.pop(f"view:B3:linked:{tid}", None)
            detached += tg["built"] + ([tg["linked"]] if tg["linked"] is not None else []) + [s.box for s in tg["slots"].values()]
            touched = True
        pending = False
        for t in targets:
            tg = self._tgroups.get(t.id)
            if tg is None and not build_new:
                pending = True                            # a NEW target: its group is built by the deferred call, after every store listener ran (scope 4's editor has its rows by then)
                continue
            sig = self._target_signature(specs, t.id)
            if tg is not None and tg["sig"] == sig:
                if tg["name"] != t.name:                  # a renamed target: only its heading text changes
                    tg["head"].value = self._target_head_html(t)
                    tg["name"] = t.name
                continue
            if tg is not None:                            # the same target, built differently (its control set changed): its group is replaced
                gone = [p for p in tg["slots"] if p not in specs]
                for p, s in tg["slots"].items():
                    s.drop_visibility_listeners(self)
                    self.slots.pop(p, None)
                    if p in gone:
                        self.rows.pop(p, None)            # a field this scope stops showing (the target still exists: its row stays bound, scope 4's ONE control)
                detached += [x for x in tg["built"] if x is not tg["linked"]] + [s.box for s in tg["slots"].values()]
            self._tgroups[t.id] = self._build_target_group(t, specs)
            touched = True
        if touched:
            want = tuple(self._adv_children())
            if tuple(self._adv_inner.children) != want:
                self._adv_inner.children = want
            self._fit_choice_widths()
            self._register_tags(self._adv_inner)
            if self.block == "B3":
                self._refresh_linked()
            self._sync_visibility()
            self._close_detached(detached)
        return "pending" if pending else ("targets" if touched else "none")

    @_locked
    def _deferred_targets(self):
        """The deferred half of `_reconcile_controls`: the groups of the targets that appeared (scheduled on the debouncer by `_on_store_inner`). Deferred so that scope 4's target editor,
        a later store listener, has built the rows of the new target first: `_ensure_control` then SHARES them instead of creating a second widget per field (review R02b)."""
        self._reconcile_controls(build_new=True)

    def _sync_visibility(self):
        """Hide (in THIS panel) every slot whose field is inactive for the configuration, or active but without effect (lab_ui NO_EFFECT_RULES, the target angles without any pattern), and
        show it again when that changes; then the Advanced title, the hidden list and the group boxes follow (one run each per batch). A control a finding flags stays visible."""
        st = self.state
        with U.visibility_batch():
            for p, s in list(self.slots.items()):
                s.set_hidden("inactive", _hide_reason(st, p, s.row))
        self._refresh_advanced()

    def _refresh_advanced(self):
        """The title of the Advanced accordion (rows shown / hidden) and the list of the hidden controls with their reasons (copies of the registry's conditions)."""
        acc = getattr(self, "advanced_acc", None)
        if acc is None:
            return
        adv = self._all_adv_slots()
        shown = sum(1 for s in adv if not s.hidden)
        title = f"{ADVANCED_TITLE} ({shown} shown" + (f", {len(adv) - shown} hidden: inactive for this configuration" if shown < len(adv) else "") + ")"
        if acc.get_title(0) != title:
            acc.set_title(0, title)
        items = [(p, next(iter(s.hidden_by.values()))) for p, s in self.slots.items() if s.hidden]
        text = ("" if not items else f'<div style="font-size:88%"><b>Hidden ({len(items)}): inactive for this configuration, each with the reason</b><ul>'
                + "".join(f"<li><code>{_esc(p)}</code>: {_esc(w)}</li>" for p, w in items) + "</ul></div>")
        if self.hidden_html.value != text:
            self.hidden_html.value = text
        disp = "" if items else "none"
        if self.hidden_html.layout.display != disp:
            self.hidden_html.layout.display = disp

    def _refresh_linked(self):
        """C2a: the read-only 'linked from scope 4' rows of scope 3 (lab_compute_a.linked_target_rows: copies of the LabState values, no computation); I1: the essential read-only line of
        the target distances, in the display unit of scope 4's own control (the same number its widget shows)."""
        rows = {r["id"]: r for r in CA.linked_target_rows(self.state)}
        for tid, wdg in getattr(self, "linked_html", {}).items():
            r = rows.get(tid)
            if r is None:
                continue
            text = (f'<div style="font-size:88%;color:#333;margin:0 0 4px 8px"><b>linked from scope 4 (read-only)</b>: {_esc(r["text"])} '
                    f'<i>({_esc(r["hint"])})</i></div>')
            if wdg.value != text:
                wdg.value = text
        dh = getattr(self, "distance_html", None)
        if dh is None:
            return
        items = []
        for t in self.state.targets.targets:
            p = f"targets[{t.id}].range_m"
            row = self.rows.get(p)
            if row is None:
                continue
            v = row.to_widget(t.range_m)
            items.append(f'<li><b>{_esc(t.id)}</b> ({_esc(t.name)}{"" if t.enabled else ", disabled"}): R = {v:.6g} {_esc(row.spec.display_unit)}</li>')
        text = ('<div class="lab-linked-distance" style="font-size:90%;margin:2px 0 4px 0"><b>Target distance, linked from scope 4 (read-only here)</b>'
                f'<ul style="margin:2px 0">{"".join(items)}</ul></div>')
        if dh.value != text:
            dh.value = text

    @_locked
    def rebuild_controls(self):
        """Rebuild the control rows from the compute layer's specs of the current state (a full build: a scale change moves the natural display units). A changed target list goes through
        `_reconcile_controls` (only the changed target's group)."""
        self._build_controls()

    def _fit_choice_widths(self):
        """A choice control (dropdown) has a select box as wide as its longest ANNOTATED label ('first_order  [REFUSED]'), so the selected label is never truncated (seen in the browser: 'first_orde');
        the widget width adds the description column."""
        for row in self.rows.values():
            if getattr(row, "kind_widget", "") != "dropdown" or not row.spec.choices:
                continue
            longest = max(len(str(c)) for c in row.spec.choices) + len("  [NOT_EVALUATED]")
            px = LABEL_PX + int(min(420, max(150, 8.0 * longest + 40)))        # the layout width of an ipywidgets Dropdown includes its description column (LABEL_PX)
            try:
                row.widget.layout.width = f"{px}px"
            except Exception as exc:                          # a widget without a layout: recorded, never silent
                self.errors.append(("layout", f"{type(exc).__name__}: {exc}"))

    def _hook_kind_row(self):
        """The waveform-family control also offers the stepped-frequency plan of the scaled scene when the user switches to SFCW (see `apply_scaled_sfcw_plan`)."""
        row = self.rows.get("generator.kind")
        if row is None or getattr(row.widget, "_a1a_sfcw_hook", False):
            return
        row.widget._a1a_sfcw_hook = True
        row.widget.observe(self._on_kind_widget, names="value")

    def _on_kind_widget(self, ch):
        if ch["new"] == "sfcw" and not self.controller._quiet_depth:      # the user's choice, not a programmatic refresh of the controller
            self.apply_scaled_sfcw_plan()

    @_locked
    def apply_scaled_sfcw_plan(self):
        """Scaled educational scene, kind 'sfcw', step fields still at the LABORATORY-CLASS defaults (5.05 MHz, 100 steps, 0.5 ms: a 500 MHz band at a 1 kHz carrier): set the plan of the
        verified scaled reference scenarios (`lab_compute_a.suggest_sfcw_plan`) through ONE atomic store change and SAY so. Anything the user already changed is never touched. Returns
        the StateChange or None."""
        st = self.state
        plan = CA.suggest_sfcw_plan(st)
        if not plan or st.generator.kind != "sfcw":
            return None
        lab = L.default_state("lab_class_example").generator
        if any(getattr(st.generator, p.split(".")[-1]) != getattr(lab, p.split(".")[-1]) for p in plan):
            return None
        try:
            ch = self.controller.store.set_many(plan)
        except LabRefusal as exc:
            self.fit_message.value = U.chip_html("REFUSED", str(exc))
            return None
        self.fit_message.value = U.chip_html("INFO", "scaled SFCW plan applied (the laboratory-class step plan would be a 500 MHz band at a 1 kHz carrier): "
                                             + ", ".join(f"{k.split('.')[-1]} = {format_value(v, 'Hz' if k.endswith('step_hz') else 's' if k.endswith('t_step_s') else '')}" for k, v in plan.items()))
        return ch

    @_locked
    def fit_view(self):
        """Scope 1: apply `lab_compute_a.suggest_view` (the view window fitted to the scene) through the shared store (an atomic `set_many`)."""
        if self.block != "B1":
            raise LabRefusal("block", "the view window belongs to scope 1")
        sug = CA.suggest_view(self.state)
        try:
            ch = self.controller.store.set_many(sug)
        except LabRefusal as exc:
            self.fit_message.value = U.chip_html("REFUSED", str(exc))
            self.controller.notify(str(exc), "refused")
            return None
        self.fit_message.value = U.chip_html("INFO", "view window: " + ", ".join(f"{k.split('.')[-1]} = {format_value(v, 'Hz' if 'fs' in k else '')}" for k, v in sug.items()))
        return ch

    # ---------------------------------------------------------------- the block compute (registered with the controller)
    def _fresh_block(self):
        """The BlockOut of this scope for the DISPLAYED configuration. B1 / B2 on a FRESH runner (its cache is empty): lab_core's block hash does not read every field B2 depends on
        (A1a_compute finding G1), so a cached entry of the same hash could belong to another scene. B3 through the shared runner (the later scopes reuse it)."""
        st = self.controller.state
        if self.block in ("B2", "B3"):                    # the EMPIRICAL cost bound of the transmit aperture (A1a_compute finding G2: lab_core.validate has none) protects Run too
            why = CA._aperture_cost_reason(CA.effective_state(st, "B2"))
            if why is not None:
                raise _Refused(str(why.parameter or "pattern"), why.text)
        runner = self.runner if self.block == "B3" else C.ChainRunner()
        out = runner.run(st, self.block, explicit=True, blocks=(self.block,), with_truth=False).blocks[self.block]
        if out.status != "EVALUATED":
            raise self._refusal_of(out, runner, st)
        return out

    def _refusal_of(self, out, runner, st) -> "_Refused":
        """The refusal the controller shows for a block the engine refuses: the engine's NAMED parameter (the root cause of an upstream refusal first)."""
        if out.status == "NOT_EVALUATED":
            for b in L.BLOCKS[:L.BLOCKS.index(self.block)]:
                e = runner.cache.get(b, st)
                if e is not None and getattr(e.result, "status", "") == "REFUSED":
                    r = next((r for r in e.result.reasons if r.status == "REFUSED"), None)
                    if r is not None:
                        return _Refused(str(r.parameter or b), f"upstream {b} is REFUSED: {r.text}")
        r = next((r for r in out.reasons if r.status in ("REFUSED", "NOT_EVALUATED")), None)
        if r is None:
            return _Refused(self.block, f"block {self.block} is {out.status}")
        return _Refused(str(r.parameter or self.block), r.text)

    def _compute(self, _canonical_state):
        return self._fresh_block()

    @_locked
    def _on_result(self, _result, _state):
        self._sync_display()

    # ---------------------------------------------------------------- what the plots are fed with
    def _results(self):
        """(results, pending): the {block: BlockOut} handed to the compute layer for the DISPLAYED configuration, and whether the block is awaiting its debounced automatic computation.
        A result of an obsolete configuration is passed on too (the compute layer flags it stale; it is never shown as current). B3: only a CURRENT record-length result (the scope-3
        plots are view evaluations; the compute layer gates refusals itself). B2: a result that lab_core calls current but the plot's own check finds inconsistent (G1) is recomputed."""
        st, B, c = self.state, self.block, self.controller
        e = c.cache.get(B, st)
        if e is None:
            self._g1_refusal = ""
        if e is not None and isinstance(e.result, C.BlockOut):
            bo = self._consistent(e)
            return (None if bo is None else {B: bo}), False
        if B == "B3":
            return None, False
        status = c.block_status(B)
        if status in ("STALE", "RUNNING", "ERROR"):
            e = c.cache.latest(B)
            if e is not None and isinstance(e.result, C.BlockOut):
                return {B: e.result}, False
        if status == "NOT_COMPUTED" and c.cost_class_fn(B, st) == "auto":
            return None, True
        return None, False

    def _consistent(self, entry):
        """The BlockOut of a cache entry that lab_core calls current. For B2 the compute layer's own check (`PlotData.stale`: scene, delay model, pattern wavelength, per-target factors)
        can say it belongs to another scene; then it is recomputed on a fresh runner and the entry is replaced (same hash, correct content)."""
        bo = entry.result
        if self.block != "B2":
            return bo
        st = self.state
        m = self._g1_memo
        if m is not None and m[0] is st and m[1] is bo:
            return m[2]
        out = bo
        self._g1_refusal = ""
        try:
            probe = CA.plot_data(CA.PLOT_IDS[self.scope_id][0], st, {"B2": bo}, None)
            if probe.stale:
                out = self._fresh_block()
                self.controller.cache.put("B2", st, out, cost_class=self.controller.cost_class_fn("B2", st), meta={"seconds": out.elapsed_s, "reason": "G1 recompute"})
                self.controller.log("recompute_inconsistent", "B2")
        except _Refused as exc:                           # the engine REFUSES the scene this configuration needs (e.g. a delay model B2 builds its scene with): the plots show the
            self._g1_refusal = f"{exc.parameter}: {exc}"   # reasons the compute layer gives when it evaluates the block itself; the status line names the parameter
            out = None
        self._g1_memo = (st, bo, out)
        return out

    def display_results(self):
        """{block: BlockOut} the plots are drawn from now (None when none exists yet)."""
        return self._results()[0]

    def block_status(self) -> str:
        return self.controller.block_status(self.block)

    # ---------------------------------------------------------------- rendering
    def visible_plot(self) -> str:
        return list(self.plots)[self.tabs.selected_index or 0]

    @_locked
    def _tab_changed(self, ch):
        self._sync_display()

    def select_plot(self, plot_id: str):
        """Select the tab of a plot (renders it when it is out of date)."""
        ids = list(self.plots)
        if plot_id not in ids:
            raise LabRefusal("plot_id", f"scope {self.block} has no plot {plot_id!r} (known: {ids})")
        self.tabs.selected_index = ids.index(plot_id)

    def render_all(self):
        """Render every plot now (ignores the lazy rendering of the hidden tabs)."""
        for pid in self.plots:
            self._ensure_plot(pid)

    @_locked
    def _sync_display(self):
        for pid in (list(self.plots) if not self.lazy else [self.visible_plot()]):
            self._ensure_plot(pid)

    def _overlay_for(self, pid: str, pd) -> object:
        """The watermark of a plot: None (current), 'STALE', 'RUNNING', or the refusal / not-computed text (those plots have no figure)."""
        if pd is None:
            return "NOT COMPUTED"
        if pd.status != "EVALUATED":
            return {"REFUSED": "REFUSED", "NOT_EVALUATED": "NOT EVALUATED", "NEEDS_RUN": "NOT COMPUTED"}[pd.status]
        if pd.stale or pd.state_hash != CA.plot_hash(pid, self.state):
            return "STALE"
        if self.block != "B3" and self.block_status() == "RUNNING":
            return "RUNNING"
        return None

    @_locked
    def _ensure_plot(self, pid: str, force: bool = False):
        pp = self.plots[pid]
        res, pending = self._results()
        ph = CA.plot_hash(pid, self.state)
        key = (id(res[self.block]) if res else None, pp.version, ph, pending, self.block_status() if self.block != "B3" else "")
        if not force and pp.shown_key == key:
            pp.set_overlay(self._overlay_for(pid, pp.pd))
            return
        if pending:
            pp.show(None, "NOT COMPUTED")
            pp.shown_key = key
            return
        try:
            pd = CA.plot_data(pid, self.state, res, pp.options)
        except LabRefusal as exc:                         # an invalid OPTION is validated before; anything else is a defect and is shown, never swallowed
            pp.errors.append(str(exc))
            self.errors.append((pid, str(exc)))
            pp.reasons.value = U.chip_html("ERROR", str(exc))
            return
        st = self.block_status()
        extra = ()
        if self.block != "B3" and st in ("REFUSED", "NOT_EVALUATED") and pd.status == "EVALUATED":
            pd = None                                     # obsolete data of a refused block: no figure (the plot takes the status of the block)
            extra = self.validation_reasons()
        ov = self._overlay_for(pid, pd)
        self._busy = True
        try:
            pp.show(pd, ov, extra)
        finally:
            self._busy = False
        pp.shown_key = key
        self._status_line()

    def _schedule_plot(self, pid: str):
        self.controller.debouncer.call(("view", self.block, pid), lambda pid=pid: self._refresh_plot(pid))

    @_locked
    def _refresh_plot(self, pid: str):
        if self.lazy and pid != self.visible_plot():
            self.plots[pid].shown_key = None             # redrawn when its tab is selected
            return
        self._ensure_plot(pid)                           # the key (block result, plot hash, options version, block status) says whether anything changed since the last draw

    def plot_data(self, plot_id: str) -> CA.PlotData:
        """The PlotData of a plot for the displayed configuration and the plot's current options (a fresh call of the compute layer: what the figure shows when it is up to date)."""
        return CA.plot_data(plot_id, self.state, self.display_results(), self.plots[plot_id].options)

    def set_option(self, plot_id: str, name: str, value):
        self.plots[plot_id].set_option(name, value)

    def options(self, plot_id: str) -> dict:
        return dict(self.plots[plot_id].options)

    def plot_status(self, plot_id: str) -> str:
        return self.plots[plot_id].status_name

    # ---------------------------------------------------------------- reaction to the controller / the store
    @_locked
    def _on_status(self):
        """Called by the controller at every status update of this block (each state change and each compute): cheap and synchronous. Flags the displayed figures STALE when their plot
        hash is no longer the hash of the displayed configuration (so nothing obsolete is current for even one callback), refreshes the status lines."""
        if self._busy:
            return
        try:                                              # this runs inside the controller's own state-change callback: it must never raise (an exception would abort the rest of it)
            self._flag_displayed()
            self._status_line()
            cat = "blocked" if self.block_status() in ("REFUSED", "NOT_EVALUATED", "ERROR", "NOT_COMPUTED") else "data"
            if cat != self._status_cat:                   # a block that became refused / blocked (or recovered): the plots show reasons (or data) instead
                self._status_cat = cat
                self._sync_display()
        except Exception as exc:                          # recorded and shown, never silent
            self.errors.append(("status", f"{type(exc).__name__}: {exc}"))
            self.change_html.value = U.chip_html("ERROR", f"{type(exc).__name__}: {exc}")

    @_locked
    def _flag_displayed(self):
        """STALE / RUNNING / current flags of the figures on screen (the hidden tabs of a lazy panel only record the flag: they are redrawn when selected)."""
        vis = self.visible_plot() if self.lazy else None
        for pid, pp in self.plots.items():
            if pp.pd is not None and pp.pd.status == "EVALUATED" and pp.view is not None and pp.view.spec is not None:
                pp.set_overlay(self._overlay_for(pid, pp.pd), render=(not self.lazy or pid == vis))

    @_locked
    def _on_store(self, ch):
        try:
            self._on_store_inner(ch)
        except Exception as exc:                          # a view failure must not hide the committed state change; it is recorded and shown
            self.errors.append(("store", f"{type(exc).__name__}: {exc}"))
            self.change_html.value = U.chip_html("ERROR", f"{type(exc).__name__}: {exc}")

    def _on_store_inner(self, ch):
        self._t_edit = time.perf_counter()
        self.errors.clear()                               # the error list describes the DISPLAYED configuration: a configuration that changed is not held to an earlier one's errors
        coupled = tuple(b for b in CA.GUARDED_BLOCKS if CA.coupling_key(b, ch.old) != CA.coupling_key(b, ch.new))
        if coupled:                                       # the controller's own change handler ran before this one and saw these blocks STALE (cache guard); schedule their automatic update
            self.controller._schedule_auto(coupled)
        paths, changed = ch.paths, ch.changed
        down = L.downstream_of(self.block)
        txt = "configuration replaced (reset, preset, experiment or scale)" if paths == ("state",) else "changed: " + ", ".join(paths[:4]) + (" ..." if len(paths) > 4 else "")
        mine = [b for b in changed if b in down]
        self.last_change = dict(paths=tuple(paths), changed=tuple(changed), mode=ch.new.mode)
        self.change_html.value = (f'<div style="font-size:88%;color:#333">{_esc(txt)} &rarr; blocks made obsolete ({_esc(ch.new.mode)}): <b>{_esc(", ".join(changed) or "none (display only)")}</b>; '
                                  f'at or after this scope: <b>{_esc(", ".join(mine) or "none")}</b></div>')
        old_ids = tuple(t.id for t in ch.old.targets.targets)
        new_ids = tuple(t.id for t in ch.new.targets.targets)
        renamed = tuple(t.name for t in ch.old.targets.targets) != tuple(t.name for t in ch.new.targets.targets)   # I1-RV-01: a rename changes only the group headings
        if (ch.old.scale != ch.new.scale or old_ids != new_ids or renamed
                or CA.control_paths(self.scope_id, ch.old) != CA.control_paths(self.scope_id, ch.new)):
            # C2a: also when the control list itself changes (scope 3: the target angles appear while a transmit pattern is on). I1: only what changed is rebuilt (`_reconcile_controls`):
            # scope 1 has no target control (nothing happens on an 'Add target'); scopes 2 / 3 remove the group of a removed target now and build the group of a new one in a
            # deferred call (after scope 4's editor, so its rows are shared, not duplicated)
            if self._reconcile_controls(build_new=False) == "pending":
                self.controller.debouncer.call(("view", self.block, "targets"), self._deferred_targets)
        self._sync_visibility()
        if self.block == "B3":
            self._refresh_linked()
        self._sync_orphans()
        self._flag_displayed()
        for pid in self.plots:
            self._schedule_plot(pid)
        self.info_flag.value = U.chip_html("STALE", "the tables below belong to the previous configuration; they update after the debounce")
        self.controller.debouncer.call(("view", self.block, "info"), self.refresh_info)

    @_locked
    def _sync_orphans(self):
        """A control another panel re-created for the same field (the target rows of scope 4) replaces this panel's row in the controller's registry: the old widget is then no longer
        refreshed by the controller. It is kept in step here (it still writes to the state through its own callbacks) through the controller's own refresh path
        (`_refresh_control` -> `_set_widget`: auto box, value AND a slider rail widened to a legal value outside it, activity and chip), the same call `lab_app.sync_shared_controls`
        makes in the shell (review C2a-REV-02: a bare `widget.value =` let the slider clamp a legal value silently, e.g. it showed 10 m while the state held 15 m)."""
        c = self.controller
        for p, row in self.rows.items():
            if c.rows.get(p) is row:
                continue
            try:
                L.get_field(self.state, p)
            except LabRefusal:
                continue
            c._refresh_control(row)

    def validation_reasons(self) -> tuple:
        """`lab_chain.Reason` rows with the NAMED parameters of the validation of this block: its own REFUSED / NOT_EVALUATED findings, or, when an upstream block blocks it, the
        findings of that block (the root cause first)."""
        rep = self.controller.report
        bs = rep.blocks[self.block]
        src, pre = (rep.blocks[bs.blocked_by], f"upstream {bs.blocked_by}: ") if bs.blocked_by else (bs, "")
        return tuple(C.Reason(f.status, f.parameter, pre + f"{f.id}: {f.summary}", f.source) for f in src.findings if f.status in ("REFUSED", "NOT_EVALUATED") and not f.informational)

    def status_reason(self) -> str:
        """The reason of the block status of the controller (empty for CURRENT / STALE)."""
        c, B = self.controller, self.block
        st = c.block_status(B)
        bs = c.report.blocks[B]
        if st in ("REFUSED", "NOT_EVALUATED"):
            if B in c.refused_runtime and bs.runnable:
                return c.refused_runtime[B]
            rows = self.validation_reasons()
            if rows:
                r = rows[0]
                return L.reason_text(r.parameter, r.text)
            return f"upstream {bs.blocked_by} is REFUSED" if bs.blocked_by else ""
        if st == "ERROR":
            return c.errors.get(B, "")
        if st == "NOT_COMPUTED":
            cls, est = c.block_cost(B)
            return f"no result yet; cost class {cls} (~{est:.2f} s, EMPIRICAL)" + (": press Run in the block bar" if cls == "run" else "")
        return ""

    @_locked
    def _status_line(self):
        c, B = self.controller, self.block
        st = c.block_status(B)
        why = self.status_reason() if st != "NOT_COMPUTED" else ""
        cls, est = c.block_cost(B)
        hint = ""
        if cls == "run" and st in ("NOT_COMPUTED", "STALE"):
            hint = f' <span style="font-size:88%">cost class <b>run</b> (~{est:.2f} s of COMPUTE, EMPIRICAL): press <b>Run</b> in the block bar; nothing is recomputed automatically.</span>'
        if self.last_update_s is not None:
            hint += (f' <span style="font-size:88%;color:#555">last edit to up-to-date tables: {self.last_update_s:.2f} s (MEASURED: debounce + compute + drawing; the cost estimate of the block bar '
                     'is compute only)</span>')
        label = "record-length block B3 (what the later scopes consume): " if B == "B3" else ""
        self.status_text = f"{st}: {why}" if why else st
        extra = ""
        if self._g1_refusal and st in _DATA_STATUSES:     # lab_core's graph calls the block current but the engine refuses the scene it needs: say so (A1a_compute finding G1)
            extra = " " + U.chip_html("REFUSED", self._g1_refusal + " (the plots below are REFUSED; lab_core's dependency graph does not list this coupling)")
        self.status_html.value = f'<div>{label}{U.chip_html(st, why)}{hint}{extra}</div>'
        if self.plot_status_html is not None:
            names = {pid: pp.status_name for pid, pp in self.plots.items() if pp.pd is not None}
            worst = ("REFUSED" if "REFUSED" in names.values() else "NOT_EVALUATED" if "NOT_EVALUATED" in names.values() else "STALE" if "STALE" in names.values() else
                     "CURRENT" if names else "NOT_COMPUTED")
            self.plot_status_html.value = ('<div>plots of this scope (view evaluation on their own short grid, cost class auto; no Run needed): '
                                           + U.chip_html(worst, ", ".join(f"{TAB_TITLES[p]}: {s}" for p, s in names.items())) + "</div>")

    # ---------------------------------------------------------------- derived quantities, validity, representation banner
    @_locked
    def refresh_info(self):
        st = self.state
        res = self.display_results()
        key = (st, self.block_status(), res[self.block] if res else None)
        m = self._info_key
        if m is not None and m[0] is key[0] and m[1] == key[1] and m[2] is key[2]:
            if not any("[STALE" in d.note for d in self.derived_shown.values()):
                self.info_flag.value = ""
            self._stamp_update()
            return
        self._info_key = key
        try:
            self.derived_shown = dict(CA.derived_quantities(self.scope_id, st, res))
            self.derived_widget.value = derived_table_html(self.scope_id, self.derived_shown)
        except Exception as exc:                          # recorded and displayed, never silent
            self.errors.append(("derived", f"{type(exc).__name__}: {exc}"))
            self.derived_shown = {}
            self.derived_widget.value = U.chip_html("ERROR", f"derived quantities: {type(exc).__name__}: {exc}")
        try:
            self.validity_shown = T.evaluate_validity(self.scope_id, st)
            worst, sentence = validity_summary(self.validity_shown)
            self.validity_chip.value = f'<div style="margin:2px 0">{U.chip_html(worst, "worst status of the conditions")} {_esc(sentence)}</div>'
            self.validity_widget.value = T.validity_html(self.validity_shown)
        except Exception as exc:
            self.errors.append(("validity", f"{type(exc).__name__}: {exc}"))
            self.validity_shown = ()
            self.validity_widget.value = U.chip_html("ERROR", f"validity conditions: {type(exc).__name__}: {exc}")
        if self.banner is not None:
            self.banner.value = self.banner_html()
        stale_note = any("[STALE" in d.note for d in self.derived_shown.values())
        self.info_flag.value = U.chip_html("STALE", "derived from a result of another configuration") if stale_note else ""
        self._stamp_update()

    def _stamp_update(self):
        """The edit this panel last saw has reached its last display (the tables): record the MEASURED wall time (debounce + compute + drawing) and show it in the status line, next to the
        compute-only estimate of the block bar."""
        if self._t_edit is None:
            return
        self.last_update_s = time.perf_counter() - self._t_edit
        self._t_edit = None
        try:
            self._status_line()
        except Exception as exc:                          # recorded, never silent
            self.errors.append(("status", f"{type(exc).__name__}: {exc}"))

    def banner_html(self) -> str:
        """Scope 1: which representation of the generator the plots show (RF versus the equivalent baseband / complex envelope), from the derived `representation` and
        `reference_carrier` of the compute layer."""
        d = self.derived_shown
        g = self.state.generator
        rep = g.spectrum_representation                  # the widget's own field (known even while the block is refused)
        fc = d["reference_carrier"].value if ("reference_carrier" in d and d["reference_carrier"].value is not None) else g.spectrum_f_c_hz
        if rep == "rf":
            txt = ("<b>RF representation.</b> The real signal x(t) with its true carrier; the spectrum axis is the absolute frequency. Needs a sampling rate above twice the highest "
                   "frequency (otherwise REFUSED, parameter fs_hz).")
        elif rep in ("envelope", "baseband"):
            fct = f" about the reference carrier f_c = {U.eng_format(fc, 'Hz')}" if isinstance(fc, (int, float)) else ""
            kind = "equivalent baseband (complex envelope)"
            txt = (f"<b>{kind.capitalize()}{fct}.</b> The plots show the complex envelope z(t) of x(t) = Re&#123;z(t) exp(j 2&pi; f_c t)&#125;: the carrier is NOT in the data and the "
                   "frequency axis is the offset f &minus; f_c. Select <i>rf</i> in the view window to see the real RF signal (needs the sampling rate of an RF signal).")
        else:
            txt = "The representation is not available for this configuration (see the derived table)."
        out = f'<div class="lab-banner" style="border-left:4px solid #0b4f8a;padding:4px 8px;margin:4px 0;font-size:90%">{txt}</div>'
        snap = self.snapshot_html()
        if snap:
            out += f'<div class="lab-banner-snapshot" style="border-left:4px solid #b36b00;padding:4px 8px;margin:4px 0;font-size:90%;background:#fff6e5;color:#222">{snap}</div>'
        return out

    def snapshot_html(self) -> str:
        """'' when the view window holds a whole repetition (or the waveform does not repeat); otherwise the SNAPSHOT warning: the window is a fraction of one repetition, so the spectrum is
        the single line of the instantaneous frequency (not the band) and the signal plot a snapshot; says whether `Fit the view window` can give a whole repetition (display arithmetic on
        the compute layer's derived quantities and `suggest_view`)."""
        d = self.derived_shown
        vc, tr = d.get("view_cover"), d.get("t_rep")
        if vc is None or tr is None or not isinstance(vc.value, (int, float)) or not isinstance(tr.value, (int, float)) or not vc.value < 1.0:
            return ""
        g = self.state.generator
        t_obs = vc.value * tr.value
        try:
            sug = CA.suggest_view(self.state)
        except Exception as exc:                          # recorded, the warning itself is still shown
            self.errors.append(("snapshot", f"{type(exc).__name__}: {exc}"))
            sug = {}
        fs_s, n_s = sug.get("generator.spectrum_fs_hz"), sug.get("generator.spectrum_n_samples")
        whole = bool(fs_s and n_s and n_s / fs_s >= tr.value * (1.0 - 1e-9))
        same = bool(fs_s == g.spectrum_fs_hz and n_s == g.spectrum_n_samples)
        if whole and not same:
            what = "Press <b>Fit the view window to the scene</b> for a view of whole repetitions."
        elif whole:
            what = "The view window is already the fitted one."
        else:
            what = (f"A whole repetition of this scene cannot be shown: at the sampling rate it needs {tr.value * fs_s:.3g} samples, more than the engine's limit. This view is a snapshot "
                    "whatever the setting; the scaled educational scene has the same sweep at kilohertz rates and shows the whole band.") if fs_s else ""
        return (f"<b>SNAPSHOT.</b> The window is {vc.value:.3g} of one repetition (T_obs = {U.eng_format(t_obs, 's')}, T_rep = {U.eng_format(tr.value, 's')}): the spectrum is the short-time "
                "spectrum of the instant (one line at the instantaneous frequency, NOT the band of the sweep) and the signal plot shows a few cycles of it. " + what)

    def derived(self) -> dict:
        """The derived quantities currently shown {name: lab_chain.Derived}."""
        return dict(self.derived_shown)

    def validity(self) -> tuple:
        """The validity conditions currently shown (tuple of lab_text_a.ConditionResult)."""
        return tuple(self.validity_shown)

    def run(self):
        """The explicit Run of this scope (the stale blocks registered upstream are computed first, in order)."""
        return self.controller.run(self.block)


# ====================================================================================================== construction helpers
def shared_runner(controller, runner=None):
    """The ChainRunner shared by the scope panels of a controller (created once and kept as `controller.chain_runner`)."""
    if runner is not None:
        controller.chain_runner = runner
        return runner
    r = getattr(controller, "chain_runner", None)
    if r is None:
        r = C.ChainRunner()
        controller.chain_runner = r
    return r


def make_scope_panel(block: str, controller, runner=None, **kw) -> ScopePanel:
    """The panel of one scope ('B1' signal generation / VCO, 'B2' transmission, 'B3' propagation)."""
    return ScopePanel(controller, block, runner=shared_runner(controller, runner), **kw)


def make_panels(controller, runner=None, blocks=BLOCKS_A, **kw) -> dict:
    """{block: ScopePanel} of scopes 1-3 on one controller and one chain runner."""
    r = shared_runner(controller, runner)
    return {b: ScopePanel(controller, b, runner=r, **kw) for b in blocks}


def scopes_tab(panels: dict):
    """A Tab of the scope panels (one tab per scope, titles from SCOPE_TITLES)."""
    _need()
    t = W.Tab(children=[p.widget for p in panels.values()])
    for i, b in enumerate(panels):
        t.set_title(i, SCOPE_TAB_TITLES[b])
    return U.tag(t, "view:scopes-1-3")


__all__ = ["LABEL", "VIEW_VERSION", "BLOCKS_A", "SCOPE_OF_BLOCK", "SCOPE_TITLES", "TAB_TITLES", "CONTROL_GROUPS", "ESSENTIAL_CONTROLS", "ESSENTIAL_TITLES", "essential_capacity", "ScopePanel", "PlotPanel", "OptionRow", "make_scope_panel", "make_panels",
           "scopes_tab", "shared_runner", "format_value", "derived_chip", "derived_rows", "derived_table_html", "table_values", "validity_summary", "control_tooltip"]

