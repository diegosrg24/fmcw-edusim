"""Phase A / A1b_view - the VIEW layer of scopes 4-6 of the FMCW EduSim laboratory (fmcwsim/lab_view_b.py). SYNTHETIC.

NO scientific computation lives here. One `ScopePanel` per scope (B4 targets, B5 reception, B6 mixer and I/Q) is built on the SHARED `lab_ui.LabController` (the shared LabStore -> LabState and
ResultCache) and the SHARED `lab_chain.ChainRunner`:

* the controls are the `lab_compute_b.controls(...)` ControlSpecs built by `lab_ui.LabController.make_control` (widget -> LabState field -> fmcwsim parameter; units, bounds, tooltip, the blocks a
  change invalidates); the target list is edited with the compute layer's editor semantics (`lab_compute_b.add_target / remove_target / edit_target / load_reference_scene`);
* the block compute registered with the controller calls `ChainRunner.run`; the render callbacks call `lab_compute_b.plot_data` and hand the result to `lab_ui.FigureView` (zoom, pan, cursor
  readout of every visible trace, STALE / REFUSED watermark, trace registration for the global oscilloscope);
* a callback (1) reads a widget into the shared state (`LabStore.set`), (2) calls the compute layer, (3) renders. Display options of one plot (`lab_compute_b.OPTION_SPECS`) are validated by
  `check_options`: an invalid value is a named LabRefusal, never clamped;
* an obsolete result is never shown as current: the figures carry the STALE watermark (block hash of the result != hash of the displayed configuration), a REFUSED / NOT_EVALUATED / NOT_COMPUTED
  block shows its named reasons instead of a figure; `s4.geometry` reads the lab state only and follows every edit;
* the derived-quantity table, the validity predicates of the displayed configuration and (scope 6) the physically-modelled-versus-baseband-equivalent table are display copies of
  `lab_compute_b.derived_quantities`, `lab_text_b.evaluate_validity` and `lab_compute_b.physical_vs_equivalent`.

ipywidgets API: only classes of the 7.7 / 8.x subset (Accordion, Button, Checkbox, Dropdown, FloatText, HBox, HTML, HTMLMath, IntText, Tab, VBox through `lab_ui` / this module); real Colab and
the Colab-provided ipywidgets 7.7.1 are NOT TESTED here (PENDING). Notes: build_lab/A1b_view/IMPLEMENTATION_NOTES.md.
"""
from __future__ import annotations

import dataclasses
import hashlib
import html
import io
import re
from types import MappingProxyType

import numpy as np

from . import lab_chain as C
from . import lab_compute_b as CB
from . import lab_core as L
from . import lab_text_b as TB
from . import lab_ui as U
from .lab_core import LabRefusal

W = U.W

LABEL = "SYNTHETIC"
VIEW_VERSION = "lab-view-b/1"
BLOCKS_B = ("B4", "B5", "B6")
SCOPE_TITLES = MappingProxyType({"B4": "4 Targets", "B5": "5 Reception (RX)", "B6": "6 Mixer and I/Q"})
TAB_TITLES = MappingProxyType({
    "s4.geometry": "Geometry", "s4.signals": "Incident / echo", "s4.inst_freq": "Inst. frequencies", "s4.spectra": "Spectra", "s4.position": "Position",
    "s4.velocity_doppler": "Velocity / Doppler", "s5.echoes_sum": "Echoes and sum", "s5.before_after": "Before / after RX", "s5.spectra": "Spectra",
    "s6.rf_lo": "RF and LO", "s6.mixer_out": "Mixer output", "s6.spectra": "Spectra", "s6.iq_traces": "I and Q", "s6.iq_overlay": "|z| and phase", "s6.iq_plane": "I/Q plane"})
CONTROL_GROUPS = MappingProxyType({                 # B2a: the C1 (polarization states, RX boresight) and C2b (leakage, feedthrough) controls have named groups (no generic 'Other')
    "B5": (("Antenna (gain law and reference frequency)", ("rx.gain_dbi", "rx.f_ref_hz", "rx.law", "rx.aperture_size_m")),
           ("Receive chain (LNA, cable, phase stage)", ("rx.lna_gain_db", "rx.cable_loss_db", "rx.phase_stage_rad")),
           ("Matching and reference impedance", ("rx.matching_r_out_ohm", "rx.reference_impedance_ohm")),
           ("Receive antenna pattern and boresight (the boresight acts only with a pattern)", ("rx.pattern", "rx.pattern_width_m", "rx.pattern_height_m", "rx.pattern_diameter_m",
                                                                                              "rx.boresight_azimuth_deg", "rx.boresight_elevation_deg")),
           ("Polarization (the scalar factor OR the polarization states: they replace each other, never both)", ("rx.polarization_model", "rx.pol_factor", "rx.pol_tx_state",
                                                                                                                 "rx.pol_tx_angle_deg", "rx.pol_rx_state", "rx.pol_rx_angle_deg")),
           ("Noise (budget and seeded realization)", ("rx.noise_enabled", "rx.noise_bandwidth_hz", "rx.antenna_temperature_k", "rx.lna_noise_figure_db", "mixer.noise_seed"))),
    "B6": (("Architecture and conversion", ("mixer.architecture", "mixer.model", "mixer.k_m_per_v", "mixer.lo_amplitude_v", "mixer.conversion_gain_db", "mixer.sum_to_difference_ratio",
                                            "mixer.if_impedance_ohm", "mixer.output")),
           ("Local oscillator and delays", ("mixer.lo_phase_rad", "mixer.rx_delay_s", "mixer.lo_delay_s")),
           ("I/Q impairments", ("mixer.iq_gain_error", "mixer.iq_phase_error_rad", "mixer.iq_dc_offset_i_v", "mixer.iq_dc_offset_q_v")),
           ("Leakage path (TX-RX coupling or LO self-mixing: a delayed copy at the mixer RF port)", ("mixer.leakage_enabled", "mixer.leak_mechanism", "mixer.leak_amplitude_v",
                                                                                                    "mixer.leak_phase_rad", "mixer.leak_delay_s", "mixer.leak_lo_port")),
           ("Port feedthrough (LO or RF reaching the mixer output directly)", ("mixer.feedthrough_enabled", "mixer.feed_source", "mixer.feed_voltage_ratio", "mixer.feed_phase_rad")),
           ("Noise", ("mixer.noise_mode", "mixer.noise_seed", "mixer.noise_additive_density_v2_hz", "mixer.noise_additive_band_hz", "mixer.noise_stage4_budget")))})
# B2a (campaign C, researcher P2): scope 4's essential group is the TARGET EDITOR itself; its limit applies PER TARGET ROW (the fields of one row shown at once, `essential_capacity`).
# velocity_mps is the parameter of the 'constant_velocity' motion: it is shown only while the oscillation fields are inactive (exclusive `when`), so a row never shows more than 8.
TARGET_ESSENTIAL_FIELDS = ("enabled", "name", "motion", "range_m", "velocity_mps", "osc_amplitude_m", "osc_frequency_hz", "osc_phase_rad", "rcs_m2")
TARGET_ADVANCED_FIELDS = ("reflection_mag", "reflection_phase_rad", "azimuth_deg", "elevation_deg")
ESSENTIAL_CONTROLS = MappingProxyType({      # the controls a scope shows OPEN (at most lab_ui.ESSENTIAL_MAX at once); every other control is under the ONE collapsed 'Advanced parameters'
    "B4": TARGET_ESSENTIAL_FIELDS,           # field names of ONE target row (scope 4 shows one row per target)
    "B5": ("rx.gain_dbi", "rx.lna_gain_db", "rx.cable_loss_db", "rx.noise_enabled", "rx.antenna_temperature_k", "rx.lna_noise_figure_db", "rx.noise_bandwidth_hz", "mixer.noise_seed"),
    "B6": ("mixer.architecture", "mixer.model", "mixer.k_m_per_v", "mixer.lo_amplitude_v", "mixer.conversion_gain_db", "mixer.output", "mixer.iq_gain_error", "mixer.iq_phase_error_rad")})
ESSENTIAL_TITLES = MappingProxyType({
    "B4": ("Essential parameters: the targets (add, remove, enable; per target the motion, mean range, oscillation amplitude / frequency / phase or velocity, RCS). The 0.2 Hz reference "
           "scene is the researcher's oscillation case; the reflection factor and the target direction are under 'Advanced parameters'"),
    "B5": "Essential parameters (antenna gain, LNA, cable, noise budget, seed; pattern, boresight, polarization and matching are under 'Advanced parameters')",
    "B6": "Essential parameters (the others are under 'Advanced parameters')"})
# B2a-REV-02 (wording only; the activity rule is the registry's, DECISIONS_PENDING row 8): scope 5's display 's5.before_after' with noise = 'realization' draws with mixer.noise_seed
# even while the mixer noise is off (lab_compute_b: the plot option noise_seed, None -> the lab field), so the hidden seed of scope 5 is NOT without effect there.
B5_SEED_NOTE = ("scope 5's display 'noise = realization' still draws with this seed (the value used is recorded in that plot's provenance); set the plot option 'noise_seed' to use "
                "another one")


def essential_capacity(block: str) -> int:
    """The largest number of essential controls of `block` (scopes 4-6) that can be ACTIVE at once, enumerated over every value of the fields their `when` conditions read (the
    choices of a choice field, True / False of a boolean; lab_core's registry). Scope 4: the fields of ONE target row (lab_core.TargetSpec). Closed form, no widget."""
    if block not in ESSENTIAL_CONTROLS:
        raise LabRefusal("block", f"scopes {tuple(ESSENTIAL_CONTROLS)} only, got {block!r}")
    conds, domains = {}, {}
    if block == "B4":
        specs = L.TargetSpec.specs()
        for f in ESSENTIAL_CONTROLS[block]:
            conds[f] = tuple((a, tuple(v)) for a, v in specs[f]["when"])
            for a, _v in conds[f]:
                domains[a] = tuple(specs[a]["choices"]) if specs[a]["choices"] else (True, False)
    else:
        reg = L.field_registry()
        for p in ESSENTIAL_CONTROLS[block]:
            obj = p.rsplit(".", 1)[0]
            conds[p] = tuple((f"{obj}.{a}", tuple(v)) for a, v in reg[p].when)
            for key, _v in conds[p]:
                info = reg[key]
                domains[key] = tuple(info.choices) if info.choices else (True, False)
    combos = [{}]
    for k in sorted(domains):                                # every combination of the values (a cartesian product, written out: this module imports no iteration helper)
        combos = [dict(c, **{k: v}) for c in combos for v in domains[k]]
    return max(sum(1 for p in conds if all(val[k] in vs for k, vs in conds[p])) for val in combos)
UNITS = MappingProxyType({"debounce_s": "s", "x": "SI base unit of the trace (labels carry the engineering prefix)", "options": "display options of one plot (never reach the engine)"})
KINDS = MappingProxyType({"widget_state": "parameter (mirrors a LabState field)", "option": "display option of one plot (validated by lab_compute_b.check_options)",
                          "table": "display copy of a compute-layer result", "png": "representation (no data of its own)"})
CONVENTIONS = MappingProxyType({
    "signs": U.CONVENTIONS["signs"], "oscillation": U.CONVENTIONS["oscillation"],
    "stale": "a figure shows data only if the block hash of its result is the hash of the displayed configuration; otherwise it carries the STALE watermark; a refused / not computed block "
             "shows its named reasons and no figure",
    "geometry": "s4.geometry reads the lab state only and is current after every edit; the physics of the laboratory is radial (the azimuth enters only the antenna pattern factor)",
    "options": "display options of a plot are validated (LabRefusal 'options.<name>'), never clamped; they do not enter the LabState or the block hashes",
    "widgets": "ipywidgets >= 7.7 API subset; real Colab / ipywidgets 7.7.1 are NOT TESTED here (PENDING)"})
VALIDITY_NOTE = ("SYNTHETIC. This module draws and routes; every number it shows is a copy of the compute layer (lab_compute_b / lab_text_b / fmcwsim). Validity predicates are CONDITIONS, never "
                 "certificates; laboratory values are EXAMPLES or UNKNOWN. Real Colab and ipywidgets 7.7.1 are NOT TESTED (PENDING).")

_CHIP_FOR_PLOT = MappingProxyType({"EVALUATED": ("CURRENT", "evaluated for this configuration"), "STALE": ("STALE", "obsolete configuration"),
                                   "NEEDS_RUN": ("NOT_COMPUTED", "needs the Run button"), "NOT_COMPUTED": ("NOT_COMPUTED", "no result yet"),
                                   "NOT_EVALUATED": ("NOT_EVALUATED", ""), "NOT_REQUESTED": ("NOT_COMPUTED", "not requested"), "REFUSED": ("REFUSED", "")})
_DATA_STATUSES = ("CURRENT", "STALE", "RUNNING")
AUTO_TARGET = ""                              # the dropdown value that stands for the option value None ('the first enabled target' / 'no reference scene selected')
AUTO_TARGET_LABEL = "(first enabled)"
REF_NONE_LABEL = "(select a reference scene)"
# display options that act only while another option has a given value: {plot id: {option: (parent option, active parent values, why it is inactive)}}
INERT_RULES = MappingProxyType({
    "s5.before_after": {n: ("noise", ("realization",), "it shapes the seeded noise draw: choose noise = realization") for n in ("noise_fs_hz", "noise_n_samples", "noise_seed")},
    "s5.spectra": {n: ("noise", ("realization",), "it shapes the seeded noise draw: choose noise = realization") for n in ("noise_fs_hz", "noise_n_samples", "noise_seed")},
    "s6.rf_lo": {n: ("signal_view", ("rf_waveform",), "it sets the RF-rate window: choose signal_view = rf_waveform") for n in ("window_fs_hz", "window_n_samples", "window_t0_s")},
    "s6.spectra": {n: ("inputs", (True,), "it sets the window of the mixer-input spectra: tick inputs") for n in ("window_fs_hz", "window_n_samples")},
})


# ====================================================================================================== the declared cost of ONE EDIT (compute AND drawing)
# `lab_core.cost_estimate_s` declares the COMPUTE time of a block only. An edit also repaints the visible figure twice (the STALE watermark while it is computed, then the new data), and the widget
# callback itself blocks the kernel for the first repaint before the quiet window starts. The constants below are EMPIRICAL UPPER BOUNDS measured on this machine
# (build_lab/A1b_view/scripts/profile_edit.py, in-process; the widget callback measured 0.13 - 0.33 s and the whole edit 0.55 - 1.2 s); they change with the machine, so they are bounds with a margin of 1.5 - 3.
RENDER_S_PER_REPAINT = 0.30            # EMPIRICAL upper bound of ONE PNG repaint of a figure of scopes 4-6 at the panel size (matplotlib Agg, 880 px): measured 0.09 - 0.13 s
CALLBACK_OVERHEAD_S = 0.20             # EMPIRICAL upper bound of the work of the widget callback other than the repaint (store.set, status hooks, derived tables): measured 0.03 - 0.12 s
COMPUTE_MARGIN = 2.0                   # EMPIRICAL: the chain recompute measured 1.0 - 1.2 x the lab_core estimate of its deepest block (that estimate is cumulative along the chain)
REPAINTS_PER_EDIT = 2                  # deterministic (tested): the STALE watermark while the edit is computed + the new data, of the VISIBLE figure only (a hidden scope / tab is not repainted)


@dataclasses.dataclass(frozen=True)
class InteractionCost:
    """The declared cost of ONE edit made in scope `block` for the configuration shown (seconds; EMPIRICAL upper bounds, this machine; kernel time only: the transport of the frontend and the
    browser are not included). cost_class 'auto': the edit is recomputed after the quiet window; 'run': the compute waits for the Run button, `idle_s` is then the time from the press of Run
    to the new figure. `callback_s` is how long the widget callback blocks the kernel (it paints the STALE watermark before anything else happens)."""
    block: str
    cost_class: str
    debounce_s: float
    compute_s: float
    callback_s: float
    repaints: int
    render_s: float
    idle_s: float
    recomputed: tuple
    label: str = "SYNTHETIC"
    kind: str = "declared_estimate (EMPIRICAL)"

    def text(self) -> str:
        if self.cost_class == "auto":
            return (f"an edit here: the widget callback blocks ~{self.callback_s:.1f} s; the figure is up to date in ~{self.idle_s:.1f} s "
                    f"(quiet window {self.debounce_s:.2f} s + compute ~{self.compute_s:.1f} s of {', '.join(self.recomputed)} + {self.repaints} repaints of the visible figure ~{self.render_s:.2f} s each; "
                    f"EMPIRICAL upper bound, kernel only; this is the time of the blocks named, not of the whole chain: an edit also updates every later scope that is open, and measured on a "
                    f"loaded machine an edit of scopes 1-6 took about 4-5 s until all nine figures were current, the callback itself about 1 s)")
        return (f"an edit here: the widget callback blocks ~{self.callback_s:.1f} s; nothing is recomputed until Run; Run takes ~{self.idle_s:.1f} s "
                f"(compute ~{self.compute_s:.1f} s + ~{self.render_s:.2f} s drawing; EMPIRICAL upper bound, kernel only)")


def interaction_cost(controller, block: str, state=None) -> InteractionCost:
    """The declared cost of one edit in scope `block` (see `InteractionCost`). The compute part is `lab_core.cost_estimate_s` of the DEEPEST block of scopes 4-6 that the edit recomputes
    automatically (contiguous 'auto' blocks from `block` on: the estimate is cumulative along the chain, so it already includes the upstream blocks) times COMPUTE_MARGIN; scopes 7-9 declare their
    own cost. The class and the estimate are the controller's (`cost_class_fn`, `cost_estimate_fn`)."""
    if block not in BLOCKS_B:
        raise LabRefusal("block", f"{block!r} is not a block of scopes 4-6 {BLOCKS_B}")
    st = controller.state if state is None else state
    cls = controller.cost_class_fn(block, st)
    cb = CALLBACK_OVERHEAD_S + RENDER_S_PER_REPAINT
    if cls == "auto":
        done = [block]
        for b in BLOCKS_B[BLOCKS_B.index(block) + 1:]:
            if controller.cost_class_fn(b, st) != "auto":
                break
            done.append(b)
        comp = COMPUTE_MARGIN * float(controller.cost_estimate_fn(done[-1], st))
        deb = float(controller.debouncer.delay_s)
        return InteractionCost(block, "auto", deb, comp, cb, REPAINTS_PER_EDIT, RENDER_S_PER_REPAINT, cb + deb + comp + RENDER_S_PER_REPAINT, tuple(done))
    comp = COMPUTE_MARGIN * float(controller.cost_estimate_fn(block, st))
    return InteractionCost(block, "run", 0.0, comp, cb, REPAINTS_PER_EDIT, RENDER_S_PER_REPAINT, comp + RENDER_S_PER_REPAINT, (block,))


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _need():
    if W is None:
        raise LabRefusal("ipywidgets", "ipywidgets is not installed: the widget layer is unavailable (pip install 'ipywidgets>=7.7')")


def _blank(view) -> bytes:
    """The image of a figure that holds no data: lab_ui's placeholder (a grey 'no data yet' PNG) when it has one."""
    ph = getattr(U, "placeholder_png", None)
    return ph(view.size_px) if ph is not None else b""


def _plain(htmltext: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", htmltext or "")).strip()


# ====================================================================================================== formatting of derived quantities (display arithmetic only)
def format_value(value, unit: str = "") -> str:
    """Text of a derived value: numbers through `lab_ui.eng_format` (engineering prefix), booleans / strings / tuples as text. The unit '1 (power)' style suffixes keep their words."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (list, tuple)):
        return ", ".join(format_value(v, unit) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) else str(v) for v in value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        u = unit
        if u.startswith("1"):
            u = u[1:].strip()
            txt = U.eng_format(float(value), "")
            return f"{txt} {u}".strip()
        return U.eng_format(float(value), u)
    return str(value)


def derived_chip(status: str) -> str:
    """The status chip of a derived quantity (EVALUATED / MODEL / DERIVED_CONDITIONAL / NOT_EVALUATED / REFUSED): the lab_ui chip colours, the project vocabulary text."""
    key = {"EVALUATED": "SUPPORTED"}.get(status, status)
    bg, fg = U.STATUS_STYLE.get(key, U.STATUS_STYLE["INFO"])
    return (f'<span class="lab-chip lab-chip-{_esc(status)}" title="{_esc(U.STATUS_MEANING.get(key, ""))}" style="background:{bg};color:{fg};border-radius:4px;padding:1px 6px;'
            f'font-size:90%;font-family:sans-serif;white-space:nowrap">{_esc(status.replace("_", " "))}</span>')


def derived_rows(derived) -> list:
    """[(name, value text, status, note, unit, kind)] of a {name: lab_chain.Derived} mapping (the rows of the table, in the order of the compute layer)."""
    rows = []
    for name, d in derived.items():
        rows.append((name, format_value(d.value, d.unit), d.status, d.note, d.unit, d.kind))
    return rows


def derived_table_html(derived, *, empty: str = "no derived quantity") -> str:
    """The HTML table of derived quantities with their status chips (values are copies of the compute layer)."""
    rows = derived_rows(derived)
    if not rows:
        return f"<i>{_esc(empty)}</i>"
    body = "".join(f'<tr class="lab-derived-row" data-name="{_esc(n)}"><td style="padding:1px 8px"><code>{_esc(n)}</code></td><td style="padding:1px 8px"><b>{_esc(v)}</b></td>'
                   f'<td style="padding:1px 8px">{derived_chip(s)}</td><td style="padding:1px 8px;font-size:85%;color:#555">{_esc(note)}</td></tr>' for n, v, s, note, _u, _k in rows)
    return ('<table class="lab-derived" style="border-collapse:collapse;font-size:90%"><tr><th align="left">quantity</th><th align="left">value</th><th align="left">status</th>'
            f'<th align="left">note</th></tr>{body}</table>')


# ====================================================================================================== presentation of a ControlSpec (units and widget kind only)
_UNIT_PIN = MappingProxyType({"range_m": "m", "osc_frequency_hz": "Hz", "velocity_mps": "m/s", "iq_dc_offset_i_v": "V", "iq_dc_offset_q_v": "V"})        # the slider hints of lab_compute_b are in these units whatever the default's magnitude


LABEL_CHAR_PX = 7.2                # width of one character of the 13 px control font
LABEL_PX_MAX = 260


def present_spec(spec: U.ControlSpec) -> U.ControlSpec:
    """The ControlSpec of the compute layer made ready for the widget: a spec that carries a slider hint becomes a slider (`widget='slider'`), and the quantities whose slider
    range is written in a base unit are pinned to it (the engineering prefix of the default value would otherwise show 0.9 m as '900 mm', 0.2 Hz as '200 mHz' and a zero DC offset as 'kV'
    next to a slider range of metres / Hz / volts). The unit is shown ONCE, in the unit label next to the widget (the label no longer repeats it in brackets), and the label column is as wide
    as the label needs (up to LABEL_PX_MAX) so that a long name is never cut off ('antenna temperature k [...'). Nothing else changes: path, bounds, tooltip and invalidations are the compute
    layer's."""
    kw = {}
    tail = spec.path.rsplit(".", 1)[-1]
    if spec.kind == "float" and tail in _UNIT_PIN:
        unit = _UNIT_PIN[tail]
        kw.update(display_unit=unit, scale=1.0)
    label = spec.label
    if spec.kind in ("float", "int") and (kw.get("display_unit") or spec.display_unit):
        label = re.sub(r"\s*\[[^\]]*\]$", "", label)                                  # the unit label next to the widget says the unit: never twice
    if label != spec.label:
        kw["label"] = label
    need = int(LABEL_CHAR_PX * len(label)) + 11                              # (a display width in pixels: integer arithmetic)
    if need > spec.label_px:
        kw["label_px"] = min(need, LABEL_PX_MAX)
    if spec.slider and spec.widget == "auto" and spec.kind == "float":
        kw["widget"] = "slider"
    return dataclasses.replace(spec, **kw) if kw else spec


# ====================================================================================================== refusal wording (display only)
def tidy_reason(parameter, text) -> tuple:
    """(parameter, text) of a refusal as the learner reads it: the parameter named ONCE (a message that repeats 'parameter: ' at its start, or twice, is stripped; the 'upstream Bn: '
    prefix is kept) and the ENGINE's name of an aperture dimension or of the noise record mapped to the lab control that sets it ('width_m' -> rx.pattern_width_m, 'n' with a band that holds
    too few DFT bins -> mixer.noise_additive_band_hz). The mapping changes the NAME only: the engine's message stays, and a parameter that is not recognised keeps its own name."""
    p = "" if parameter is None else str(parameter)
    t = str(text)
    if p:
        t = re.sub(rf"^((?:upstream B\d: )?(?:[A-Z][A-Z0-9-]+: )?)(?:{re.escape(p)}: )+", r"\1", t)
    m = re.search(r"\b(rx|tx) (?:rectangular|circular) aperture", t)
    if p in ("width_m", "height_m", "diameter_m") and m:
        t = f"(engine parameter {p}) " + t
        p = f"{m.group(1)}.pattern_{p}"
    elif p == "n" and "DFT bins" in t:
        t = "(engine parameter n, the record length) " + t
        p = "mixer.noise_additive_band_hz"
    elif p == "additive":
        t = "(engine parameter additive) " + t
        p = "mixer.noise_additive_band_hz"
    return p, t


# ====================================================================================================== option availability (display logic, tested against the compute layer)
def option_availability(plot_id: str, name: str, value, state) -> tuple:
    """(available, parameter, reason): whether the compute layer can evaluate `value` of the option `name` of `plot_id` on `state`. The combinations that depend on the lab state are
    known here (RF-rate waveforms: the educationally scaled scene only and never in the spectra; a noise realization: the noise budget on and the CW waveform; masked instants with
    'refuse': a chirp has them); `tests/test_lab_view_b_core.py` compares every rule with the compute layer on several scenes (a drift between the two fails the test)."""
    block = CB.PLOT_BLOCK.get(plot_id)
    kind = (L.canonical_state(state, block) if block else state).generator.kind              # the waveform the BLOCK RUNS ON: in ISOLATED mode the canonical upstream's, not the user's generator
    if name == "signal_view" and value == "rf_waveform":
        if plot_id == "s4.spectra":
            return False, "signal_view", "the spectra are drawn for the envelope window; the RF-rate waveform has the same spectra at the RF frequencies"
        if state.scale != "scaled_educational":
            return False, "signal_view", "RF-rate waveforms exist only on the educationally scaled scene (the laboratory-class carrier is never sampled)"
    if name == "noise" and value == "realization":
        if not state.rx.noise_enabled:
            return False, "rx.noise_enabled", "a noise realization draws the Stage 4 budget: switch the receiver noise on (rx.noise_enabled)"
        if kind != "cw":
            why = " (isolated mode: the block runs on the canonical upstream, a ramp)" if state.mode == "isolated" else ""
            return False, "generator.kind", "a seeded noise realization is supported for the CW waveform only (a swept or stepped envelope is as wide as the sweep: R-NOISE-ENV-SWEPT)" + why
    if name == "masked" and value == "refuse" and plot_id in ("s5.spectra", "s6.spectra") and kind in ("sawtooth", "triangle"):
        return False, "masked_policy", "a chirp record has masked (undefined) instants at the ramp boundaries; 'refuse' is the engine's answer, choose 'auto', 'segment' or 'placeholder_zero'"
    return True, "", ""


# ====================================================================================================== figure view of the geometry map
class PlotFigureView(U.FigureView):
    """`lab_ui.FigureView` for the plots of scopes 4-6. Every figure is drawn by `lab_ui.FigureView` itself; only the geometry MAP (`plane_param=True`) is drawn here, because its two axes are
    named after the compute layer's labels ('along boresight' / 'across boresight' instead of the I / Q of the I/Q plane) and its parameter axis is an index: the x-window and cursor
    controls are hidden (the zoom of a map is not a window of an index) and a note replaces the cursor readout. The activation (a hidden tab is not repainted) is honoured."""

    _hold = 0                                       # > 0: `_render` is deferred (set_spec draws once, after the opening window is applied)

    def __init__(self, spec=None, *, plane_param: bool = False, **kw):
        self.plane_param = plane_param
        self.last_axis_labels = ()                  # (x label, y label) of the last render of the map (inspection / tests)
        self.default_window = None                  # (x0, x1) in SI: the x window a NEW extent / a NEW default opens with (PlotData.default_window of this figure); None = the whole extent
        self._last_default = None
        super().__init__(spec, **kw)
        if plane_param:
            for w in (self.xrange, self.cursor, self.b_zoom_in, self.b_zoom_out, self.b_pan_l, self.b_pan_r, self.b_reset, self.window_label):
                w.layout.display = "none"

    def set_spec(self, spec, overlay="__keep__"):
        """`FigureView.set_spec` that opens a repeated-ramp plot on its declared window (two ramp repetitions) instead of the whole record: applied when the extent is new or the declared window
        changed (another scene), never over a zoom the learner made on the same data; the Reset button shows the whole extent. One repaint."""
        if self.plane_param:
            return super().set_spec(spec, overlay)
        win = self.default_window
        new_ext = spec.x_extent()
        fresh = self.spec is None or self.spec.x_extent() != new_ext
        self._hold += 1
        try:
            super().set_spec(spec, overlay)
        finally:
            self._hold -= 1
        if fresh or win != self._last_default:
            lo, hi = new_ext
            f0, f1 = 0.0, 1.0
            if win is not None and hi > lo:
                x0, x1 = max(win[0], lo), min(win[1], hi)
                if x1 > x0:
                    f0, f1 = (x0 - lo) / (hi - lo), (x1 - lo) / (hi - lo)
            self._f0, self._f1 = f0, f1
            self._sync_slider()
            self._snap_cursor_to_valid()            # VAL2 fix ped-F03: the first cursor was placed on the WHOLE extent; the opening window moved it (e.g. into the ramp-reset gap): re-snap
        self._last_default = win
        self._render()
        self._update_flag()

    def _render(self):
        if self._hold:
            return
        if not self.plane_param:
            return super()._render()
        if self.spec is None:
            return
        flag = getattr(self, "_update_flag", None)
        if not getattr(self, "active", True):
            self._dirty = True
            if flag:
                flag()
            return
        self._dirty = False
        spec = self.spec
        x0, x1 = self.xlim()
        fig = U.build_figure(spec, xlim=(x0, x1), cursor_x=None, overlay=self.overlay, hidden=self.hidden, size_px=self.size_px)
        ax = fig.axes[0]
        for getter, setter, new, old in ((ax.get_xlabel, ax.set_xlabel, spec.xlabel, "I"), (ax.get_ylabel, ax.set_ylabel, spec.panels[0].ylabel, "Q")):
            cur = getter()
            unit = cur[cur.find("["):] if "[" in cur else ""
            if new and new != old:
                setter((new + " " + unit).strip())
        self.last_axis_labels = (ax.get_xlabel(), ax.get_ylabel())
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        self._png = buf.getvalue()
        self.renders += 1
        self.image.value = self._png
        self.window_label.value = ""
        self.readout_html.value = ('<div style="font-size:90%">positions and delays of the targets: see the derived quantities below (a map has no cursor); the markers are of display size, '
                                   'not physical sizes</div>')

# ====================================================================================================== display options of one plot
class OptionRow:
    """One display option of a plot (an `lab_compute_b.OptionSpec`): a widget that holds the value; a change is validated by `check_options` (a LabRefusal is shown and the widget reverts)."""

    def __init__(self, plot: "PlotPanel", spec: CB.OptionSpec):
        _need()
        self.plot, self.spec = plot, spec
        pid, name = plot.pid, spec.name
        desc = name.replace("_", " ") + (f" [{spec.unit}]" if spec.unit else "")
        lay = U._layout(width="480px")
        sty = {"description_width": "150px"}
        self.auto = None
        default = spec.default
        if spec.kind == "choice":
            self.widget = W.Dropdown(options=list(spec.choices), value=default, description=desc, layout=lay, style=sty)
        elif spec.kind == "bool":
            self.widget = W.Checkbox(value=bool(default), description=desc, indent=False, layout=U._layout(width="360px"))
        elif spec.kind == "target":
            self.widget = W.Dropdown(options=[(AUTO_TARGET_LABEL, AUTO_TARGET)], value=AUTO_TARGET, description=desc, layout=lay, style=sty)      # a real value, never None: a None selection renders blank in the browser
        elif spec.kind == "int":
            start = default if default is not None else (spec.lo if spec.lo is not None else 0)
            self.widget = W.IntText(value=int(start), description=desc, layout=lay, style=sty)
        else:
            start = default if default is not None else (spec.lo if (spec.lo is not None and not spec.lo_open) else 1.0)
            self.widget = W.FloatText(value=float(start), description=desc, layout=lay, style=sty)
        U._tip(self.widget, spec.doc)
        U.tag(self.widget, f"opt:{pid}:{name}")
        parts = [self.widget]
        if spec.optional and spec.kind in ("int", "float"):
            self.auto = W.Checkbox(value=default is None, description="auto", indent=False, layout=U._layout(width="80px"))
            U._tip(self.auto, "checked: the option is None (automatic: the compute layer chooses). Unchecked: the number is used")
            U.tag(self.auto, f"opt:{pid}:{name}:auto")
            self.widget.disabled = default is None
            parts.append(self.auto)
        self.chip = U._html("", f"opt:{pid}:{name}:chip")
        self.refusal = ""                                          # the chip html of the last refused (typed) value; '' = none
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
        if self.spec.kind == "target" and self.widget.value == AUTO_TARGET:
            return None
        return self.widget.value

    def set_quiet(self, value):
        """Show `value` (an option value) without triggering the callbacks."""
        with self.plot.scope._quiet():
            if self.auto is not None:
                self.auto.value = value is None
                self.widget.disabled = value is None or self.inert
                if value is None:
                    return
            if value is None and self.spec.kind != "target":
                return
            self.widget.value = AUTO_TARGET if (value is None and self.spec.kind == "target") else value

    inert_reason = ""
    inert = False                                              # True while the option cannot act (its parent option is off): the widget is disabled and the chip says why

    def set_inert(self, reason: str):
        """Disable the row (reason != '') or enable it (''): an inactive display option is never an enabled control that silently does nothing."""
        self.inert = bool(reason)
        self.inert_reason = reason
        self.widget.disabled = self.inert or (self.auto is not None and bool(self.auto.value))
        if self.auto is not None:
            self.auto.disabled = self.inert

    def _changed(self, _ch):
        if self.auto is not None:
            self.widget.disabled = bool(self.auto.value) or self.inert
        self.plot.option_changed(self)

    def refresh_chip(self, state):
        """The chip of the option: the refusal of the last typed value, else the reason why the CURRENT value cannot be evaluated on `state` (empty when it can)."""
        if self.refusal:
            self.chip.value = self.refusal
            return
        if self.inert:
            self.chip.value = U.chip_html("INFO", f"inactive: {self.inert_reason}")
            return
        ok, _p, why = option_availability(self.plot.pid, self.spec.name, self.value(), state)
        self.chip.value = "" if ok else U.chip_html("NOT_EVALUATED", f"{_p}: {why}")

    def relabel(self, state, targets=None):
        """Annotate the choices of a choice option with their availability on `state` (the value stays the raw choice); refresh the target list of a 'target' option and the chip."""
        sc = self.plot.scope
        self.refresh_chip(state)
        if self.spec.kind == "choice":
            labels = []
            for c in self.spec.choices:
                ok, par, _why = option_availability(self.plot.pid, self.spec.name, c, state)
                labels.append(c if ok else f"{c}  [NOT_EVALUATED: {par}]")
            opts = list(zip(labels, self.spec.choices))
            if [o[0] for o in self.widget.options] != labels:
                cur = self.widget.value
                with sc._quiet():
                    self.widget.options = opts
                    self.widget.value = cur
        elif self.spec.kind == "target":
            opts = [(AUTO_TARGET_LABEL, AUTO_TARGET)] + [(f"{t.id}  {t.name}", t.id) for t in state.targets.targets]
            if list(self.widget.options) != opts:
                cur = self.widget.value
                with sc._quiet():
                    self.widget.options = opts
                    self.widget.value = cur if cur in [o[1] for o in opts] else AUTO_TARGET


# ====================================================================================================== one plot of a scope
class PlotPanel:
    """The widgets of ONE plot: question line, display options, status chips and named reasons, the figure(s) (one `PlotFigureView` per figure number of the compute layer's PlotData), the
    calculation record and the collapsed seven-item explanation. `scope` is the owning ScopePanel."""

    def __init__(self, scope: "ScopePanel", plot_id: str):
        _need()
        self.scope, self.pid = scope, plot_id
        self.block = scope.block
        self.text = TB.plot_text(plot_id)
        self.state_only = plot_id == "s4.geometry"
        self.options = CB.default_options(plot_id)
        self.pd = None                                            # the last PlotData shown
        self.shown_key = None
        self.views = []
        self.version = 0
        self.errors = []
        q = " ".join(U._text_items(self.text.question))
        self.question = W.HTMLMath(value=f'<div style="margin:2px 0"><b>Question.</b> {U._text(q)}</div>')
        U.tag(self.question, f"view:{plot_id}:question")
        self.option_rows = {}
        for spec in CB.option_specs(plot_id):
            self.option_rows[spec.name] = OptionRow(self, spec)
        self.refresh_inert(chips=False)                          # an option that cannot act yet starts disabled (its chip is written by the first relabel)
        self.opt_box = W.VBox([r.box for r in self.option_rows.values()]) if self.option_rows else W.VBox([])
        self.status = U._html("", f"view:{plot_id}:status")
        self.reasons = U._html("", f"view:{plot_id}:reasons")
        self.note = U._html("", f"view:{plot_id}:note")
        self.figs_box = W.VBox([])
        self.record = U._html("", f"view:{plot_id}:record")
        self.record_acc = W.Accordion(children=[self.record])
        self.record_acc.set_title(0, "How this plot was computed (formulation, fmcwsim calls, notes)")
        self.record_acc.selected_index = None
        U.tag(self.record_acc, f"view:{plot_id}:record-acc")
        self.explanation = TB.plot_explanation_widget(plot_id)
        parts = [self.question]
        if self.option_rows:
            self.opt_acc = W.Accordion(children=[self.opt_box])
            self.opt_acc.set_title(0, f"Display options of this plot ({len(self.option_rows)}): view modes, windows, noise draw")
            self.opt_acc.selected_index = 0
            U.tag(self.opt_acc, f"view:{plot_id}:options")
            parts.append(self.opt_acc)
        parts += [self.status, self.reasons, self.figs_box, self.note, self.record_acc, self.explanation]
        self.widget = U.tag(W.VBox(parts), f"view:{plot_id}")

    # ---------------------------------------------------------------- options
    def option_changed(self, row: OptionRow):
        sc = self.scope
        if sc._quiet_depth:
            return
        cand = dict(self.options)
        cand[row.name] = row.value()
        try:
            valid = CB.check_options(self.pid, cand)
        except LabRefusal as exc:
            row.refusal = U.chip_html("REFUSED", str(exc))
            sc.controller.log("option_rejected", self.pid, row.name, str(exc))
            row.set_quiet(self.options[row.name])
            row.refresh_chip(sc.state)
            return
        row.refusal = ""
        row.refresh_chip(sc.state)
        if valid == self.options:
            return
        self.options = valid
        self.version += 1
        self.refresh_inert()
        sc.controller.log("option", self.pid, row.name, valid[row.name])
        sc._schedule_plot(self.pid)

    def refresh_inert(self, chips: bool = True):
        """Disable (with the reason in the chip) the display options that act only while a parent option has a given value (INERT_RULES), enable them again when it has."""
        for name, (parent, active, why) in INERT_RULES.get(self.pid, {}).items():
            row = self.option_rows.get(name)
            if row is None:
                continue
            row.set_inert("" if self.options.get(parent) in active else why)
            if chips:
                row.refresh_chip(self.scope.state)

    def set_option(self, name: str, value):
        """Set one display option through its widget (the observers run exactly as for a frontend change)."""
        row = self.option_rows.get(name)
        if row is None:
            raise LabRefusal(f"options.{name}", f"unknown option of {self.pid} (known: {sorted(self.option_rows)})")
        if value is None and row.auto is not None:
            row.auto.value = True
            return
        if value is None and row.spec.kind == "target":
            value = AUTO_TARGET
        row.widget.value = value
        if row.auto is not None and row.auto.value:
            row.auto.value = False

    def relabel(self, state):
        self.refresh_inert(chips=False)
        for r in self.option_rows.values():
            r.relabel(state)

    # ---------------------------------------------------------------- display
    def view_name(self, k: int) -> str:
        return self.pid if k == 0 else f"{self.pid}#{k + 1}"

    def _view(self, k: int) -> PlotFigureView:
        sc = self.scope
        while len(self.views) <= k:
            idx = len(self.views)
            if self.state_only:
                v = PlotFigureView(None, plane_param=True, name=self.view_name(idx), block="", controller=None, registry=sc.controller.registry, size_px=sc.size_px,
                                   tag_registry=sc.controller._tags)
                v.set_overlay(None, render=False)
                sc._register_tags(v.widget)
            else:
                v = PlotFigureView(None, name=self.view_name(idx), block=self.block, controller=sc.controller, registry=sc.controller.registry, size_px=sc.size_px)
            self.views.append(v)
            self.figs_box.children = tuple(x.widget for x in self.views)
        return self.views[k]

    def hide_figures(self):
        for v in self.views:
            v.widget.layout.display = "none"
            v.registry.withdraw(v.name)
            v.spec = None                                         # a hidden figure holds no data (a later show sets a spec again)
            v.image.value = _blank(v)

    def show(self, pd: CB.PlotData, controller_status: str, extra_reasons=()):
        """Display `pd`: its status chips, named reasons (the PlotData's, then `extra_reasons`: the validation findings of a blocked block), figures (when it has data) and the record."""
        self.pd = pd
        sc = self.scope
        try:
            specs = CB.to_figure_specs(pd) if pd.has_data else ()
        except LabRefusal as exc:
            self.errors.append(str(exc))
            sc.errors.append((self.pid, str(exc)))
            specs = ()
            self.reasons.value = U.chip_html("ERROR", f"figure specification: {exc}")
        if specs:
            figs = pd.figures()
            for k, spec in enumerate(specs):
                v = self._view(k)
                v.widget.layout.display = ""
                if not self.state_only:
                    v.default_window = pd.default_window.get(figs[k]) if k < len(figs) else None       # the opening x window of a repeated-ramp time plot (compute layer's decision)
                # ONE repaint with the right watermark: current data of a CURRENT block is drawn without the STALE mark it carried while the edit was being computed
                ov = None if self.state_only else ("STALE" if pd.stale else (None if controller_status == "CURRENT" else "__keep__"))
                v.set_spec(spec, overlay=ov)
            for k in range(len(specs), len(self.views)):
                self.views[k].widget.layout.display = "none"
                self.views[k].registry.withdraw(self.views[k].name)
                self.views[k].spec = None
                self.views[k].image.value = _blank(self.views[k])
        else:
            self.hide_figures()
        self.update_status(controller_status)
        seen = set()
        rows = []
        for r in tuple(pd.reasons) + tuple(extra_reasons):
            k = (r.status, str(r.parameter), r.text)
            if k not in seen:
                seen.add(k)
                rows.append(r)
        tidy = [(r, *tidy_reason(r.parameter, r.text)) for r in rows]
        self.reasons.value = "".join(f'<div style="margin:2px 0">{U.chip_html(r.status, f"{p}: {t}" if p else t, title=r.source)}</div>' for r, p, t in tidy)
        warn = "".join(f"<li>{_esc(w)}</li>" for w in pd.warnings)
        iso = next((n for n in pd.notes if n.startswith("ISOLATED")), "")
        self.note.value = (f'<div style="font-size:88%;color:#444">{_esc(iso)}</div>' if iso else "") + (f'<ul style="font-size:88%;color:#7a5200">{warn}</ul>' if warn else "")
        self.record.value = self._record_html(pd)

    def update_status(self, controller_status: str):
        pd = self.pd
        if pd is None:
            self.status.value = U.chip_html("NOT_COMPUTED", "not rendered yet" if self.scope.lazy else "no result yet")
            return
        chip, txt = _CHIP_FOR_PLOT[pd.status]
        live = ""
        if controller_status not in _DATA_STATUSES:                       # refused / not evaluated / not computed / error: whatever the stored data, no figure is current
            chip, txt = controller_status, self.scope.status_reason()
            live = controller_status
        elif pd.status == "EVALUATED" and controller_status == "STALE":
            chip, txt = "STALE", "the block configuration changed since this plot was drawn"
            live = controller_status
        self.status.value = (f'<span style="font-size:90%">{_esc(self.text.title)}: </span>' + U.chip_html(chip, txt) +
                             (f' <span style="font-size:85%;color:#555">view: {_esc(pd.view)}; mode: {_esc(pd.mode)}; cost class: {_esc(pd.cost_class)}</span>' if pd.has_data else "") +
                             (f' <span style="font-size:85%">block {_esc(live)}</span>' if live else ""))

    @staticmethod
    def _record_html(pd) -> str:
        calls = "".join(f"<li><code>{_esc(c)}</code></li>" for c in pd.engine_calls)
        notes = "".join(f"<li>{_esc(n)}</li>" for n in pd.notes)
        opts = ", ".join(f"{_esc(k)} = {_esc(v)}" for k, v in pd.options.items())
        return (f'<div style="font-size:88%"><p><b>formulation</b>: {_esc(pd.formulation)}</p><p><b>options</b>: {opts or "none"}</p><p><b>fmcwsim calls</b></p><ul>{calls or "<li>none</li>"}</ul>'
                f'<p><b>notes</b></p><ul>{notes or "<li>none</li>"}</ul><p><b>block hash of the result</b>: {_esc((pd.state_hash or "none")[:16])}; label {_esc(pd.label)}. {_esc(pd.validity_note)}</p></div>')

    def readout(self, k: int = 0) -> list:
        """The cursor readout rows of figure k (copies of the data)."""
        return self.views[k].readout_rows() if k < len(self.views) and self.views[k].spec is not None else []


# ====================================================================================================== target editor (scope 4)
class TargetEditor(U.TargetTable):
    """`lab_ui.TargetTable` with the compute layer's editor semantics: add / remove / reference go through `lab_compute_b.add_target / remove_target / load_reference_scene` (a TargetChange
    names the blocks made obsolete in the current mode; a refusal names its parameter), the per-target controls are the ControlSpecs of `lab_compute_b.controls('B4')` (sliders, mm for the
    amplitude), and the scene summary lists every target. The reference scenes of `ext_reference` of the current scale can be loaded (the 0.2 Hz case in the laboratory-class scene)."""

    ADVANCED_TITLE = "Advanced parameters"

    def __init__(self, controller, *, width_px: int = 300):
        _need()
        self.summary = U._html("", "targets-summary")
        self.ref_select = W.Dropdown(options=[(REF_NONE_LABEL, AUTO_TARGET)], value=AUTO_TARGET, description="reference scene", layout=U._layout(width="420px"),
                                     style={"description_width": "110px"})
        self.ref_load = W.Button(description="Load scene", layout=U._layout(width="110px"), tooltip="replace the target list by the selected ext_reference scene (only the targets change)")
        # B2a: the ONE collapsed 'Advanced parameters' accordion of scope 4 (built before the first reconciliation, which fills it): one group per target with the fields of
        # TARGET_ADVANCED_FIELDS, then the list of the hidden controls of every row with the reason of each
        self.hidden_html = U._html("", "view:B4:hidden-controls")
        self.hidden_html.layout.display = "none"
        self.advanced_box = W.VBox([self.hidden_html])
        self.advanced_acc = W.Accordion(children=[self.advanced_box])
        self.advanced_acc.selected_index = None
        self.advanced_acc.set_title(0, self.ADVANCED_TITLE)
        U.tag(self.advanced_acc, "view:B4:advanced")
        self.hidden_paths = {}                      # {path: reason} of the controls of the rows hidden now (inactive, or without effect yet)
        super().__init__(controller, width_px=width_px)
        controller._reg(self.ref_select, "targets-ref-select")
        controller._reg(self.ref_load, "targets-ref-load")
        self.ref_load.on_click(lambda _b: self.load_selected())
        self.widget.children = (self.widget.children[0], W.HBox([self.ref_select, self.ref_load], layout=U._layout(flex_flow="row wrap")), self.summary, self.rows_box,
                                self.advanced_acc)
        self._fill_reference_choices()
        self._refresh_summary()

    # ---------------------------------------------------------------- B2a: one row = the essential fields; its advanced fields are shown in the ONE Advanced accordion
    def _adv_heading(self, tid: str) -> str:
        try:
            name = self.c.state.targets.by_id(tid).name
        except LabRefusal:
            name = ""
        return (f'<div style="margin:6px 0 2px"><b>Target {_esc(tid)} ({_esc(name)})</b>: reflection factor and direction (the angles act only through an antenna pattern of '
                f'scope 2 or 5; radar-frame angles)</div>')

    def _build_row(self, tid: str, specs: dict) -> dict:
        """One target row (R02b reconciliation unit). The row box holds the HEAD (enabled, name, motion, Remove) and the ESSENTIAL fields; the TARGET_ADVANCED_FIELDS of the target are
        built here too (one ControlRow each, the controller's registered control of the field, exactly as before) and grouped, each in a panel slot (`lab_ui.PanelSlot`: scope 4
        hides an angle without effect in ITS slot, the shared row of scopes 2 / 3 is untouched), in a per-target group that the ONE Advanced accordion displays (`_place_rows`).
        The row box also OWNS that group through a hidden holder (display 'none', never visible): every model of the target is reachable from the row box, so the R02b lifecycle
        is unchanged - an 'Add target' opens exactly the models of the row box, a removal closes exactly them, after `rebuild` detached the row AND its group (`_place_rows`)."""
        c = self.c
        en, nm, mo = (c.make_control(specs[k]) for k in self.HEAD)
        rm = c._reg(W.Button(description="Remove", layout=U._layout(width="90px")), f"target-remove:{tid}")
        rm.on_click(lambda _b, tid=tid: self.remove(tid))
        head = W.HBox([en.box, nm.box, mo.box, rm], layout=U._layout(flex_flow="row wrap", align_items="center"))
        fields = {f: c.make_control(specs[f]) for f in self.FIELDS if f in specs}
        body = W.HBox([fields[f].box for f in self.FIELDS if f in fields and f not in TARGET_ADVANCED_FIELDS], layout=U._layout(flex_flow="row wrap"))
        slots = {f: U.PanelSlot(fields[f], tag_name=f"slot:B4:{fields[f].spec.path}") for f in TARGET_ADVANCED_FIELDS if f in fields}
        adv_head = W.HTML(value=self._adv_heading(tid))
        adv = U.tag(W.VBox([adv_head, W.HBox([s.box for s in slots.values()], layout=U._layout(flex_flow="row wrap"))],
                           layout=U._layout(border="1px solid #ddd", padding="2px 4px", margin="2px 0")), f"target-advanced:{tid}")
        holder = W.HBox([adv], layout=U._layout(display="none"))
        box = U.tag(W.VBox([head, body, holder], layout=U._layout(border="1px solid #ccc", padding="4px", margin="3px 0")), f"target-row:{tid}")
        self.lifecycle["rows_built"] += 1
        return dict(enabled=en, name=nm, motion=mo, remove=rm, fields=fields, body=body, box=box, slots=slots, adv=adv, adv_head=adv_head, holder=holder)

    def _place_rows(self, rows: dict, ids: tuple):
        want = tuple(rows[t]["adv"] for t in ids if "adv" in rows[t]) + (self.hidden_html,)
        if tuple(self.advanced_box.children) != want:
            self.advanced_box.children = want                    # a dropped target's group is detached HERE, before `_dispose` closes its row

    def advanced_slots(self) -> dict:
        """{path: PanelSlot} of the advanced fields of every row (what the Advanced accordion holds)."""
        return {s.spec.path: s for r in self._rows.values() for s in r.get("slots", {}).values()}

    def _update_visibility(self):
        """Rows: the fields of another motion model are hidden in the row (lab_ui.TargetTable, unchanged); the advanced slots are hidden while their field is inactive or has no effect
        (the target angles without any antenna pattern: lab_ui.panel_hide_reason, the rule of every scope). Every hidden control of every row is LISTED with its reason inside the
        Advanced accordion, and the accordion's title counts its shown / hidden fields (lab_ui.advanced_title). Only changed values are sent."""
        super()._update_visibility()
        st = self.c.state
        hidden = {}
        for tid, r in self._rows.items():
            try:
                st.targets.by_id(tid)
            except LabRefusal:
                continue
            slots = r.get("slots", {})
            for f, row in r["fields"].items():
                if f in slots:
                    why = U.panel_hide_reason(st, row)
                    slots[f].set_hidden("inactive", why or None)
                else:
                    active, why = U._is_active(st, row.spec.path)
                    why = "" if active else why
                if why:
                    hidden[row.spec.path] = why
            if "adv_head" in r:
                txt = self._adv_heading(tid)
                if r["adv_head"].value != txt:
                    r["adv_head"].value = txt
        self.hidden_paths = hidden
        adv_paths = self.advanced_slots()
        # B2a-REV-01: the controls hidden in the rows (essential group) are listed apart from those hidden in this accordion, whose count is the title's hidden count
        html_ = U.hidden_list_markup(hidden.items(), tuple(p for p in hidden if p not in adv_paths))
        if self.hidden_html.value != html_:
            self.hidden_html.value = html_
        disp = "" if hidden else "none"
        if self.hidden_html.layout.display != disp:
            self.hidden_html.layout.display = disp
        title = U.advanced_title(self.ADVANCED_TITLE, adv_paths.values())
        if self.advanced_acc.get_title(0) != title:
            self.advanced_acc.set_title(0, title)

    # ---------------------------------------------------------------- reference scenes of the current scale
    def _fill_reference_choices(self):
        sc = "lab" if self.c.state.scale == "lab_class_example" else "scaled"
        opts = [(REF_NONE_LABEL, AUTO_TARGET)]
        for kind, label in (("single", "single oscillating target"), ("multi", "multi-target scene")):
            nm = next((n for n in CB.reference_scene_names() if f"_{kind}_{sc}_" in n), None)
            if nm is not None:
                opts.append((f"{label} ({nm})", nm))
        if list(self.ref_select.options) != opts:
            cur = self.ref_select.value
            self.ref_select.options = opts
            self.ref_select.value = cur if cur in [o[1] for o in opts] else AUTO_TARGET

    def _refresh_summary(self):
        lines = CB.scene_summary(self.c.state)
        self.summary.value = '<div style="font-size:90%"><b>scene</b><ul style="margin:2px 0">' + "".join(f"<li>{_esc(s)}</li>" for s in lines) + "</ul></div>"

    def _on_change(self, ch):
        super()._on_change(ch)
        if ch.paths == ("state",) or any(p.startswith("targets") or p == "scale" for p in ch.paths):
            self._fill_reference_choices()
        self._refresh_summary()

    # ---------------------------------------------------------------- rows from the compute layer's specs
    def _target_specs(self, state) -> dict:
        """{target id: {key: ControlSpec}}: the presented `lab_compute_b.controls('B4')` specs (sliders, mm for the amplitude, scale-aware rails). R02b: `lab_ui.TargetTable.rebuild`
        reconciles the rows with these specs (a new target gets a row, a removed target loses its row, an unchanged row is kept); the full re-creation of every row is gone."""
        by_target = {}
        for s in map(present_spec, CB.controls("B4", state)):
            pk, _b, _a, fname, tid = L._parse_path(s.path)
            by_target.setdefault(tid, {})[fname] = s
        out = {}
        for t in state.targets.targets:
            sp = by_target[t.id]
            d = {"enabled": dataclasses.replace(sp["enabled"], label=f"{t.id} enabled", width_px=130),
                 "name": dataclasses.replace(sp["name"], label="name", width_px=300, label_px=60),
                 "motion": dataclasses.replace(sp["motion"], label="motion", width_px=300, label_px=70)}
            for f in self.FIELDS:
                if f in sp:
                    d[f] = dataclasses.replace(sp[f], width_px=self.width_px)
            out[t.id] = d
        return out

    # ---------------------------------------------------------------- operations (compute-layer semantics)
    def _apply(self, make_change):
        """H2 (R02c / F3 residual): the TargetChange is built FROM the state it is committed over, through `LabStore.update` (read -> pure compute -> commit, recomputed on the current
        state when another thread committed in between). Before H2 `_operate` built it from a state read first and `store.replace`d it afterwards: an edit committed meanwhile by
        another kernel thread (outside LabApp, which also serialises the operation under UI_LOCK) was silently undone. The reason the scope panels read ('target t2 added') is set
        for the very state about to be committed (the last computed one); the message and the log use that committed TargetChange."""
        made = []

        def fn(base):
            change = make_change(base)
            made[:] = [change]
            self.c._lab_view_b_reason = (change.state, change.message)                  # the scope panels read it to say WHAT happened ('target t2 added'), not 'configuration replaced'
            return change.state
        self.c.store.update(fn)
        change = made[0]
        mode = change.state.mode                                                        # the mode of the state committed over (a target operation never changes it)
        inv = change.invalidated_isolated if mode == "isolated" else change.invalidated_integrated
        self.message.value = U.chip_html("INFO", f"{change.message}; blocks made obsolete ({mode}): {', '.join(inv) or 'none'}")
        self.c.log("target_" + change.action, change.target_ids)

    def _refuse(self, exc):
        self.message.value = U.chip_html("REFUSED", str(exc))
        self.c.notify(str(exc), "refused")

    def _operate(self, what: str, make_change):
        """Apply the TargetChange `make_change(state)` builds (atomically: `_apply`). A named refusal is shown as REFUSED; ANY other failure (R02bV-01: a defect, a store listener
        that raised after the commit) is recorded and shown by `lab_ui.TargetTable._failed`, never left to ipywidgets' dispatcher (whose traceback no notebook cell shows)."""
        st = self.c.state
        try:
            self._apply(make_change)
        except LabRefusal as exc:
            self._refuse(exc)
        except Exception as exc:                                                        # recorded and shown, never silent
            self._failed(what, exc, st)

    def add(self):
        self._operate("add target", CB.add_target)

    def remove(self, tid: str):
        self._operate(f"remove {tid}", lambda st: CB.remove_target(st, tid))

    def reference(self):
        self._operate("reference scene", CB.load_reference_scene)

    def load_selected(self):
        name = self.ref_select.value
        if not name:                                                                    # the sentinel '' (no scene selected)
            self._refuse(LabRefusal("name", "select a reference scene first"))
            return
        self._operate(f"load scene {name}", lambda st: CB.load_reference_scene(st, name))


# ====================================================================================================== the status probe (the controller's own hook)
class _StatusProbe:
    """Registered with `LabController.attach_view`: the controller calls `set_overlay` at every status change of the block, which is the hook that keeps the status line, the derived-quantity
    table, the validity predicates and the 'no figure for a refused block' rule in step with the block status."""

    def __init__(self, scope: "ScopePanel"):
        self.scope = scope
        self.overlay = None

    def set_overlay(self, text, render: bool = True):
        self.overlay = text
        self.scope._on_status()


# ====================================================================================================== the scope panel
class ScopePanel:
    """The view of ONE scope (block B4, B5 or B6) on the shared controller and chain runner. Public: `widget`, `plots` {plot_id: PlotPanel}, `rows` {path: ControlRow}, `select_plot`,
    `render_all`, `run`, `derived`, `validity`, `set_option`, `plot_data`. `include_mode` adds the isolated / integrated toggle (the shell normally owns it); `lazy` renders only the plot of
    the selected tab (the others when selected); `size_px` the figure width."""

    def __init__(self, controller, block: str, *, runner=None, include_mode: bool = False, lazy: bool = True, size_px=(880, 0)):
        _need()
        if block not in BLOCKS_B:
            raise LabRefusal("block", f"scopes 4-6 only: {BLOCKS_B}, got {block!r}")
        self.controller, self.block, self.lazy, self.size_px = controller, block, lazy, size_px
        self.runner = runner if runner is not None else shared_runner(controller)
        self.errors = []
        self._quiet_depth = 0
        self._busy = False
        self._memo = None
        self._hash_memo = (None, None)
        self.last_change = None
        self.n_changes = 0
        self._last_current = None
        self._display_memo = None                    # (signature, answer) of the last `display_results` (see there)
        self.interaction = None                      # the InteractionCost declared for the configuration shown (set by `_status_line`)
        self.derived_shown = {}
        self.validity_shown = ()
        self.status_text = ""
        self.mode_row = None
        if include_mode and "mode" not in controller.rows:
            self.mode_row = controller.make_control("mode")
        self.header = TB.scope_header_widget(block)             # objective and question stay visible; the eleven collapsed sections go into ONE collapsed accordion (a shorter page)
        sections = self.header.children[1]
        self.theory = W.Accordion(children=[sections])
        self.theory.set_title(0, "Theory of this scope: equations, derivations, units, assumptions, validity, correspondence, limitations, references")
        self.theory.selected_index = None
        U.tag(self.theory, f"view:{block}:theory")
        self.header.children = (self.header.children[0], self.theory)
        self.experiments = W.Accordion(children=[W.HTML(value=TB.experiments_html(block))])
        self.experiments.set_title(0, f"Experiments to try ({len(TB.EXPERIMENTS[block])})")
        self.experiments.selected_index = None
        U.tag(self.experiments, f"view:{block}:experiments")
        self.bar = controller.block_bar(block)
        self.change_html = U._html("", f"view:{block}:change")
        self.status_html = U._html("", f"view:{block}:status")
        self.rows = {}
        self.targets = None
        self.advanced_acc = None                       # the collapsed 'Advanced parameters' accordion (scope 6) and the list of hidden (inactive) controls, set by `_build_controls`
        self.hidden_html = None
        self.controls_box = W.VBox([])
        U.tag(self.controls_box, f"view:{block}:controls")
        self._build_controls()
        self.plots = {pid: PlotPanel(self, pid) for pid in CB.PLOT_IDS[block]}
        self.tabs = W.Tab(children=[p.widget for p in self.plots.values()])
        for i, pid in enumerate(self.plots):
            self.tabs.set_title(i, TAB_TITLES[pid])
        U.tag(self.tabs, f"view:{block}:tabs")
        self.derived_widget = U._html("", f"view:{block}:derived")
        self.derived_acc = W.Accordion(children=[W.VBox([self.derived_widget], layout=U._layout(max_height="320px", overflow="auto"))])
        self.derived_acc.set_title(0, "Derived quantities (status of each: EVALUATED / MODEL / DERIVED_CONDITIONAL / NOT_EVALUATED)")
        self.derived_acc.selected_index = 0
        U.tag(self.derived_acc, f"view:{block}:derived-acc")
        self.physical_widget = U._html("", f"view:{block}:physical") if block == "B6" else None
        self.validity_widget = U._html("", f"view:{block}:validity")
        self.validity_chip = U._html("", f"view:{block}:validity-chip")
        parts = [self.header, self.experiments]
        if self.mode_row is not None:
            parts.append(self.mode_row.box)
        parts += [self.bar.widget, self.change_html, self.status_html, self.controls_box, self.tabs, self.derived_acc]
        if self.physical_widget is not None:
            self.physical_acc = W.Accordion(children=[self.physical_widget])
            self.physical_acc.set_title(0, "Physically modelled versus baseband-equivalent representations")
            self.physical_acc.selected_index = 0
            U.tag(self.physical_acc, f"view:{block}:physical-acc")
            parts.append(self.physical_acc)
        self.validity_acc = W.Accordion(children=[W.VBox([self.validity_chip, self.validity_widget])])
        self.validity_acc.set_title(0, "Validity conditions of the displayed configuration (conditions, never certificates)")
        self.validity_acc.selected_index = 0
        U.tag(self.validity_acc, f"view:{block}:validity-acc")
        parts.append(self.validity_acc)
        self.widget = U.tag(W.VBox(parts), f"view:{block}")
        for w in U.walk(self.widget):
            t = getattr(w, "_lab_tag", None)
            if t and t not in controller._tags:
                controller._tags[t] = w
        self.tabs.observe(self._tab_changed, names="selected_index")
        controller.register_block(block, self._compute, self._on_result)
        controller._refresh_block(block)                          # the block bar was built before the compute existed: its Run button is enabled only now (found in the real browser)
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

    def _block_hash(self) -> str:
        st = self.state
        if self._hash_memo[0] is not st:
            self._hash_memo = (st, L.block_hash(st, self.block))
        return self._hash_memo[1]

    # ---------------------------------------------------------------- controls
    def _ensure_control(self, spec: U.ControlSpec):
        row = self.controller.rows.get(spec.path)
        if row is not None and (row.spec.kind, row.spec.display_unit, row.spec.scale, row.spec.slider, row.spec.choices) == (spec.kind, spec.display_unit, spec.scale, spec.slider, spec.choices):
            return row                                   # a field two scopes share (mixer.noise_seed): ONE widget, shown in both
        return self.controller.make_control(spec)

    def _reusable(self, spec: U.ControlSpec) -> bool:
        """True when `_ensure_control(spec)` would return the row this panel already shows for the path (nothing to re-create)."""
        row = self.controller.rows.get(spec.path)
        return (row is not None and self.rows.get(spec.path) is row
                and (row.spec.kind, row.spec.display_unit, row.spec.scale, row.spec.slider, row.spec.choices) == (spec.kind, spec.display_unit, spec.scale, spec.slider, spec.choices))

    def _build_controls(self):
        c, b = self.controller, self.block
        heads = lambda text: W.HTML(value=f'<div style="margin:6px 0 2px"><b>{_esc(text)}</b></div>')
        if b == "B4":
            # R02b: the target editor reconciles its rows (only a changed target's row is built or closed); the heading is built once and the box is re-assigned only when it differs
            if self.targets is None:
                self.targets = TargetEditor(c)
            else:
                self.targets.rebuild()
            if getattr(self, "_targets_head", None) is None:
                self._targets_head = U.tag(heads(ESSENTIAL_TITLES["B4"]), "view:B4:essential-title")
            want = (self._targets_head, self.targets.widget)
            if tuple(self.controls_box.children) != want:
                self.controls_box.children = want
            self.rows = self.targets.controls()
            self.advanced_acc, self.hidden_html = self.targets.advanced_acc, self.targets.hidden_html       # B2a: the ONE Advanced accordion of scope 4 is the editor's
            return
        specs = {s.path: s for s in map(present_spec, CB.controls(b, c.state))}
        if self.rows and set(specs) == set(self.rows) and all(self._reusable(s) for s in specs.values()):
            return                                           # R02b: the same controls, built the same way (a scale change that moves no unit / rail of this scope): the containers are kept
        for row in self.rows.values():                       # a rebuild: the listeners of the old group boxes must not pile up on rows that survive it (scope 6 keeps its rows)
            row.drop_visibility_listeners(self)
        self.rows = {}
        old_containers = tuple(getattr(self, "_own_containers", ()))
        self._built_containers = built = []                  # R02b: the containers THIS build creates (closed at the next rebuild, once detached)
        heads0 = heads

        def heads(text):
            h = heads0(text)
            built.append(h)
            return h
        _HBox, _VBox = W.HBox, W.VBox

        def hbox(children, **kw):
            x = _HBox(children, **kw)
            built.append(x)
            return x

        def vbox(children, **kw):
            x = _VBox(children, **kw)
            built.append(x)
            return x
        self._build_rest(c, b, specs, heads, hbox, vbox)
        if b in ESSENTIAL_CONTROLS and self.advanced_acc is not None:     # scope 6: the accordion, its inner box and the list of hidden controls are this build's too
            built += [self.advanced_acc, *self.advanced_acc.children, self.hidden_html]
        self._own_containers = tuple(built)
        roots = U.display_roots(c)
        if old_containers and roots:                         # closed only where the displayed tree is known (the application root); otherwise only detached, as before
            U.close_detached(old_containers, roots, descend=False)

    def _build_rest(self, c, b, specs, heads, hbox, vbox):
        """The containers of scopes 5 and 6 (`heads` / `hbox` / `vbox` record what they create)."""
        children = []
        done = set()
        if b == "B5" and ESSENTIAL_CONTROLS.get("B5"):
            self._build_b5(c, specs, heads, hbox, vbox)
            return
        if b not in ESSENTIAL_CONTROLS:                      # (a scope without an essential set: the layout of the earlier rounds, inactive controls greyed with their chip)
            for title, paths in CONTROL_GROUPS[b]:
                rows = []
                for p in paths:
                    if p in specs:
                        r = self._ensure_control(specs[p])
                        self.rows[p] = r
                        rows.append(r.box)
                        done.add(p)
                if rows:
                    children += [heads(title), hbox(rows, layout=U._layout(flex_flow="row wrap"))]
            rest = [p for p in specs if p not in done]
            if rest:                                         # a control of the compute layer that no group names is still shown (never a hidden parameter)
                rows = []
                for p in rest:
                    self.rows[p] = self._ensure_control(specs[p])
                    rows.append(self.rows[p].box)
                children += [heads("Other"), hbox(rows, layout=U._layout(flex_flow="row wrap"))]
            self.controls_box.children = tuple(children)
            return
        # scope 6 (review ped-recheck-F06): 'Essential' controls open, the rest under ONE collapsed 'Advanced parameters'; an inactive control is hidden, not greyed
        essential = tuple(p for p in ESSENTIAL_CONTROLS[b] if p in specs)
        if len(essential) > U.ESSENTIAL_MAX:
            raise LabRefusal("essential", f"the essential group of {b} holds {len(essential)} controls (at most {U.ESSENTIAL_MAX})")

        def group(title, paths):
            """(group box, rows) of the controls `paths` under a title; the box hides itself while every row is hidden."""
            rows = []
            for p in paths:
                if p in specs:
                    r = self._ensure_control(specs[p])
                    r.hide_inactive = True
                    self.rows[p] = r
                    rows.append(r)
                    done.add(p)
            if not rows:
                return None, ()
            box = vbox([heads(title), hbox([r.box for r in rows], layout=U._layout(flex_flow="row wrap"))])
            U.bind_group_visibility(box, rows, owner=self)
            return box, rows
        if essential:
            box, rows = group("Essential parameters (the others are under 'Advanced parameters')", essential)
            children.append(box)
        adv_boxes, adv_rows = [], []
        for title, paths in CONTROL_GROUPS[b]:
            box, rows = group(title, tuple(p for p in paths if p not in essential))
            if box is not None:
                adv_boxes.append(box)
                adv_rows += rows
        rest = [p for p in specs if p not in done]
        if rest:                                             # a control of the compute layer that no group names is still shown (never a hidden parameter)
            box, rows = group("Other", rest)
            adv_boxes.append(box)
            adv_rows += rows
        # the list of the hidden (inactive) controls, with the reason of each, is the last section INSIDE the collapsed accordion (no extra header)
        self.hidden_html = U.hidden_controls_html(self.rows, tag_name=f"view:{b}:hidden-controls", owner=self, essential=essential)   # B2a-REV-01: split list
        self.advanced_acc = U.advanced_accordion(adv_boxes + [self.hidden_html], adv_rows, tag_name=f"view:{b}:advanced", owner=self)
        children.append(self.advanced_acc)
        self.controls_box.children = tuple(children)
        for r in self.rows.values():                         # the opt-in reaches rows made before it (a row of another scope shared with this one) at once
            self.controller._refresh_control(r)

    def _build_b5(self, c, specs, heads, hbox, vbox):
        """B2a (researcher P2): scope 5 follows the ONE presentation policy. The ESSENTIAL group (always open, at most lab_ui.ESSENTIAL_MAX controls at once: `essential_capacity`)
        holds the researcher's controls; every other control is under ONE collapsed 'Advanced parameters' accordion, grouped by CONTROL_GROUPS, then the list of the hidden controls
        with the reason of each. An inactive control (or one without effect yet) is HIDDEN in THIS panel, never greyed: each control sits in a panel slot (`lab_ui.PanelSlot`) around
        the ONE row of its field, so the row shared with scope 2 (rx.pol_*) or scope 6 (mixer.noise_seed) keeps the presentation of the other scope (the rows of scope 5 do not opt
        in to row-level hiding)."""
        b = "B5"
        cap = essential_capacity(b)
        if cap > U.ESSENTIAL_MAX:
            raise LabRefusal("essential", f"the essential group of {b} can show {cap} controls at once (at most {U.ESSENTIAL_MAX})")
        essential = tuple(p for p in ESSENTIAL_CONTROLS[b] if p in specs)
        self.slots = {}
        done = set()

        def slot_of(p):
            r = self._ensure_control(specs[p])
            self.rows[p] = r
            s = U.PanelSlot(r, tag_name=f"slot:B5:{p}")
            self._built_containers.append(s.box)
            self.slots[p] = s
            done.add(p)
            return s

        children = []
        ess = [slot_of(p) for p in essential]
        if ess:
            ess_box = U.tag(hbox([s.box for s in ess], layout=U._layout(flex_flow="row wrap")), f"view:{b}:essential")
            box = vbox([heads(ESSENTIAL_TITLES[b]), ess_box])
            U.bind_group_visibility(box, ess, owner=self)
            children.append(box)
        adv_boxes, adv_slots = [], []
        groups = [(t, tuple(p for p in ps if p not in essential)) for t, ps in CONTROL_GROUPS[b]]
        rest = tuple(p for p in specs if p not in essential and not any(p in ps for _t, ps in groups))
        if rest:                                             # a control of the compute layer that no group names is still shown (never a lost parameter)
            groups.append(("Other", rest))
        for title, paths in groups:
            sl = [slot_of(p) for p in paths if p in specs and p not in done]
            if not sl:
                continue
            box = vbox([heads(title), hbox([s.box for s in sl], layout=U._layout(flex_flow="row wrap"))])
            U.bind_group_visibility(box, sl, owner=self)
            adv_boxes.append(box)
            adv_slots += sl
        self.hidden_html = U.hidden_controls_html(self.slots, tag_name=f"view:{b}:hidden-controls", owner=self, essential=essential)   # B2a-REV-01: split list
        self.advanced_acc = U.advanced_accordion(adv_boxes + [self.hidden_html], adv_slots, tag_name=f"view:{b}:advanced", owner=self)
        children.append(self.advanced_acc)
        self.controls_box.children = tuple(children)
        self._sync_slots()

    def _sync_slots(self):
        """Hide (in this panel) every slot whose field is inactive for the displayed configuration or has no effect yet, show every other one (lab_ui.panel_hide_reason)."""
        slots = getattr(self, "slots", None)
        if not slots:
            return
        st = self.state
        with U.visibility_batch():
            for s in slots.values():
                why = U.panel_hide_reason(st, s.row)
                if why and s.spec.path == "mixer.noise_seed":           # B2a-REV-02: the activity rule stays the registry's (DECISIONS row 8); the reason says what scope 5 still does with it
                    why = f"{why}; {B5_SEED_NOTE}"
                s.set_hidden("inactive", why or None)

    def rebuild_controls(self):
        """Rebuild the control rows from the compute layer's specs of the current state (a scale change moves the natural display units)."""
        self._build_controls()
        self._register_tags(self.controls_box)

    # ---------------------------------------------------------------- the block compute (registered with the controller)
    def _compute(self, _canonical_state):
        st = self.controller.state
        run = self.runner.run(st, self.block, explicit=True, blocks=(self.block,), with_truth=False)
        out = run.blocks[self.block]
        if out.status != "EVALUATED":
            raise self._refusal_of(out, st)
        return out

    def _refusal_of(self, out, st) -> LabRefusal:
        """The LabRefusal the controller shows for a block the engine refuses: the engine's NAMED parameter (the root cause of an upstream refusal first)."""
        if out.status == "NOT_EVALUATED":
            for b in L.BLOCKS[:L.BLOCKS.index(self.block)]:
                e = self.runner.cache.get(b, st)
                if e is not None and getattr(e.result, "status", "") == "REFUSED":
                    r = next((r for r in e.result.reasons if r.status == "REFUSED"), None)
                    if r is not None:
                        p, t = tidy_reason(r.parameter or b, r.text)
                        return LabRefusal(p, f"upstream {b} is REFUSED: {t}")
        r = next((r for r in out.reasons if r.status in ("REFUSED", "NOT_EVALUATED")), None)
        if r is None:
            return LabRefusal(self.block, f"block {self.block} is {out.status}")
        p, t = tidy_reason(r.parameter or self.block, r.text)
        return LabRefusal(p, t)

    def _on_result(self, _result, _state):
        self._sync_display()

    # ---------------------------------------------------------------- what the plots are fed with
    def display_results(self):
        """{block: BlockOut} of the blocks up to this scope for the DISPLAYED configuration (the chain's own results: a refused upstream block names the root cause); when none exists for it,
        the LAST EVALUATED result this panel displayed (obsolete: the compute layer flags it STALE), else the latest cached one; None when nothing was ever computed."""
        st, B = self.state, self.block
        chain = L.BLOCKS[:L.BLOCKS.index(B) + 1]
        sig = (st, self._last_current, self.controller.cache.latest(B)) + tuple(self.runner.cache.latest(b) for b in chain)       # identities only (a flat tuple: compared with `is`)
        memo = self._display_memo
        if memo is not None and all(a is b for a, b in zip(memo[0], sig)):
            return None if memo[1] is None else dict(memo[1])       # the same state and the same cached entries: the answer cannot differ (ResultCache.get hashes the nine blocks at every call: ~35 calls per edit)
        res = self._display_results(st, B, chain)
        self._display_memo = (sig, res)
        if res is not None and self._last_current is not sig[1]:   # the fallback moved while the answer was built: the next call re-evaluates once
            self._display_memo = None
        return None if res is None else dict(res)

    def _display_results(self, st, B, chain):
        out = {}
        for b in chain:
            e = self.runner.cache.get(b, st)
            if e is not None and isinstance(e.result, C.BlockOut):
                out[b] = e.result
        if B not in out:
            e = self.controller.cache.get(B, st)
            if e is not None and isinstance(e.result, C.BlockOut):
                out[B] = e.result
        if B in out:
            if out[B].status == "EVALUATED":
                self._last_current = out[B]                 # the result the displays are drawn from while the configuration moves on (obsolete, flagged STALE by the compute layer)
            return out
        if self._last_current is not None:
            return {B: self._last_current}
        e = self.runner.cache.latest(B) or self.controller.cache.latest(B)
        if e is not None and isinstance(e.result, C.BlockOut):
            return {B: e.result}
        return None

    def block_status(self) -> str:
        return self.controller.block_status(self.block)

    def _category(self, st: str) -> str:
        return "data" if st in _DATA_STATUSES else st

    # ---------------------------------------------------------------- rendering
    def visible_plot(self) -> str:
        return list(self.plots)[self.tabs.selected_index or 0]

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

    def _sync_display(self):
        targets = list(self.plots) if not self.lazy else [self.visible_plot()]
        for pid, pp in self.plots.items():                      # lab_ui: a figure of a tab that is not open is not repainted (cost control); the open one is, at once
            for v in pp.views:
                v.activate(pid in targets)
        for pid in targets:
            self._ensure_plot(pid)
        for pid, pp in self.plots.items():                      # a tab that is not open never keeps the figure of an out-of-date result (the controller clears the STALE watermark when a new
            if pid in targets or pp.state_only or not pp.views:  # result arrives, and the oscilloscope would publish it as current): it is withdrawn and drawn again when the tab is opened
                continue
            if pp.shown_key != self._plot_key(pp):
                pp.hide_figures()
                pp.pd = None
                pp.shown_key = None
                pp.update_status(self.block_status())

    def _unhashed_key(self, pp):
        """The fields of the lab state that a plot READS but that are NOT in the block hash, so that a change of one of them neither marks the block obsolete nor makes a new result: the target
        names (legend labels of every plot of the scope) and, for a plot that draws a seeded noise realization with the LAB seed (option noise = realization, option noise_seed = None), the
        field mixer.noise_seed (hashed for B6 only: scope 5 draws it without being invalidated by it). Without them a renamed target keeps its old legend and an edited seed keeps the old draw."""
        st = self.state
        seed = st.mixer.noise_seed if (pp.options.get("noise") == "realization" and pp.options.get("noise_seed") is None) else None
        return (tuple((t.id, t.name) for t in st.targets.targets), seed)

    def _plot_key(self, pp, res="__fetch__", st=None):
        """What a drawn plot depends on: the identity of the block result, its display options, the status category (and the validation report while the block is blocked), and the lab fields
        it reads outside the block hash (`_unhashed_key`)."""
        if res == "__fetch__":
            res = self.display_results()
        cat = self._category(st if st is not None else self.block_status())
        return (id(res[self.block]) if res else None, pp.version, cat, id(self.controller.report) if cat != "data" else 0, self._unhashed_key(pp))

    def _ensure_plot(self, pid: str, force: bool = False):
        pp = self.plots[pid]
        st = self.block_status()
        if pp.state_only:
            self._render_geometry(force=force)
            return
        res = self.display_results()
        key = self._plot_key(pp, res, st)
        if not force and pp.shown_key == key:
            pp.update_status(st)
            return
        try:
            pd = CB.plot_data(pid, self.state, res, pp.options)
        except LabRefusal as exc:                       # an invalid OPTION is validated before; anything else is a defect and is shown, never swallowed
            pp.errors.append(str(exc))
            self.errors.append((pid, str(exc)))
            pp.reasons.value = U.chip_html("ERROR", str(exc))
            return
        extra = ()
        if self._category(st) != "data":
            if pd.has_data:                                 # obsolete data of a refused / not computed block: no figure, and the plot takes the status of the block
                pd = dataclasses.replace(pd, panels=(), stale=False, status={"REFUSED": "REFUSED", "NOT_COMPUTED": "NOT_COMPUTED"}.get(st, "NOT_EVALUATED"))
            if not pd.reasons:
                extra = self.validation_reasons()
            if st == "NOT_COMPUTED":
                extra = tuple(extra) + (C.Reason("NOT_EVALUATED", None, self.status_reason(), "lab_view_b"),)
        self._busy = True
        try:
            pp.show(pd, st, extra)
        finally:
            self._busy = False
        pp.shown_key = key

    def _render_geometry(self, force: bool = False):
        pp = self.plots["s4.geometry"]
        pd = CB.s4_geometry(self.state, None, pp.options)
        dig = hashlib.sha256()
        for t in pd.traces():
            dig.update(t.x.tobytes())
            dig.update(t.y.tobytes())
        key = (dig.hexdigest(), pd.status, pp.version, tuple(r.text for r in pd.reasons), tuple(t.name for t in pd.traces()))              # the legend labels (target names) too
        if not force and pp.shown_key == key:
            return
        self._busy = True
        try:
            pp.show(pd, "CURRENT")
        finally:
            self._busy = False
        pp.shown_key = key

    def _schedule_plot(self, pid: str):
        self.controller.debouncer.call(("view", self.block, pid), lambda pid=pid: self._refresh_plot(pid))

    def _refresh_plot(self, pid: str):
        pp = self.plots[pid]
        if self.lazy and pid != self.visible_plot() and not pp.state_only:
            pp.shown_key = None                          # redrawn when its tab is selected (the state-only geometry is cheap and always current)
            return
        self._ensure_plot(pid, force=True)

    def plot_data(self, plot_id: str) -> CB.PlotData:
        """The PlotData of a plot for the displayed configuration and the plot's current options (a fresh call of the compute layer; what the figure shows when it is up to date)."""
        pp = self.plots[plot_id]
        if pp.state_only:
            return CB.s4_geometry(self.state, None, pp.options)
        return CB.plot_data(plot_id, self.state, self.display_results(), pp.options)

    def set_option(self, plot_id: str, name: str, value):
        self.plots[plot_id].set_option(name, value)

    def options(self, plot_id: str) -> dict:
        return dict(self.plots[plot_id].options)

    # ---------------------------------------------------------------- reaction to the controller / the store
    def _on_status(self):
        if self._busy:                                    # creating a figure view attaches it to the controller, which calls this hook again: the outer call finishes the work
            return
        for pp in self.plots.values():
            pp.relabel(self.state)
        self._sync_display()
        st = self.block_status()
        for pp in self.plots.values():                    # the status chip of every plot follows the block (a hidden tab shows it when it is opened)
            pp.update_status(st)
        self._status_line()
        self._tidy_badge()
        self.refresh_info()

    def _tidy_badge(self):
        """The badge of the block bar (lab_ui's text 'REFUSED: width_m: rx rectangular aperture: ...') says the parameter once and by the lab control that sets it (`tidy_reason`); the status
        and the reasons below it say the same. Only the wording changes: the status, the engine's message and its source are the controller's."""
        c = self.controller
        st = c.block_status(self.block)
        if st not in ("REFUSED", "NOT_EVALUATED") or getattr(self, "bar", None) is None:
            return
        txt = c._status_text(self.block, st)
        m = re.match(r"^([A-Za-z_][\w.\[\]]*): (.*)$", txt, re.S)
        if not m:
            return
        p, t = tidy_reason(m.group(1), m.group(2))
        new = f"{p}: {t}" if p else t
        if new != txt:
            self.bar.badge.value = U.chip_html(st, new)

    def _on_store(self, ch):
        paths = ch.paths
        changed = ch.changed
        down = L.downstream_of(self.block)
        why = getattr(self.controller, "_lab_view_b_reason", None)                      # a target operation names itself ('target t2 added'); a preset / reset / scale change does not
        if paths == ("state",) and why is not None and why[0] is ch.new:
            txt = why[1]
        elif paths == ("state",):
            txt = "configuration replaced (reset, preset or scale)"
        else:
            txt = "changed: " + ", ".join(paths[:4]) + (" ..." if len(paths) > 4 else "")
        later = [b for b in changed if b in down and b != self.block]
        self.n_changes += 1
        self.last_change = dict(paths=tuple(paths), changed=tuple(changed), mode=ch.new.mode, n=self.n_changes)
        own = "OBSOLETE" if self.block in changed else "unchanged"
        self.change_html.value = (f'<div style="font-size:88%;color:#333">[{self.n_changes}] {_esc(txt)} &rarr; blocks made obsolete ({_esc(ch.new.mode)}): <b>{_esc(", ".join(changed) or "none (display only)")}</b>; '
                                  f'this scope ({_esc(self.block)}): <b>{own}</b>; later blocks made obsolete: <b>{_esc(", ".join(later) or "none")}</b></div>')
        if ch.old.scale != ch.new.scale:
            self.rebuild_controls()
        if self.block == "B5":
            self._sync_slots()                           # B2a: the panel-local hiding follows the configuration (the controller refreshed the rows and their findings first)
        if self.block == "B4" and self.targets is not None:
            self.rows = self.targets.controls()           # R02b: the scope-4 controls are the editor's rows of the CURRENT target list (it reconciled them before this handler ran)
        if self.block == "B4":                           # the geometry reads the state only and costs a few milliseconds: it follows the edit at once (never a moment of an obsolete map)
            self._render_geometry()


    def validation_reasons(self) -> tuple:
        """`lab_chain.Reason` rows with the NAMED parameters of the validation of this block (the engine's support matrix and the lab rules): its own REFUSED / NOT_EVALUATED findings, or, when
        an upstream block blocks it, the findings of that block (the root cause first)."""
        rep = self.controller.report
        bs = rep.blocks[self.block]
        src, pre = (rep.blocks[bs.blocked_by], f"upstream {bs.blocked_by}: ") if bs.blocked_by else (bs, "")
        out = []
        for f in src.findings:
            if f.status in ("REFUSED", "NOT_EVALUATED") and not f.informational:
                p, t = tidy_reason(f.parameter, f"{f.id}: {f.summary}")                       # the parameter is named once, and by the lab control that sets it
                out.append(C.Reason(f.status, p or f.parameter, pre + t, f.source))
        return tuple(out)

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

    def _status_line(self):
        c, B = self.controller, self.block
        st = c.block_status(B)
        why = self.status_reason() if st != "NOT_COMPUTED" else ""
        cls, est = c.block_cost(B)
        hint = ""
        if cls == "run" and st in ("NOT_COMPUTED", "STALE"):
            hint = f' <span style="font-size:88%">cost class <b>run</b> (~{est:.2f} s, EMPIRICAL): press <b>Run</b> in the block bar; nothing is recomputed automatically.</span>'
        self.interaction = interaction_cost(c, B)                                       # compute AND drawing: lab_core declares the compute only
        self.status_text = f"{st}: {why}" if why else st
        self.status_html.value = (f'<div>{U.chip_html(st, why)}{hint}</div>'
                                  f'<div style="font-size:82%;color:#555">{_esc(self.interaction.text())}</div>')

    # ---------------------------------------------------------------- derived quantities, validity, physical vs equivalent
    def refresh_info(self):
        st = self.state
        res = self.display_results()
        out_b = res.get(self.block) if res else None
        status = self.block_status()
        m = self._memo
        if m is not None and m[0] is st and m[1] == status and m[2] is out_b:
            return
        self._memo = (st, status, out_b)
        try:
            self.derived_shown = dict(CB.derived_quantities(self.block, st, res))
            banner = ""
            if status != "CURRENT":                       # the quantities of an obsolete / missing / refused block result are not shown: only what reads the lab state remains
                banner = (f'<div style="margin:2px 0">{U.chip_html(status, self.status_reason())} <span style="font-size:88%">the quantities of the block result are not shown for this '
                          f'configuration (only the quantities that read the lab state remain)</span></div>')
            self.derived_widget.value = banner + derived_table_html(self.derived_shown)
        except Exception as exc:                          # recorded and displayed, never silent
            self.errors.append(("derived", f"{type(exc).__name__}: {exc}"))
            self.derived_shown = {}
            self.derived_widget.value = U.chip_html("ERROR", f"derived quantities: {type(exc).__name__}: {exc}")
        if self.physical_widget is not None:
            try:
                ph = CB.physical_vs_equivalent(st, res)
                rows = "".join(f'<tr><td style="padding:1px 8px"><code>{_esc(n)}</code></td><td style="padding:1px 8px">{derived_chip(d.status)}</td>'
                               f'<td style="padding:1px 8px">{_esc(d.value)}</td><td style="padding:1px 8px;font-size:85%;color:#555">{_esc(d.note)}</td></tr>' for n, d in ph.items())
                self.physical_widget.value = ('<table class="lab-physical" style="border-collapse:collapse;font-size:90%"><tr><th align="left">representation</th><th align="left">status</th>'
                                              f'<th align="left">what it is</th><th align="left">note</th></tr>{rows}</table>')
            except Exception as exc:
                self.errors.append(("physical", f"{type(exc).__name__}: {exc}"))
                self.physical_widget.value = U.chip_html("ERROR", f"{type(exc).__name__}: {exc}")
        try:
            self.validity_shown = TB.evaluate_validity(self.block, st)
            worst = TB.worst_status(self.validity_shown)
            self.validity_chip.value = (f'<div style="margin:2px 0">worst status of the predicates: <b>{_esc(worst)}</b> &mdash; OK is not a certificate: each predicate is a condition '
                                        f'of the models, evaluated on the displayed configuration.</div>')
            self.validity_widget.value = TB.validity_html(self.validity_shown)
        except Exception as exc:
            self.errors.append(("validity", f"{type(exc).__name__}: {exc}"))
            self.validity_shown = ()
            self.validity_widget.value = U.chip_html("ERROR", f"validity predicates: {type(exc).__name__}: {exc}")

    def derived(self) -> dict:
        """The derived quantities currently shown {name: lab_chain.Derived}."""
        return dict(self.derived_shown)

    def validity(self) -> tuple:
        """The validity predicates currently shown (tuple of lab_text_b.PredicateResult)."""
        return tuple(self.validity_shown)

    def run(self):
        """The explicit Run of this scope (the stale blocks registered upstream are computed first, in order)."""
        return self.controller.run(self.block)


# ====================================================================================================== construction helpers
def shared_runner(controller, runner=None):
    """The ChainRunner shared by the scope panels of a controller (created once and kept as `controller.chain_runner`). Its ResultCache may be the store's (the block results are BlockOut
    objects in both) or its own."""
    if runner is not None:
        controller.chain_runner = runner
        return runner
    r = getattr(controller, "chain_runner", None)
    if r is None:
        r = C.ChainRunner()
        controller.chain_runner = r
    return r


def make_scope_panel(block: str, controller, runner=None, **kw) -> ScopePanel:
    """The panel of one scope ('B4' targets, 'B5' reception, 'B6' mixer and I/Q)."""
    return ScopePanel(controller, block, runner=shared_runner(controller, runner), **kw)


def make_panels(controller, runner=None, blocks=BLOCKS_B, **kw) -> dict:
    """{block: ScopePanel} of scopes 4-6 on one controller and one chain runner."""
    r = shared_runner(controller, runner)
    return {b: ScopePanel(controller, b, runner=r, **kw) for b in blocks}


def scopes_tab(panels: dict):
    """A Tab of the scope panels (one tab per scope, titles from SCOPE_TITLES)."""
    _need()
    t = W.Tab(children=[p.widget for p in panels.values()])
    for i, b in enumerate(panels):
        t.set_title(i, SCOPE_TITLES[b])
    return U.tag(t, "view:scopes-4-6")


__all__ = ["LABEL", "VIEW_VERSION", "BLOCKS_B", "SCOPE_TITLES", "TAB_TITLES", "CONTROL_GROUPS", "ScopePanel", "PlotPanel", "OptionRow", "PlotFigureView", "TargetEditor", "make_scope_panel",
           "make_panels", "scopes_tab", "shared_runner", "option_availability", "format_value", "derived_chip", "derived_rows", "derived_table_html", "InteractionCost", "interaction_cost", "RENDER_S_PER_REPAINT", "CALLBACK_OVERHEAD_S",
           "COMPUTE_MARGIN", "REPAINTS_PER_EDIT"]

