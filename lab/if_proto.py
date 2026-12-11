"""FMCW EduSim - IF-scope PROTOTYPE of the designer's interface (FMCW_EduSim_mockup.html + FMCW_EduSim_prompt.md). SYNTHETIC. UI layer only.

Layout copied from the designer's HTML: a small header (title, scenario selector, Reset, Update), a navigation bar of nine blocks plus Compare, and ONE workspace with
a left column of essential controls (one collapsed Advanced section) and a right column of plot checkboxes, the selected plots, compact readouts and one
collapsed "Show relevant equations" panel. Only the IF block is functional; the other destinations show a short note and build nothing.

Science: every curve and readout comes from fmcwsim through the ACCEPTED IF code of ui_workspace/if_workspace.py (class IFWorkspace, UI Increment 1),
reused here by subclassing and never modified: validated edits (lab_core.set_field), the auto / run policy (lab_core.cost_class), CURRENT / STALE by the
engine block hash, lab_chain.ChainRunner for the B7 run and lab_compute_c.plot_data / derived_quantities('S7') for the plots and numbers. No signal, filter,
spectrum or estimate is computed in this module; it only arranges widgets and chooses which engine plots are drawn. Plots are interactive plotly figures
(if_plotly.py: zoom, pan, reset axes, hover values, legend click to show / hide a trace), built from the engine PlotData only.
Scenarios are unchanged engine presets (plus the accepted Fast IF demonstration scene of if_workspace.default_state)."""
from __future__ import annotations

import html
import math
import sys
import time

import ipywidgets as W
import numpy as np

from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L

from fmcwsim import lab_compute_b as B

import if_plotly as FP
import if_workspace as UI

_tag = UI._tag
_fmt_hz = UI._fmt_hz

SCOPES = ("Generator", "TX", "Propagation", "Targets", "RX", "Mixer", "IF", "ADC", "DSP", "Compare")
SCOPE_TITLES = {"Generator": "Signal generator / VCO", "TX": "Transmitter", "Propagation": "Propagation", "Targets": "Targets", "RX": "Receiver",
                "Mixer": "Mixer", "IF": "Analog IF filter", "ADC": "ADC", "DSP": "DSP", "Compare": "Compare"}
FUNCTIONAL = ("IF",)

# Scenario selector: (label, key, engine preset; None = the accepted Fast IF demonstration scene). Engine presets are loaded UNCHANGED (lab_core.preset_state).
REAL_C = "real c"
PRESETS = (
    ("FMCW sawtooth · 1 target at 1.5 m · lab-class example · real c", "saw_lab", "ref_sawtooth_real_single_lab_if"),
    ("FMCW sawtooth · 2 static targets (1 m, 3 m) · lab-class example · real c", "two_lab", "edusim_lab_like_sawtooth_EXAMPLE"),
    ("FMCW triangular · 1 target at 1.5 m · lab-class example · real c", "tri_lab", "ref_triangle_real_single_lab_if"),
    ("CW · target oscillating at 0.2 Hz · lab-class example · real c", "cw_lab", "ref_cw_real_single_lab_if"),
    ("SFCW · 1 target · scaled teaching scene (c = 1000 m/s)", "sfcw_scaled", "ref_sfcw_real_single_scaled_if"),
    ("Fast IF demonstration · 3 targets · scaled teaching scene (c = 1000 m/s)", "demo_scaled", None),
)
PRESET_BY_KEY = {k: (lab, name) for lab, k, name in PRESETS}
DEFAULT_PRESET = "saw_lab"


# Default density of the engine's analog time grid (record.oversample: dense grid = f_s x factor; 1 = the analog samples ARE the ADC samples). At factor 1 the
# lab-class sawtooth has 2000 Hz / 253 Hz ~ 8 samples per beat cycle, drawn as a visibly polygonal sinusoid; x2 gives ~16 real engine samples per cycle at about
# twice the run time. Scenes already dense (1 MHz) or slow (CW, 0.2 Hz motion at 40 Hz) keep x1. Changeable in Advanced; no sample is interpolated.
GRID_DEFAULT = {"saw_lab": 2, "two_lab": 1, "tri_lab": 2, "cw_lab": 1, "sfcw_scaled": 2, "demo_scaled": 2}
GRID_CHOICES = (("x1: ADC rate (fastest)", 1), ("x2: denser analog grid", 2), ("x4: finest (slowest)", 4))


def preset_state(key: str) -> L.LabState:
    """The engine LabState of a scenario: an unchanged engine preset (or the accepted demonstration scene) with only the analog-grid density of GRID_DEFAULT
    set through the engine's validated field record.oversample."""
    name = PRESET_BY_KEY[key][1]
    st = UI.default_state() if name is None else L.preset_state(name)
    g = GRID_DEFAULT.get(key, 1)
    return st if int(st.record.oversample) == g else L.set_field(st, "record.oversample", g)


FIELD_LABELS = {"if_chain.lpf_ripple_db": "Ripple", "if_chain.lpf_fc_hz": "Cutoff", "if_chain.hpf_fc_hz": "High-pass corner", "if_chain.gain_v": "IF gain",
                "if_chain.lpf_order": "Order", "if_chain.hpf_order": "High-pass order", "if_chain.lpf_family": "Filter family",
                "if_chain.hpf_family": "High-pass family", "record.oversample": "Analog time grid", "if_chain.post_sections": "Extra low-pass sections"}


def friendly_refusal(text: str):
    """(one concise sentence, kind) of an engine refusal: 'numerical' (a computation-accuracy limit of the engine, not a physical impossibility), 'design'
    (an unsupported filter design) or 'value' (a value outside the engine's accepted range). The complete engine text stays available under Details."""
    t = text or ""
    if "numerical error bound" in t or "output_tolerance" in t:
        return ("Numerical limit, not a physical impossibility: the engine cannot keep the computation-error bound of this filter output within its "
                "declared tolerance on the present analog time grid. A finer grid (Advanced → Analog time grid), a higher high-pass corner or a lower gain may "
                "avoid it; the tolerance itself is never relaxed."), "numerical"
    if "L-IF-FILTER-DESIGN" in t or "refuses this family" in t:
        return "This filter design is not supported by the engine (family / order / ripple combination, e.g. RC is first order only).", "design"
    m = __import__("re").match(r"\s*(?:Refused by the engine:\s*)?([\w.]+):\s*(must be [^,]+),\s*got (.+)$", t)
    if m:
        return f"Not accepted: {FIELD_LABELS.get(m.group(1), m.group(1))} {m.group(2)} (entered {m.group(3)}).", "value"
    return "The engine did not accept this configuration.", "other"


# Plot selector: (key, title, engine plot id, primary). Exactly five primary plots; the others sit in the collapsed "Additional plots" section.
PLOTS = (
    ("response", "Frequency response", "s7_response", True),
    ("time", "Input / output waveform", "s7_waveform", True),
    ("spectrum", "Input / output spectrum", "s7_spectrum", True),
    ("beat", "Beat frequency vs time", "s7_beat", True),
    ("spectrogram", "Time-frequency spectrogram", "s7_spectrogram", True),
    ("phase", "Phase response", "s7_phase_delay", False),
    ("gdelay", "Group delay", "s7_phase_delay", False),
    ("impulse", "Impulse response", "s7_impulse_step", False),
    ("step", "Step response", "s7_impulse_step", False),
    ("iq", "I/Q trajectory (before / after)", "s7_iq", False),
)
PLOT = {p[0]: p for p in PLOTS}
DEFAULT_SELECTION = ("response", "time")
THEORY_KEYS = ("response", "phase", "gdelay", "impulse", "step")    # functions of the IF controls alone: a bypassed filter shows them as a labelled design preview
SHOW_IO = (("Input and output", "Input and output"), ("Input only", "Input only"), ("Output only", "Output only"))
SG_SOURCE = (("Filter output", "Filter output"), ("Filter input", "Filter input"))
TIME_WINDOWS = (("Automatic (first 1 s)", "default"), ("First 100 ms", 0.1), ("First 1 s", 1.0), ("Whole record (slower)", "all"))
INIT_STATES = (("At rest", "rest"), ("Periodic steady state", "periodic"))
PREVIEW_NOTE = "DESIGN PREVIEW, NOT APPLIED: the filter is bypassed, so the mixer output reaches the ADC unchanged."
STALE_NOTE = "Drawn from the present settings (no run needed); the target beat markers return after Update."
RENDERER = "plotly_mimetype"                                   # JupyterLab / Notebook 7: plotly's mime extension inside a widget Output
FRAMED = "google.colab" in sys.modules                         # Colab: each figure in its own iframe (see IFPrototype._card)

# Equations panel: (equation, meaning, limits, notebook reference). The response equation of a family comes from the accepted IF tables.
EQ_INFO = {
    "response": (None, "Gain of the configured IF chain versus frequency; the dots mark the gain each target's theoretical beat meets.",
                 "Ideal analog design of the selected family (engine filter design); it depends on the controls only, so it updates before Update.",
                 "NB-C2 §F1.1 Magnitude across families"),
    "time": (UI.EQUATIONS["Time signal"], "The output is the mixer output convolved with the impulse response of the chain.",
             "Difference (beat) channel only: the engine excludes the mixer sum component (rule R-IF-TOTAL); the filter starts at rest.",
             "NB-C2 §F2.1 A low-pass on the mixer output · §F2.2 Memory horizon"),
    "spectrum": (UI.EQUATIONS["Spectrum"], "Every spectral line is multiplied by the response at its frequency: lines above the cutoff are attenuated, not removed.",
                 "Finite record: the line width follows from the record length; the dashed lines are the theoretical beats.",
                 "NB-C2 §F2.1 · §F2.4 What the cutoff choice costs"),
    "beat": (UI.EQUATIONS["Beat frequency"], "Dashed: theoretical beat of each target (truth side). Markers: the engine estimate from the filtered signal.",
             "Only the strongest line of each STFT segment is estimated; a real channel gives |f_b| without sign.",
             "NB-C1 §6 FMCW beat: magnitude and sign · NB-D §F3.1"),
    "spectrogram": (UI.EQUATIONS["Spectrogram"], "Each column is the spectrum of one windowed segment; a target appears as a ridge near its beat.",
                    "Frequency cell ≈ f_s / N_seg (zero padding only smooths); the time cell is the hop.",
                    "engine plot s7_spectrogram (fmcwsim.lab_compute_c); NB-C2 has no STFT section"),
    "phase": (UI.EQ_SIG[("Frequency response", "Phase")], "Phase shift of the chain; it lags more near and above the cutoff.",
              "Same ideal design as the magnitude response.", "NB-C2 §F1.2 Group delay"),
    "gdelay": (UI.EQ_SIG[("Frequency response", "Group delay")], "Delay of the signal envelope; a beat measurement inherits it from the filter.",
               "Same ideal design; flat well below the cutoff, peaking near it.", "NB-C2 §F1.2 Group delay"),
    # the two halves of the accepted impulse / step equation (if_workspace.EQUATIONS['Impulse / step'])
    "impulse": (r"$$h(t) = \mathcal{L}^{-1}\{H(s)\}$$", "Memory of the filter: how long an input keeps influencing the output.",
                "Ideal design of the chain; the Dirac weight, if any, is reported separately.", "NB-C2 §F1.3 Step response and settling"),
    "step": (r"$$s(t) = \int_0^t h(\tau)\,d\tau$$", "How fast and with what overshoot the output settles after a sudden change.",
             "Ideal design of the chain; the dotted line is the engine's 1 % settling time.", "NB-C2 §F1.3 Step response and settling"),
    "iq": (UI.EQUATIONS["I/Q trajectory"], "With an I/Q mixer each beat is a rotating phasor; the filter shrinks and delays tones above the cutoff.",
           "Needs an I/Q mixer; equal axis scales.", "NB-C2 §F3.5 I/Q with mismatched filters"),
}


CSS = """<style>
.pf-root{--ink:#172b3d;--muted:#64748b;--line:#dbe3ea;--acc:#176c9e;font-family:system-ui,"Segoe UI",sans-serif;color:var(--ink);background:#f3f6fa;max-width:1400px;width:100%;
 box-sizing:border-box;border-radius:12px;font-size:14px;color-scheme:light;
 /* the workspace is a light instrument panel in every host theme (Colab dark included): widget colour variables are fixed here */
 --jp-widgets-color:#172b3d;--jp-widgets-label-color:#172b3d;--jp-widgets-readout-color:#172b3d;--jp-widgets-input-color:#172b3d;
 --jp-widgets-input-background-color:#ffffff;--jp-widgets-input-border-color:#cdd9e3;--jp-widgets-slider-active-handle-color:#176c9e;
 --jp-ui-font-color0:#172b3d;--jp-ui-font-color1:#172b3d;--jp-ui-font-color2:#475569;--jp-content-font-color1:#172b3d;--jp-layout-color0:#ffffff;
 --jp-layout-color1:#ffffff;--jp-layout-color2:#eef2f6;--jp-border-color1:#cdd9e3;--colab-primary-text-color:#172b3d}
.pf-root .widget-label,.pf-root .widget-label-basic,.pf-root .widget-html,.pf-root .widget-html-content,.pf-root .widget-checkbox label,.pf-root label,
.pf-root .widget-readout{color:#172b3d}
.pf-root select,.pf-root input,.pf-root textarea{background:#fff;color:#172b3d;border-color:#cdd9e3}
.pf-root .lm-AccordionPanel-title,.pf-root .p-Collapse-header,.pf-root .jupyter-widget-Collapse-header{background:#f6f8fb;color:#176c9e}
.pf-root .widget-inline-hbox .widget-label{color:#334155}
.pf-hdr{background:#142c40;color:#fff;padding:14px 20px;border-radius:12px 12px 0 0}
.pf-brand{font-size:20px;font-weight:650;line-height:1.15;color:#fff}.pf-brand small{display:block;font-size:12px;font-weight:400;color:#b8d2e4}
.pf-main{padding:12px 16px 4px 16px}
.pf-notice{padding:7px 11px;background:#fff6df;color:#79571c;border-radius:7px;font-size:12px;margin-bottom:8px}
.pf-scene{font-size:11.5px;color:var(--muted);margin:2px 0 10px 2px}
.pf-bar{gap:7px;align-items:center;background:#fff;border:1px solid var(--line);border-radius:10px;padding:7px 10px;margin-bottom:4px}
.pf-bar .widget-dropdown select{border-radius:7px;height:30px}
.pf-pending{font-size:11.5px;color:#8a96a3;margin-left:auto;white-space:nowrap}
.pf-more{margin-top:6px;font-size:12px}.pf-more summary{cursor:pointer;color:var(--acc);font-weight:600}
.pf-more .pf-metrics{margin-top:6px}
.pf-det{font-size:11px;color:var(--muted);margin-top:2px}.pf-det summary{cursor:pointer;color:#5f7b93}
.pf-root .widget-button{border-radius:7px;border:1px solid #cdd9e3;background:#fff;color:var(--ink);font-size:13px}
.pf-root .widget-button.mod-primary{background:var(--acc);color:#fff;border-color:var(--acc)}
.pf-root .widget-button:disabled{opacity:.6}
.pf-nav{gap:6px;flex-wrap:wrap;margin:4px 0 12px 0}
.pf-nav .widget-button{flex:1 1 83px;min-width:83px;height:32px}
.pf-nav .widget-button.pf-sel{background:var(--acc);color:#fff;border-color:var(--acc);font-weight:600}
.pf-nav .widget-button.pf-off{color:#7b8794;background:#f8fafc}
.pf-ws{display:flex;flex-wrap:wrap;gap:13px;align-items:flex-start}
.pf-panel{background:#fff;border:1px solid var(--line);border-radius:12px;padding:12px 14px;box-sizing:border-box}
.pf-left{flex:0 0 292px;max-width:100%}.pf-right{flex:1 1 480px;min-width:0}
@media (max-width:760px){.pf-left{flex:1 1 100%}.pf-right{flex:1 1 100%}}
.pf-h2{font-size:17px;font-weight:650;margin:0 0 4px 0}.pf-intro{font-size:12.5px;color:var(--muted);margin-bottom:6px}
.pf-flabel{display:flex;justify-content:space-between;align-items:center;font-size:13px;font-weight:600;gap:6px;margin-top:8px}
.pf-flabel .pf-v{font-weight:500;color:#334155;font-variant-numeric:tabular-nums}
.pf-hint{font-size:11.5px;color:var(--muted);line-height:1.4}
.pf-grp{font-size:11px;text-transform:uppercase;letter-spacing:.4px;color:var(--muted);font-weight:600;margin:6px 0 0 0}
.pf-choices{gap:6px;flex-wrap:wrap;margin:6px 0 10px 0}
.pf-root .pf-choice{border:1px solid var(--line);border-radius:7px;padding:1px 8px 1px 6px;width:auto;margin:0;font-size:12px;background:#fff}
.pf-root .pf-choice.pf-on{background:#e8f3fa;border-color:#90bed8}
.pf-root .pf-choice.pf-na{opacity:.55}
.pf-plots{margin-top:2px}
.pf-plot{border:1px solid var(--line);border-radius:9px;padding:9px 10px;min-width:0;background:#fff;justify-content:flex-start}
.pf-plot h3{font-size:13.5px;margin:0 0 4px 0}.pf-plot img{width:100%;height:auto}
.pf-note{font-size:11px;color:var(--muted);line-height:1.45;margin-top:2px}
.pf-empty{padding:30px;text-align:center;color:var(--muted)}
.pf-msgc{padding:28px 18px;text-align:center;color:#5f6b7a;font-size:13px;line-height:1.5;background:#fafbfc;border-radius:6px;min-height:120px}
.pf-msgc.bad{color:#8f1d1d;background:#fff6f6}
.pf-root .pf-addl{margin:0 0 10px 0}
.pf-plot .widget-output{min-width:0}
.pf-plot .js-plotly-plot,.pf-plot .plotly-graph-div{height:340px}
.pf-plot .pf-h420 .js-plotly-plot,.pf-plot .pf-h420 .plotly-graph-div{height:420px}
.pf-metrics{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.pf-metric{padding:7px 11px;border-radius:7px;background:#eef4f8;min-width:118px}.pf-metric b{display:block;font-size:17px;font-variant-numeric:tabular-nums}
.pf-metric small{font-size:11px;color:var(--muted)}.pf-metric i{display:block;font-style:normal;font-size:10.5px;color:#8a96a3}
.pf-chip{display:inline-flex;align-items:center;gap:6px;padding:2px 9px;border:1px solid var(--line);border-radius:12px;background:#fff;font-size:12px;color:var(--ink);white-space:nowrap}
.pf-dot{width:8px;height:8px;border-radius:50%;display:inline-block;background:#168477}.pf-dot.stale{background:#b7791f}.pf-dot.bad{background:#c92a2a}
.pf-dot.off{background:#9aa4b1}.pf-dot.cond{background:#fff;border:2px solid #b7791f;width:6px;height:6px}
.pf-warn{font-size:12.5px;line-height:1.45;border-radius:6px;padding:5px 9px;margin:4px 0;background:#fff8e6;color:#7a5410;border:1px solid #f0dfb0}
.pf-warn.bad{background:#fff1f1;color:#8f1d1d;border-color:#f3caca}.pf-warn summary{cursor:pointer;color:var(--acc)}
.pf-eqb{margin:6px 0 10px 0}.pf-eqt{font-size:11.5px;color:var(--muted);font-weight:600}.pf-eqm{font-size:12.5px}.pf-eql,.pf-eqr{font-size:11.5px;color:var(--muted)}
.pf-root .jupyter-widget-Accordion .lm-AccordionPanel-title,.pf-root .p-Collapse-header{color:var(--acc);font-weight:600}
.pf-foot{font-size:11.5px;color:var(--muted);padding:8px 16px 0 16px}
.pf-root .ws-attr{font-size:11.5px;color:#5f6b7a;padding:6px 16px 10px 16px;margin-top:4px;border-top:1px solid var(--line)}
.pf-placeholder{padding:22px;color:#334155;font-size:13.5px;line-height:1.6}
</style>"""


def _box(children, cls, vertical=False, **layout):
    b = (W.VBox if vertical else W.Box)(children, layout=W.Layout(**layout))
    for c in cls.split():
        b.add_class(c)
    return b


class IFPrototype(UI.IFWorkspace):
    """The IF-scope prototype. `widget` is the single root; `state` the LabState; `run` the last ChainRun (engine), `n_runs` counts chain runs."""

    def __init__(self, preset: str = DEFAULT_PRESET):
        # attributes used by the accepted IFWorkspace engine / drawing methods (its __init__ builds the accepted layout, so it is not called)
        self.preset = preset
        self.state = preset_state(preset)
        self.runner = C.ChainRunner()
        self.run = None
        self.view = "Frequency response"
        self.message = ""
        self.compute_s = None
        self._muted = False
        self.if_sig = {}
        self.if_zoom = "default"
        self.if_sections = "default"
        self.if_stft = {"segment": 0, "hop": 0, "window": "hann"}
        self._if_cache = {}
        # prototype state (display choices only: never an engine edit)
        self.block = "IF"
        self.selection = {"IF": list(DEFAULT_SELECTION)}         # kept per block while navigating
        self.show_io = "Input and output"
        self.sg_source = "Filter output"
        self.n_runs = 0
        self.n_renders = 0
        self._cards = {}                                          # plot key -> (card, output, message, note); created only when the plot is first selected
        self._shown = {}                                          # plot key -> cache key of what its card shows (an unchanged plot is never re-sent)
        self.figs = {}                                            # plot key -> the plotly figure (or message) last shown
        self.timings = {}                                         # measured durations (s) of the last run / render
        self._build()
        self._compute()
        self._render()

    # ------------------------------------------------------------------ widgets
    def _build(self):
        def st_full():
            return W.Layout(width="100%")     # one Layout per widget: a shared Layout would hide every widget when one row is hidden
        # dark header: the title only (as in the mockup); a light toolbar underneath: scenario, Reset, Update, concise status, discreet pending note
        hdr = _box([W.HTML('<div class="pf-brand">FMCW EduSim<small>Virtual radar laboratory · IF-scope prototype</small></div>')], "pf-hdr")
        self.w_preset = _tag(W.Dropdown(options=[(lab, k) for lab, k, _ in PRESETS], value=self.preset, layout=W.Layout(width="430px", max_width="100%")), "pf-preset")
        self.w_reset = _tag(W.Button(description="Reset", layout=W.Layout(width="80px"), tooltip="Restore the selected scenario (engine preset) and the default plots"), "pf-reset")
        self.w_run = _tag(W.Button(description="Update ▸", button_style="primary", layout=W.Layout(width="120px"),
                                   tooltip="Run the IF chain with the present settings (engine policy: expensive blocks wait for Update)"), "pf-run")
        self.w_status = _tag(W.HTML(), "pf-status")
        self.w_files = _tag(W.HTML('<span class="pf-pending" title="Not connected in this prototype: no scenario file is saved, loaded or exported.">'
                                   'Save / load / export: not available</span>'), "pf-files")
        self.w_files.layout.margin = "0 0 0 auto"
        bar = _box([self.w_preset, self.w_reset, self.w_run, self.w_status, self.w_files], "pf-bar", display="flex", flex_flow="row wrap", align_items="center")
        # the ONE statement of provenance and SYNTHETIC status (not repeated on the plots)
        self.w_notice = W.HTML('<div class="pf-notice">Prototype of the designer\'s interface · only the <b>IF</b> block is functional · every curve and number is '
                               'computed by fmcwsim · SYNTHETIC (computed does not mean certified).</div>')
        self.w_scene = _tag(W.HTML(), "pf-scene")

        self._nav = {}
        for b in SCOPES:
            btn = _tag(W.Button(description=b, layout=W.Layout(width="auto")), f"pf-nav-{b}")
            btn.tooltip = "Analog IF filter (functional)" if b in FUNCTIONAL else "Not built in this prototype (pending the researcher's approval of the IF layout)"
            if b not in FUNCTIONAL:
                btn.add_class("pf-off")
            btn.on_click(lambda _b, b=b: self.select(b))
            self._nav[b] = btn
        nav = _box(list(self._nav.values()), "pf-nav", display="flex", flex_flow="row wrap")

        # left column: essential controls + one collapsed Advanced section
        ic = self.state.if_chain
        self._labels = {}

        def head(key, label):
            h = W.HTML()
            self._labels[key] = (h, label)
            return h

        self.w_enable = _tag(W.Checkbox(value=ic.enabled, description="Filter enabled (off = bypass)", indent=False, layout=st_full()), "pf-enable")
        self.w_family = _tag(W.Dropdown(options=[("Butterworth", "butterworth"), ("Chebyshev I", "chebyshev1"), ("Bessel", "bessel"), ("RC (first order)", "rc")],
                                        value=ic.lpf_family, layout=st_full()), "pf-family")
        self.w_type = _tag(W.Dropdown(options=[("Low-pass (LPF)", "lpf"), ("High-pass + low-pass (cascade)", "cascade")], value="cascade" if ic.hpf_enabled else "lpf",
                                      layout=st_full()), "pf-type")
        self.w_type_hint = W.HTML('<div class="pf-hint">A high-pass alone is not an engine option: the low-pass section is always present.</div>')
        self.w_order = _tag(W.IntSlider(value=ic.lpf_order, min=1, max=10, readout=False, continuous_update=False, layout=st_full()), "pf-order")
        self.w_order_hint = W.HTML()
        self.w_fc = _tag(W.FloatLogSlider(value=ic.lpf_fc_hz, base=10, min=1, max=3, step=0.01, readout=False, continuous_update=False,
                                          layout=W.Layout(width="auto", flex="1 1 auto")), "pf-cutoff")
        self.w_fc_num = _tag(W.BoundedFloatText(value=ic.lpf_fc_hz, min=1e-6, max=1e12, step=1.0, layout=W.Layout(width="92px")), "pf-cutoff-num")
        self.w_hfc = _tag(W.FloatLogSlider(value=ic.hpf_fc_hz, base=10, min=0, max=2, step=0.01, readout=False, continuous_update=False,
                                           layout=W.Layout(width="auto", flex="1 1 auto")), "pf-hpf-cutoff")
        self.w_hfc_num = _tag(W.BoundedFloatText(value=ic.hpf_fc_hz, min=1e-6, max=1e12, step=1.0, layout=W.Layout(width="92px")), "pf-hpf-cutoff-num")
        self.w_gain = _tag(W.FloatLogSlider(value=ic.gain_v, base=10, min=-1, max=2, step=0.01, readout=False, continuous_update=False, layout=st_full()), "pf-gain")
        self._hfc_row = W.VBox([head("hfc", "High-pass corner (Hz)"), W.HBox([self.w_hfc, self.w_hfc_num], layout=W.Layout(align_items="center"))])
        basic = [W.HTML('<div class="pf-h2">Parameters</div>'), self.w_enable,
                 head("family", "Filter family"), self.w_family,
                 head("type", "Filter type"), self.w_type, self.w_type_hint,
                 head("order", "Order"), self.w_order, self.w_order_hint,
                 head("fc", "Cutoff f<sub>c</sub> (Hz)"), W.HBox([self.w_fc, self.w_fc_num], layout=W.Layout(align_items="center")),
                 self._hfc_row,
                 head("gain", "IF gain"), self.w_gain]

        sty = {"description_width": "150px"}
        self.w_ripple = _tag(W.BoundedFloatText(value=ic.lpf_ripple_db, min=0.0, max=20.0, step=0.1, description="Ripple (dB)", style=sty, layout=st_full()), "pf-ripple")
        self.w_hfam = _tag(W.Dropdown(options=[("Butterworth", "butterworth"), ("Bessel", "bessel"), ("RC (first order)", "rc")], value=ic.hpf_family,
                                      description="High-pass family", style=sty, layout=st_full()), "pf-hpf-family")
        self.w_hord = _tag(W.Dropdown(options=list(range(1, 11)), value=ic.hpf_order, description="High-pass order", style=sty, layout=st_full()), "pf-hpf-order")
        self.w_post = _tag(W.Dropdown(options=[0, 1, 2, 3], value=ic.post_sections, description="Extra low-pass sections", style=sty, layout=st_full()), "pf-post")
        self.w_init = _tag(W.Dropdown(options=INIT_STATES, value=ic.initial_state, description="Filter initial state", style=sty, layout=st_full()), "pf-init")
        self.w_grid = _tag(W.Dropdown(options=GRID_CHOICES, value=int(self.state.record.oversample), description="Analog time grid", style=sty, layout=st_full()), "pf-grid")
        self.w_show = _tag(W.Dropdown(options=SHOW_IO, value=self.show_io, description="Signals shown", style=sty, layout=st_full()), "pf-show")
        self.w_twin = _tag(W.Dropdown(options=TIME_WINDOWS, value="default", description="Time window", style=sty, layout=st_full()), "pf-twin")
        self.w_sgsrc = _tag(W.Dropdown(options=SG_SOURCE, value=self.sg_source, description="Spectrogram of", style=sty, layout=st_full()), "pf-sgsrc")
        self.w_seg = _tag(W.BoundedIntText(value=0, min=0, max=1 << 20, description="STFT segment (0 = auto)", style=sty, layout=st_full()), "pf-seg")
        self.w_hop = _tag(W.BoundedIntText(value=0, min=0, max=1 << 20, description="STFT hop (0 = auto)", style=sty, layout=st_full()), "pf-hop")
        self.w_win = _tag(W.Dropdown(options=list(UI.IF_WINDOWS), value="hann", description="STFT window", style=sty, layout=st_full()), "pf-win")
        def arow(w):
            """Label above a full-width control (the narrow column cannot hold a label and a readable dropdown side by side). The row is hidden with its control."""
            lab, w.description = w.description, ""
            w.style.description_width = "0px"
            row = W.VBox([W.HTML(f'<div class="pf-flabel" style="margin-top:6px;font-weight:500">{lab}</div>'), w])
            self._arows[w] = row
            return row
        self._arows = {}
        self.w_adv = _tag(W.Accordion(children=[W.VBox([W.HTML('<div class="pf-grp">Filter (engine settings)</div>')]
                                                       + [arow(w) for w in (self.w_ripple, self.w_hfam, self.w_hord, self.w_post, self.w_init, self.w_grid)]
                                                       + [W.HTML('<div class="pf-grp">Display (no recomputation)</div>')]
                                                       + [arow(w) for w in (self.w_show, self.w_twin, self.w_sgsrc, self.w_seg, self.w_hop, self.w_win)])],
                                      selected_index=None, layout=W.Layout(margin="12px 0 0 0")), "pf-advanced")
        self.w_adv.set_title(0, "Advanced settings")
        self._if_left = W.VBox(basic + [self.w_adv])
        self.w_left_other = W.HTML()
        left = _box([self._if_left, self.w_left_other], "pf-panel pf-left", vertical=True, flex="1 0 292px", max_width="100%")

        # right column: title, status, message, plot checkboxes, plots, readouts, equations
        self.w_title = _tag(W.HTML(), "pf-title")
        self.w_msg = _tag(W.HTML(), "pf-message")
        self._chk = {}
        chips, extra = [W.HTML('<span class="pf-grp" style="margin:0 4px 0 0">Plots</span>')], []
        for key, title, _pid, primary in PLOTS:
            cb = _tag(W.Checkbox(value=key in self.selection["IF"], description=title, indent=False, layout=W.Layout(width="auto")), f"pf-chk-{key}")
            cb.add_class("pf-choice")
            cb.observe(lambda c, key=key: self._on_choice(key, c["new"]), "value")
            self._chk[key] = cb
            (chips if primary else extra).append(cb)
        self.w_choices = _box(chips, "pf-choices", display="flex", flex_flow="row wrap", align_items="center")
        self.w_addl = _tag(W.Accordion(children=[_box(extra, "pf-choices", display="flex", flex_flow="row wrap", align_items="center")], selected_index=None), "pf-additional")
        self.w_addl.set_title(0, "Additional plots")
        self.w_addl.add_class("pf-addl")
        self.w_plots = _tag(W.GridBox([], layout=W.Layout(grid_template_columns="repeat(auto-fit, minmax(min(100%, 460px), 1fr))", grid_gap="12px", width="100%")), "pf-plots")
        self.w_plots.add_class("pf-plots")
        self.w_empty = W.HTML('<div class="pf-empty">Select a plot.</div>')
        self.w_metrics = _tag(W.HTML(), "pf-metrics")
        self.w_eq = _tag(W.HTMLMath(), "pf-eq")
        self.w_eqs = _tag(W.Accordion(children=[self.w_eq], selected_index=None, layout=W.Layout(margin="12px 0 0 0")), "pf-equations")
        self.w_eqs.set_title(0, "Show relevant equations")
        self._if_right = W.VBox([self.w_msg, self.w_choices, self.w_addl, self.w_plots, self.w_empty, self.w_metrics, self.w_eqs])
        self.w_right_other = _tag(W.HTML(), "pf-placeholder")
        right = _box([self.w_title, self._if_right, self.w_right_other], "pf-panel pf-right", vertical=True, flex="999 1 480px", min_width="0")

        # the classic wrapping sidebar: side by side when the notebook is wide, stacked (controls first, full width) when it is narrow
        ws = _box([left, right], "pf-ws", display="flex", flex_flow="row wrap", align_items="flex-start", width="100%")
        foot = W.HTML('<div class="pf-foot">One block visible at a time · plots are drawn only when selected.</div>')
        main = _box([self.w_notice, bar, self.w_scene, nav, ws], "pf-main", vertical=True)
        self.widget = _tag(W.VBox([W.HTML(CSS), hdr, main, foot, W.HTML(UI.ATTRIBUTION_HTML)]), "pf-root")
        self.widget.add_class("pf-root")

        # engine edits (validated by lab_core.set_field; a refusal keeps the previous state and is reported)
        self.w_enable.observe(lambda c: self._edit("if_chain.enabled", bool(c["new"])), "value")
        self.w_family.observe(lambda c: self._on_family(c["new"]), "value")
        self.w_type.observe(lambda c: self._edit("if_chain.hpf_enabled", c["new"] == "cascade"), "value")
        self.w_order.observe(lambda c: self._edit("if_chain.lpf_order", int(c["new"])), "value")
        for w_ in (self.w_fc, self.w_fc_num):
            w_.observe(lambda c: self._edit("if_chain.lpf_fc_hz", float(c["new"])), "value")
        for w_ in (self.w_hfc, self.w_hfc_num):
            w_.observe(lambda c: self._edit("if_chain.hpf_fc_hz", float(c["new"])), "value")
        self.w_gain.observe(lambda c: self._edit("if_chain.gain_v", float(c["new"])), "value")
        self.w_ripple.observe(lambda c: self._edit("if_chain.lpf_ripple_db", float(c["new"])), "value")
        self.w_hfam.observe(lambda c: self._edit("if_chain.hpf_family", c["new"]), "value")
        self.w_hord.observe(lambda c: self._edit("if_chain.hpf_order", int(c["new"])), "value")
        self.w_post.observe(lambda c: self._edit("if_chain.post_sections", int(c["new"])), "value")
        self.w_init.observe(lambda c: self._on_init(c["new"]), "value")
        self.w_grid.observe(lambda c: self._edit("record.oversample", int(c["new"])), "value")
        # display choices (never an engine edit, never a chain run)
        self.w_show.observe(lambda c: self._on_display("show_io", c["new"]), "value")
        self.w_twin.observe(lambda c: self._on_display("if_zoom", c["new"]), "value")
        self.w_sgsrc.observe(lambda c: self._on_display("sg_source", c["new"]), "value")
        for w_, k in ((self.w_seg, "segment"), (self.w_hop, "hop"), (self.w_win, "window")):
            w_.observe(lambda c, k=k: self._on_stft(k, c["new"]), "value")
        self.w_preset.observe(lambda c: self._on_preset(c["new"]), "value")
        self.w_run.on_click(lambda _: self.update())
        self.w_reset.on_click(lambda _: self.reset())

    # ------------------------------------------------------------------ engine edits and runs
    def _edit(self, path, value):
        self._edits([(path, value)])

    def _edits(self, pairs):
        """Validated LabState edits (lab_core.set_field), applied together; a refusal keeps the previous state, names the engine reason and resets the widgets."""
        if self._muted:
            return
        st = self.state
        try:
            for p, v in pairs:
                st = L.set_field(st, p, v)
        except L.LabRefusal as e:
            self.message = f"Refused by the engine: {e}"
            self._render()
            return
        self.message = ""
        self.state = st
        if self.auto():
            self._compute()
        self._render()

    def _on_family(self, fam):
        """An RC low-pass is first order only (engine design rule L-IF-FILTER-DESIGN): choosing RC also sets the order to 1, and the order control is disabled."""
        self._edits([("if_chain.lpf_family", fam)] + ([("if_chain.lpf_order", 1)] if fam == "rc" else []))

    def _compute(self, force=False):
        if hasattr(self, "w_status"):
            self.w_status.value = '<span class="pf-chip"><span class="pf-dot stale"></span>Computing…</span>'
        super()._compute(force)
        self.n_runs += 1
        self.timings["run_s"] = self.compute_s

    def _on_init(self, value):
        """Filter initial state. 'periodic' needs the input period: the sweep repetition period of the scene is used (engine field if_chain.period_s)."""
        pairs = [("if_chain.initial_state", value)]
        try:
            tr = float(self.state.generator.t_rep_s)
        except Exception:
            tr = float("inf")
        if value == "periodic" and math.isfinite(tr) and tr > 0:
            pairs.append(("if_chain.period_s", tr))
        self._edits(pairs)

    def update(self):
        """The Update button: run the IF chain for the present settings (explicit run)."""
        self._compute(force=True)
        self._render()

    def reset(self):
        """Restore the selected scenario's engine preset, the default plots and the default display choices; collapse Advanced and the equations."""
        self.state = preset_state(self.preset)
        self.message = ""
        self.selection["IF"] = list(DEFAULT_SELECTION)
        self.show_io, self.sg_source, self.if_zoom = "Input and output", "Filter output", "default"
        self.if_stft = {"segment": 0, "hop": 0, "window": "hann"}
        self.w_adv.selected_index = None
        self.w_eqs.selected_index = None
        self.w_addl.selected_index = None
        self._compute()
        self._render()

    def _on_preset(self, key):
        if self._muted:
            return
        self.preset = key
        self.state = preset_state(key)
        self.message = ""
        self._compute()                     # a scenario change loads the whole engine preset and runs it once
        self._render()

    def select(self, block):
        """Show one block. Only IF is functional; the other destinations build nothing (a short note) and keep the IF state and plot selection."""
        self.block = block
        self._render()

    def _on_choice(self, key, on):
        if self._muted:
            return
        sel = [k for k, *_ in PLOTS if (k in self.selection["IF"] and k != key) or (k == key and on)]
        self.selection["IF"] = sel
        self._render_plots()                # a display choice: never reruns the chain
        self._render_equations()
        self._sync_choices()

    def _on_display(self, attr, value):
        if self._muted:
            return
        setattr(self, attr, value)
        self._render_plots()

    def _on_stft(self, key, value):
        if self._muted:
            return
        self.if_stft[key] = value
        self._render_plots()

    # ------------------------------------------------------------------ data windows (display only)
    def data_window(self):
        """(t0, t1) in s of the time samples sent to the waveform plot, or None for the whole record (a display choice; the engine arrays are not altered)."""
        z, rec = self.if_zoom, self.state.record
        T = rec.n_samples / rec.fs_hz
        if z == "all":
            return None
        return (0.0, min(T, 1.0 if z == "default" else float(z)))

    def initial_view(self):
        """(t0, t1) in s of the initial x range of the waveform: 3 sweep periods (FMCW / SFCW) inside the data window; None = the whole data window."""
        g = self.state.generator
        try:
            tr = float(g.t_rep_s)
        except Exception:
            tr = float("inf")
        w = self.data_window()
        end = w[1] if w is not None else self.state.record.n_samples / self.state.record.fs_hz
        return None if (g.kind == "cw" or not math.isfinite(tr) or tr <= 0 or 3 * tr >= end) else (0.0, 3 * tr)
    def _if_pd(self, pid):
        """Engine plot data. The response, phase / group delay and impulse / step plots depend on the IF controls only: while the run is STALE they are drawn
        from the present settings without the obsolete run (lab_compute_c.plot_data with no results), so a cutoff change shows at once; the target beat
        markers need the run and return after Update."""
        if pid in UI.IF_THEORY_PIDS and not self.current():
            saved, self.run = self.run, None
            try:
                return super()._if_pd(pid)
            finally:
                self.run = saved
        return super()._if_pd(pid)

    def _available(self, key):
        """(available, reason): only the I/Q trajectory depends on the scene (engine plot s7_iq needs an I/Q mixer); the engine reports every other limit."""
        if key == "iq" and self.state.mixer.architecture != "iq":
            return False, "Needs an I/Q mixer: this scene's mixer has one real channel (no Q branch)."
        return True, ""

    def _visible_keys(self):
        return [k for k in self.selection["IF"] if self._available(k)[0]]

    def _build_figure(self, key, pd):
        if key == "response":
            return FP.response(self, pd)
        if key in ("phase", "gdelay"):
            return FP.phase(self, pd, key == "gdelay")
        if key in ("impulse", "step"):
            return FP.impulse_step(self, pd, key == "step")
        if key == "time":
            return FP.waveform(self, pd, self.data_window(), self.initial_view())
        if key == "spectrum":
            return FP.spectrum(self, pd)
        if key == "beat":
            return FP.beat(self, pd)
        if key == "spectrogram":
            return FP.spectrogram(self, pd)
        return FP.iq(self, pd, self.initial_view() or self.data_window())

    def plot_figure(self, key):
        """(plotly figure or message text, notes [(kind, text)]) of one plot, from the engine result held by the workspace. Never a result of other settings:
        a run-class plot of a STALE state is a message; a refusal / not-applicable status of the engine is a message naming the engine reason."""
        pid, ic, cur = PLOT[key][2], self.state.if_chain, self.current()
        self.view, self.if_sig["Spectrogram"] = "Spectrogram", self.sg_source          # the accepted option mapper reads the spectrogram source from here
        if not ic.enabled:
            if key in ("time", "spectrum"):
                # the mixer output reaches the ADC unchanged: it is shown from the engine's mixer (B6) results, only when they match the present mixer settings
                b6 = self.run.blocks.get("B6") if self.run is not None else None
                if b6 is None or b6.status != "EVALUATED" or L.block_hash(self.run.state, "B6") != L.block_hash(self.state, "B6"):
                    return "Settings changed — press Update to compute the mixer output. (No result of the previous settings is shown as current.)", []
                if key == "time":
                    return FP.bypass_waveform(self, self.data_window(), self.initial_view())
                try:
                    pd6 = B.plot_data("s6.spectra", self.run.state, self.run, {"scale": "linear", "inputs": False})
                except Exception as e:
                    return f"The engine could not evaluate the mixer-output spectrum: {type(e).__name__}", []
                if pd6.status != "EVALUATED":
                    return f"{pd6.status}: " + "; ".join(r.text for r in pd6.reasons), []
                return FP.bypass_spectrum(self, pd6)
            if key not in THEORY_KEYS:
                # beat / spectrogram / I/Q: the engine's IF estimators analyse the IF-chain output and are not evaluated without the chain (engine status
                # NOT_REQUESTED); no filtered signal is fabricated
                return ("Filter bypassed: the engine's IF beat estimator and spectrogram analyse the IF-chain output, so they are not evaluated without the chain. "
                        "The waveform and spectrum show the mixer output = ADC input."), []
            saved, self.state = self.state, L.set_field(self.state, "if_chain.enabled", True)      # the configured (NOT applied) design, labelled as a preview
            self._if_cache = {}
            try:
                pd = self._if_pd(pid)
                fig, notes = self._build_figure(key, pd) if not isinstance(pd, Exception) and pd.status == "EVALUATED" else (None, [])
            finally:
                self.state, self._if_cache = saved, {}
            if fig is None:
                return "The engine could not draw the design preview of the bypassed filter.", []
            fig.add_annotation(text="PREVIEW · NOT APPLIED<br>(filter bypassed)", xref="paper", yref="paper", x=0.5, y=0.45, showarrow=False,
                               font=dict(size=16, color="#b7791f"), opacity=0.85, bgcolor="rgba(255,255,255,0.7)")
            for tr in fig.data:
                tr.opacity = 0.55
            return fig, [("warn", PREVIEW_NOTE)] + notes
        if pid not in UI.IF_THEORY_PIDS and not cur:
            return "Settings changed — press Update to compute the IF chain. (No result of the previous settings is shown as current.)", []
        pd = self._if_pd(pid)
        if isinstance(pd, Exception):
            return f"The engine could not evaluate this view: {type(pd).__name__}: {pd}", []
        if pd.status == "REFUSED":
            return "Not computed: the engine refused this configuration (see the message above).", [("tech", pd.reason)]
        if pd.status != "EVALUATED":
            return f"{pd.status}: {pd.reason}", []
        fig, notes = self._build_figure(key, pd)
        if pid in UI.IF_THEORY_PIDS and not cur:
            notes = [("warn", STALE_NOTE)] + notes
        return fig, notes
    # ------------------------------------------------------------------ rendering
    def _render(self):
        self.n_renders += 1
        self._if_cache = {}
        self._sync_widgets()
        self._render_header()
        is_if = self.block in FUNCTIONAL
        for b, btn in self._nav.items():
            if b == self.block:
                btn.add_class("pf-sel")
            else:
                btn.remove_class("pf-sel")
        self._if_left.layout.display = None if is_if else "none"
        self._if_right.layout.display = None if is_if else "none"
        self.w_left_other.layout.display = "none" if is_if else None
        self.w_right_other.layout.display = "none" if is_if else None
        if not is_if:
            t = SCOPE_TITLES[self.block]
            self.w_title.value = f'<div class="pf-h2">{"Global scope — Compare" if self.block == "Compare" else t}</div>'
            self.w_left_other.value = '<div class="pf-h2">Parameters</div><div class="pf-hint">No controls: this block is not part of the prototype.</div>'
            self.w_right_other.value = (f'<div class="pf-placeholder"><b>{html.escape(t)}</b> is not built in this prototype. Only the IF scope is functional until the '
                                        'researcher approves this layout; the IF settings and plot selection are kept. The accepted integrated workspace '
                                        '(LAB-WS_integrated.ipynb) is unchanged.</div>')
            return
        self.w_title.value = ('<div class="pf-h2">Scope 7 — Analog IF filter</div><div class="pf-intro">Change the filter and observe its effect on the real engine '
                              'signals: the response updates at once; time signals and spectra follow the chain run.</div>')
        self._render_message()
        self._render_plots()
        self._render_metrics()
        self._render_equations()

    def _render_header(self):
        cur = self.current()
        b7 = self.run.blocks.get("B7") if self.run is not None else None
        if cur and b7 is not None and b7.status == "REFUSED":
            chip = '<span class="pf-dot bad"></span>REFUSED by the engine'
        elif cur:
            chip = '<span class="pf-dot"></span>CURRENT'
        else:
            chip = '<span class="pf-dot stale"></span>STALE · press Update'
        vd, vtext, vtip = self._validity()
        self.w_status.value = (f'<span class="pf-chip lab-tag-pf-currency">{chip}</span> '
                               f'<span class="pf-chip" title="{html.escape(vtip)}"><span class="pf-dot {vd}"></span>{html.escape(vtext)}</span>')
        self.w_run.disabled = cur
        self.w_run.description = "Up to date ✓" if cur else "Update ▸"
        st = self.state
        rec = st.record.n_samples / st.record.fs_hz
        name = PRESET_BY_KEY[self.preset][1] or f"{UI.SCENARIO_PRESET} (accepted Fast IF demonstration edits)"
        scaled = st.scale == "scaled_educational"
        c_txt = f"{st.propagation.c_mps:,.0f}".replace(",", " ")
        n_t = len(st.targets.enabled)
        self.w_scene.value = (f'<div class="pf-scene">Scenario: engine preset <code>{html.escape(name)}</code> · '
                              f'{"<b>SCALED teaching scene</b>" if scaled else "lab-class EXAMPLE values (not measurements)"} · c = {c_txt} m/s · '
                              f'{n_t} target{"s" if n_t != 1 else ""} · record {rec:g} s · {st.mixer.architecture} mixer · analog grid '
                              f'{_fmt_hz(st.record.fs_hz * int(st.record.oversample))} (x{int(st.record.oversample)} the ADC rate)</div>')

    def _render_message(self):
        cur = self.current()
        b7 = self.run.blocks.get("B7") if self.run is not None else None
        if self.message or (cur and b7 is not None and b7.status == "REFUSED" and b7.reasons):
            # ONE concise, actionable sentence; the complete engine diagnostic (with internal parameter names) under Details
            full = self.message or "; ".join(r.text for r in b7.reasons)
            short, kind = friendly_refusal(full)
            cls = "pf-warn" if kind == "numerical" else "pf-warn bad"
            self.w_msg.value = (f'<div class="{cls} lab-tag-pf-refusal" data-kind="{kind}">⚠ {html.escape(short)}'
                                f'<details><summary>Details</summary>{html.escape(full)}</details></div>')
        elif not cur:
            self.w_msg.value = ('<div class="pf-warn">Settings changed: the response is already updated; time signals, spectra, beat and spectrogram '
                                'need <b>Update</b> (no result of the previous settings is shown as current).</div>')
        else:
            self.w_msg.value = ""

    def _sync_choices(self):
        was, self._muted = self._muted, True
        try:
            for key, cb in self._chk.items():
                ok, why = self._available(key)
                cb.disabled = not ok
                cb.value = ok and key in self.selection["IF"]
                cb.description = PLOT[key][1] + ("" if ok else " · N/A")
                UI._set_tip(cb, why or None)
                (cb.add_class if cb.value else cb.remove_class)("pf-on")
                (cb.add_class if not ok else cb.remove_class)("pf-na")
        finally:
            self._muted = was

    def _card(self, key):
        """One plot card (title, plotly output, message, notes), created the first time the plot is selected and reused afterwards."""
        if key not in self._cards:
            # JupyterLab / Notebook: an Output receiving plotly's mime bundle. Colab: an HTML widget holding the figure in an iframe (Colab does not run
            # plotly's scripts inside widget outputs, tested 2026-12-04; inside its own iframe document the figure keeps zoom, pan, hover, reset, legend)
            out = _tag(W.Output(layout=W.Layout(width="100%")), f"pf-fig-{key}") if not FRAMED else _tag(W.HTML(layout=W.Layout(width="100%")), f"pf-fig-{key}")
            msg, note = _tag(W.HTML(), f"pf-msg-{key}"), W.HTML()
            card = _tag(W.VBox([W.HTML(f"<h3>{html.escape(PLOT[key][1])}</h3>"), out, msg, note]), f"pf-plot-{key}")
            card.add_class("pf-plot")
            self._cards[key] = (card, out, msg, note)
        return self._cards[key]

    @staticmethod
    def framed_html(fig) -> str:
        """The figure as a self-contained page in an iframe (plotly.js from its CDN; Colab has internet). Same figure, same interactive config."""
        h = int(fig.layout.height or 340)
        page = fig.to_html(include_plotlyjs="cdn", full_html=True, config=FP.CONFIG, default_height=f"{h}px", default_width="100%")
        page = page.replace("<head>", '<head><style>html,body{margin:0;padding:0;background:#fff;overflow:hidden}</style>', 1)
        return f'<iframe class="pf-frame" style="width:100%;height:{h + 6}px;border:0;display:block" srcdoc="{html.escape(page, quote=True)}"></iframe>'

    def _cache_key(self, key):
        """What the content of one plot depends on: the engine state and run, plus only the display options that plot uses."""
        opts = {"time": (self.show_io, self.if_zoom), "spectrum": (self.show_io,), "iq": (self.if_zoom,), "beat": (tuple(sorted(self.if_stft.items())),),
                "spectrogram": (self.sg_source, tuple(sorted(self.if_stft.items())))}.get(key, ())
        single = len(self._visible_keys()) == 1                     # one plot uses the full width: redrawn when the number of columns changes
        return (key, self.state.name, L.block_hash(self.state, "B7"), id(self.run), self.current(), self.state.if_chain.enabled, single) + opts

    def _show(self, key, obj, notes):
        card, out, msg, note = self._card(key)
        self.figs[key] = obj
        if isinstance(obj, str):
            bad = obj.startswith(("REFUSED", "The engine could not", "Not computed"))
            msg.value = f'<div class="pf-msgc{" bad" if bad else ""}">{html.escape(obj)}</div>'
            msg.layout.display, out.layout.display = None, "none"
            if FRAMED:
                out.value = ""
            else:
                out.clear_output()
        elif FRAMED:
            msg.layout.display, out.layout.display = "none", None
            out.value = self.framed_html(obj)
        else:
            msg.layout.display, out.layout.display = "none", None
            tall = (obj.layout.height or 340) > 380
            (out.add_class if tall else out.remove_class)("pf-h420")         # the card CSS fixes the plot height (the responsive plot follows the width)
            out.clear_output(wait=True)
            try:
                from IPython import get_ipython
                live = get_ipython() is not None
            except Exception:
                live = False
            if live:                                    # a kernel with a frontend: send the figure (plotly mime bundle: zoom, pan, reset, hover, legend toggling)
                import plotly.io as pio
                with out:
                    pio.show(obj, renderer=RENDERER, config=FP.CONFIG)
        warn = [t for k, t in notes if k == "warn"]
        tech = [t for k, t in notes if k == "tech"]
        note.value = (('<div class="pf-note">' + "<br>".join(html.escape(n) for n in warn) + "</div>" if warn else "")
                      + ('<details class="pf-det"><summary>Plot details</summary>' + "<br>".join(html.escape(n) for n in tech) + "</details>" if tech else ""))

    def _render_plots(self):
        t0 = time.perf_counter()
        self._sync_choices()
        keys = self._visible_keys()
        cards, sent = [], 0
        for k in keys:
            ck = self._cache_key(k)
            if self._shown.get(k) != ck:                # only a plot whose engine state, run or display choices changed is rebuilt and re-sent
                obj, notes = self.plot_figure(k)
                self._show(k, obj, notes)
                self._shown[k] = ck
                sent += 1
            cards.append(self._cards[k][0])
        self.w_plots.children = tuple(cards)
        self.w_plots.layout.display = None if cards else "none"
        self.w_empty.layout.display = "none" if cards else None
        self.timings["plots_s"], self.timings["plots_sent"] = time.perf_counter() - t0, sent

    def metric_rows(self):
        """[(name, value, note)] of the readouts: set values of the controls and engine values of the current run (derived_quantities('S7'))."""
        ic = self.state.if_chain
        if not ic.enabled:
            return [("Filter", "bypassed", "mixer output reaches the ADC unchanged")]
        d = self._if_d()

        def ok(k):
            q = d.get(k)
            return q if q is not None and q.status == "EVALUATED" and q.value is not None else None
        rows = [("Cutoff f_c", _fmt_hz(ic.lpf_fc_hz), "engine value" if ok("lpf_fc_hz") else "set value")]
        if ic.hpf_enabled:
            rows.append(("High-pass corner", _fmt_hz(ic.hpf_fc_hz), "AC coupling"))
        g = ok("gain_db")
        rows.append(("IF gain", f"{ic.gain_v:.3g} V/V", f"{float(g.value):.1f} dB (engine)" if g else "set value"))
        if not self.current():
            rows.append(("Run results", "—", "press Update"))
            return rows
        ids = [t.id for t in self.state.targets.enabled]
        mags, fbs, gd = ok("chain_mag_db_at_fb"), ok("fb_theory_nominal_hz"), ok("chain_group_delay_at_fb_s")
        if mags is not None and fbs is not None and len(mags.value) == len(ids):
            for k, (tid, fb, m) in enumerate(zip(ids, fbs.value, mags.value)):
                if k < 3 and np.isfinite(m):
                    rows.append((f"Gain at beat · {tid}", f"{float(m):.2f} dB" if abs(float(m)) < 1 else f"{float(m):.1f} dB", f"theoretical beat {_fmt_hz(abs(float(fb)))}"))
            if gd is not None and len(gd.value) == len(ids):
                k = int(np.argmax(np.abs(np.asarray(fbs.value, dtype=float))))
                rows.append(("Group delay at beat", f"{float(gd.value[k]) * 1e3:.3g} ms", f"target {ids[k]}"))
        bn, stl, est = ok("noise_bandwidth_lpf_hz"), ok("settling_1pct_lpf_s"), ok("beat_estimate_hz")
        if bn is not None:
            rows.append(("Noise bandwidth B_n", _fmt_hz(float(bn.value)), "low-pass section (ENBW)"))
        if stl is not None and np.isfinite(float(stl.value)):
            rows.append(("Settling time (1 %)", f"{float(stl.value) * 1e3:.3g} ms", "low-pass section"))
        if est is not None:
            v = float(est.value)
            rows.append(("Estimated beat", f"{abs(v):.0f} Hz" if self.state.mixer.architecture != "iq" else f"{v:+.0f} Hz",
                         "strongest line · estimate, not certified"))
        return rows

    def metric_groups(self):
        """(primary, more): about four high-value readouts first (cutoff, gain at the farthest target's beat, group delay at that beat, estimated beat),
        filled from the remaining rows when some do not apply; every other engine readout stays available under 'More results'."""
        rows = self.metric_rows()
        gd = next((r for r in rows if r[0] == "Group delay at beat"), None)
        far = f"Gain at beat · {gd[2].split()[-1]}" if gd else None
        gains = [r for r in rows if r[0].startswith("Gain at beat")]
        far_row = next((r for r in gains if r[0] == far), gains[-1] if gains else None)
        primary = [r for r in (next((r for r in rows if r[0] == "Cutoff f_c"), None), far_row, gd,
                               next((r for r in rows if r[0] == "Estimated beat"), None)) if r is not None]
        for r in rows:
            if len(primary) >= 4:
                break
            if r not in primary:
                primary.append(r)
        return primary, [r for r in rows if r not in primary]

    def _render_metrics(self):
        cards = lambda rs: "".join(f'<div class="pf-metric"><small>{html.escape(n)}</small><b>{html.escape(v)}</b><i>{html.escape(t)}</i></div>' for n, v, t in rs)
        primary, more = self.metric_groups()
        self.w_metrics.value = (f'<div class="pf-metrics">{cards(primary)}</div>'
                                + (f'<details class="pf-more"><summary>More results ({len(more)})</summary><div class="pf-metrics">{cards(more)}</div></details>' if more else ""))

    def equations_html(self) -> str:
        keys = self._visible_keys()
        if not keys:
            return '<span class="pf-hint">Select a plot.</span>'
        ic = self.state.if_chain
        out = []
        for k in keys:
            eq, meaning, limits, ref = EQ_INFO[k]
            if k == "response":
                eq = UI.EQ_RESPONSE.get(ic.lpf_family, r"$$Y(f) = H(f)\,X(f)$$")
            if not ic.enabled and k not in THEORY_KEYS:
                eq, meaning = r"$$y(t) = x(t)$$", "Filter bypassed: the output equals the input."
            out.append(f'<div class="pf-eqb"><div class="pf-eqt">{html.escape(PLOT[k][1])}</div>{eq}<div class="pf-eqm">{html.escape(meaning)}</div>'
                       f'<div class="pf-eql">Limits: {html.escape(limits)}</div><div class="pf-eqr">Reference: {html.escape(ref)}</div></div>')
        return "".join(out)

    def _render_equations(self):
        self.w_eq.value = self.equations_html()

    def _sync_widgets(self):
        """Write the engine state into the controls (no events): a refused edit snaps back to the value the engine holds; rails widen to hold the value."""
        ic, rec = self.state.if_chain, self.state.record
        f_dense = rec.fs_hz * max(1, int(rec.oversample or 1))
        hi = 0.49 * f_dense
        lo = min(ic.lpf_fc_hz / 10.0, hi / 40.0)
        was, self._muted = self._muted, True
        try:
            if self.w_preset.value != self.preset:
                self.w_preset.value = self.preset
            self._set_log(self.w_fc, ic.lpf_fc_hz, lo, max(hi, ic.lpf_fc_hz))
            self.w_fc_num.value = ic.lpf_fc_hz
            self._set_log(self.w_hfc, ic.hpf_fc_hz, min(lo / 10.0, ic.hpf_fc_hz), max(hi, ic.hpf_fc_hz))
            self.w_hfc_num.value = ic.hpf_fc_hz
            self._set_log(self.w_gain, ic.gain_v, min(0.1, ic.gain_v), max(100.0, ic.gain_v))
            self.w_enable.value = ic.enabled
            self.w_family.value = ic.lpf_family
            self.w_type.value = "cascade" if ic.hpf_enabled else "lpf"
            self.w_order.value = ic.lpf_order
            self.w_ripple.value = ic.lpf_ripple_db
            self.w_hfam.value = ic.hpf_family
            self.w_hord.value = ic.hpf_order
            self.w_post.value = ic.post_sections
            self.w_init.value = ic.initial_state
            g = int(self.state.record.oversample)
            if g not in [v for _l, v in self.w_grid.options]:
                self.w_grid.options = list(GRID_CHOICES) + [(f"x{g}", g)]
            self.w_grid.value = g
            self.w_show.value, self.w_sgsrc.value, self.w_twin.value = self.show_io, self.sg_source, self.if_zoom
            self.w_seg.value, self.w_hop.value, self.w_win.value = int(self.if_stft["segment"]), int(self.if_stft["hop"]), self.if_stft["window"]
        finally:
            self._muted = was
        on = ic.enabled
        for w_ in (self.w_family, self.w_type, self.w_fc, self.w_fc_num, self.w_hfc, self.w_hfc_num, self.w_gain, self.w_ripple, self.w_hfam, self.w_hord, self.w_post, self.w_init):
            w_.disabled = not on
        self.w_order.disabled = (not on) or ic.lpf_family == "rc"
        self.w_order_hint.value = '<div class="pf-hint">RC is first order only (engine design rule).</div>' if ic.lpf_family == "rc" else ""
        self._hfc_row.layout.display = None if ic.hpf_enabled else "none"
        self.w_ripple.layout.display = None if ic.lpf_family == "chebyshev1" else "none"
        for w_ in (self.w_hfam, self.w_hord):
            w_.layout.display = None if ic.hpf_enabled else "none"
        for w_, row in self._arows.items():                       # a hidden control hides its label too
            row.layout.display = w_.layout.display
        db = 20.0 * math.log10(ic.gain_v)
        vals = {"family": "", "type": "", "order": f"{ic.lpf_order}", "fc": _fmt_hz(ic.lpf_fc_hz), "hfc": _fmt_hz(ic.hpf_fc_hz),
                "gain": f"{ic.gain_v:.3g} V/V ({db:+.1f} dB)"}
        for k, (h, label) in self._labels.items():
            h.value = f'<div class="pf-flabel"><span>{label}</span><span class="pf-v">{html.escape(vals.get(k, ""))}</span></div>'

    @staticmethod
    def _set_log(sl, v, lo, hi):
        a, b = math.log10(lo), math.log10(hi)
        if b <= a:
            b = a + 1.0
        if sl.max < a:                      # keep min <= max while moving the rail
            sl.max = b
            sl.min = a
        else:
            sl.min = a
            sl.max = b
        sl.value = v


def launch(preset: str = DEFAULT_PRESET, report=None):
    """Create the IF prototype and display it (one root widget). `report` is the fmcwsim.lab_ui.guard_setup() report of the launch cell; an unusable
    environment shows the engine's degraded message and builds nothing."""
    from fmcwsim import lab_ui as _LU
    if report is not None and not report.usable:
        _LU.show(None, report=report)
        return None
    ws = IFPrototype(preset)
    _LU.show(ws.widget, "FMCW EduSim IF prototype: this frontend shows no interactive widgets (a widget manager is needed: JupyterLab / Notebook 7 / Colab).")
    return ws
