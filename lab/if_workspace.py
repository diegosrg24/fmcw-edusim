"""FMCW EduSim - unified laboratory workspace, UI Increment 1: the Analog IF scope only. SYNTHETIC.

UI layer ONLY. Every number and curve comes from the accepted engine through the existing facades:
  * fmcwsim.lab_core     - LabState, presets, set_field (validated edits), cost_class (auto / run policy)
  * fmcwsim.lab_chain    - ChainRunner (computes only the stale blocks, cached upstream B1-B6)
  * fmcwsim.lab_compute_c - plot_data('s7_waveform' | 's7_spectrum' | 's7_response'), derived_quantities('S7')
No signal, filter or spectrum is computed here; this module only draws engine arrays and arranges widgets.
It lives OUTSIDE the fmcwsim package on purpose: adding a file to fmcwsim would change the package source
fingerprint that the delivered notebooks are pinned to. Design reference: fmcw_ui_mockups (corrected).
"""
from __future__ import annotations

import dataclasses
import html
import io
import math
import re

import ipywidgets as W
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from fmcwsim import lab_chain as C
from fmcwsim import lab_compute_c as P
from fmcwsim import lab_core as L
from fmcwsim import adc as _adc_engine

# ---------------------------------------------------------------------------------------------- scenario
SCENARIO_PRESET = "ref_sawtooth_real_multi_scaled_if"   # accepted scaled reference: real mixer, 3 targets, IF chain on
# FAST IF DEMONSTRATION ONLY. These edits are applied to a private copy of the preset inside this workspace (lab_core.set_field
# returns a new LabState; the preset registry is never modified). The 0.5 s record keeps B7 in the engine's 'auto' cost class for
# an interactive filter demonstration; it is NOT an acquisition setting for slow-motion / DSP experiments (a 0.2 Hz oscillation has
# a 5 s period), which keep their own record lengths when those scopes are implemented.
SCENARIO_EDITS = (("record.n_samples", 4000),            # 0.5 s record (fast IF demonstration only)
                  ("if_chain.lpf_fc_hz", 1000.0))        # corner below the farthest target's beat: visible filtering
SCENARIO_LABEL = "Fast IF demonstration · 3 targets · 0.5 s record"
SCENARIO_TIP = ("Scaled educational scene. The 0.5 s record is used only for this fast IF demonstration; slow-motion and DSP experiments "
                "(e.g. a 0.2 Hz oscillation, 5 s period) need and keep longer acquisitions.")
DISCLOSURE = ("difference (beat) channel only: the engine excludes the mixer sum-frequency component from the IF chain (rule R-IF-TOTAL)")
SCENARIO_NOTE = "illustrative scaled scene (c = 1000 m/s), not laboratory measurements"
# UI Increment 10E.1: the Physical / laboratory configuration loads this accepted engine reference preset (scale lab_class_example) as a whole scene. It is an
# engine-accepted reference with laboratory-class EXAMPLE values (2.1475 GHz, 505 MHz, 20 ms ramp, f_s = 2 kHz, 25 s), not a scientifically validated experiment.
PHYSICAL_PRESET = "ref_sawtooth_iq_single_lab_noif"


_REF_C = {}


def _reference_c(name):
    """The propagation speed of the reference scene a state was loaded from (the demonstration, or the engine preset of that name), None if unknown."""
    if name not in _REF_C:
        try:
            _REF_C[name] = float((default_state() if name == SCENARIO_PRESET else L.preset_state(name)).propagation.c_mps)
        except Exception:
            _REF_C[name] = None
    return _REF_C[name]


def scenario_texts(state) -> tuple:
    """(chip label, chip tooltip) of the scene really held; 10E.1: a propagation speed that differs from the scene's reference c is named in the chip (never an
    unchanged-reference label over a modified c)."""
    label, tip = _scenario_texts(state)
    ref = _reference_c(state.name)
    c = float(state.propagation.c_mps)
    if ref is not None and c != ref:
        label += f" · c = {c:g} m/s (modified)"
        tip += f" The propagation speed {c:g} m/s differs from this scene's reference c = {ref:g} m/s; Reset restores it."
    return label, tip


def _scenario_texts(state) -> tuple:
    """10B.4 final corrections: (chip label, chip tooltip) of the scene the workspace REALLY holds. The Fast IF demonstration texts only for a state derived from
    SCENARIO_PRESET (the default and Reset); a workspace started from another engine preset names that preset, so it never appears to be the default scene."""
    if state.name == SCENARIO_PRESET:
        return SCENARIO_LABEL, SCENARIO_TIP
    n = len(state.targets.enabled)
    rec = state.record.n_samples / state.record.fs_hz
    if state.name == PHYSICAL_PRESET:                    # 10E.1: the reference scene of the Physical / laboratory configuration
        return (f"Physical reference (lab-class EXAMPLE) · {n} target{'s' if n != 1 else ''} · {rec:g} s record",
                f"Engine-accepted reference preset {PHYSICAL_PRESET} (scale {state.scale}): laboratory-class EXAMPLE values reused from an earlier simulator, "
                "not laboratory measurements and not a scientifically validated experiment. Reset returns to this reference while the Physical configuration is selected.")
    return (f"Engine preset {state.name} · {n} target{'s' if n != 1 else ''} · {rec:g} s record",
            f"Started from the engine preset {state.name} (scale {state.scale}), not from the Fast IF demonstration scene: notes that describe the demonstration scene "
            "(scaled c = 1000 m/s, 0.5 s record) do not apply. Reset returns to the demonstration scene.")


def scenario_fig_note(text: str, state) -> str:
    """In-figure footnote: 'scaled educational scene' only for the demonstration scene; otherwise the engine preset really held."""
    return text if state.name == SCENARIO_PRESET else text.replace("scaled educational scene", f"engine preset {state.name}")


def scenario_foot(foot: str, state) -> str:
    """Footnote of a scope for the scene really held: unchanged for the demonstration scene; otherwise the demonstration-scene statements (scaled-scene note,
    0.5 s record segments) are replaced by the engine preset's name and scale."""
    if state.name == SCENARIO_PRESET:
        return foot
    foot = foot.replace(SCENARIO_NOTE, f"engine preset {state.name} ({state.scale}), not laboratory measurements")
    return re.sub(r" · [^·<]*0\.5 s record[^·<]*?(?= ·|<)", "", foot)

CHAIN = ("Generator", "TX", "Propagation", "Targets", "RX", "Mixer", "IF", "ADC", "DSP")
# Increment 10B.1: the plot selector groups related engine plots under ONE view plus a Signal / Show sub-selector (a display choice, never a state edit):
#   Frequency response -> s7_response (Magnitude) | s7_phase_delay (Phase, Group delay);  Impulse / step -> s7_impulse_step;  Beat frequency -> s7_beat;
#   Spectrogram -> s7_spectrogram;  I/Q trajectory -> s7_iq.
VIEWS = {"Time signal": "s7_waveform", "Spectrum": "s7_spectrum", "Frequency response": "s7_response", "Beat frequency": "s7_beat",
         "Spectrogram": "s7_spectrogram", "Impulse / step": "s7_impulse_step", "I/Q trajectory": "s7_iq"}
IF_SIGNALS = {"Time signal": ("Input and output", "Input only", "Output only"),
              "Spectrum": ("Input and output", "Input only", "Output only"),
              "Frequency response": ("Magnitude", "Phase", "Group delay"),
              "Spectrogram": ("Filter output", "Filter input"),
              "Impulse / step": ("Impulse and step", "Impulse response", "Step response"),
              "I/Q trajectory": ("Before and after", "Before the filter", "After the filter")}
# Increment 10B.4: axis windows on the engine arrays. Final corrections: the default is labelled by its duration (it equals three ramp periods of the demonstration sawtooth only)
IF_ZOOMS = (("First 36.8 ms (default)", "default"), ("First 10 ms", 0.01), ("First 100 ms", 0.1), ("Whole record", "all"))
IF_SECTIONS = (("Default for the view", "default"), ("Complete cascade only", "cascade"), ("Each section only", "sections"), ("Cascade and each section", "both"))
IF_THEORY_PIDS = ("s7_response", "s7_phase_delay", "s7_impulse_step")    # functions of the IF controls alone (the engine draws them as a preview even when the run is stale)
IF_WINDOWS = ("hann", "hamming", "blackman", "rectangular")
CUTOFF_MIN_HZ, CUTOFF_MAX_HZ = 100.0, 3900.0
TGT_PAL = ["#1d63c7", "#2b8a3e", "#7a4fd6", "#b7791f", "#0d8a8a", "#c2255c", "#6b7685", "#5c940d"]
TIME_WINDOW_S = (0.0, 0.0368)                            # three ramp periods (12.25 ms each) of the record

IN_C, OUT_C, MODEL_C, THEORY_C = "#1d63c7", "#e0610e", "#0d5c8c", "#6b7685"

INTERP = {
    "Time signal": "The filter passes the slow beat tones of the near targets and attenuates the fastest one (the farthest target) according to its response.",
    "Spectrum": "Peaks appear near the expected beat frequencies (dashed, theory); the {res} spectral resolution widens them and can merge close ones, and peaks above the cutoff are attenuated by the filter, not removed.",
    "Frequency response": "Magnitude response of the configured filter: flat in the passband and falling above the cutoff at a rate set by the order; the markers show the gain each target's theoretical beat meets.",
    "Beat frequency": ("Dashed lines are the THEORETICAL beat of each target (truth side). The markers are what the engine really ESTIMATES from the filtered signal: only the strongest spectral line of each "
                       "STFT segment, so the other targets get no estimate here and one line is never the whole multi-target scene."),
    "Spectrogram": "Each column is the spectrum of one windowed segment of the {src}; every target is a ridge near its beat. The frequency cell is set by the segment length (zero padding only smooths), the time cell by the hop; the horizontal stripes are the line comb of the repeated ramp, not extra targets.",
    "Impulse / step": "The impulse response is the filter's memory; the step response shows how fast and with what overshoot the output settles after a sudden change.",
    "I/Q trajectory": "With an I/Q mixer each beat tone is a rotating phasor: a circle whose radius is the amplitude and whose sense of rotation is the sign of the beat. The filter shrinks and delays tones above its cutoff.",
}
INTERP_SIG = {
    ("Frequency response", "Phase"): "Phase of the chain: it lags more as the frequency approaches and passes the cutoff; the markers sit at each target's theoretical beat.",
    ("Frequency response", "Group delay"): "Group delay = delay of the signal envelope: flat well below the cutoff and peaking near it; it is the delay a beat measurement inherits from the filter.",
}
INTERP_OFF = "Filter OFF: the IF chain is bypassed and the mixer output reaches the ADC unchanged."
# waveforms without a frequency sweep (reachable from the Generator since Increment 2): the FMCW beat wording does not apply
INTERP_NON_FMCW = {
    ("Time signal", "sfcw"): "The filter smooths the dwell-by-dwell values of the stepped-frequency mixer output; each step transition shows the filter's settling.",
    ("Time signal", "cw"): "The filter passes the slowly varying CW mixer output and smooths faster transients according to its response.",
    ("Spectrum", "sfcw"): "Spectrum of the IF input and output; with the {res} spectral resolution, components above the cutoff are attenuated by the filter response, not removed.",
    ("Spectrum", "cw"): "Spectrum of the IF input and output; with the {res} spectral resolution, components above the cutoff are attenuated by the filter response, not removed.",
}
EQUATIONS = {
    "Time signal": r"$$y(t) = (h * x)(t)$$",
    "Spectrum": r"$$Y(f) = H(f)\,X(f)$$",
    "Beat frequency": r"$$f_b = f_{echo} - f_{TX} \approx -S\,\tau + f_D,\qquad \hat f_b(t_k) = \arg\max_f |X_k(f)|$$",
    "Spectrogram": r"$$X_k(f) = \sum_n w[n]\,x[n + kH]\,e^{-j2\pi f n/f_s},\qquad \Delta f \approx \frac{f_s}{N_{seg}}$$",
    "Impulse / step": r"$$s(t) = \int_0^t h(\tau)\,d\tau,\qquad h(t) = \mathcal{L}^{-1}\{H(s)\}$$",
    "I/Q trajectory": r"$$z(t) = I + jQ = A\,e^{\,j2\pi f_b t}\;\;\Rightarrow\;\;\text{circle of radius }A$$",
}
EQ_SIG = {("Frequency response", "Phase"): r"$$\varphi(f) = \arg H(f)$$",
          ("Frequency response", "Group delay"): r"$$\tau_g(f) = -\frac{1}{2\pi}\,\frac{d\varphi(f)}{df}$$"}
EQ_RESPONSE = {
    "butterworth": r"$$|H(f)| = \frac{1}{\sqrt{1 + (f/f_c)^{2n}}}$$",
    "rc": r"$$|H(f)| = \frac{1}{\sqrt{1 + (f/f_c)^{2}}}$$",
}

CSS = """<style>
.ws-root{--ink:#17202b;--muted:#5f6b7a;--line:#e2e7ee;--accent:#0d5c8c;--soft:#e6f0f7;font-family:"Segoe UI",system-ui,sans-serif;color:var(--ink);max-width:1440px;width:100%;background:#f3f5f8;border:1px solid var(--line);border-radius:10px;padding:0 0 10px 0;box-sizing:border-box}
.ws-hdr{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:8px 16px;background:#fff;border-bottom:1px solid var(--line);border-radius:10px 10px 0 0}
.ws-logo{font-weight:650;font-size:15px}.ws-logo small{font-weight:400;color:var(--muted);font-size:12px;margin-left:6px}
.ws-chip{display:inline-flex;align-items:center;gap:6px;height:26px;padding:0 10px;border:1px solid var(--line);border-radius:13px;background:#fff;font-size:12.5px;white-space:nowrap}
.ws-chip .k{color:var(--muted)}.ws-dot{width:8px;height:8px;border-radius:50%;display:inline-block;background:#2b8a3e}
.ws-dot.stale{background:#b7791f}.ws-dot.cond{background:#fff;border:2px solid #b7791f;width:6px;height:6px}.ws-dot.bad{background:#c92a2a}.ws-dot.off{background:#9aa4b1}
.ws-nav{padding:6px 16px 8px 16px;background:#fff;border-bottom:1px solid var(--line)}
.ws-nav .widget-button{border-radius:16px;border:1px solid var(--line);background:#fff;font-size:12.5px;height:30px;margin:2px 3px}
.ws-nav .widget-button:disabled{color:#9aa4b1;background:#f7f8fa;opacity:1}
.ws-nav .ws-sel{background:var(--accent)!important;color:#fff!important;font-weight:600;border-color:var(--accent)}
.ws-title h2{margin:0;font-size:19px;font-weight:650;display:inline}.ws-title .role{color:var(--muted);font-size:13.5px;margin-left:12px}
.ws-ctrls{align-items:center;gap:18px;flex-wrap:wrap}
.ws-lbl{font-size:12.5px;color:var(--muted)}
.ws-val{display:inline-flex;align-items:center;height:28px;padding:0 9px;border:1px solid var(--line);border-radius:6px;background:#fff;font-size:12.5px;font-variant-numeric:tabular-nums;min-width:70px;justify-content:center}
.ws-card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:4px 8px 6px 8px}
.ws-plot img{width:100%;height:auto}
.ws-interp{font-size:13.5px;color:#273241}
.ws-metric{border:1px solid var(--line);border-radius:9px;background:#fff;padding:4px 12px;min-width:150px}
.ws-metric .n{font-size:11.5px;color:var(--muted)}.ws-metric .v{font-size:16px;font-weight:650}.ws-metric .t{font-size:10.5px;color:#9aa4b1}
.ws-msg{font-size:12.5px;color:#7a5410}
.ws-foot{font-size:11px;color:#8a95a3;padding:0 16px}
.ws-attr{font-size:11.5px;color:#5f6b7a;padding:6px 16px 8px 16px;margin-top:4px;border-top:1px solid var(--line)}
.ws-attr a{color:#0d5c8c;text-decoration:underline}
.ws-root .ws-ib{border-radius:50%;width:22px;min-width:0;height:22px;padding:0;margin:0 0 0 5px;font-weight:700;font-size:11.5px;line-height:20px;color:#0d5c8c;background:#fff;border:1px solid #c9d3de}
.ws-root .ws-ib.mod-active{background:#0d5c8c;color:#fff;border-color:#0d5c8c}
.ws-offscale{opacity:.45}
.ws-cap{font-size:11px;color:#8a95a3}
.ws-help{border:1px solid #c9d3de;border-left:3px solid #0d5c8c;border-radius:6px;background:#fff;padding:4px 8px;margin:6px 0 2px 0;max-width:820px;font-size:12px;line-height:1.6}
.ws-tag{display:inline-block;font-size:10.5px;font-weight:600;border-radius:4px;padding:0 6px;width:136px;text-align:center;margin-right:8px;border:1px solid}
.ws-tag.dom{background:#eef1f4;color:#4b5767;border-color:#dfe4ea}.ws-tag.ex{background:#fdf3e1;color:#8a5a10;border-color:#f0d9ae}
.ws-tag.ui{background:#eaf5f6;color:#14707d;border-color:#cfe7ea}.ws-tag.st{background:#f3eefb;color:#5b3fa0;border-color:#e2d8f5}
.ws-fb{font-size:12.5px;line-height:1.45;border-radius:6px;padding:4px 9px;margin:4px 0}
.ws-fb.bad{background:#fff1f1;color:#8f1d1d;border:1px solid #f3caca}.ws-fb.warn{background:#fff8e6;color:#7a5410;border:1px solid #f0dfb0}
.ws-fb.info{background:#eef4f9;color:#2c4d66;border:1px solid #d3e2ee}
.ws-fb details{display:inline}.ws-fb summary{display:inline;cursor:pointer;color:#0d5c8c;text-decoration:underline}
.ws-fb details[open]{display:block;margin-top:3px;color:#3a4656}
.ws-confirm{background:#f4f8fb;border-bottom:1px solid var(--line);font-size:12.5px;color:#2c4d66}
.ws-nav .widget-button.ws-flag-bad{box-shadow:inset 0 -3px 0 #c92a2a}.ws-nav .widget-button.ws-flag-warn{box-shadow:inset 0 -3px 0 #b7791f}
.ws-gt{font-size:10.5px;color:#5f6b7a;text-transform:uppercase;letter-spacing:.4px;font-weight:600}
.ws-root .ws-cat{border-radius:15px;border:1px solid #d6dbe1;background:#fff;font-size:12.5px;height:28px;padding:0 11px}
.ws-root .ws-cat::before{content:"";display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;vertical-align:middle;box-sizing:border-box}
.ws-root .ws-cat.ws-cat-cur::before{background:#2b8a3e}.ws-root .ws-cat.ws-cat-stale::before{background:#b7791f}.ws-root .ws-cat.ws-cat-bad::before{background:#c92a2a}
.ws-root .ws-cat.ws-cat-insuf::before{background:linear-gradient(90deg,#2b8a3e 50%,#b7791f 50%)}
.ws-root .ws-cat.ws-cat-route::before{background:#fff;border:2px solid #3f6a8a}.ws-root .ws-cat.ws-cat-na::before{background:#d6dbe1}
.ws-root .ws-cat.ws-cat-route,.ws-root .ws-cat.ws-cat-na{color:#8a95a3;border-style:dashed}
.ws-root .ws-cat.ws-cat-on{background:#0d5c8c;color:#fff;border-color:#0d5c8c;border-style:solid}
.ws-cat-legend{font-size:11.5px;color:#5f6b7a}.ws-cat-legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 4px 0 10px;vertical-align:middle;box-sizing:border-box}
.ws-cat-legend i.cur{background:#2b8a3e}.ws-cat-legend i.stale{background:#b7791f}.ws-cat-legend i.bad{background:#c92a2a}.ws-cat-legend i.na{background:#d6dbe1}
.ws-cat-legend i.insuf{background:linear-gradient(90deg,#2b8a3e 50%,#b7791f 50%)}.ws-cat-legend i.route{border:2px solid #3f6a8a}
.ws-trail{font-size:12px;display:flex;flex-wrap:wrap;gap:5px;align-items:center;margin:4px 0 2px 0}.ws-trail .ar{color:#9aa4b1}
.ws-trail-t{border:1px solid #e2e7ee;border-radius:12px;padding:1px 8px;background:#fff}.ws-trail-t.cur{border-color:#0d5c8c;color:#0d5c8c;font-weight:600}
.ws-trail-t.other{border-style:dashed;color:#8a95a3}
.ws-rcard{border:1px solid #c9d3de;border-left:4px solid #3f6a8a;border-radius:8px;background:#fbfdff;padding:8px 12px}
.ws-rc{font-size:12.8px;line-height:1.55;color:#273241}
.ws-prov{font-size:11px;color:#5f6b7a;display:flex;gap:6px;flex-wrap:wrap;margin:4px 0 0 0}.ws-prov span{background:#f4f6f9;border:1px solid #e2e7ee;border-radius:10px;padding:1px 8px}
</style>"""

# Authorship and contact (researcher's text, verbatim): ONE line at the bottom of the workspace, the same for every scope (never repeated per scope).
ATTRIBUTION_HTML = ('<div class="ws-attr">© 2026 Diego Sebastian Rojas Godoy. For inquiries, please contact me at: '
                    '<a href="mailto:diego.rojasg@pucp.edu.pe">diego.rojasg@pucp.edu.pe</a></div>')


def _set_tip(w, text):
    """10D.1 portability (ipywidgets 7.7 and 8.x): the hover text of a non-button widget is the trait `tooltip` in 8.x and `description_tooltip` in 7.x; only the trait
    that exists is set (the engine's lab_ui rule). Returns the trait name used ('' when neither exists)."""
    for t in ("tooltip", "description_tooltip"):
        if w.has_trait(t):
            setattr(w, t, text or None)
            return t
    return ""


def _tag(w, name):
    """Stable CSS hook for the browser checks (same convention as tests/lab_browser_harness.tag_class)."""
    w.add_class("lab-tag-" + re.sub(r"[^A-Za-z0-9_-]", "_", name))
    return w


def default_state() -> L.LabState:
    st = L.preset_state(SCENARIO_PRESET)
    for path, value in SCENARIO_EDITS:
        st = L.set_field(st, path, value)
    return st


def _fmt_speed(v, signed: bool = False) -> str:
    """10E.2 display correction: a speed with 3 significant digits (mm/s below 0.1 m/s), so a small nonzero engine value is never shown as 0.00 m/s; an exact zero stays '0 m/s'."""
    v = float(v)
    if v == 0.0:
        return "0 m/s"
    s = "+" if signed else ""
    sc, u = (1e3, "mm/s") if abs(v) < 0.1 else (1.0, "m/s")
    return f"{v * sc:{s}.3g} {u}"


def _fmt_doppler(f, signed: bool = False) -> str:
    """Doppler frequency with 3 significant digits (exact zero stays '0 Hz'); display only."""
    f = float(f)
    return "0 Hz" if f == 0.0 else f"{f:{'+' if signed else ''}.3g} Hz"


def _fmt_hz(f: float) -> str:
    if abs(f) >= 1e9:                     # 10E.1: physical-scale values (lab-class scene) in GHz / MHz; the scaled scene (< 1 MHz) keeps its kHz / Hz text
        return f"{f / 1e9:.6g} GHz"
    if abs(f) >= 1e6:
        return f"{f / 1e6:.6g} MHz"
    return f"{f / 1000:.2f} kHz" if abs(f) >= 1000 else f"{f:.0f} Hz"


class IFWorkspace:
    """The unified workspace with ONE operational scope (Analog IF). `widget` is the root; `state` the LabState; `run` the last ChainRun."""

    def __init__(self, state: L.LabState | None = None):
        self.state = state if state is not None else default_state()
        self.runner = C.ChainRunner()
        self.run = None
        self.view = "Time signal"
        self.message = ""
        self.compute_s = None
        self._muted = False
        self.if_sig = {}                 # per view: the selected Signal / Show option (a display choice)
        self.if_zoom = "default"         # Increment 10B.4: time window of the Time signal view (an axis window on the engine arrays)
        self.if_sections = "default"     # Increment 10B.4: sections drawn by the Frequency response views (the engine plots the cascade and each section)
        self.if_stft = {"segment": 0, "hop": 0, "window": "hann"}          # view options of the beat / spectrogram views (0 = engine default)
        self._if_cache = {}
        self._fig = Figure(figsize=(12.8, 4.3), dpi=110)
        self._canvas = FigureCanvasAgg(self._fig)
        self._build()
        self._compute()
        self._render()

    # ------------------------------------------------------------------ widgets
    def _build(self):
        ic = self.state.if_chain
        self.w_header = W.HTML()
        self.w_reset = _tag(W.Button(description="⟲ Reset", layout=W.Layout(width="90px")), "ws-reset")
        hdr = W.HBox([self.w_header, self.w_reset], layout=W.Layout(justify_content="space-between", align_items="center"))
        hdr.add_class("ws-hdr")

        nav = []
        for b in CHAIN:
            btn = W.Button(description=b, layout=W.Layout(width="auto"))
            if b == "IF":
                btn.add_class("ws-sel")
                btn.tooltip = "Analog IF filter (selected)"
            else:
                btn.disabled = True
                btn.tooltip = "Not yet available (UI Increment 1)"
            nav.append(_tag(btn, f"ws-nav-{b}"))
        scope = _tag(W.Button(description="Global oscilloscope", disabled=True, tooltip="Not yet available (UI Increment 1)",
                              layout=W.Layout(width="auto", margin="2px 3px 2px auto")), "ws-nav-scope")
        self._nav = dict(zip(CHAIN, nav))
        self._scope_btn = scope
        self.w_nav_note = W.HTML('<span class="ws-lbl">Only the IF block is operational in this increment; the other blocks are not yet available.</span>')
        navbox = W.VBox([W.HBox(nav + [scope], layout=W.Layout(flex_flow="row wrap", width="100%")), self.w_nav_note])
        navbox.add_class("ws-nav")

        self.w_title = W.HTML('<div class="ws-title"><h2>Analog IF filter</h2><span class="role">Shapes the mixer output before it is digitized.</span></div>')
        self.w_status = _tag(W.HTML(), "ws-status")
        self.w_run = _tag(W.Button(description="Run ▸", button_style="primary", layout=W.Layout(width="80px", display="none")), "ws-run")
        title = W.HBox([self.w_title, W.HBox([self.w_status, self.w_run], layout=W.Layout(align_items="center"))],
                       layout=W.Layout(justify_content="space-between", align_items="center", padding="10px 16px 2px 16px"))

        self.w_filter = _tag(W.ToggleButtons(options=["On", "Off"], value="On" if ic.enabled else "Off", style={"button_width": "56px"}), "ws-filter")
        self.w_cutoff = _tag(W.FloatLogSlider(value=ic.lpf_fc_hz, base=10, min=math.log10(CUTOFF_MIN_HZ), max=math.log10(CUTOFF_MAX_HZ),
                                              step=0.01, readout=False, continuous_update=False, layout=W.Layout(width="260px")), "ws-cutoff")
        self.w_cutoff_val = _tag(W.HTML(), "ws-cutoff-value")
        ctrls = W.HBox([W.HTML('<span class="ws-lbl">Filter</span>'), self.w_filter,
                        W.HTML('<span class="ws-lbl">Cutoff frequency f<sub>c</sub></span>'), self.w_cutoff, self.w_cutoff_val],
                       layout=W.Layout(padding="0 16px", align_items="center", flex_flow="row wrap"))
        ctrls.add_class("ws-ctrls")
        self._ctrls_box = ctrls

        self.w_view = _tag(W.ToggleButtons(options=list(VIEWS), value=self.view, style={"button_width": "138px"}), "ws-view")
        self.w_sig = _tag(W.ToggleButtons(options=list(IF_SIGNALS["Time signal"]), value=IF_SIGNALS["Time signal"][0], style={"button_width": "150px"}), "ws-sig")
        self.w_sig_lbl = W.HTML('<span class="ws-lbl">Show</span>')
        self.w_sig_box = W.HBox([self.w_sig_lbl, self.w_sig], layout=W.Layout(align_items="center"))
        # Increment 10B.4: time window of the Time signal view and the sections shown by the Frequency response view (display choices, row visibility by layout.display only)
        self.w_zoom = _tag(W.ToggleButtons(options=list(IF_ZOOMS), value="default", style={"button_width": "190px"}), "ws-if-zoom")
        self.w_zoom_box = W.HBox([W.HTML('<span class="ws-lbl">Time window</span>'), self.w_zoom], layout=W.Layout(align_items="center", display="none"))
        self.w_sec = _tag(W.ToggleButtons(options=list(IF_SECTIONS), value="default", style={"button_width": "175px"}), "ws-if-sections")
        self.w_sec_box = W.HBox([W.HTML('<span class="ws-lbl">Sections</span>'), self.w_sec], layout=W.Layout(align_items="center", display="none"))
        viewbar = W.VBox([W.HBox([W.HTML('<span class="ws-lbl">View</span>'), self.w_view], layout=W.Layout(align_items="center")), self.w_sig_box, self.w_zoom_box, self.w_sec_box])
        self.w_plot = _tag(W.Image(format="png", layout=W.Layout(width="100%")), "ws-plot")
        self.w_plot.add_class("ws-plot")
        card = W.VBox([viewbar, self.w_plot], layout=W.Layout(margin="6px 16px"))
        card.add_class("ws-card")
        self._card = card

        self.w_interp = _tag(W.HTML(), "ws-interp")
        self.w_eq_btn = _tag(W.ToggleButton(value=False, description="ƒ Show equation", layout=W.Layout(width="140px")), "ws-eq-toggle")
        self.w_eq = _tag(W.HTMLMath(layout=W.Layout(display="none")), "ws-eq")
        self.w_m1 = _tag(W.HTML(), "ws-metric-1")
        self.w_m2 = _tag(W.HTML(), "ws-metric-2")
        foot = W.HBox([W.VBox([self.w_interp, self.w_eq], layout=W.Layout(flex="1")), self.w_eq_btn, self.w_m1, self.w_m2],
                      layout=W.Layout(padding="0 16px", align_items="center"))

        fam_opts = [("Butterworth", "butterworth"), ("Chebyshev I", "chebyshev1"), ("Bessel", "bessel"), ("RC (first order)", "rc")]
        self.w_family = _tag(W.Dropdown(options=fam_opts, value=ic.lpf_family, description="Filter family", style={"description_width": "110px"}), "ws-family")
        self.w_order = _tag(W.Dropdown(options=list(range(1, 11)), value=ic.lpf_order, description="Filter order", style={"description_width": "110px"}), "ws-order")
        self.w_ripple = _tag(W.BoundedFloatText(value=ic.lpf_ripple_db, min=0.01, max=20.0, step=0.1, description="Ripple (dB)",
                                                style={"description_width": "110px"}), "ws-ripple")
        # Increment 10B.1: the remaining engine-supported chain controls (HPF section, gain, extra low-pass sections) and the STFT view options
        st_ = {"description_width": "230px"}
        self.w_hpf = _tag(W.Checkbox(value=ic.hpf_enabled, description="High-pass section (AC coupling)", indent=False, layout=W.Layout(width="420px")), "ws-hpf")
        self.w_hpf_family = _tag(W.Dropdown(options=[("Butterworth", "butterworth"), ("Bessel", "bessel"), ("RC (first order)", "rc")], value=ic.hpf_family,
                                            description="High-pass family", style=st_), "ws-hpf-family")
        self.w_hpf_order = _tag(W.Dropdown(options=list(range(1, 11)), value=ic.hpf_order, description="High-pass order", style=st_), "ws-hpf-order")
        self.w_hpf_fc = _tag(W.BoundedFloatText(value=ic.hpf_fc_hz, min=0.1, max=1.0e4, step=1.0, description="High-pass corner (Hz)", style=st_), "ws-hpf-fc")
        self.w_gain = _tag(W.BoundedFloatText(value=ic.gain_v, min=0.01, max=1000.0, step=0.1, description="IF amplifier gain (V/V)", style=st_), "ws-gain")
        self.w_post = _tag(W.Dropdown(options=[0, 1, 2, 3], value=ic.post_sections, description="Extra low-pass sections", style=st_), "ws-post")
        self.w_seg = _tag(W.BoundedIntText(value=0, min=0, max=1 << 20, description="STFT segment (samples, 0 = auto)", style=st_), "ws-stft-segment")
        self.w_hop = _tag(W.BoundedIntText(value=0, min=0, max=1 << 20, description="STFT hop (samples, 0 = auto)", style=st_), "ws-stft-hop")
        self.w_win = _tag(W.Dropdown(options=list(IF_WINDOWS), value="hann", description="STFT window", style=st_), "ws-stft-window")
        self._adv_rows = [self.w_family, self.w_order, self.w_ripple, self.w_hpf, self.w_hpf_family, self.w_hpf_order, self.w_hpf_fc, self.w_gain, self.w_post,
                          self.w_seg, self.w_hop, self.w_win]
        self.w_adv = _tag(W.Accordion(children=[W.VBox(self._adv_rows)], selected_index=None,
                                      layout=W.Layout(margin="6px 16px 0 16px")), "ws-advanced")
        self.w_adv.set_title(0, "Advanced settings · 3 parameters")
        self.w_msg = _tag(W.HTML(), "ws-message")
        self.w_foot = W.HTML(f'<div class="ws-foot">UI Increment 1 · {SCENARIO_NOTE} · {DISCLOSURE} · results computed by fmcwsim</div>')

        self.widget = _tag(W.VBox([W.HTML(CSS), hdr, navbox, title, ctrls, card, foot, self.w_msg, self.w_adv, self.w_foot]), "ws-root")
        self.widget.add_class("ws-root")

        self.w_filter.observe(lambda c: self._edit("if_chain.enabled", c["new"] == "On"), "value")
        self.w_cutoff.observe(lambda c: self._edit("if_chain.lpf_fc_hz", float(c["new"])), "value")
        self.w_family.observe(lambda c: self._edit("if_chain.lpf_family", c["new"]), "value")
        self.w_order.observe(lambda c: self._edit("if_chain.lpf_order", int(c["new"])), "value")
        self.w_ripple.observe(lambda c: self._edit("if_chain.lpf_ripple_db", float(c["new"])), "value")
        self.w_hpf.observe(lambda c: self._edit("if_chain.hpf_enabled", bool(c["new"])), "value")
        self.w_hpf_family.observe(lambda c: self._edit("if_chain.hpf_family", c["new"]), "value")
        self.w_hpf_order.observe(lambda c: self._edit("if_chain.hpf_order", int(c["new"])), "value")
        self.w_hpf_fc.observe(lambda c: self._edit("if_chain.hpf_fc_hz", float(c["new"])), "value")
        self.w_gain.observe(lambda c: self._edit("if_chain.gain_v", float(c["new"])), "value")
        self.w_post.observe(lambda c: self._edit("if_chain.post_sections", int(c["new"])), "value")
        for w_, key in ((self.w_seg, "segment"), (self.w_hop, "hop"), (self.w_win, "window")):
            w_.observe(lambda c, key=key: self._on_stft(key, c["new"]), "value")
        self.w_view.observe(self._on_view, "value")
        self.w_sig.observe(self._on_sig, "value")
        self.w_zoom.observe(lambda c: self._on_if_choice("if_zoom", c["new"]), "value")
        self.w_sec.observe(lambda c: self._on_if_choice("if_sections", c["new"]), "value")
        self.w_eq_btn.observe(self._on_eq, "value")
        self.w_run.on_click(lambda _: (self._compute(force=True), self._render()))
        self.w_reset.on_click(lambda _: self.reset())

    _mp_width = None             # Increment 10B.4: figure width forced while one panel of a side-by-side layout is drawn (None = the standard 12.8 in)

    def _fig_width(self) -> float:
        return 12.8 if self._mp_width is None else float(self._mp_width)

    # ------------------------------------------------------------------ state and engine
    def _edit(self, path, value):
        """A validated LabState edit (lab_core.set_field); a refusal keeps the previous state and is shown by name."""
        if self._muted:
            return
        try:
            new = L.set_field(self.state, path, value)
        except L.LabRefusal as e:
            self.message = f"Refused by the engine model: {e}"
            self._render()
            return
        self.message = ""
        self.state = new
        if self.auto():
            self._compute()
        self._render()

    def auto(self) -> bool:
        """Engine policy (lab_core.cost_class): 'auto' blocks recompute on every edit, 'run' blocks wait for the Run button."""
        return L.cost_class("B7", self.state) == "auto"

    def _compute(self, force=False):
        import time
        t0 = time.perf_counter()
        self.run = self.runner.run(self.state, "B7", explicit=True, with_truth=False)
        self.compute_s = time.perf_counter() - t0

    def current(self) -> bool:
        """The IF result is current when the engine's B7 block hash of the computed state equals the one of the present state (lab_core.block_hash: every
        upstream field that reaches B7 is in it; display-only fields of other blocks are not)."""
        return self.run is not None and L.block_hash(self.run.state, "B7") == L.block_hash(self.state, "B7")

    def _reference_state(self) -> L.LabState:
        """The scene Reset returns to (the default scenario; the laboratory workspace overrides it with the reference of the selected configuration, 10E.1)."""
        return default_state()

    def reset(self):
        """Back to the reference scenario; widget values are synchronised without triggering edits."""
        self.state = self._reference_state()
        self.message = ""
        ic = self.state.if_chain
        self._muted = True
        try:
            self.w_filter.value = "On" if ic.enabled else "Off"
            lg = math.log10(ic.lpf_fc_hz)                     # 10E.1: the slider rail is widened to a value outside it, never clipped (no misrepresented position)
            if lg > self.w_cutoff.max:
                self.w_cutoff.max = lg
            if lg < self.w_cutoff.min:
                self.w_cutoff.min = lg
            self.w_cutoff.value = ic.lpf_fc_hz
            self.w_family.value = ic.lpf_family
            self.w_order.value = ic.lpf_order
            self.w_ripple.value = ic.lpf_ripple_db
            self.w_hpf.value = ic.hpf_enabled
            self.w_hpf_family.value = ic.hpf_family
            self.w_hpf_order.value = ic.hpf_order
            self.w_hpf_fc.value = ic.hpf_fc_hz
            self.w_gain.value = ic.gain_v
            self.w_post.value = ic.post_sections
            self.w_seg.value = 0
            self.w_hop.value = 0
            self.w_win.value = "hann"
            self.w_view.value = "Time signal"
        finally:
            self._muted = False
        self.if_sig = {}
        self.if_zoom, self.if_sections = "default", "default"
        self.if_stft = {"segment": 0, "hop": 0, "window": "hann"}
        self.view = "Time signal"
        self._sync_sig()
        self._sync_if_zoom()
        self.w_eq_btn.value = False
        self.w_adv.selected_index = None
        self._compute()
        self._render()

    def _on_view(self, change):
        if self._muted:
            return
        self.view = change["new"]
        self._sync_sig()
        self._sync_if_zoom()
        self._render()          # a view change never reruns the chain: plot_data reads the cached run

    def _sig(self):
        """The selected Signal / Show option of the present view (None when the view has none)."""
        opts = IF_SIGNALS.get(self.view)
        if not opts:
            return None
        s = self.if_sig.get(self.view)
        return s if s in opts else opts[0]

    def _sync_sig(self):
        """Options of the Show selector follow the view (layout.display only: no children of the plot card ever change)."""
        opts = IF_SIGNALS.get(self.view)
        self.w_sig_box.layout.display = None if opts else "none"
        if not opts:
            return
        was, self._muted = self._muted, True
        try:
            self.w_sig.options = list(opts)
            self.w_sig.value = self._sig()
        finally:
            self._muted = was

    def _on_sig(self, change):
        if self._muted:
            return
        self.if_sig[self.view] = change["new"]
        self._render()          # a display choice: never reruns the chain

    def _sync_if_zoom(self):
        """Rows of the Increment 10B.4 choices follow the view (layout.display only); the stored choices are written to the widgets without any event."""
        was, self._muted = self._muted, True
        try:
            self.w_zoom.value = self.if_zoom
            self.w_sec.value = self.if_sections
        finally:
            self._muted = was
        self.w_zoom_box.layout.display = None if self.view == "Time signal" else "none"
        self.w_sec_box.layout.display = None if self.view == "Frequency response" else "none"

    def _on_if_choice(self, attr, value):
        if self._muted:
            return
        setattr(self, attr, value)
        self._render()          # a display choice (axis window / which engine series are drawn): never reruns the chain

    def _if_time_window(self):
        """(t_lo, t_hi) in s of the Time signal axis window, or None for the whole record: an axis window on the engine arrays, never a recomputation."""
        z = self.if_zoom
        return TIME_WINDOW_S if z == "default" else None if z == "all" else (0.0, float(z))

    def _on_stft(self, key, value):
        if self._muted:
            return
        self.if_stft[key] = value
        self._render()          # STFT view options: the engine recomputes the plot only, never the chain

    def _on_eq(self, change):
        self.w_eq.layout.display = None if change["new"] else "none"
        self.w_eq_btn.description = "ƒ Hide equation" if change["new"] else "ƒ Show equation"

    # ------------------------------------------------------------------ rendering
    _ORDER = ("REFUSED", "NOT_EVALUATED", "DERIVED_CONDITIONAL", "MODEL", "SUPPORTED")

    def _validity(self):
        """(dot class, text, tooltip) of the IF block from the engine's own BlockOut and ValidationReport (lab_core.validate)."""
        if self.run is None or "B7" not in self.run.blocks:
            return "off", "IF validity: not computed", ""
        if not self.state.if_chain.enabled:
            return "off", "IF filter bypassed", "if_chain.enabled = False: no filter is applied"
        blk = self.run.blocks["B7"]
        if blk.status == "REFUSED":
            why = blk.reasons[0].text if blk.reasons else ""
            return "bad", "IF refused by the model", why
        if blk.status != "EVALUATED":
            return "off", f"IF {blk.status.replace('_', ' ').lower()}", blk.reasons[0].text if blk.reasons else ""
        bs = self.run.validation.blocks.get("B7")
        # R-IF-BOUND-TOLERANCE is decided only at run time: an EVALUATED B7 means the derived output bound stayed inside the tolerance (else the run is REFUSED)
        fs = [f for f in (bs.findings if bs else ()) if not f.informational and f.id != "R-IF-BOUND-TOLERANCE"]
        sts = [f.status for f in fs if f.status in self._ORDER]
        st = min(sts, key=self._ORDER.index) if sts else "SUPPORTED"
        # computation success (CURRENT) and scientific validity are separate indicators: only SUPPORTED is green
        dot = {"REFUSED": "bad", "NOT_EVALUATED": "stale", "SUPPORTED": ""}.get(st, "cond")
        text = {"DERIVED_CONDITIONAL": "IF validity: conditional (bound not certified)", "MODEL": "IF validity: model-level",
                "SUPPORTED": "IF validity: supported", "NOT_EVALUATED": "IF validity: not evaluated"}.get(st, f"IF validity: {st.lower()}")
        return dot, text, "; ".join(f.summary for f in fs)

    def _render(self):
        ic = self.state.if_chain
        self._sync_if_zoom()                 # Increment 10B.4: the Time window / Sections rows follow the view (layout.display only)
        vd, vtext, vtip = self._validity()
        vtip = vtip.replace('"', "'")
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            f'<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity" title="{vtip}"><span class="ws-dot {vd}"></span>{vtext}</span></div>')
        self.w_cutoff_val.value = f'<span class="ws-val">{_fmt_hz(ic.lpf_fc_hz)}</span>'
        self.w_cutoff.disabled = not ic.enabled
        self._if_cache = {}
        self.w_ripple.layout.display = None if ic.lpf_family == "chebyshev1" else "none"
        for w_ in (self.w_hpf_family, self.w_hpf_order, self.w_hpf_fc):
            w_.layout.display = None if ic.hpf_enabled else "none"
        n_adv = sum(1 for w_ in self._adv_rows if w_.layout.display != "none")
        self.w_adv.set_title(0, f"Advanced settings · {n_adv} parameters")

        cur = self.current()
        b7 = self.run.blocks.get("B7") if self.run is not None else None
        if cur and b7 is not None and b7.status != "EVALUATED":
            # Integration fix (10A): a current run whose IF block is REFUSED / NOT_EVALUATED (e.g. an upstream TX refusal) must not read "Computed · CURRENT"
            lab = "REFUSED by the model" if b7.status == "REFUSED" else "NOT EVALUATED — upstream refused"
            self.w_status.value = f'<span class="ws-chip"><span class="ws-dot bad"></span>{lab}</span>'
            self.w_run.layout.display = "none"
        elif cur:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed</span>'
            self.w_run.layout.display = None
        self.w_msg.value = f'<div class="ws-msg" style="padding:2px 16px">⚠ {self.message}</div>' if self.message else ""
        if cur and b7 is not None and b7.status == "REFUSED" and not self.message and b7.reasons:
            # 10B.1: an engine refusal of the IF chain (e.g. a high-pass corner that makes the derived output bound exceed the tolerance) is explained, never only a red chip
            self.w_msg.value = ('<div class="ws-msg lab-tag-ws-if-refusal" style="padding:2px 16px">⚠ Refused by the engine model: ' + html.escape("; ".join(r.text for r in b7.reasons)) + "</div>")

        sentence = INTERP_SIG.get((self.view, self._sig()), INTERP[self.view]) if ic.enabled else INTERP_OFF
        if ic.enabled and self.state.generator.kind not in ("sawtooth", "triangle"):
            sentence = INTERP_NON_FMCW.get((self.view, self.state.generator.kind), sentence)
        sentence = sentence.replace("{src}", "filter input" if self._sig() == "Filter input" else "filter output")
        if "{res}" in sentence:
            res = None
            if self.current() and ic.enabled:
                try:
                    d = P.derived_quantities("S7", self.state, self.run)
                    r = d.get("beat_resolution_hz")
                    res = _fmt_hz(r.value) if r is not None and r.status == "EVALUATED" else None
                except Exception:
                    res = None
            sentence = sentence.replace("{res}", f"≈ {res}" if res else "finite")
        self.w_interp.value = f'<span class="ws-interp">ⓘ {sentence}</span>'
        if not ic.enabled:
            eq = r"$$y(t) = x(t)$$"                     # bypassed: no filter acts on the signal
        elif (self.view, self._sig()) in EQ_SIG:
            eq = EQ_SIG[(self.view, self._sig())]
        elif self.view == "Frequency response":
            eq = EQ_RESPONSE.get(ic.lpf_family, r"$$Y(f) = H(f)\,X(f)$$")
        else:
            eq = EQUATIONS[self.view]
        self.w_eq.value = eq
        self._metrics()
        self.w_plot.value = self._if_plot_png(cur)

    def _if_plot_png(self, cur) -> bytes:
        """The bytes of the plot Image: the single IF renderer (the Increment 10B.4 multi-plot mixin composes several IF views here)."""
        return self._figure_png(cur)

    def _metrics(self):
        ic = self.state.if_chain
        box = '<div class="ws-metric"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        if not ic.enabled:
            self.w_m1.value = box.format(n="Filter", v="bypassed", t="IF chain off")
            self.w_m2.value = box.format(n="Gain at farthest beat", v="—", t="no filter applied")
            return
        try:
            d = P.derived_quantities("S7", self.state, self.run if self.current() else None) if self.current() else {}
        except Exception:
            d = {}
        if self.view in ("Beat frequency", "Spectrogram") and self.current() and self._metrics_stft(box, d):
            return
        fc = d.get("lpf_fc_hz")
        self.w_m1.value = box.format(n="Cutoff frequency", v=_fmt_hz(fc.value) if fc is not None and fc.status == "EVALUATED" else _fmt_hz(ic.lpf_fc_hz),
                                     t="engine value" if fc is not None else "set value (not yet computed)")
        mags, fbs = d.get("chain_mag_db_at_fb"), d.get("fb_theory_nominal_hz")
        if self.state.generator.kind not in ("sawtooth", "triangle"):
            # CW / SFCW (selectable since Increment 2): no sweep beat exists; report the engine's filter settling time instead
            stl = d.get("settling_1pct_lpf_s")
            ok = stl is not None and stl.status == "EVALUATED" and stl.value is not None and np.isfinite(stl.value)
            self.w_m2.value = box.format(n="Filter settling time (1 %)", v=f"{stl.value * 1e3:.2f} ms" if ok else "—",
                                         t="no sweep beat for CW / SFCW" if ok else ("press Run" if not self.current() else "not evaluated"))
        elif mags is not None and fbs is not None and mags.status == "EVALUATED":
            k = int(np.argmax(np.abs(np.asarray(fbs.value, dtype=float))))
            self.w_m2.value = box.format(n="Gain at farthest target's beat", v=f"{mags.value[k]:.1f} dB",
                                         t=f"at {_fmt_hz(abs(fbs.value[k]))} (theoretical beat)")
        else:
            self.w_m2.value = box.format(n="Gain at farthest target's beat", v="—", t="press Run" if not self.current() else "not evaluated")

    # ------------------------------------------------------------------ engine data of the IF views (10B.1)
    def _if_pid(self) -> str:
        v, s = self.view, self._sig()
        if v == "Frequency response" and s in ("Phase", "Group delay"):
            return "s7_phase_delay"
        return VIEWS[v]

    def _if_options(self, pid) -> dict:
        o = {}
        if pid in ("s7_beat", "s7_spectrogram"):
            if self.if_stft["segment"]:
                o["s7_stft_segment"] = int(self.if_stft["segment"])
            if self.if_stft["hop"]:
                o["s7_stft_hop"] = int(self.if_stft["hop"])
            o["s7_stft_window"] = self.if_stft["window"]
        if pid == "s7_spectrogram" and self._sig() == "Filter input":
            o["s7_spectrogram_source"] = "input"
        return o

    def _if_pd(self, pid):
        """lab_compute_c.plot_data of an S7 plot (cached for one render); an engine failure is returned, never hidden."""
        opts = self._if_options(pid)
        key = (pid, tuple(sorted(opts.items())))
        c = self._if_cache
        if key not in c:
            try:
                c[key] = P.plot_data(pid, self.state, self.run if self.run is not None else {}, opts or None, explicit=True)
            except Exception as e:
                c[key] = e
        return c[key]

    def _if_d(self) -> dict:
        c = self._if_cache
        if "d" not in c:
            try:
                c["d"] = dict(P.derived_quantities("S7", self.state, self.run)) if self.current() and self.state.if_chain.enabled else {}
            except Exception:
                c["d"] = {}
        return c["d"]

    def _if_beats(self) -> list:
        """[(target id, nominal theoretical beat in Hz)] from the engine row fb_theory_nominal_hz (THEORY side)."""
        f = self._if_d().get("fb_theory_nominal_hz")
        ids = [t.id for t in self.state.targets.enabled]
        if f is None or f.value is None or len(f.value) != len(ids):
            return []
        return [(i, float(v)) for i, v in zip(ids, f.value)]

    def _metrics_stft(self, box, d) -> bool:
        """Compact indicators of the Beat frequency / Spectrogram views (engine values only). True when written."""
        pd = self._if_pd(self._if_pid())
        if isinstance(pd, Exception) or pd.status != "EVALUATED":
            return False
        if self.view == "Spectrogram":
            res, seg, hop = pd.derived.get("stft_resolution_hz"), pd.derived.get("stft_segment_s"), pd.derived.get("stft_hop_s")
            self.w_m1.value = box.format(n="STFT frequency cell", v=f"{res.value:.1f} Hz" if res is not None else "—", t="1 / segment duration · zero padding only smooths")
            self.w_m2.value = box.format(n="Segment / hop", v=f"{seg.value * 1e3:.1f} / {hop.value * 1e3:.1f} ms" if seg is not None and hop is not None else "—",
                                         t=f"{self.if_stft['window']} window · engine values")
            return True
        est, set_ = d.get("beat_estimate_hz"), d.get("beat_theory_settled_hz")
        if est is None or est.value is None or set_ is None:
            return False
        ids = [t.id for t in self.state.targets.enabled]
        cmp_ = np.abs(np.asarray(set_.value, dtype=float))
        k = int(np.nanargmin(np.abs(cmp_ - abs(float(est.value)))))
        diff = float(est.value) - (float(set_.value[k]) if float(est.value) < 0 else cmp_[k])
        self.w_m1.value = box.format(n="Estimated beat (strongest line)", v=f"{float(est.value):+.0f} Hz" if self.state.mixer.architecture == "iq" else f"{abs(float(est.value)):.0f} Hz",
                                     t="single-tone fit of the filtered signal")
        self.w_m2.value = box.format(n=f"Nearest theory beat ({ids[k]}, settled)", v=f"{set_.value[k]:+.0f} Hz" if self.state.mixer.architecture == "iq" else f"{cmp_[k]:.0f} Hz",
                                     t=f"estimate − theory = {diff:+.0f} Hz · other targets not estimated" if len(ids) > 1 else f"estimate − theory = {diff:+.0f} Hz")
        return True

    # ------------------------------------------------------------------ figures
    def _message_fig(self, text):
        fig = self._fig
        fig.clf()
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=13, color="#5f6b7a", wrap=True)

    def _figure_png(self, current) -> bytes:
        ic = self.state.if_chain
        fig = self._fig
        fig.clf()
        pid = self._if_pid()
        fig.set_size_inches(self._fig_width(), 5.6 if self.view == "I/Q trajectory" else 4.3)
        if not ic.enabled:
            if self.view == "Time signal" and self.run is not None and "B6" in self.run.blocks and self.run.blocks["B6"].status == "EVALUATED":
                a = self.run.blocks["B6"].arrays
                t = np.asarray(a["t_dense_s"])
                ax = fig.add_subplot(111)
                tw = self._if_time_window()
                m = np.ones(t.shape, dtype=bool) if tw is None else (t >= tw[0]) & (t <= tw[1])
                if "if_v" in a:            # real mixer: one IF channel
                    ax.plot(t[m] * 1e3, np.real(np.asarray(a["if_v"]))[m], color=IN_C, lw=1.2, label="mixer output = ADC input (filter bypassed)")
                else:                      # I/Q mixer: the engine publishes the two channels i_v, q_v (lab_chain B6), no 'if_v'
                    ax.plot(t[m] * 1e3, np.real(np.asarray(a["i_v"]))[m], color=IN_C, lw=1.2, label="I channel: mixer output = ADC input (filter bypassed)")
                    ax.plot(t[m] * 1e3, np.real(np.asarray(a["q_v"]))[m], color=OUT_C, lw=1.2, label="Q channel: mixer output = ADC input (filter bypassed)")
                self._style(ax, "Time t (ms)", "Voltage (V)")
            else:
                self._message_fig("Filter OFF — the IF chain is bypassed:\nno filter response is applied to the signal.")
            return self._png()
        if pid not in IF_THEORY_PIDS and not current:
            self._message_fig("Settings changed — press Run to compute the IF block.\n(No result of the previous settings is shown as current.)")
            return self._png()
        pd = self._if_pd(pid)
        if isinstance(pd, Exception):
            self._message_fig(f"The engine could not evaluate this view:\n{type(pd).__name__}: {textwrap.fill(str(pd), 100)}")
            return self._png()
        if pd.status != "EVALUATED":
            hint = "\n\nSelect the I/Q architecture in the Mixer scope to see this view." if pid == "s7_iq" else ""
            self._message_fig(f"{pd.status}: " + textwrap.fill(pd.reason, 100) + hint)
            return self._png()
        draw = {"s7_waveform": self._if_time, "s7_spectrum": self._if_spectrum, "s7_response": self._if_magnitude, "s7_phase_delay": self._if_phase,
                "s7_beat": self._if_beat, "s7_spectrogram": self._if_spectrogram, "s7_impulse_step": self._if_impulse, "s7_iq": self._if_iq}[pid]
        return draw(pd)

    def _if_time(self, pd) -> bytes:
        fig, sig = self._fig, self._sig()
        iq = any(s.name == "input I" for s in pd.series)
        pairs = (("input I", "output I"), ("input Q", "output Q")) if iq else (("input", "output"),)
        ylabs = ("I branch (V)", "Q branch (V)") if iq else ("Voltage (V)",)
        axes = np.atleast_1d(fig.subplots(len(pairs), 1, sharex=True))
        tw = self._if_time_window()
        for k, (ax, (ni, no), yl) in enumerate(zip(axes, pairs, ylabs)):
            for s in pd.series:
                if s.name == ni and sig != "Output only":
                    col, lw, al, lab = IN_C, 1.1, 0.75, "IF input (mixer output)"
                elif s.name == no and sig != "Input only":
                    col, lw, al, lab = OUT_C, 1.8, 1.0, "filter output"
                else:
                    continue
                x, y = np.asarray(s.x), np.real(np.asarray(s.y))
                m = np.ones(x.shape, dtype=bool) if tw is None else (x >= tw[0]) & (x <= tw[1])
                ax.plot(x[m] * 1e3, y[m], color=col, lw=lw, alpha=al, label=lab)
            self._style(ax, "Time t (ms)" if k == len(axes) - 1 else "", yl, footer=k == 0, inside=iq)
        return self._png(**({"top": 0.93, "bottom": 0.12, "hspace": 0.12} if iq else {}))

    def _if_spectrum(self, pd) -> bytes:
        fig, sig, ic = self._fig, self._sig(), self.state.if_chain
        ax = fig.add_subplot(111)
        psd = "PSD" in (pd.panels[0].ylabel or "")
        for s in pd.series:
            if s.panel != 0 or (s.name == "input" and sig == "Output only") or (s.name == "output" and sig == "Input only"):
                continue
            x, y = np.asarray(s.x), np.abs(np.asarray(s.y))
            lab = "IF input spectrum" if s.name == "input" else "filter output spectrum" if s.name == "output" else s.name
            ax.plot(x / 1e3, y, color=IN_C if s.name == "input" else OUT_C, lw=1.2 if s.name == "input" else 2.0, marker="o", ms=3,
                    alpha=0.8 if s.name == "input" else 1.0, label=lab)
        ymax = ax.get_ylim()[1]
        for v in pd.vlines:
            if v.name.startswith("theory beat"):
                ax.axvline(v.x / 1e3, color=THEORY_C, ls="--", lw=1)             # signed for an I/Q channel, |f_b| for a real one (engine value)
                ax.text(v.x / 1e3, ymax * 0.97, " " + v.name.replace("theory beat ", "beat ") + " (theory)", color=THEORY_C, fontsize=9, va="top")
            elif v.role == "estimate":
                ax.axvline(v.x / 1e3, color="#c2255c", ls="-", lw=1.3, alpha=0.85, label=f"{v.name}: {v.x:+.0f} Hz" if self.state.mixer.architecture == "iq" else f"{v.name}: {abs(v.x):.0f} Hz")
        ax.axvline(ic.lpf_fc_hz / 1e3, color=MODEL_C, ls=":", lw=1.6, label=f"cutoff f_c = {_fmt_hz(ic.lpf_fc_hz)}")
        self._style(ax, "Frequency f (kHz)", "Power spectral density (V²/Hz)" if psd else "Amplitude spectrum (V)")
        return self._png()

    def _if_section_mode(self, default) -> str:
        """Which curves of a Frequency response view are drawn: 'cascade', 'sections' or 'both'; 'default' = the accepted drawing of the view."""
        return default if self.if_sections == "default" else self.if_sections

    def _if_markers(self, ax, pd, y_of=None):
        """The theoretical beat of every target on a response plot: dashed vertical line plus a label (THEORY, engine row fb_theory_nominal_hz)."""
        for k, (tid, fb) in enumerate(self._if_beats()):
            if abs(fb) <= 0:
                continue
            ax.axvline(abs(fb), color=TGT_PAL[k % len(TGT_PAL)], ls="--", lw=1.0, alpha=0.8)
            ax.text(abs(fb), 0.02, f" {tid}: {abs(fb):.0f} Hz", transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="bottom", fontsize=8.5, color=TGT_PAL[k % len(TGT_PAL)])

    def _if_magnitude(self, pd) -> bytes:
        ax, ic = self._fig.add_subplot(111), self.state.if_chain
        mode = self._if_section_mode("cascade")
        n_post = ic.post_sections
        for s in pd.series:
            x_, y_ = np.asarray(s.x), np.real(np.asarray(s.y))
            if s.name == "chain total" and mode in ("cascade", "both"):
                ax.semilogx(x_, y_, color=MODEL_C, lw=2.2, label=f"|H(f)| of the complete cascade ({'HP x ' if ic.hpf_enabled else ''}gain x {ic.lpf_family} LP, order {ic.lpf_order}"
                                                               + (f", + {n_post} identical post section{'s' if n_post > 1 else ''}" if n_post else "") + ")")
            elif s.name == "low-pass section" and mode in ("sections", "both"):
                ax.semilogx(x_, y_, color=THEORY_C, lw=1.5, ls="--", label="low-pass section alone (one stage, no gain)" + (f"; the cascade holds it {n_post + 1} times" if n_post else ""))
            elif s.name == "high-pass section" and mode in ("sections", "both"):
                ax.semilogx(x_, y_, color="#7a4fd6", lw=1.5, ls="--", label="high-pass section alone (AC coupling, no gain)")
        for v in pd.vlines:
            if "corner" in v.name:
                ax.axvline(v.x, color=MODEL_C, ls=":", lw=1.6, label=f"{'cutoff f_c' if v.name.startswith('low') else 'high-pass corner'} = {_fmt_hz(v.x)}")
            elif "Nyquist" in v.name:
                ax.axvline(v.x, color=THEORY_C, ls="--", lw=1, label="ADC Nyquist f_s/2")
        for m in pd.markers:
            for k, (x_, y_) in enumerate(zip(m.x, m.y)):
                ax.plot([x_], [y_], "o", color=OUT_C, ms=7, mec="#7a2e00", zorder=5, label="gain at each target's theoretical beat" if k == 0 else None)
        self._if_markers(ax, pd)
        ax.set_ylim(-60, 5)
        ax.set_xlim(left=50.0)
        self._style(ax, "Frequency f (Hz, log scale)", "Magnitude |H| (dB)")
        return self._png()

    def _if_phase(self, pd) -> bytes:
        ax, group = self._fig.add_subplot(111), self._sig() == "Group delay"
        panel = 1 if group else 0
        mode = self._if_section_mode("both")
        for s in pd.series:
            if s.panel != panel:
                continue
            tot = "total" in s.name
            if (tot and mode == "sections") or (not tot and mode == "cascade"):
                continue
            y = np.real(np.asarray(s.y)) * (1e3 if group else 1.0)
            ax.semilogx(np.asarray(s.x), y, color=MODEL_C if tot else (THEORY_C if "low" in s.name else "#7a4fd6"), ls="-" if tot else "--", lw=2.2 if tot else 1.3,
                        label=s.name.replace("chain total", "whole IF chain").replace("low-pass", "low-pass section").replace("high-pass", "high-pass section"))
        for v in pd.vlines:
            ax.axvline(v.x, color=MODEL_C, ls=":", lw=1.4, label=f"{v.name} = {_fmt_hz(v.x)}")
        self._if_markers(ax, pd)
        ax.set_xlim(left=10.0)
        self._style(ax, "Frequency f (Hz, log scale)", "Group delay τ_g (ms)" if group else "Phase arg H(f) (rad)")
        return self._png()

    def _if_impulse(self, pd) -> bytes:
        fig, sig = self._fig, self._sig()
        panels = [p for p in (0, 1) if not (p == 0 and sig == "Step response") and not (p == 1 and sig == "Impulse response")]
        axes = np.atleast_1d(fig.subplots(len(panels), 1))
        for k, (ax, pn) in enumerate(zip(axes, panels)):
            for s in pd.series:
                if s.panel != pn:
                    continue
                tot = "section" not in s.name
                ax.plot(np.asarray(s.x) * 1e3, np.real(np.asarray(s.y)), color=MODEL_C if tot else THEORY_C, ls="-" if tot else "--", lw=2.0 if tot else 1.3,
                        label=("impulse response h(t), strictly proper part" if pn == 0 else s.name.replace("step response of the chain", "step response of the whole IF chain")))
            if pn == 1:
                for v in pd.vlines:
                    ax.axvline(v.x * 1e3, color=OUT_C, ls=":", lw=1.4, label=f"{v.name} = {v.x * 1e3:.2f} ms")
            self._style(ax, "Time t (ms)" if k == len(axes) - 1 else "", "h(t) (1/s)" if pn == 0 else "Step response s(t) (1)", footer=k == 0, inside=len(axes) > 1)
        dw = pd.derived.get("dirac_weight")
        if dw is not None and dw.value:
            self._fig.text(0.07, 0.93, f"Dirac weight at t = 0: {dw.value:.4g}", fontsize=9, color=THEORY_C)
        return self._png(**({"top": 0.93, "bottom": 0.12, "hspace": 0.12} if len(axes) > 1 else {}))

    def _stft_caption(self, pd, dt):
        """The explicit STFT parameters of the beat / spectrogram views: window, segment, hop / overlap, frequency cell (engine values)."""
        dv = pd.derived
        seg = dv.get("stft_segment_length")
        hop = dv.get("stft_hop")
        res = dv.get("stft_resolution_hz")
        if seg is None:                                           # spectrogram: seconds are engine values, samples follow from the dense grid
            seg_s, hop_s = float(dv["stft_segment_s"].value), float(dv["stft_hop_s"].value)
            seg_n, hop_n = int(round(seg_s / dt)), int(round(hop_s / dt))
        else:
            seg_n, hop_n = int(seg.value), int(hop.value)
            seg_s, hop_s = seg_n * dt, hop_n * dt
        ov = 100.0 * (1.0 - hop_n / max(seg_n, 1))
        return (f"STFT: {self.if_stft['window']} window · segment {seg_n} samples ({seg_s * 1e3:.1f} ms) · hop {hop_n} samples ({hop_s * 1e3:.1f} ms), overlap {ov:.0f} % · "
                f"frequency cell {float(res.value):.1f} Hz (zero padding only smooths) · sampling {1.0 / dt:.0f} Hz")

    def _if_beat(self, pd) -> bytes:
        fig, ic = self._fig, self.state.if_chain
        ax = fig.add_subplot(111)
        k, dt = 0, None
        lim = 1.8 * max([abs(b) for _i, b in self._if_beats()] + [1.0])
        iq_ = self.state.mixer.architecture == "iq"
        for s in pd.series:
            x, y = np.asarray(s.x), np.real(np.asarray(s.y))
            if s.name.startswith("theory beat"):
                y = np.where(np.abs(y) <= lim, y, np.nan)           # display only: the sweep-restart transients (far above every beat) are clipped, never the estimate
                ax.plot(x, y, color=TGT_PAL[k % len(TGT_PAL)], ls="--", lw=1.2, alpha=0.9, label="theory " + s.name[len("theory beat "):])
                k += 1
                dt = float(np.median(np.diff(x))) if dt is None else dt
            elif s.style == "markers":
                ax.plot(x, y, "o", color=OUT_C, ms=5.5, mec="#7a2e00", label="engine estimate: strongest line of each STFT segment")
            else:
                ax.plot(x, y, color="#c2255c", lw=2.4, label=f"{s.name} (longest unmasked run)")
        if dt is None:
            dt = 1.0 / 8000.0
        ax.set_xlim(0, float(pd.series[0].x[-1]))
        ax.set_ylim(-lim if iq_ else 0.0, lim)
        self._style(ax, "Time t (s)", "Beat frequency (Hz)" if iq_ else "Beat frequency |f_b| (Hz)")
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.2), ncol=3, frameon=False, fontsize=9)
        several = len(self.state.targets.enabled) > 1
        cap = self._stft_caption(pd, dt)
        if several:
            cap += "\nSeveral targets: only the STRONGEST line per segment is estimated; the other targets have no estimate here and the scene is never reduced to one instantaneous frequency."
        cap += " · restart transients above the beat range are clipped from the theory lines"
        self._fig.text(0.06, 0.01, textwrap.fill(cap, 165), fontsize=8.6, color="#4a5565", va="bottom", ha="left")
        return self._png(top=0.80, bottom=0.25 if several else 0.2)

    def _if_spectrogram(self, pd) -> bytes:
        fig = self._fig
        ax = fig.add_subplot(111)
        im = pd.images[0]
        z = np.abs(np.asarray(im.z, dtype=complex))
        zmax = float(np.nanmax(z)) if np.isfinite(z).any() else 1.0
        zdb = 20.0 * np.log10(np.maximum(z, zmax * 1e-12) / zmax)
        mesh = ax.pcolormesh(np.asarray(im.x), np.asarray(im.y), zdb, shading="auto", cmap="viridis", vmin=-60.0, vmax=0.0, rasterized=True,
                             edgecolors="none", linewidth=0, antialiased=False)
        cb = fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.025)
        cb.set_label("STFT amplitude (dB re the largest cell; 60 dB shown)", fontsize=9.5, color="#4a5565")
        cb.ax.tick_params(labelsize=9, colors="#6b7685")
        dt, k = 1.0 / 8000.0, 0
        for s in pd.series:
            x, y = np.asarray(s.x), np.real(np.asarray(s.y))
            if s.name.startswith("theory beat"):
                lim0 = 1.8 * max([abs(b) for _i, b in self._if_beats()] + [1.0])
                ax.plot(x, np.where(np.abs(y) <= lim0, y, np.nan), color="white", ls="--", lw=0.9, alpha=0.75)
                k += 1
                dt = float(np.median(np.diff(x)))
            elif s.style == "markers":
                ax.plot(x, y, "o", color="#ffb000", ms=4.5, mec="black", mew=0.6, label="engine ridge: strongest line per segment")
        lim = max([abs(b) for _i, b in self._if_beats()] + [0.0]) * 1.8
        nyq = float(np.nanmax(np.abs(np.asarray(im.y))))
        lim = min(nyq, max(lim, 6.0 * float(pd.derived["stft_resolution_hz"].value)))
        ax.set_ylim((-lim if self.state.mixer.architecture == "iq" else 0.0), lim)
        ax.set_xlim(float(im.x[0]), float(im.x[-1]))
        self._style(ax, "Time t (s)", "Frequency f (Hz)")
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], marker="o", ls="", color="#ffb000", mec="black", ms=5.5), Line2D([], [], color="#6b7685", ls="--", lw=1.2)]
        ax.legend(hs, ["engine ridge: strongest line per segment", "theory beat of each target (dashed, truth side)"], loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2, frameon=False, fontsize=9.5)
        cap = self._stft_caption(pd, dt) + f" · frequency axis shown to ±{lim:.0f} Hz of ±{nyq:.0f} Hz" if self.state.mixer.architecture == "iq" else self._stft_caption(pd, dt) + f" · frequency axis shown to {lim:.0f} Hz of {nyq:.0f} Hz"
        self._fig.text(0.06, 0.01, textwrap.fill(cap, 165), fontsize=8.6, color="#4a5565", va="bottom", ha="left")
        return self._png(top=0.86, bottom=0.2, right=0.93)

    def _if_iq(self, pd) -> bytes:
        ax, sig = self._fig.add_subplot(111), self._sig()
        for s in pd.series:
            before = s.name.startswith("before")
            if (before and sig == "After the filter") or (not before and sig == "Before the filter"):
                continue
            z = np.asarray(s.y)
            tt = np.asarray(s.x)
            ok = np.isfinite(z) & (tt >= TIME_WINDOW_S[0]) & (tt <= TIME_WINDOW_S[1])           # the first three ramp periods, as in the time view (display window)
            ax.plot(z.real[ok], z.imag[ok], color=IN_C if before else OUT_C, lw=1.0 if before else 1.6, alpha=0.7 if before else 1.0,
                    label="before the filter (I + jQ)" if before else "after the filter (I + jQ)")
            if ok.any():
                i0 = int(np.flatnonzero(ok)[0])
                ax.plot([z.real[i0]], [z.imag[i0]], "o", color=IN_C if before else OUT_C, ms=6, mec="black", mew=0.6)
        ax.axhline(0, color="#c9d1db", lw=0.8)
        ax.axvline(0, color="#c9d1db", lw=0.8)
        ax.set_aspect("equal", adjustable="datalim")                               # EQUAL physical scales: a circle stays a circle
        self._style(ax, "I (V)", "Q (V)")
        self._fig.text(0.06, 0.035, textwrap.fill("Equal axis scales (an imbalance would show as an ellipse) · first 36.8 ms of the record (display window) · dots mark the first valid sample · "
                                                  "counter-clockwise = positive beat", 120), fontsize=8.6, color="#4a5565", va="bottom", ha="left")
        return self._png(top=0.88, bottom=0.2)

    def _style(self, ax, xl, yl, footer=True, inside=False):
        ax.set_xlabel(xl, fontsize=10.5, color="#4a5565")
        ax.set_ylabel(yl, fontsize=10.5, color="#4a5565")
        ax.grid(True, color="#edf0f4")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#c9d1db")
        ax.tick_params(colors="#6b7685", labelsize=9.5)
        if inside:
            ax.legend(loc="best", ncol=1, frameon=True, framealpha=0.9, edgecolor="#e2e7ee", fontsize=9)
        else:
            ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=4, frameon=False, fontsize=9.5)
        if footer:
            self._fig.text(0.995, 0.01, scenario_fig_note("computed by fmcwsim · scaled educational scene", self.state), ha="right", va="bottom", fontsize=8, color="#a3adb9")

    def _png(self, **adj) -> bytes:
        kw = dict(left=0.06, right=0.99, top=0.86, bottom=0.13)
        kw.update(adj)
        self._fig.subplots_adjust(**kw)
        buf = io.BytesIO()
        self._canvas.print_png(buf)
        return buf.getvalue()


# ============================================================================================== UI Increment 2: Signal generator / VCO
# Same workspace (LabWorkspace extends the accepted IF workspace; the IF code above is unchanged except for widget references and the
# hash-based currency test). Engine facade of scope 1: fmcwsim.lab_compute_a (plot_data b1.inst_frequency / b1.signal / b1.spectrum,
# derived_quantities('scope1_generation'), suggest_view, suggest_sfcw_plan) on the B1 result of the shared lab_chain.ChainRunner.
from fmcwsim import lab_compute_a as A  # noqa: E402

OPERATIONAL = ("Generator", "TX", "Propagation", "Targets", "RX", "Mixer", "IF", "ADC", "DSP")
SCOPE_BLOCK = {"Generator": "B1", "TX": "B2", "Propagation": "B3", "Targets": "B4", "RX": "B5", "Mixer": "B6", "IF": "B7", "ADC": "B8", "DSP": "B9"}
GEN_VIEWS = {"Instantaneous frequency": A.S1_FREQ, "Generated signal": A.S1_SIGNAL, "Spectrum": A.S1_SPECTRUM}
GEN_KINDS = (("CW", "cw"), ("Triangular FMCW", "triangle"), ("Sawtooth FMCW", "sawtooth"), ("SFCW", "sfcw"))
# the second primary control follows the waveform: (field, label, min, max) in Hz
GEN_P2 = {"sawtooth": ("generator.bandwidth_hz", "Bandwidth B", 500.0, 8000.0),
          "triangle": ("generator.bandwidth_hz", "Bandwidth B", 500.0, 8000.0),
          "cw": ("generator.f0_hz", "Carrier frequency f<sub>0</sub>", 300.0, 3000.0),
          "sfcw": ("generator.sfcw_step_hz", "Frequency step Δf", 100.0, 1000.0)}
# phase convention per waveform = the one of the accepted scaled reference presets (ref_*_scaled_*); the engine refuses 'vco' for SFCW
GEN_PHASE_MODEL = {"sfcw": "coherent", "cw": "vco", "sawtooth": "vco", "triangle": "vco"}
# advanced fields: (path, label, unit scale, unit text); shown only while the engine registry marks them active (and not the primary control)
GEN_ADV = (("generator.f0_hz", "Carrier frequency f0", 1.0, "Hz"), ("generator.chirp_s", "Ramp duration", 1e3, "ms"),
           ("generator.idle_s", "Reset (idle) time", 1e3, "ms"), ("generator.sfcw_n_steps", "Number of steps N", None, ""),
           ("generator.sfcw_t_step_s", "Step duration", 1e3, "ms"), ("tx.a_in_v", "Signal amplitude A_in (shared with TX)", 1.0, "V"),
           ("generator.phi0_rad", "Initial phase", 1.0, "rad"), ("generator.phase_model", "Phase model", None, ""),
           ("generator.spectrum_representation", "Signal representation", None, ""),
           ("generator.k_v_hz_per_v", "VCO gain", 1.0, "Hz/V"), ("generator.v0_v", "VCO offset voltage", 1.0, "V"))
GEN_INTERP = {
    ("Instantaneous frequency", "sawtooth"): "Each ramp sweeps the frequency linearly by B, then the generator returns to the start frequency during the reset interval.",
    ("Instantaneous frequency", "triangle"): "The frequency rises by B on the up-ramp and falls back on the down-ramp, so up- and down-sweeps alternate.",
    ("Instantaneous frequency", "cw"): "The frequency stays constant: a CW waveform carries no frequency modulation, so it gives Doppler but no range from the sweep.",
    ("Instantaneous frequency", "sfcw"): "The frequency steps by Δf at every dwell; the N steps together span the synthetic bandwidth.",
    ("Generated signal", None): "Real (I) and imaginary (Q) parts of the signal's complex envelope about the reference carrier; their oscillation rate follows f(t) − f_c.",
    ("Spectrum", "cw"): "A single line at the carrier, widened by the finite observation window.",
    ("Spectrum", "sfcw"): "Energy at the step frequencies, each widened by the finite dwell and observation time.",
    ("Spectrum", None): "The sweep spreads the energy over the band between f_min and f_max; window and observation time shape the edges.",
}
GEN_EQ = {
    ("Instantaneous frequency", "sawtooth"): r"$$f(t) = f_0 + \frac{B}{T_c}\,t,\quad 0 \le t < T_c$$",
    ("Instantaneous frequency", "triangle"): r"$$f(t) = f_0 + \frac{B}{T_c}\,t \;\;(\text{up}),\qquad f(t) = f_0 + B - \frac{B}{T_c}\,t \;\;(\text{down})$$",
    ("Instantaneous frequency", "cw"): r"$$f(t) = f_0$$",
    ("Instantaneous frequency", "sfcw"): r"$$f_k = f_0 + k\,\Delta f,\quad k = 0,\dots,N-1$$",
    ("Generated signal", None): r"$$s(t) = A\cos\!\left(2\pi\!\int_0^t f(\tau)\,d\tau + \varphi_0\right)$$",
    ("Spectrum", None): r"$$S(f) = \mathcal{F}\{\,w(t)\,s(t)\,\}$$",
}


def _vals(s):
    """The values a lab_compute_a Series is drawn with (its declared transform: real / imag / abs ...), as the engine facade defines them."""
    v = getattr(s, "values", None)
    if callable(v):
        v = v()
    return np.asarray(v if v is not None else np.real(s.y), dtype=float)


# ============================================================================================== UI Increment 3: Transmitter (TX)
# Engine facade of scope 2: fmcwsim.lab_compute_a (plot_data b2.signals / b2.spectra / b2.pattern, derived_quantities('scope2_tx')) on the
# B2 result of the shared lab_chain.ChainRunner. Nothing is computed here: amplitudes, spectra, powers and patterns are engine values.
import textwrap  # noqa: E402

TX_VIEWS = {"Input / output signals": A.S2_SIGNALS, "Input / output spectra": A.S2_SPECTRA, "Antenna radiation pattern": A.S2_PATTERN}
TX_DEFAULT_VIEW = "Input / output signals"
TX_PATTERNS = (("None (factor 1)", "none"), ("Rectangular aperture", "rectangular_aperture"), ("Circular aperture", "circular_aperture"))
# advanced fields: (path, label, unit); shown only while the engine registry marks them active for the present state
TX_ADV = (("tx.antenna_directivity_dbi", "Antenna directivity D", "dBi"), ("tx.antenna_efficiency", "Antenna efficiency η", ""),
          ("tx.pattern", "Antenna pattern", ""), ("tx.pattern_width_m", "Aperture width a", "m"), ("tx.pattern_height_m", "Aperture height b", "m"),
          ("tx.pattern_diameter_m", "Aperture diameter d", "m"), ("tx.boresight_azimuth_deg", "Boresight azimuth", "deg"),
          ("tx.boresight_elevation_deg", "Boresight elevation", "deg"), ("tx.phase_rad", "Insertion phase θ", "rad"),
          ("tx.r_load_ohm", "Reference impedance R_load", "Ω"), ("rx.polarization_model", "Polarization model", ""),
          ("rx.pol_tx_state", "TX polarization state", ""), ("rx.pol_tx_angle_deg", "TX linear polarization angle", "deg"))
TX_EXAMPLE_PRESET = "edusim_lab_like_sawtooth_EXAMPLE"   # engine preset of scale 'lab_class_example' (lambda = 0.14 m, aperture 0.22 m = 1.6 lambda)
TX_EQ = {"Input / output signals": r"$$P_t\,[\mathrm{dBm}] = P_{in}\,[\mathrm{dBm}] + G_{PA}\,[\mathrm{dB}] - L_{line}\,[\mathrm{dB}]$$",
         "Input / output spectra": r"$$|Y(f)| = g\,|X(f)|,\qquad g = 10^{(G_{PA}-L_{line})/20}$$",
         "Antenna radiation pattern": r"$$\mathrm{EIRP} = G_t\,P_t,\qquad G_t = \eta\,D$$"}


def _fmt_w(w: float) -> str:
    a = abs(w)
    return f"{w:.3g} W" if a >= 1 else f"{w * 1e3:.3g} mW" if a >= 1e-3 else f"{w * 1e6:.3g} µW" if a >= 1e-6 else f"{w * 1e9:.3g} nW"


def _fmt_v(v: float) -> str:
    return f"{v:.3g} V" if abs(v) >= 1 else f"{v * 1e3:.3g} mV"


class _TxMixin:
    """TX scope of the unified workspace (mixed into LabWorkspace below)."""

    # ------------------------------------------------------------------ widgets
    def _show_tx(self):
        if self._tx is None:
            self._build_tx()
        self._sync_tx()
        t = self._tx
        self._set_slots('<div class="ws-title"><h2>Transmitter (TX)</h2><span class="role">Amplifies the waveform and radiates it through the antenna.</span></div>',
                        t["ctrls"], t["viewbar"], t["adv"], t["foot"])

    def _build_tx(self):
        t = {}
        tx = self.state.tx
        t["gain"] = _tag(W.FloatSlider(value=tx.gain_db, min=-20.0, max=40.0, step=0.5, readout=False, continuous_update=False,
                                       layout=W.Layout(width="260px")), "ws-tx-gain")
        t["gain_val"] = _tag(W.HTML(), "ws-tx-gain-value")
        t["loss"] = _tag(W.FloatSlider(value=tx.line_loss_db, min=0.0, max=30.0, step=0.1, readout=False, continuous_update=False,
                                       layout=W.Layout(width="260px")), "ws-tx-loss")
        t["loss_val"] = _tag(W.HTML(), "ws-tx-loss-value")
        t["ctrls"] = (W.HTML('<span class="ws-lbl">Amplifier gain G<sub>PA</sub> (power)</span>'), t["gain"], t["gain_val"],
                      W.HTML('<span class="ws-lbl">Feed-line loss L<sub>line</sub></span>'), t["loss"], t["loss_val"])
        t["view"] = _tag(W.ToggleButtons(options=list(TX_VIEWS), value=self.tx_view, style={"button_width": "190px"}), "ws-tx-view")
        t["example"] = _tag(W.ToggleButton(value=False, description="Lab-class example preview", layout=W.Layout(width="200px", display="none"),
                                           tooltip="Separate lab-class configuration (not your shared experiment); never written into the shared state"),
                            "ws-tx-example")
        t["viewbar"] = self._sub_build("TX", W.HBox([W.HTML('<span class="ws-lbl">View</span>'), t["view"], t["example"]], layout=W.Layout(align_items="center")))
        t["adv_box"] = W.VBox()
        t["adv"] = _tag(W.Accordion(children=[t["adv_box"]], selected_index=None, layout=W.Layout(margin="6px 16px 0 16px")), "ws-tx-advanced")
        t["fields"] = {}
        t["foot"] = (f'<div class="ws-foot">UI Increment 3 · {SCENARIO_NOTE} · ideal linear, memoryless amplifier with matched terminals (no compression, noise or '
                     'harmonics) · G is a POWER gain: the voltage amplitude scales by 10<sup>G/20</sup> · results computed by fmcwsim</div>')
        self._tx = t
        t["gain"].observe(lambda c: self._tx_edit("tx.gain_db", float(c["new"])), "value")
        t["loss"].observe(lambda c: self._tx_edit("tx.line_loss_db", float(c["new"])), "value")
        t["view"].observe(self._on_tx_view, "value")
        t["example"].observe(lambda c: None if self._muted else self._render(), "value")

    @staticmethod
    def _fit(slider, v):
        slider.max = max(slider.max, v)
        slider.min = min(slider.min, v)

    def _sync_tx(self):
        """Put the widget values and advanced rows in line with the state, without triggering edits."""
        t, tx = self._tx, self.state.tx
        self._muted = True
        try:
            self._fit(t["gain"], tx.gain_db)
            t["gain"].value = tx.gain_db
            self._fit(t["loss"], tx.line_loss_db)
            t["loss"].value = tx.line_loss_db
            rows = []
            for path, label, unit in TX_ADV:
                blk, name = path.split(".")
                if not getattr(self.state, blk).is_active(name):
                    continue
                w = t["fields"].get(path) or self._make_tx_adv(path, label, unit)
                v = self._get(path)
                if w.value != v:
                    w.value = v
                rows.append(w)
            t["adv_box"].children = tuple(rows)
        finally:
            self._muted = False
        t["gain_val"].value = f'<span class="ws-val">{tx.gain_db:.1f} dB</span>'
        t["loss_val"].value = f'<span class="ws-val">{tx.line_loss_db:.1f} dB</span>'
        t["adv"].set_title(0, f"Advanced settings · {len(rows)} parameters")

    def _make_tx_adv(self, path, label, unit):
        st, lay = {"description_width": "230px"}, W.Layout(width="400px")
        lab = f"{label} ({unit})" if unit else label
        if path == "tx.pattern":
            w = W.Dropdown(options=list(TX_PATTERNS), value="none", description=lab, style=st, layout=lay)
        elif path == "rx.polarization_model":
            w = W.Dropdown(options=["scalar", "states"], value="scalar", description=lab, style=st, layout=lay)
        elif path == "rx.pol_tx_state":
            w = W.Dropdown(options=["linear", "RHC", "LHC"], value="linear", description=lab, style=st, layout=lay)
        else:
            w = W.FloatText(description=lab, style=st, layout=lay)
        w.observe(lambda c: self._tx_edit(path, c["new"] if isinstance(c["new"], str) else float(c["new"])), "value")
        self._tx["fields"][path] = _tag(w, "ws-tx-adv-" + path.split(".")[1])
        return w

    # ------------------------------------------------------------------ state and engine
    def _tx_edit(self, path, value):
        """A validated LabState edit (lab_core.set_field); a refusal keeps the previous state and is shown by name."""
        if self._muted:
            return
        try:
            new = L.set_field(self.state, path, value)
        except L.LabRefusal as e:
            self.message = f"Refused by the engine model: {e}"
            self._sync_tx()                 # widgets back to the (unchanged) state
            self._render()
            return
        self.message = ""
        self.state = new
        self._sync_tx()
        if self.auto():
            self._compute()
        self._render()

    def _on_tx_view(self, change):
        if self._muted:
            return
        self.tx_view = change["new"]
        self._render()          # never reruns the engine: plot_data reads the cached B2 run

    def _tx_b2(self):
        return self.tx_run.blocks.get("B2") if self.tx_run is not None else None

    def _tx_refused(self):
        b = self._tx_b2()
        return b is not None and b.status == "REFUSED"

    def _tx_reason(self):
        b = self._tx_b2()
        return "; ".join(r.text for r in b.reasons) if b is not None and b.reasons else ""

    def _tx_derived(self):
        if not self.current():
            return {}
        try:
            return A.derived_quantities("scope2_tx", self.state, self.tx_run)
        except Exception:
            return {}

    def _tx_example(self):
        """(state, run) of the lab-class example: a SEPARATE engine preset (never written into self.state), pattern type of the shared choice if it
        is an aperture, else a rectangular aperture. Evaluated by its own ChainRunner; its B2 status is the engine's verdict."""
        pat = self.state.tx.pattern if self.state.tx.pattern != "none" else "rectangular_aperture"
        if self._ex_cache is None or self._ex_cache[0] != pat:
            if self._ex_runner is None:
                self._ex_runner = C.ChainRunner()
            st = L.set_field(L.preset_state(TX_EXAMPLE_PRESET), "tx.pattern", pat)
            self._ex_cache = (pat, st, self._ex_runner.run(st, "B2", with_truth=False))
        return self._ex_cache[1], self._ex_cache[2]

    def _tx_preview(self) -> dict:
        """Validity and per-target applicability of the lab-class preview, from the ENGINE only: the preview's B2 validation and
        lab_core.pattern_farfield_distance_m (the closed form behind L-PATTERN-FARFIELD, evaluated at f_hi). B2 itself does not judge target distances."""
        st, run = self._tx_example()
        tx = st.tx
        dim = tx.pattern_diameter_m if tx.pattern == "circular_aperture" else max(tx.pattern_width_m, tx.pattern_height_m)
        r_ff, lam_hi = L.pattern_farfield_distance_m(st, dim)
        bs = run.validation.blocks.get("B2")
        ids = [f.id for f in (bs.findings if bs else ()) if not f.informational and f.status == bs.status]
        label = (bs.status if bs else "NOT_EVALUATED").replace("_", " ").lower()
        rows = [(t.id, t.range_m, t.range_m >= r_ff) for t in st.targets.enabled]
        return {"r_ff": r_ff, "lam_hi": lam_hi, "rows": rows, "validity": f"Preview: pattern {label}" + (f" ({', '.join(ids)})" if ids else "")}

    def _tx_preview_text(self) -> str:
        pv = self._tx_preview()
        tg = " · ".join(f"{i} {r:g} m: " + ("far field" if far else "near field, the pattern does not apply") for i, r, far in pv["rows"])
        return f"{pv['validity']} · Far-field distance {pv['r_ff']:.2f} m (λ at f_max = {pv['lam_hi']:.3f} m) · {tg}"

    def _tx_action_sentence(self) -> str:
        """ONE short actionable sentence for a refused B2 (the full engine diagnostic stays in the collapsed 'Technical detail')."""
        why, s = self._tx_reason(), self.state
        if "L-PATTERN-APERTURE" in why:
            lam0 = s.propagation.c_mps / s.generator.f0_hz
            return (f"An aperture pattern needs an aperture of at least one wavelength ({lam0:g} m in this scaled scene): "
                    "choose pattern 'none', or open the lab-class preview.")
        if "L-PATTERN-FARFIELD" in why:
            return ("A target lies inside the far-field distance of this aperture, where the pattern does not apply: choose pattern 'none', "
                    "a smaller aperture (at least one wavelength), or open the lab-class preview.")
        return "The engine refuses this TX configuration: change the setting that was just edited, or press Reset (details below)."

    # ------------------------------------------------------------------ rendering
    def _tx_validity(self):
        b = self._tx_b2()
        if b is None:
            return "off", "TX validity: not computed", ""
        if b.status == "REFUSED":
            return "bad", "TX refused by the model", "configuration refused by the engine model (see Technical detail)"
        bs = self.tx_run.validation.blocks.get("B2")
        st = bs.status if bs is not None else "NOT_EVALUATED"
        dot = {"REFUSED": "bad", "NOT_EVALUATED": "stale", "SUPPORTED": ""}.get(st, "cond")
        return dot, f"TX validity: {st.replace('_', ' ').lower()}", "; ".join(f.summary for f in (bs.findings if bs else ()))

    def _render_tx(self):
        self._sub_sync("TX")
        vd, vtext, vtip = self._tx_validity()
        vtip = vtip.replace('"', "'")
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            f'<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity" title="{vtip}"><span class="ws-dot {vd}"></span>{vtext}</span></div>')
        refused = self.current() and self._tx_refused()
        if refused:
            # the result is current, but the configuration is refused: never shown as a green success
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot bad"></span>REFUSED by the model</span>'
            self.w_run.layout.display = "none"
        elif self.current():
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed</span>'
            self.w_run.layout.display = None
        parts = []
        if self.message:
            parts.append(f'<div class="ws-msg" style="padding:2px 16px">ⓘ {html.escape(self.message)}</div>')
        if refused:
            parts.append('<div class="ws-msg lab-tag-ws-tx-refusal" style="padding:2px 16px">ⓘ ' + html.escape(self._tx_action_sentence()) +
                         '<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">' +
                         html.escape(self._tx_reason()) + '</div></details></div>')
        if self._tx_example_on():
            parts.append('<div class="ws-msg lab-tag-ws-tx-preview" style="padding:2px 16px">ⓘ ' + html.escape(self._tx_preview_text()) + '</div>')
        self.w_msg.value = "".join(parts)
        self._tx["example"].layout.display = None if self.tx_view == "Antenna radiation pattern" else "none"
        sentence = self._tx_interp()
        self.w_interp.value = f'<span class="ws-interp">ⓘ {sentence}</span>' if sentence else ""
        self.w_eq.value = TX_EQ[self.tx_view]
        self._tx_metrics()
        self.w_plot.value = self._mp_plot("TX")

    def _tx_example_on(self):
        return self.tx_view == "Antenna radiation pattern" and bool(self._tx["example"].value)

    def _tx_interp(self) -> str:
        v, tx = self.tx_view, self.state.tx
        d = self._tx_derived()
        g, net = d.get("amplitude_gain"), d.get("gain_pa_db")
        ok = g is not None and g.status == "EVALUATED" and net is not None and net.status == "EVALUATED"
        if self._tx_example_on():
            return ("Lab-class example, not your shared experiment: normalised power pattern F (0 dB at the peak) of the aperture in the front half-space; "
                    "the pattern applies only to targets beyond the far-field distance.")
        if self._tx_refused():
            return ""                      # the single actionable sentence is in the message line
        if v == "Input / output signals":
            if not ok:
                return "The amplifier scales the envelope; press Run to compute it."
            return (f"G is a POWER gain: the net {net.value:+.1f} dB (gain minus feed-line loss) multiplies power by {10 ** (net.value / 10):.3g} but the voltage "
                    f"amplitude only by g = {g.value:.3g} (matched R_load = {tx.r_load_ohm:g} Ω); both curves share one voltage scale.")
        if v == "Input / output spectra":
            if not ok:
                return "The amplifier scales the spectrum; press Run to compute it."
            return (f"Every spectral line rises by the same {20 * math.log10(g.value):+.1f} dB and no new frequency appears, so the occupied band, i.e. the "
                    "sweep bandwidth, is unchanged; the absence of harmonics is a property of this linear model.")
        if tx.pattern == "none":
            return ("Pattern 'none' means factor 1 in every direction (a flat 0 dB line): no angular information, and NOT an isotropic antenna; the declared "
                    "directivity D still applies at the peak. Gain G_t = η D, pattern F and directivity are different quantities.")
        return ("Normalised power pattern F (0 dB at the peak) in the azimuth and elevation cuts; the gain G_t = η D is the peak value and F scales it toward "
                "each target (directivity D, efficiency η and pattern F are distinct).")

    def _tx_metrics(self):
        box = '<div class="ws-metric" title="{ti}"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        d = self._tx_derived()

        def one(name, key_w, key_dbm, label_t):
            q = d.get(key_w)
            if q is not None and q.status == "EVALUATED" and q.value is not None:
                dbm = d.get(key_dbm)
                v = f"{dbm.value:.1f} dBm" if dbm is not None and dbm.status == "EVALUATED" else _fmt_w(q.value)
                return box.format(n=name, v=v, t=f"{_fmt_w(q.value)} · {label_t}", ti="")
            if q is None:
                return box.format(n=name, v="—", t="press Run" if not self.current() else "not available", ti="")
            return box.format(n=name, v="—", t=f"{q.status.replace('_', ' ').lower()} by the model", ti="")
        if self._tx_example_on():
            # preview-labelled values of the SEPARATE lab-class state; never the shared experiment's numbers
            pv = self._tx_preview()
            far = sum(1 for r in pv["rows"] if r[2])
            self.w_m1.value = box.format(n="Far-field distance (preview)", v=f"{pv['r_ff']:.2f} m", t=f"λ at f_max = {pv['lam_hi']:.3f} m", ti="")
            self.w_m2.value = box.format(n="Targets in far field (preview)", v=f"{far} of {len(pv['rows'])}", t="lab-class example", ti="")
            return
        self.w_m1.value = one("Power at the antenna P_t", "p_t", "p_t_dbm", "engine value")
        self.w_m2.value = one("EIRP", "eirp", "eirp_dbm", "equivalent power")

    def _tx_wrapped_message(self, text):
        self._message_fig("\n".join(textwrap.fill(p, 120) if p else "" for p in text.split("\n")))
        return self._tx_png_bytes()

    def _tx_png_bytes(self, **adj):
        kw = dict(left=0.06, right=0.99, top=0.86, bottom=0.13)
        kw.update(adj)
        self._fig.subplots_adjust(**kw)
        buf = io.BytesIO()
        self._canvas.print_png(buf)
        return buf.getvalue()

    def _tx_axes_style(self, ax, xl, yl):
        ax.set_xlabel(xl, fontsize=10.5, color="#4a5565")
        ax.set_ylabel(yl, fontsize=10.5, color="#4a5565")
        ax.grid(True, color="#edf0f4")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#c9d1db")
        ax.tick_params(colors="#6b7685", labelsize=9.5)

    def _tx_footer(self, text="computed by fmcwsim · scaled educational scene"):
        self._fig.text(0.995, 0.01, scenario_fig_note(text, self.state), ha="right", va="bottom", fontsize=8, color="#a3adb9")

    def _tx_png(self) -> bytes:
        fig = self._fig
        fig.clf()
        view = self.tx_view
        if not self.current():
            return self._tx_wrapped_message("Settings changed — press Run to compute the transmitter.")
        if view == "Antenna radiation pattern":
            return self._tx_pattern_png()
        if self._tx_refused():
            return self._tx_wrapped_message("REFUSED by the model — no result is shown for this configuration.")
        pd = A.plot_data(TX_VIEWS[view], self.state, self.tx_run)
        if pd.status != "EVALUATED":
            return self._tx_wrapped_message(f"{pd.status}: {'; '.join(r.text for r in pd.reasons)}")
        d = self._tx_derived()
        a_in, a_out = d.get("a_in"), d.get("a_out")
        show = self._sub("TX", "show")
        keep = lambda s: show == "both" or (show == "in") == s.name.startswith("before")  # noqa: E731  (the engine series of the selected signal(s))
        if view == "Input / output signals":
            axes = fig.subplots(1, 2, sharey=True)                  # the engine's two panels: the I and the Q part, input and output overlaid in each
            titles = [p.title for p in pd.panels]
            top = max([1.0] + [float(np.nanmax(np.abs(_vals(s)))) * 1e3 for s in pd.series])          # one scale for every choice: the selection never rescales the curves
            for s in pd.series:
                if not keep(s):
                    continue
                ax = axes[s.panel]
                inp = s.name.startswith("before")
                ax.plot(np.asarray(s.x) * 1e3, _vals(s) * 1e3, color=IN_C if inp else OUT_C, lw=1.4 if inp else 2.0, alpha=0.85 if inp else 1.0,
                        label=("amplifier input" + (f" (A_in = {_fmt_v(a_in.value)})" if a_in is not None and a_in.value is not None else "")) if inp
                        else ("antenna terminals" + (f" (A_out = {_fmt_v(a_out.value)})" if a_out is not None and a_out.value is not None else "")))
            for ax, ti, yl in zip(axes, titles, ("Voltage (mV)", "")):
                ax.set_ylim(-1.18 * top, 1.18 * top)
                ax.set_title(ti, fontsize=10, color="#4a5565", loc="left")
                self._tx_axes_style(ax, "Time t (ms)", yl)
            h, lab = axes[0].get_legend_handles_labels()
            fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=2, frameon=False, fontsize=9.5)
            fig.text(0.99, 0.985, "same voltage scale in both panels · " + {"both": "input and output overlaid", "in": "input only", "out": "output only"}[show],
                     ha="right", va="top", fontsize=9, color=THEORY_C)
            self._tx_footer()
            return self._tx_png_bytes(top=0.80, bottom=0.14, wspace=0.06)
        # spectra: both curves on ONE dB scale; the engine's own normalisation (amplitude spectrum, dB re 1 V)
        ax = fig.add_subplot(111)
        fc = pd.window.get("f_c_hz")
        peak = max(float(np.nanmax(_vals(s))) for s in pd.series)
        floor = peak - 70.0                                  # display range below the strongest bin (display only)
        for s in pd.series:
            if not keep(s):
                continue
            inp = s.name.startswith("before")
            ax.plot(np.asarray(s.x) / 1e3, np.maximum(_vals(s), floor), color=IN_C if inp else OUT_C, lw=1.4 if inp else 2.0, alpha=0.85 if inp else 1.0,
                    marker="o", ms=2.5, label="amplifier input spectrum" if inp else "antenna-terminal spectrum")
        ax.set_ylim(floor, peak + 6)
        if g := d.get("amplitude_gain"):
            if g.status == "EVALUATED":
                ax.text(0.99, 0.04, f"whole spectrum shifted by 20 log10 g = {20 * math.log10(g.value):+.1f} dB · same frequency support",
                        transform=ax.transAxes, ha="right", fontsize=9.5, color=THEORY_C)
        ax.set_title(f"amplitude spectrum (Hann window, dB re 1 V) of the complex envelope about f_c = {_fmt_hz(fc)}" if fc else "amplitude spectrum", fontsize=9.5,
                     color=THEORY_C, loc="right")
        self._tx_axes_style(ax, "Frequency offset f − f_c (kHz)", "Amplitude spectrum (dB re 1 V)")
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2, frameon=False, fontsize=9.5)
        self._tx_footer()
        return self._tx_png_bytes()

    def _tx_pattern_png(self) -> bytes:
        fig = self._fig
        example = self._tx_example_on()
        if example:
            st, run = self._tx_example()
            b = run.blocks.get("B2")
            if b is None or b.status != "EVALUATED":
                return self._tx_wrapped_message("LAB-CLASS EXAMPLE (not your shared experiment) — " + ("; ".join(r.text for r in b.reasons) if b is not None else "not computed"))
        else:
            st, run = self.state, self.tx_run
            if self._tx_refused():
                return self._tx_wrapped_message("REFUSED by the model — no pattern is drawn for the shared scaled experiment.\n"
                                                "The 'Lab-class example preview' shows a supported configuration instead.")
        pd = A.plot_data(A.S2_PATTERN, st, run)
        if pd.status != "EVALUATED":
            return self._tx_wrapped_message(f"{pd.status}: {'; '.join(r.text for r in pd.reasons)}")
        axes = fig.subplots(1, 2, sharey=True)
        titles = [p.title for p in pd.panels]
        for s in pd.series:
            ax = axes[s.panel]
            ax.plot(np.asarray(s.x), np.maximum(_vals(s), -50.0), color=OUT_C if not example else MODEL_C, lw=2.0, label="normalised power pattern F (dB, floor −50 dB)")
        marks = {}
        far = {i: f for i, _r, f in self._tx_preview()["rows"]} if example else {}
        for a in pd.annotations:
            if a.kind == "point" and a.x is not None and a.panel is not None:
                tid = a.name.split(" ")[0]
                tag = "" if tid not in far else " (far field)" if far[tid] else " (NEAR field: pattern n/a)"
                marks.setdefault((a.panel, round(a.x, 3), round(a.y, 3)), []).append(tid + tag)
        for (panel, x, y), names in marks.items():
            axes[panel].plot([x], [y], "o", color=THEORY_C, ms=6)
            axes[panel].annotate(", ".join(names), (x, y), textcoords="offset points", xytext=(30, -34), fontsize=9, color=THEORY_C,
                                   bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d5dbe3"), arrowprops=dict(arrowstyle="-", color="#c9d1db"))
        for ax, ti, yl, xl in zip(axes, titles, ("Normalised pattern F (dB)", ""), ("Azimuth (deg)", "Elevation (deg)")):
            ax.set_ylim(-52, 4)
            ax.set_xlim(-90, 90)
            ax.set_title(ti, fontsize=10, color="#4a5565", loc="left")
            self._tx_axes_style(ax, xl, yl)
        lam = pd.window.get("wavelength_m")
        if st.tx.pattern == "none":
            axes[0].text(0.5, 0.45, "pattern 'none': factor 1 in every direction\n(no angular information; NOT an isotropic antenna)", transform=axes[0].transAxes,
                         ha="center", va="center", fontsize=10.5, color=THEORY_C)
        if example:
            pat = st.tx.pattern.replace("_", " ")
            dim = st.tx.pattern_diameter_m if st.tx.pattern == "circular_aperture" else st.tx.pattern_width_m
            fig.text(0.06, 0.985, f"LAB-CLASS EXAMPLE — not your shared experiment · preset {TX_EXAMPLE_PRESET} · {pat} {dim:g} m · λ0 = {lam:.3f} m",
                     ha="left", va="top", fontsize=10, color="#7a4a00", bbox=dict(boxstyle="round,pad=0.3", fc="#fff3d6", ec="#e0b04a"))
            self._tx_footer("lab-class example (separate configuration) · computed by fmcwsim")
        else:
            fig.text(0.06, 0.985, f"shared scaled experiment · pattern '{st.tx.pattern}' · λ = {lam:.3f} m" if lam else "shared scaled experiment",
                     ha="left", va="top", fontsize=10, color=THEORY_C)
            self._tx_footer()
        return self._tx_png_bytes(top=0.84, bottom=0.14, wspace=0.06)


# ============================================================================================== UI Increment 4: Propagation
# Engine facade of scope 3: fmcwsim.lab_compute_a (plot_data b3.signals / b3.power_distance / b3.frequencies, derived_quantities('scope3_propagation'),
# controls('scope3_propagation')) on the B3 result of the shared lab_chain.ChainRunner. The scope-3 plots evaluate engine functions on their OWN short view
# grid (PlotData.source says so); nothing is computed here except display arithmetic of engine values (unit conversion, axis windows).
PROP_VIEWS = {"Transmitted / delayed signals": A.S3_SIGNALS, "Power vs distance": A.S3_POWER, "Instantaneous frequency": A.S3_FREQ}
PROP_DEFAULT_VIEW = "Transmitted / delayed signals"
PROP_DIST_MIN_M, PROP_DIST_MAX_M, PROP_DIST_STEP_M = 0.1, 3.0, 0.01       # sensible window of the scaled scene inside the engine's legal range (0 ... 1e7 m)
PROP_MODELS = (("Exact (retarded time)", "exact"),)                         # the ONLY delay model the engine supports (L-DELAY-MODEL refuses the others)
PROP_BLOCK_NAME = {"B1": "Generator", "B2": "TX"}
PROP_EQ_DELAY = r"$$\tau = \frac{2R}{c}\quad(\text{static target; a moving target follows the engine's exact retarded-time model})$$"
PROP_EQ_POWER = r"$$Q_t = \frac{\mathrm{EIRP}}{4\pi R^2},\qquad Q_b = \frac{\sigma\,Q_t}{4\pi R^2} = \frac{\mathrm{EIRP}\,\sigma}{(4\pi)^2 R^4}$$"
PROP_EQ_FREQ = {"sawtooth": r"$$f_{echo}(t) - f_{TX}(t) = -S\,\tau + f_D$$", "triangle": r"$$f_{echo}(t) - f_{TX}(t) = -S\,\tau + f_D$$",
                "cw": r"$$f_{echo}(t) - f_{TX}(t) = f_D$$", "sfcw": r"$$f_{echo}(t) = f_{TX}(t-\tau) + f_D$$"}


def _fmt_s(s: float) -> str:
    a = abs(s)
    return f"{s * 1e3:.3g} ms" if a >= 1e-3 else f"{s * 1e6:.3g} µs" if a >= 1e-6 else f"{s * 1e9:.3g} ns"


def _ann_y(a) -> float:
    """The displayed y of an engine annotation (its declared transform; same display arithmetic as lab_compute_a.Series.values)."""
    y = float(a.y)
    return 10.0 * math.log10(abs(y)) if a.transform == "db10" else 20.0 * math.log10(abs(y)) if a.transform == "db20" else y


class _PropMixin:
    """Propagation scope of the unified workspace (mixed into LabWorkspace below)."""

    # ------------------------------------------------------------------ widgets
    def _show_prop(self):
        if self._prop is None:
            self._build_prop()
        self._sync_prop()
        p = self._prop
        self._set_slots('<div class="ws-title"><h2>Propagation</h2><span class="role">Delays and weakens the transmitted wave on its way to the target and back.</span></div>',
                        p["ctrls"], p["viewbar"], p["adv"], p["foot"])

    def _build_prop(self):
        p = {}
        p["target"] = _tag(W.ToggleButtons(options=self._prop_target_options(), value=self.prop_target, style={"button_width": "150px"}), "ws-prop-target")
        p["dist"] = _tag(W.FloatSlider(value=PROP_DIST_MIN_M, min=PROP_DIST_MIN_M, max=PROP_DIST_MAX_M, step=PROP_DIST_STEP_M, readout=False,
                                       continuous_update=False, layout=W.Layout(width="200px")), "ws-prop-dist")
        p["dist_val"] = _tag(W.HTML(), "ws-prop-dist-value")
        p["model"] = _tag(W.HTML(), "ws-prop-model")      # read-only: the engine supports ONE delay model (exact retarded time); nothing to choose
        p["dist_lbl"] = _tag(W.HTML(), "ws-prop-dist-label")
        p["ctrls"] = (W.HTML('<span class="ws-lbl">Target examined</span>'), p["target"],
                      p["dist_lbl"], p["dist"], p["dist_val"], p["model"])
        p["view"] = _tag(W.ToggleButtons(options=list(PROP_VIEWS), value=self.prop_view, style={"button_width": "210px"}), "ws-prop-view")
        p["viewbar"] = self._sub_build("Propagation", W.HBox([W.HTML('<span class="ws-lbl">View</span>'), p["view"]], layout=W.Layout(align_items="center")))
        # 10E.1 (approved design): c is set by the selected configuration (Educational · scaled 1000 m/s, Physical · laboratory 299 792 458 m/s); read-only in the workspace
        p["c"] = _tag(W.FloatText(value=self.state.propagation.c_mps, description="Propagation speed c (m/s) · set by the configuration", style={"description_width": "330px"},
                                  disabled=True, layout=W.Layout(width="520px")), "ws-prop-c")
        _set_tip(p["c"], "The propagation speed belongs to the selected configuration: 1000 m/s in the illustrative scaled scene, 299 792 458 m/s in the physical laboratory "
                         "reference. Choose the configuration in the header.")
        gaps = ('<div class="ws-lbl" style="margin:4px 0 0 2px">Not modelled by the engine: atmospheric attenuation and clutter (no value is invented); '
                'only the exact delay model is supported.'
                '<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">'
                f'atmospheric attenuation: {html.escape(A.ATMOSPHERIC_GAP)}<br>clutter: {html.escape(A.CLUTTER_GAP)}<br>'
                "delay models 'first_order' and 'stop_and_hop': refused by the engine (L-DELAY-MODEL).</div></details></div>")
        p["adv"] = _tag(W.Accordion(children=[W.VBox([p["c"], W.HTML(gaps)])], selected_index=None, layout=W.Layout(margin="6px 16px 0 16px")), "ws-prop-advanced")
        p["adv"].set_title(0, "Advanced settings · 1 parameter")
        p["foot"] = (f'<div class="ws-foot">UI Increment 4 · {SCENARIO_NOTE} · free-space spreading only (no atmosphere, clutter or receive aperture) · '
                     'the propagation plots are evaluated by the engine on their own short view grid · results computed by fmcwsim</div>')
        self._prop = p
        p["target"].observe(self._on_prop_target, "value")
        p["dist"].observe(lambda c: self._prop_edit(self._prop_path(), float(c["new"])), "value")
        p["c"].observe(lambda c: self._prop_edit("propagation.c_mps", float(c["new"])), "value")
        p["view"].observe(self._on_prop_view, "value")

    def _prop_target_options(self):
        ts = self.state.targets.enabled
        return [(f"{t.id} · {t.name.replace(' target', '')}", t.id) for t in ts]

    def _prop_path(self):
        return f"targets[{self.prop_target}].range_m"

    def _sync_prop(self):
        """Widget values in line with the shared state (target ranges are owned by scope 4's fields), without triggering edits."""
        p, st = self._prop, self.state
        self._muted = True
        try:
            opts = self._prop_target_options()
            if [o[1] for o in p["target"].options] != [o[1] for o in opts]:
                p["target"].options = opts
            if self.prop_target not in [o[1] for o in opts] and opts:
                self.prop_target = opts[0][1]
            p["target"].value = self.prop_target
            r = float(L.get_field(st, self._prop_path()))
            self._fit(p["dist"], r)
            p["dist"].value = r
            if p["c"].value != st.propagation.c_mps:
                p["c"].value = st.propagation.c_mps
        finally:
            self._muted = False
        p["dist_val"].value = f'<span class="ws-val">{r:.2f} m</span>'
        name, tip = self._prop_r0_meaning()
        p["dist_lbl"].value = f'<span class="ws-lbl" title="{tip}">{name}</span>'
        dm = st.propagation.delay_model
        txt = "exact (retarded time)" if dm == "exact" else f"{html.escape(str(dm))} (not supported by the engine)"
        p["model"].value = (f'<span class="ws-lbl" title="The engine supports only the exact retarded-time delay model">Delay model</span> '
                            f'<span class="ws-chip" style="margin-left:4px">{txt}</span>')

    def _prop_motion(self):
        t = next((t for t in self.state.targets.enabled if t.id == self.prop_target), None)
        return t.motion if t is not None else "static"

    def _prop_r0_meaning(self):
        """Label of the distance control: the configured range field targets[id].range_m means the range (static), the range at t = 0 (constant velocity) or
        the mean range (oscillating) -- engine semantics (lab_core TargetSpec.range_m / lab_text_b control text)."""
        m = self._prop_motion()
        if m == "oscillating":
            return "Mean range R₀", "Configured mean range of the oscillating target; the delay and power metrics use the instantaneous range R(t)"
        if m in ("constant_velocity", "constant-velocity", "velocity"):
            return "Range at t = 0, R₀", "Configured range at t = 0 of the moving target; the delay and power metrics use the instantaneous range R(t)"
        return "Distance R", "Range of the static target"

    # ------------------------------------------------------------------ state and engine
    def _prop_edit(self, path, value):
        if self._muted:
            return
        try:
            new = L.set_field(self.state, path, value)
        except L.LabRefusal as e:
            self.message = f"Refused by the engine model: {e}"
            self._sync_prop()
            self._render()
            return
        self.message = ""
        self.state = new
        self._sync_prop()
        if self.auto():
            self._compute()
        self._render()

    def _on_prop_target(self, change):
        if self._muted:
            return
        self.prop_target = change["new"]          # examines another target: no state edit, no engine run
        self._sync_prop()
        self._render()

    def _on_prop_view(self, change):
        if self._muted:
            return
        self.prop_view = change["new"]
        self._render()          # never reruns the chain: plot_data reads the cached B3 run

    def _prop_b3(self):
        return self.prop_run.blocks.get("B3") if self.prop_run is not None else None

    def _prop_ok(self):
        b = self._prop_b3()
        return self.current() and b is not None and b.status == "EVALUATED"

    def _prop_upstream(self):
        """Name of the first refused upstream block (engine statuses), or None."""
        if self.prop_run is None:
            return None
        for b in ("B1", "B2"):
            blk = self.prop_run.blocks.get(b)
            if blk is not None and blk.status == "REFUSED":
                return b
        return None

    def _prop_reason(self) -> str:
        parts = []
        for b in ("B1", "B2", "B3"):
            blk = self.prop_run.blocks.get(b) if self.prop_run is not None else None
            if blk is not None and blk.status in ("REFUSED", "NOT_EVALUATED"):
                parts.append(f"{b} {blk.status}: " + "; ".join(r.text for r in blk.reasons))
        return " | ".join(parts)

    def _prop_derived(self, probe=None):
        if not self._prop_ok():
            return {}
        try:
            return A.derived_quantities("scope3_propagation", self.state, self.prop_run, {"t_probe_s": probe} if probe is not None else None)
        except Exception:
            return {}

    def _prop_action_sentence(self) -> str:
        b, up = self._prop_b3(), self._prop_upstream()
        why = self._prop_reason()
        if up == "B2":
            if "L-PATTERN-FARFIELD" in why:
                return ("Propagation is NOT EVALUATED because the TX block is refused: a target lies inside the far-field distance of the TX aperture. Increase the "
                        "distance R, or open the TX scope and choose pattern 'none'.")
            return "Propagation is NOT EVALUATED because the TX block is refused: open the TX scope and fix the antenna pattern (e.g. choose 'none'), or press Reset."
        if up == "B1":
            return "Propagation is NOT EVALUATED because the Generator is refused: open the Generator scope and change the waveform setting, or press Reset."
        if b is not None and b.status == "REFUSED":
            if "L-DELAY-MODEL" in why:
                return "The engine supports only the exact retarded-time delay model: press Reset to restore it."
            return "The engine refuses this propagation configuration: change the setting that was just edited, or press Reset (details below)."
        return "Propagation could not be evaluated: change the setting that was just edited, or press Reset (details below)."

    # ------------------------------------------------------------------ rendering
    def _prop_validity(self):
        b = self._prop_b3()
        if b is None:
            return "off", "Propagation validity: not computed", ""
        if b.status == "REFUSED":
            return "bad", "Propagation refused by the model", "configuration refused by the engine model (see Technical detail)"
        if b.status == "NOT_EVALUATED":
            up = self._prop_upstream()
            nm = PROP_BLOCK_NAME.get(up, "upstream block")
            return "bad", f"Propagation not evaluated ({nm} refused)", f"B3 NOT_EVALUATED: upstream {nm} is REFUSED by the engine model"
        bs = self.prop_run.validation.blocks.get("B3")
        st = bs.status if bs is not None else "NOT_EVALUATED"
        dot = {"REFUSED": "bad", "NOT_EVALUATED": "stale", "SUPPORTED": ""}.get(st, "cond")
        return dot, f"Propagation validity: {st.replace('_', ' ').lower()}", "; ".join(f.summary for f in (bs.findings if bs else ()))

    def _prop_span_options(self):
        """Time spans the engine can draw for the present scene: repetitions always; around a sweep reset only for a repeating waveform; mechanical periods only with an
        enabled oscillating target (the engine refuses the others by name)."""
        opts = [("Sweep repetitions", "repetitions")]
        if self.state.generator.kind != "cw":
            opts.append(("Around a sweep reset", "reset_zoom"))
        if any(t.motion == "oscillating" for t in self.state.targets.enabled):
            opts.append(("Mechanical periods", "mechanical"))
        return opts

    def _render_prop(self):
        self._sub_sync("Propagation")
        vd, vtext, vtip = self._prop_validity()
        vtip = vtip.replace('"', "'")
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            f'<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity" title="{vtip}"><span class="ws-dot {vd}"></span>{vtext}</span></div>')
        b = self._prop_b3()
        bad = self.current() and b is not None and b.status in ("REFUSED", "NOT_EVALUATED")
        if bad:
            lab = "REFUSED by the model" if b.status == "REFUSED" else "NOT EVALUATED — upstream refused"
            self.w_status.value = f'<span class="ws-chip"><span class="ws-dot bad"></span>{lab}</span>'
            self.w_run.layout.display = "none"
        elif self.current():
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed</span>'
            self.w_run.layout.display = None
        parts = []
        if self.message:
            parts.append(f'<div class="ws-msg" style="padding:2px 16px">ⓘ {html.escape(self.message)}</div>')
        if bad:
            parts.append('<div class="ws-msg lab-tag-ws-prop-refusal" style="padding:2px 16px">ⓘ ' + html.escape(self._prop_action_sentence()) +
                         '<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">' +
                         html.escape(self._prop_reason()) + '</div></details></div>')
        self.w_msg.value = "".join(parts)
        self._prop_zoom_cache = None
        sentence = self._prop_interp()
        self.w_interp.value = f'<span class="ws-interp">ⓘ {sentence}</span>' if sentence else ""
        self.w_eq.value = self._prop_eq()
        self._prop_metrics()
        self.w_plot.value = self._mp_plot("Propagation")

    def _prop_eq(self) -> str:
        if self.prop_view == "Transmitted / delayed signals":
            return PROP_EQ_DELAY
        if self.prop_view == "Power vs distance":
            return PROP_EQ_POWER
        return PROP_EQ_FREQ.get(self.state.generator.kind, PROP_EQ_FREQ["sawtooth"])

    def _prop_interp(self) -> str:
        if not self._prop_ok():
            return ""                          # the single actionable sentence (or the STALE notice) is in the message line / plot
        v, tid = self.prop_view, self.prop_target
        if v == "Transmitted / delayed signals" and self._sub("Propagation", "show") == "atten":
            return (f"The echo of {tid} with the engine's range-equation attenuation (amplitude in W^½/m, reflection phase included): it is far weaker than the transmitted wave, so the "
                    "unit-amplitude transmitted copy (a different quantity) is not overlaid; the dashed curve is the coherent sum of every enabled echo and the grey curves are the other targets.")
        if v == "Transmitted / delayed signals":
            return (f"The echo of {tid} is the transmitted waveform arriving one round-trip delay τ later; it is drawn NORMALIZED to unit amplitude, so its real "
                    "weakening is not visible here but is given by the second metric and by the power-vs-distance view.")
        if v == "Power vs distance":
            return ("The incident density Q_t falls as 1/R² and the returned echo Q_b as 1/R⁴ (a second spreading step on the way back), so the echo weakens much "
                    "faster than the incident wave as the target moves away; free-space spreading only.")
        s = ("The delayed echo repeats the transmitted frequency law after τ, so the echo-minus-transmitted offset follows the delay (about −S·τ on a linear "
             "sweep) plus the Doppler shift of a moving target; the mixer later turns this offset into the beat frequency.")
        if self.state.generator.kind == "sawtooth":
            s += " The tall jumps at each chirp reset are sweep-boundary effects (echo and transmission on different ramps), not Doppler peaks."
        if self._sub("Propagation", "show") == "decomp":
            s += (" Delay and Doppler parts: the delay part −S·τ is the RANGE term (it follows R(t) and dominates), the Doppler part f_D is the physical frequency shift of the moving target "
                  "(scene truth, much smaller here); a delay-induced offset is not a Doppler shift.")
        return s

    def _prop_metrics(self):
        box = '<div class="ws-metric"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        tid, v = self.prop_target, self.prop_view
        if not self._prop_ok():
            why = "not evaluated" if self.current() else "press Run"
            self.w_m1.value = box.format(n="Round-trip delay τ", v="—", t=why)
            self.w_m2.value = box.format(n="Echo power density Q_b", v="—", t=why)
            return
        probe = self._prop_probe() if v == "Transmitted / delayed signals" else None
        d = self._prop_derived(probe)

        def q(key):
            x = d.get(f"{tid}.{key}")
            return x if x is not None and x.status in ("EVALUATED", "DERIVED_CONDITIONAL") and x.value is not None else None

        def cond(x):
            return " · CONDITIONAL" if x is not None and x.status != "EVALUATED" else ""
        tp = d.get("t_probe")
        when = f"at t = {_fmt_s(tp.value)}" if tp is not None and tp.value is not None else ""
        dl, rr = q("delay_s"), q("reflection_range_m")
        rn = "R" if self._prop_motion() == "static" else "R(t)"       # the engine metrics use the instantaneous range at the probe instant
        if v in ("Transmitted / delayed signals", "Instantaneous frequency"):
            self.w_m1.value = box.format(n=f"Round-trip delay τ ({tid})", v=_fmt_s(dl.value) if dl else "—",
                                         t=(f"engine value {when} · {rn} = {rr.value:.3f} m" if rr else f"engine value {when}") + cond(dl))
            qb = q("power_density_radar_w_m2")
            sp = q("spreading_loss_echo_db")
            self.w_m2.value = box.format(n=f"Echo power density Q_b ({tid})", v=f"{qb.value:.3g} W/m²" if qb else "—",
                                         t=(f"{when} · " if when else "") + (f"two-way spreading {sp.value:+.1f} dB re R₀ = {A.SPREADING_R0_M:g} m" if sp else "") + cond(qb))
        else:
            qt, qb = q("power_density_target_w_m2"), q("power_density_radar_w_m2")
            self.w_m1.value = box.format(n=f"Incident Q_t at {tid} (one-way)", v=f"{qt.value:.3g} W/m²" if qt else "—",
                                         t=(f"EIRP/(4πR²) at {rn} = {rr.value:.3f} m" + (f", {when[3:]}" if when and rn != "R" else "") if rr else "boresight") + cond(qt))
            self.w_m2.value = box.format(n=f"Returned Q_b at radar ({tid}, two-way)", v=f"{qb.value:.3g} W/m²" if qb else "—",
                                         t="σ·Q_t/(4πR²) · echo weakens as 1/R⁴" + cond(qb))

    def _prop_probe(self):
        """Instant of the signals view: the first mid-ramp instant (tp + k T_rep) whose 4-delay zoom lies in the engine window, so that metric and arrow refer to the SAME
        instant; None -> the engine's default probe. Display arithmetic of engine values only (derived t_probe, tau, r_period -> T_rep, the plot window)."""
        z = self._prop_zoom()
        return None if z is None else z["x_c"]

    def _prop_zoom(self):
        if getattr(self, "_prop_zoom_cache", None) is not None:
            return self._prop_zoom_cache or None
        res = {}
        try:
            if self.state.generator.kind in ("sawtooth", "triangle") and self._prop_ok():
                d = A.derived_quantities("scope3_propagation", self.state, self.prop_run)
                pd = A.plot_data(A.S3_SIGNALS, self.state, self.prop_run)
                tp, tau, rp = d.get("t_probe"), d.get(f"{self.prop_target}.delay_s"), d.get("r_period")
                if pd.status == "EVALUATED" and tp and tau and rp and rp.value and tau.value:
                    T = 2.0 * rp.value / float(self.state.propagation.c_mps)      # r_period = c T_rep / 2 (engine)
                    t_a, t_b = pd.window["t_start_s"], pd.window["t_stop_s"]
                    for before, after in ((1.0, 3.0), (0.5, 2.5), (0.25, 1.5)):          # zoom around the instant (in round-trip delays), widest first
                        for k in range(0, 200):
                            x_c = tp.value + k * T
                            if x_c - before * tau.value >= t_a and x_c + after * tau.value <= t_b:
                                res = {"x_c": x_c, "lo": x_c - before * tau.value, "hi": x_c + after * tau.value}
                                break
                        if res:
                            break
        except Exception:
            res = {}
        self._prop_zoom_cache = res
        return res or None

    # ------------------------------------------------------------------ figure
    def _prop_png(self) -> bytes:
        fig = self._fig
        fig.clf()
        b = self._prop_b3()
        if not self.current():
            return self._tx_wrapped_message("Settings changed — press Run to compute the propagation.")
        if b is not None and b.status != "EVALUATED":
            up = PROP_BLOCK_NAME.get(self._prop_upstream(), "")
            return self._tx_wrapped_message(("REFUSED by the model" if b.status == "REFUSED" else f"NOT EVALUATED — the {up} block is refused upstream") +
                                            " — no result is shown for this configuration.\nThe engine verdict and an actionable hint are below the plot.")
        v = self.prop_view
        opts = None
        if v == "Transmitted / delayed signals" and self._sub("Propagation", "show") == "atten":
            opts = {"apply_amplitudes": True}                       # the engine's range-equation amplitudes (W^0.5/m): a different unit from the unit-amplitude transmitted copy
        elif v == "Instantaneous frequency":
            opts = {"span": self._sub("Propagation", "span"), "decompose": self._sub("Propagation", "show") == "decomp"}
        pd = A.plot_data(PROP_VIEWS[v], self.state, self.prop_run, opts)
        if pd.status != "EVALUATED":
            return self._tx_wrapped_message(f"{pd.status}: {'; '.join(r.text for r in pd.reasons)}")
        if v == "Transmitted / delayed signals":
            return self._prop_signals_png(pd)
        if v == "Power vs distance":
            return self._prop_power_png(pd)
        return self._prop_freq_png(pd)

    def _prop_lim(self, pd, z, tau):
        """The time zoom of the signals view as an axis window on engine data: (lo, hi) in s, or None for the whole engine window."""
        zoom = self._sub("Propagation", "zoom")
        if not z or zoom == "full":
            return None
        if zoom == "close" or not (tau is not None and tau.value):
            return z["lo"], z["hi"]
        return max(pd.window["t_start_s"], z["x_c"] - 3.0 * tau.value), min(pd.window["t_stop_s"], z["x_c"] + 9.0 * tau.value)

    def _prop_signals_png(self, pd) -> bytes:
        fig, tid = self._fig, self.prop_target
        show = self._sub("Propagation", "show")
        atten = show == "atten"
        axes = fig.subplots(1, 2, sharey=True)
        z = self._prop_zoom()
        d = self._prop_derived(z["x_c"] if z else None)
        tau = d.get(f"{tid}.delay_s")
        lim = self._prop_lim(pd, z, tau)
        other = False
        for s in pd.series:
            tx = s.name.startswith("transmitted")
            mine = s.name.startswith(f"echo {tid} ")
            x, y = np.asarray(s.x) * 1e3, _vals(s)
            if tx and show in ("both", "tx"):
                axes[s.panel].plot(x, y, color=IN_C, lw=1.4, alpha=0.9, label="transmitted signal (unit amplitude)")
            elif mine and show in ("both", "echo", "atten"):
                axes[s.panel].plot(x, y, color=OUT_C, lw=1.9, label=f"delayed echo of {tid} WITH range-equation attenuation" if atten else f"delayed echo of {tid} (NORMALIZED to unit amplitude)")
            elif atten and s.name.startswith("coherent sum"):
                axes[s.panel].plot(x, y, color=THEORY_C, lw=1.2, ls="--", label="coherent sum of all enabled echoes")
            elif atten and s.name.startswith("echo "):
                axes[s.panel].plot(x, y, color=TGT_MUTED, lw=0.9, label=None if other else "other targets")
                other = True
        # Normalized copies have max |y| = 1 (the engine note: "a wave at the aperture plane ... not a received voltage"), so that axis is a dimensionless normalized amplitude even
        # though the engine Series carries y_unit 'V'; the attenuated copies are in the engine unit W^0.5/m.
        top = 1.45
        if atten:
            top = max((float(np.nanmax(np.abs(_vals(s)[(np.asarray(s.x) >= (lim[0] if lim else -1e9)) & (np.asarray(s.x) <= (lim[1] if lim else 1e9))]))) for s in pd.series
                       if not s.name.startswith("transmitted")), default=1.0) * 1.35
        for ax, p, yl in zip(axes, pd.panels, ("Envelope (W^½/m, range-equation amplitude)" if atten else "Normalized amplitude (dimensionless)", "")):
            ax.set_ylim(-top, top)
            if lim:
                ax.set_xlim(lim[0] * 1e3, lim[1] * 1e3)
            ax.set_title(p.title, fontsize=10, color="#4a5565", loc="left")
            self._tx_axes_style(ax, "Time t (ms)", yl)
        if z and lim and tau is not None and tau.value:
            ya = 0.86 * top if atten else 1.25
            for ax in axes:
                ax.annotate("", xy=((z["x_c"] + tau.value) * 1e3, ya), xytext=(z["x_c"] * 1e3, ya), arrowprops=dict(arrowstyle="<->", color=THEORY_C, lw=1.4))
                ax.text((z["x_c"] + 0.5 * tau.value) * 1e3, ya + 0.05 * top, f"τ = {_fmt_s(tau.value)}", ha="center", va="bottom", fontsize=9.5, color=THEORY_C)
                if show in ("both", "tx"):
                    ax.axvline(z["x_c"] * 1e3, color=IN_C, ls=":", lw=1)
                if show != "tx":
                    ax.axvline((z["x_c"] + tau.value) * 1e3, color=OUT_C, ls=":", lw=1)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=2 if atten else 3, frameon=False, fontsize=9.5)
        if atten:
            fig.text(0.99, 0.985, "ATTENUATED: range equation (W^½/m)", ha="right", va="top", fontsize=9, color="#7a4a00",
                     bbox=dict(boxstyle="round,pad=0.25", fc="#fff3d6", ec="#e0b04a"))
        else:
            fig.text(0.99, 0.985, "NORMALIZED echo: shows the delay, not the attenuation", ha="right", va="top", fontsize=9, color="#7a4a00",
                     bbox=dict(boxstyle="round,pad=0.25", fc="#fff3d6", ec="#e0b04a"))
        self._tx_footer("complex envelope about f_c · engine view grid · computed by fmcwsim · scaled educational scene")
        return self._tx_png_bytes(top=0.80, bottom=0.14, wspace=0.06)

    def _prop_rx_pd(self):
        """Increment 10B.4: the validated RECEIVED echo power product of the engine: s5.echoes_sum (power, plane = antenna port, B5 delivered power in W). It belongs to the RX block (B5), downstream of
        this one: the shared RX run is reused when it is current, else B5 is computed ONCE through the shared runner (declared cost class 'auto'; never when it is 'run'). Returns PlotData or a str."""
        r = self.rx_run
        if r is None or L.block_hash(r.state, "B5") != L.block_hash(self.state, "B5"):
            if L.cost_class("B5", self.state) != "auto":
                return "The receive block is not computed and its cost class is 'run': open the RX scope and press Run."
            r = self.rx_run = self.runner.run(self.state, "B5", with_truth=False)
        b5 = r.blocks.get("B5")
        if b5 is None or b5.status != "EVALUATED":
            return f"The RX block (B5) is {'not evaluated' if b5 is None else b5.status}: " + ("; ".join(x.text for x in b5.reasons)[:240] if b5 is not None else "no result")
        try:
            pr = B.plot_data("s5.echoes_sum", self.state, r, {"plane": "port", "quantity": "power", "mode": "separate", "show_coherent": False, "show_incoherent": False})
        except Exception as e:
            return f"The engine could not evaluate the received power: {type(e).__name__}"
        return pr if pr.status == "EVALUATED" else f"{pr.status}: " + "; ".join(x.text for x in pr.reasons)

    def _prop_power_png(self, pd) -> bytes:
        fig, tid = self._fig, self.prop_target
        received = self._sub("Propagation", "show") == "received"
        if received:
            ax, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1.0]})
        else:
            ax = fig.add_subplot(111)
        for s in pd.series:
            if s.name.startswith("Q_t"):
                ax.plot(np.asarray(s.x), _vals(s), color=IN_C, lw=2.0, label="Q_t: incident density at the target (one-way) = EIRP/(4πR²)")
            elif s.name == f"Q_b backscattered {tid}":
                ax.plot(np.asarray(s.x), _vals(s), color=OUT_C, lw=2.2, label=f"Q_b: returned echo density at the radar ({tid}, two-way) = σQ_t/(4πR²)")
        ax.set_xscale("log")
        for a in pd.annotations:
            if a.kind == "point" and a.name in (f"Q_t at {tid}", f"Q_b at {tid}") and a.x is not None:
                col = IN_C if a.name.startswith("Q_t") else OUT_C
                y = _ann_y(a)
                ax.plot([a.x], [y], "o", color=col, ms=7)
                ax.annotate(f"{tid}: {'R' if self._prop_motion() == 'static' else 'R₀'} = {a.x:.2f} m\n{y:+.1f} dB", (a.x, y), textcoords="offset points", xytext=(16, 16) if a.name.startswith("Q_t") else (16, -40),
                            fontsize=9, color=col,
                            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d5dbe3"))
            elif a.kind == "vline" and a.x is not None:
                ax.axvline(a.x, color=THEORY_C, ls="--", lw=1)
                ax.text(a.x, ax.get_ylim()[1], " R_ff (far field to the right)", color=THEORY_C, fontsize=9, va="top")
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=1, frameon=False, fontsize=9.5)
        ax.set_title("power density, dB re 1 W/m² · free-space spreading only · other targets have other cross-sections", fontsize=9, color=THEORY_C, loc="right", pad=24)
        self._tx_axes_style(ax, "Distance R (m, log scale)", "Power density (dB re 1 W/m²)")
        if received:
            self._prop_received_panel(ax2, ax, pd)
            self._tx_footer()
            return self._tx_png_bytes(top=0.80, bottom=0.17, wspace=0.22)
        self._tx_footer()
        return self._tx_png_bytes(top=0.80)

    def _prop_received_panel(self, ax2, ax, pd):
        """Right panel of 'Density and received echo power': the engine's mean delivered echo power at the receive-antenna port (W) of every enabled target, plotted at that target's range. A power in
        W, never the density of the left panel (W/m²): the two quantities have their own axes; there is no engine curve of received power against distance, so only the scene's own ranges carry a value."""
        tid = self.prop_target
        rp = self._prop_rx_pd()
        ax2.set_xscale("log")
        ax2.set_xlim(*ax.get_xlim())
        if isinstance(rp, str):
            ax2.axis("off")
            ax2.text(0.5, 0.5, "Received power not available:\n" + textwrap.fill(rp, 48), ha="center", va="center", fontsize=10.5, color="#5f6b7a", transform=ax2.transAxes)
            return
        rng = {a.name[len("Q_b at "):]: float(a.x) for a in pd.annotations if a.kind == "point" and a.name.startswith("Q_b at ") and a.x is not None}
        pts = [(rng[t.id], float(rp.value(f"{t.id}.mean_power_w")), t.id) for t in self.state.targets.enabled if t.id in rng and f"{t.id}.mean_power_w" in rp.derived]
        for x, y, i in pts:
            col = OUT_C if i == tid else TGT_MUTED
            ax2.plot([x], [y], "o", color=col, ms=8 if i == tid else 6, mec="#7a2e00" if i == tid else col, zorder=4 if i == tid else 3,
                     label=f"{tid}: mean echo power at the antenna port" if i == tid else "other targets")
            ax2.annotate(f"{i}: R = {x:.2f} m\n{y:.3g} W", (x, y), textcoords="offset points", xytext=(8, 8), fontsize=8.8, color=col)
        ax2.set_yscale("log")
        if pts:
            lo, hi = min(p[1] for p in pts), max(p[1] for p in pts)
            ax2.set_ylim(lo / 3.0, hi * 3.0)
        h, lab = ax2.get_legend_handles_labels()
        seen = {}
        for hh, ll in zip(h, lab):
            seen.setdefault(ll, hh)
        ax2.legend(list(seen.values()), list(seen), loc="lower left", frameon=False, fontsize=8.8)
        ax2.set_title("received power in W (not a density) · RX block, antenna port", fontsize=8.8, color=THEORY_C, loc="left", pad=24)
        self._tx_axes_style(ax2, "Target range R (m, log scale)", "Mean received echo power (W, log scale)")

    def _prop_freq_png(self, pd) -> bytes:
        fig, tid = self._fig, self.prop_target
        n = len(pd.panels)
        axes = fig.subplots(1, n) if n > 1 else [fig.add_subplot(111)]
        axes = list(np.atleast_1d(axes))
        d = self._prop_derived()
        kinds = ["abs" if p.title.startswith("transmitted and echo") else "dop" if p.title.startswith("Doppler") else "diff" for p in pd.panels]
        for s in pd.series:
            ax = axes[s.panel]
            x = np.asarray(s.x) * 1e3
            if s.name == "f_TX(t)":
                ax.plot(x, _vals(s) / 1e3, color=IN_C, lw=1.6, label="transmitted f_TX(t)")
            elif s.name == f"f_echo {tid}":
                ax.plot(x, _vals(s) / 1e3, color=OUT_C, lw=1.9, label=f"delayed echo f_echo ({tid})")
            elif s.name == f"f_echo - f_TX {tid}":
                ax.plot(x, _vals(s), color=MODEL_C, lw=1.9, label=f"echo minus transmitted ({tid})")
            elif s.name == f"delay part {tid}":
                ax.plot(x, _vals(s), color="#b7791f", lw=1.6, ls="--", label=f"delay part −S·τ ({tid}, range term)")
            elif s.name == f"Doppler part {tid}":
                ax.plot(x, _vals(s), color="#2b8a3e", lw=1.9, label=f"Doppler part f_D ({tid}, physical motion, scene truth)")
        t_a, t_b = pd.window["t_start_s"], pd.window["t_stop_s"]
        tp, tau, ftx = d.get("t_probe"), d.get(f"{tid}.delay_s"), d.get("f_tx_probe")
        if tp and tau and ftx and tp.value is not None and tau.value and t_a <= tp.value <= t_b:
            if "abs" in kinds:
                axes[kinds.index("abs")].annotate("", xy=((tp.value + tau.value) * 1e3, ftx.value / 1e3), xytext=(tp.value * 1e3, ftx.value / 1e3),
                                                  arrowprops=dict(arrowstyle="<->", color=THEORY_C, lw=1.4))
            if "abs" in kinds and "dop" not in kinds:
                fig.text(0.99, 0.985, f"↔ arrow: round-trip delay τ = {_fmt_s(tau.value)} (engine value)", ha="right", va="top", fontsize=9.5, color=THEORY_C)
            off = d.get(f"{tid}.echo_minus_tx_hz")
            if off is not None and off.value is not None and "diff" in kinds:
                ad = axes[kinds.index("diff")]
                ad.plot([tp.value * 1e3], [off.value], "o", color=THEORY_C, ms=6)
                ad.annotate(f"engine value at t = {_fmt_s(tp.value)}:\n{off.value:+.0f} Hz", (tp.value * 1e3, off.value), textcoords="offset points",
                            xytext=(40, 60), fontsize=9, color=THEORY_C, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d5dbe3"),
                            arrowprops=dict(arrowstyle="-", color="#c9d1db"))
        for ax, p, k in zip(axes, pd.panels, kinds):
            ax.set_title("Doppler f_D: physical motion (truth)" if k == "dop" else p.title, fontsize=10, color="#4a5565", loc="left")
            self._tx_axes_style(ax, "Time t (ms)", {"abs": "Frequency (kHz)", "diff": "f_echo − f_TX (Hz)", "dop": "Doppler part f_D (Hz)"}[k])
        hs, ls = [], []
        for ax in axes:
            h, lab = ax.get_legend_handles_labels()
            hs, ls = hs + h, ls + lab
        fig.legend(hs, ls, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=3, frameon=False, fontsize=9.5)
        self._tx_footer()
        return self._tx_png_bytes(top=0.82, bottom=0.14, wspace=0.18 if n == 2 else 0.28)


# ============================================================================================== UI Increment 5: Targets
# Engine facade of scope 4: fmcwsim.lab_compute_b (plot_data s4.geometry / s4.signals / s4.spectra / s4.inst_freq / s4.position / s4.velocity_doppler,
# derived_quantities_s4, controls_s4 / s4_rail, add_target / remove_target / set_target_enabled, scene_summary) on the B4 result of the shared
# lab_chain.ChainRunner. Every trace of scope 4 that is configured motion is the simulated TRUTH of the scene (kind 'ground_truth'): nothing here is a
# radar estimate. Nothing is computed here except display arithmetic of engine values (unit scaling, axis windows, nearest-sample readout).
from fmcwsim import lab_compute_b as B  # noqa: E402

TGT_VIEWS = {   # view -> (engine plot id, engine display options)
    "Scene geometry": ("s4.geometry", {}),
    "Incident / reflected signals": ("s4.signals", {}),
    "Spectra": ("s4.spectra", {}),
    "Instantaneous frequencies": ("s4.inst_freq", {"view": "offset"}),
    "Position vs time": ("s4.position", {"quantity": "position"}),
    "Displacement vs time": ("s4.position", {"quantity": "displacement"}),       # the engine's own R(t) - R_ref (mean range of an oscillation, range at t = 0 otherwise)
    "Velocity vs time": ("s4.velocity_doppler", {}),                              # panel 0 of the engine plot
    "Doppler vs time": ("s4.velocity_doppler", {}),                               # panel 1 of the engine plot
}
TGT_DEFAULT_VIEW = "Scene geometry"
TGT_MOTIONS = (("Stationary", "static"), ("Constant velocity", "constant_velocity"), ("Oscillating", "oscillating"))
TGT_MAGNIFICATION = (("1 (true size)", 1.0), ("10", 10.0), ("100", 100.0), ("1000", 1000.0))
TGT_BLOCK_NAME = {"B1": "Generator", "B2": "TX", "B3": "Propagation"}
TGT_MUTED = "#b6c0cc"
TGT_EQ = {
    "Scene geometry": r"$$\mathbf{r}_k = R_k\,\hat{\mathbf{u}}(\mathrm{az},\mathrm{el}),\qquad \tau_k = \frac{2R_k}{c}$$",
    "Incident / reflected signals": r"$$\varphi_{echo} = -\frac{4\pi R}{\lambda}$$",
    "Spectra": r"$$Z(f) = \mathcal{F}\{\,w(t)\,z(t)\,\}$$",
    "Instantaneous frequencies": r"$$f_{echo}(t) - f_{TX}(t) = -S\,\tau + f_D$$",
    "Displacement vs time": r"$$d(t) = R(t) - R_{ref}$$",
    "Velocity vs time": r"$$v(t) = \frac{dR}{dt}\quad(v > 0\ \text{receding})$$",
    "Doppler vs time": r"$$f_D = -\frac{2v}{\lambda}$$",
}
TGT_EQ_POSITION = {"static": r"$$R(t) = R$$", "constant_velocity": r"$$R(t) = R_0 + v\,t$$",
                   "oscillating": r"$$R(t) = R_0 + x_r \sin\!\left(2\pi f_m (t - t_{ref}) + \varphi_m\right)$$"}
# advanced fields: (field, label, unit); the oscillation phase only matters for an oscillating target
TGT_ADV = (("rcs_m2", "Radar cross section σ", "m²"), ("reflection_mag", "Reflection magnitude |Γ|", ""), ("reflection_phase_rad", "Reflection phase", "rad"),
           ("osc_phase_rad", "Oscillation phase φ_m", "rad"), ("azimuth_deg", "Azimuth", "deg"), ("elevation_deg", "Elevation", "deg"))


def _tgt_plain(exc) -> str:
    """ONE plain sentence for an engine refusal of a target edit (the engine text itself goes into the collapsed technical detail)."""
    t = str(exc)
    if "between 1 and" in t:
        return f"The engine allows at most {L.MAX_TARGETS} targets: remove one before adding another."
    if "last target cannot be removed" in t:
        return "The scene needs at least one target, so the last one cannot be removed."
    if "last ENABLED" in t:
        return "The last enabled target cannot be removed: enable another target first."
    if "cannot be disabled" in t:
        return "The scene needs at least one enabled target, so this one cannot be disabled."
    if "R(t) >= 0" in t:
        return "The mean range must be at least the oscillation amplitude, otherwise the target would reach a negative range."
    if "must be >=" in t or "must be <=" in t:
        return "That value is outside the range the engine allows."
    return "The engine refused this change; the scene is unchanged."


class _TargetsMixin:
    """Targets scope of the unified workspace (mixed into LabWorkspace below)."""

    # ------------------------------------------------------------------ widgets
    def _show_tgt(self):
        if self._tgt is None:
            self._build_tgt()
        self.tgt_notice = None
        self._sync_tgt()
        t = self._tgt
        self._set_slots('<div class="ws-title"><h2>Targets</h2><span class="role">Defines what reflects the wave: where each target is and how it moves.</span></div>',
                        t["ctrls"], t["viewbar"], t["adv"], t["foot"])

    def _build_tgt(self):
        t = {}
        st = self.state
        t["target"] = _tag(W.ToggleButtons(options=self._tgt_options(), value=self.tgt_target, style={"button_width": "54px"}), "ws-tgt-target")
        t["add"] = _tag(W.Button(description="＋ Add", tooltip="Add a target (engine defaults: static, 0.5 m beyond the last one)", layout=W.Layout(width="80px")), "ws-tgt-add")
        t["remove"] = _tag(W.Button(description="− Remove", tooltip="Remove the examined target", layout=W.Layout(width="95px")), "ws-tgt-remove")
        t["motion"] = _tag(W.ToggleButtons(options=list(TGT_MOTIONS), value="static", style={"button_width": "150px"}), "ws-tgt-motion")
        t["range_lbl"] = _tag(W.HTML(), "ws-tgt-range-label")
        lo, hi, step = B.s4_rail("range_m", st.scale)
        t["range"] = _tag(W.FloatSlider(value=lo, min=lo, max=hi, step=step, readout=False, continuous_update=False, layout=W.Layout(width="240px")), "ws-tgt-range")
        t["range_val"] = _tag(W.HTML(), "ws-tgt-range-value")
        lo, hi, step = B.s4_rail("velocity_mps", st.scale)
        t["vel"] = _tag(W.FloatSlider(value=0.0, min=lo, max=hi, step=step, readout=False, continuous_update=False, layout=W.Layout(width="200px")), "ws-tgt-vel")
        t["vel_val"] = _tag(W.HTML(), "ws-tgt-vel-value")
        lo, hi, step = B.s4_rail("osc_amplitude_m", st.scale)
        t["amp"] = _tag(W.FloatSlider(value=0.0, min=lo, max=hi, step=step, readout=False, continuous_update=False, layout=W.Layout(width="200px")), "ws-tgt-amp")
        t["amp_val"] = _tag(W.HTML(), "ws-tgt-amp-value")
        lo, hi, step = B.s4_rail("osc_frequency_hz", st.scale)
        t["freq"] = _tag(W.FloatSlider(value=0.0, min=lo, max=hi, step=step, readout=False, continuous_update=False, layout=W.Layout(width="200px")), "ws-tgt-freq")
        t["freq_val"] = _tag(W.HTML(), "ws-tgt-freq-value")
        def _lay():
            return W.Layout(align_items="center", margin="0 14px 0 0")      # one Layout per group: display is toggled per group

        t["g_vel"] = W.HBox([W.HTML('<span class="ws-lbl" title="Radial velocity dR/dt: positive = receding, negative = approaching">Velocity v (m/s, positive = receding)</span>'),
                             t["vel"], t["vel_val"]], layout=_lay())
        t["g_amp"] = W.HBox([W.HTML('<span class="ws-lbl" title="Peak excursion x_r about the mean range">Oscillation amplitude x<sub>r</sub></span>'), t["amp"], t["amp_val"]], layout=_lay())
        t["g_freq"] = W.HBox([W.HTML('<span class="ws-lbl" title="MECHANICAL frequency f_m of the vibration; it is not a Doppler frequency">Mechanical frequency f<sub>m</sub></span>'),
                              t["freq"], t["freq_val"]], layout=_lay())
        row1 = W.HBox([W.HTML('<span class="ws-lbl">Target</span>'), t["target"], t["add"], t["remove"], W.HTML('<span class="ws-lbl" style="margin-left:14px">Motion</span>'), t["motion"]],
                      layout=W.Layout(align_items="center", flex_flow="row wrap", width="100%"))
        row2 = W.HBox([W.HBox([t["range_lbl"], t["range"], t["range_val"]], layout=_lay()), t["g_vel"], t["g_amp"], t["g_freq"]],
                      layout=W.Layout(align_items="center", flex_flow="row wrap", width="100%", margin="4px 0 0 0"))
        t["ctrls"] = (row1, row2)
        t["view"] = _tag(W.Dropdown(options=list(TGT_VIEWS), value=self.tgt_view, layout=W.Layout(width="300px")), "ws-tgt-view")
        t["viewbar"] = self._sub_build("Targets", W.HBox([W.HTML('<span class="ws-lbl" style="margin-right:6px">View</span>'), t["view"]], layout=W.Layout(align_items="center")))
        sty, wl = {"description_width": "230px"}, W.Layout(width="420px")
        t["fields"] = {}
        for field, label, unit in TGT_ADV:
            w = W.FloatText(description=f"{label} ({unit})" if unit else label, style=sty, layout=wl)
            t["fields"][field] = _tag(w, "ws-tgt-adv-" + field)
            w.observe(lambda c, f=field: self._tgt_edit(f, float(c["new"])), "value")
        t["enabled"] = _tag(W.Checkbox(value=True, description="Target enabled (part of the scene)", indent=False, layout=W.Layout(width="420px")), "ws-tgt-adv-enabled")
        t["mag"] = _tag(W.Dropdown(options=list(TGT_MAGNIFICATION), value=1.0, description="Geometry excursion magnification (display only)", style={"description_width": "330px"},
                                   layout=W.Layout(width="560px")), "ws-tgt-adv-magnification")
        t["adv_box"] = W.VBox()
        t["adv"] = _tag(W.Accordion(children=[t["adv_box"]], selected_index=None, layout=W.Layout(margin="6px 16px 0 16px")), "ws-tgt-advanced")
        t["foot"] = (f'<div class="ws-foot">UI Increment 5 · {SCENARIO_NOTE} · the traces of this scope are the configured motion of the scene (ground truth), '
                     'not radar estimates · radial model: azimuth and elevation affect only the antenna pattern · results computed by fmcwsim</div>')
        self._tgt = t
        t["target"].observe(self._on_tgt_target, "value")
        t["add"].on_click(lambda _b: self._tgt_add())
        t["remove"].on_click(lambda _b: self._tgt_remove())
        t["motion"].observe(lambda c: self._tgt_edit("motion", c["new"]), "value")
        t["range"].observe(lambda c: self._tgt_edit("range_m", float(c["new"])), "value")
        t["vel"].observe(lambda c: self._tgt_edit("velocity_mps", float(c["new"])), "value")
        t["amp"].observe(lambda c: self._tgt_edit("osc_amplitude_m", float(c["new"]) * 1e-3), "value")
        t["freq"].observe(lambda c: self._tgt_edit("osc_frequency_hz", float(c["new"])), "value")
        t["enabled"].observe(self._on_tgt_enabled, "value")
        t["mag"].observe(self._on_tgt_mag, "value")
        t["view"].observe(self._on_tgt_view, "value")

    def _tgt_options(self):
        return [(t.id if t.enabled else f"{t.id} (off)", t.id) for t in self.state.targets.targets]

    def _tgt_spec(self):
        ids = [t.id for t in self.state.targets.targets]
        if self.tgt_target not in ids:
            self.tgt_target = ids[0]
        return self.state.targets.by_id(self.tgt_target)

    @staticmethod
    def _fit_rail(slider, v):
        if v > slider.max:
            slider.max = v
        if v < slider.min:
            slider.min = v

    def _sync_tgt(self):
        """Widget values, conditional controls and advanced rows in line with the shared state, without triggering edits."""
        p, st = self._tgt, self.state
        tg = self._tgt_spec()
        self._muted = True
        try:
            opts = self._tgt_options()
            if list(p["target"].options) != opts:
                p["target"].options = opts
            p["target"].tooltips = [f"{t.id}: {t.name} ({t.motion.replace('_', ' ')}, {t.range_m:g} m)" for t in st.targets.targets]      # identifiable target labels
            p["target"].value = tg.id
            p["motion"].value = tg.motion
            for key, field, scale in (("range", "range_m", 1.0), ("vel", "velocity_mps", 1.0), ("amp", "osc_amplitude_m", 1e3), ("freq", "osc_frequency_hz", 1.0)):
                v = float(getattr(tg, field)) * scale
                self._fit_rail(p[key], v)
                p[key].value = v
            p["enabled"].value = tg.enabled
            for field, w in p["fields"].items():
                v = float(getattr(tg, field))
                if w.value != v:
                    w.value = v
        finally:
            self._muted = False
        mo = tg.motion
        p["g_vel"].layout.display = None if mo == "constant_velocity" else "none"
        p["g_amp"].layout.display = None if mo == "oscillating" else "none"
        p["g_freq"].layout.display = None if mo == "oscillating" else "none"
        p["range_val"].value = f'<span class="ws-val">{tg.range_m:.2f} m</span>'
        p["vel_val"].value = f'<span class="ws-val">{tg.velocity_mps:+.2f} m/s</span>'
        p["amp_val"].value = f'<span class="ws-val">{tg.osc_amplitude_m * 1e3:.1f} mm</span>'
        p["freq_val"].value = f'<span class="ws-val">{tg.osc_frequency_hz:.2f} Hz</span>'
        name, tip = self._tgt_r0_meaning(tg)
        p["range_lbl"].value = f'<span class="ws-lbl" title="{tip}">{name}</span>'
        rows = [p["fields"][f] for f, _l, _u in TGT_ADV if f != "osc_phase_rad" or mo == "oscillating"] + [p["enabled"], p["mag"]]
        p["adv_box"].children = tuple(rows)
        p["adv"].set_title(0, f"Advanced settings · {len(rows)} parameters")
        p["remove"].tooltip = f"Remove {tg.id}"

    @staticmethod
    def _tgt_r0_meaning(tg):
        """Label of the range control by engine semantics of TargetSpec.range_m (static range / range at t = 0 / mean range)."""
        if tg.motion == "oscillating":
            return "Mean range R₀", "Configured mean range of the oscillating target; the instantaneous range R(t) swings about it"
        if tg.motion == "constant_velocity":
            return "Range at t = 0, R₀", "Configured range at t = 0 of the moving target; the instantaneous range R(t) changes with time"
        return "Distance R", "Range of the stationary target"

    # ------------------------------------------------------------------ state and engine
    def _tgt_refuse(self, exc):
        self.tgt_notice = (_tgt_plain(exc), str(exc))
        self._sync_tgt()                 # widgets back to the (unchanged) state
        self._render()

    def _tgt_apply(self, new_state, notice=None):
        self.state = new_state
        self.tgt_notice = (notice, "") if notice else None
        self._sync_tgt()
        if self.auto():
            self._compute()
        self._render()

    def _tgt_edit(self, field, value):
        """A validated LabState edit of the examined target (lab_core.set_field); a refusal keeps the previous state."""
        if self._muted:
            return
        try:
            new = L.set_field(self.state, f"targets[{self.tgt_target}].{field}", value)
        except L.LabRefusal as e:
            self._tgt_refuse(e)
            return
        self._tgt_apply(new)

    def _tgt_add(self):
        try:
            ch = B.add_target(self.state)
        except L.LabRefusal as e:
            self._tgt_refuse(e)
            return
        self.tgt_target = ch.target_ids[0]
        self._tgt_apply(ch.state, f"Target {ch.target_ids[0]} added with the engine defaults (stationary, 0.5 m beyond the last target).")

    def _tgt_remove(self):
        tid = self.tgt_target
        try:
            ch = B.remove_target(self.state, tid)
        except L.LabRefusal as e:
            self._tgt_refuse(e)
            return
        ids = [t.id for t in self.state.targets.targets]
        rest = [i for i in ids if i != tid]
        self.tgt_target = rest[min(ids.index(tid), len(rest) - 1)]
        self._tgt_apply(ch.state, f"Target {tid} removed.")

    def _on_tgt_enabled(self, change):
        if self._muted:
            return
        try:
            ch = B.set_target_enabled(self.state, self.tgt_target, bool(change["new"]))
        except L.LabRefusal as e:
            self._tgt_refuse(e)
            return
        self._tgt_apply(ch.state)

    def _on_tgt_target(self, change):
        if self._muted:
            return
        self.tgt_target = change["new"]           # examines another target: no state edit, no engine run
        self.tgt_notice = None
        self._sync_tgt()
        self._render()

    def _on_tgt_view(self, change):
        if self._muted:
            return
        self.tgt_view = change["new"]
        self._render()          # never reruns the chain: plot_data reads the cached B4 run

    def _on_tgt_mag(self, change):
        if self._muted:
            return
        self._render()

    def _tgt_b4(self):
        return self.tgt_run.blocks.get("B4") if self.tgt_run is not None else None

    def _tgt_ok(self):
        b = self._tgt_b4()
        return self.current() and b is not None and b.status == "EVALUATED"

    def _tgt_upstream(self):
        if self.tgt_run is None:
            return None
        for b in ("B1", "B2", "B3"):
            blk = self.tgt_run.blocks.get(b)
            if blk is not None and blk.status == "REFUSED":
                return b
        return None

    def _tgt_reason(self) -> str:
        parts = []
        for b in ("B1", "B2", "B3", "B4"):
            blk = self.tgt_run.blocks.get(b) if self.tgt_run is not None else None
            if blk is not None and blk.status in ("REFUSED", "NOT_EVALUATED"):
                parts.append(f"{b} {blk.status}: " + "; ".join(r.text for r in blk.reasons))
        return " | ".join(parts)

    def _tgt_action_sentence(self) -> str:
        b, up, why = self._tgt_b4(), self._tgt_upstream(), self._tgt_reason()
        if up == "B2":
            if "L-PATTERN-FARFIELD" in why:
                return ("The targets are NOT EVALUATED because the TX block is refused: a target lies inside the far-field distance of the TX aperture. Increase its "
                        "range, or open the TX scope and choose pattern 'none'.")
            return "The targets are NOT EVALUATED because the TX block is refused: open the TX scope and fix the antenna pattern (e.g. choose 'none'), or press Reset."
        if up == "B1":
            return "The targets are NOT EVALUATED because the Generator is refused: open the Generator scope and change the waveform setting, or press Reset."
        if up == "B3":
            return "The targets are NOT EVALUATED because Propagation is refused: open the Propagation scope and change the setting that was just edited, or press Reset."
        if b is not None and b.status == "REFUSED":
            return "The engine refuses this target configuration: change the setting that was just edited, or press Reset (details below)."
        return "The targets could not be evaluated: change the setting that was just edited, or press Reset (details below)."

    # ------------------------------------------------------------------ engine data (cached per render)
    def _tgt_data(self, key):
        c = self._tgt_cache
        if key in c:
            return c[key]
        v = None
        if key == "derived":
            try:
                v = B.derived_quantities_s4(self.state, self.tgt_run)
            except Exception:
                v = {}
        elif key == "summary":
            v = B.scene_summary(self.state)
        else:
            pid, opts = key
            opts = dict(opts)
            if pid == "s4.geometry":
                opts["excursion_magnification"] = float(self._tgt["mag"].value)
            try:
                v = B.plot_data(pid, self.state, self.tgt_run, opts)
            except Exception as e:                         # an engine failure is shown, never hidden
                v = e
        c[key] = v
        return v

    def _tgt_sub_opts(self, v) -> dict:
        """Engine plot options chosen by the display sub-selectors of the present view (a display choice: part of the envelope, spectrum scale, offset / absolute frequencies)."""
        if v == "Incident / reflected signals":
            return {"part": self._sub("Targets", "part")}
        if v == "Spectra":
            o = {"scale": self._sub("Targets", "scale")}
            if self._sub_masked_visible() and self._sub("Targets", "masked") != "auto":
                o["masked"] = self._sub("Targets", "masked")              # Increment 10B.4: the engine option for a stepped record (longest unmasked run)
            return o
        if v == "Instantaneous frequencies":
            return {"view": self._sub("Targets", "show")}
        return {}

    def _tgt_pd(self, view=None):
        pid, opts = TGT_VIEWS[view or self.tgt_view]
        opts = dict(opts)
        if (view or self.tgt_view) == self.tgt_view:
            opts.update(self._tgt_sub_opts(self.tgt_view))
        key = (pid, tuple(sorted(opts.items())))
        if pid == "s4.geometry":
            key = (pid, (("excursion_magnification", float(self._tgt["mag"].value)),))
        return self._tgt_data(key)

    def _tgt_selected(self):
        """The examined TargetSpec when it is enabled (part of the scene), else None."""
        tg = self._tgt_spec()
        return tg if tg.enabled else None

    def _tgt_record_s(self):
        r = self.state.record
        return r.n_samples / r.fs_hz

    def _tgt_cycles_text(self, tg):
        """Statement about the shared record: how many mechanical cycles f_m x T_record it covers (display arithmetic of engine parameters)."""
        T = self._tgt_record_s()
        if tg.motion != "oscillating" or tg.osc_frequency_hz <= 0.0:
            return ""
        n = tg.osc_frequency_hz * T
        if n < 0.95:
            return (f"the {T:.2f} s record covers only {n:.2f} of one cycle of f_m = {tg.osc_frequency_hz:g} Hz: it does not show a full oscillation "
                    "and cannot demonstrate recovery of this slow motion")
        return f"the {T:.2f} s record covers {n:.1f} cycle{'s' if n >= 1.95 else ''} of f_m = {tg.osc_frequency_hz:g} Hz"

    # ------------------------------------------------------------------ rendering
    def _tgt_validity(self):
        b = self._tgt_b4()
        if b is None:
            return "off", "Targets validity: not computed", ""
        if b.status == "REFUSED":
            return "bad", "Targets refused by the model", "configuration refused by the engine model (see Technical detail)"
        if b.status == "NOT_EVALUATED":
            up = self._tgt_upstream()
            nm = TGT_BLOCK_NAME.get(up, "upstream block")
            return "bad", f"Targets not evaluated ({nm} refused)", f"the {nm} block is refused by the engine model"
        bs = self.tgt_run.validation.blocks.get("B4")
        st = bs.status if bs is not None else "NOT_EVALUATED"
        dot = {"REFUSED": "bad", "NOT_EVALUATED": "stale", "SUPPORTED": ""}.get(st, "cond")
        word = {"SUPPORTED": "supported", "DERIVED_CONDITIONAL": "conditional", "MODEL": "model-level", "NOT_EVALUATED": "not evaluated", "REFUSED": "refused"}.get(st, "model-level")
        tip = "; ".join(f.summary for f in (bs.findings if bs else ()) if not f.informational)
        return dot, f"Targets validity: {word}", tip

    def _render_tgt(self):
        self._tgt_cache = {}
        self._sub_sync("Targets")
        vd, vtext, vtip = self._tgt_validity()
        vtip = vtip.replace('"', "'")
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            f'<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity" title="{html.escape(vtip)}"><span class="ws-dot {vd}"></span>{vtext}</span></div>')
        b = self._tgt_b4()
        bad = self.current() and b is not None and b.status in ("REFUSED", "NOT_EVALUATED")
        if bad:
            lab = "REFUSED by the model" if b.status == "REFUSED" else "NOT EVALUATED — upstream refused"
            self.w_status.value = f'<span class="ws-chip"><span class="ws-dot bad"></span>{lab}</span>'
            self.w_run.layout.display = "none"
        elif self.current():
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed</span>'
            self.w_run.layout.display = None
        parts = []
        if self.tgt_notice:
            sentence, detail = self.tgt_notice
            det = (f'<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">{html.escape(detail)}</div></details>'
                   if detail else "")
            parts.append(f'<div class="ws-msg lab-tag-ws-tgt-notice" style="padding:2px 16px">ⓘ {html.escape(sentence)}{det}</div>')
        if bad:
            parts.append('<div class="ws-msg lab-tag-ws-tgt-refusal" style="padding:2px 16px">ⓘ ' + html.escape(self._tgt_action_sentence()) +
                         '<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">' +
                         html.escape(self._tgt_reason()) + '</div></details></div>')
        self.w_msg.value = "".join(parts)
        sentence = self._tgt_interp()
        self.w_interp.value = f'<span class="ws-interp">ⓘ {sentence}</span>' if sentence else ""
        self.w_eq.value = self._tgt_eq()
        self._tgt_metrics()
        self.w_plot.value = self._mp_plot("Targets")

    def _tgt_eq(self) -> str:
        if self.tgt_view in ("Position vs time",):
            return TGT_EQ_POSITION[self._tgt_spec().motion]
        return TGT_EQ[self.tgt_view]

    def _tgt_interp(self) -> str:
        if not self._tgt_ok():
            return ""
        v, tg = self.tgt_view, self._tgt_spec()
        if not tg.enabled and v != "Scene geometry":
            return ""
        if v == "Scene geometry":
            s = ("The radar sits at the origin and every target on its own ray at its configured range; only the radial distance R enters delay, Doppler and echo phase "
                 "(azimuth and elevation affect only the antenna pattern).")
            if float(self._tgt["mag"].value) > 1.0:
                s += f" The excursion segments are magnified ×{self._tgt['mag'].value:g} for display only."
            return s
        if v == "Incident / reflected signals":
            return ("The incident wave at each target (left) and the echoes at the radar (right) have very different amplitudes (about 1/R against 1/R²), so each panel has "
                    "its own scale and nothing is normalised; the window shown is the engine's own view window, not the shared record.")
        if v == "Spectra":
            return "A delay changes the phase of a spectrum, not its magnitude; the lines are widened by the finite engine view window (resolution about 1/T) and its Hann weighting."
        if v == "Instantaneous frequencies" and self._sub("Targets", "show") == "absolute":
            return ("Incident: the transmitted frequency law f_TX(t) that reaches every target. Reflected: each echo repeats that law one round-trip delay later (the horizontal shift, "
                    "larger for a farther target) and, for a moving target, slightly Doppler shifted. Simulated ground truth of the scene, not an estimate.")
        if v == "Instantaneous frequencies":
            return ("The echo repeats the transmitted frequency law one round-trip delay later, so f_echo − f_TX ≈ −S·τ (dotted, model); the exact Doppler part of a "
                    "moving target is the small additional offset in the right panel.")
        mo = tg.motion
        if v == "Position vs time":
            return {"static": "A stationary target keeps one range R for the whole record.",
                    "constant_velocity": "The range changes linearly with time at the configured velocity (positive slope = receding).",
                    "oscillating": "The range swings sinusoidally about the mean range R₀ with amplitude x_r at the mechanical frequency f_m."}[mo]
        if v == "Displacement vs time":
            return ("Displacement is the engine's R(t) − R_ref, measured from the mean range of an oscillation or from the range at t = 0 for a stationary or "
                    "constant-velocity target.")
        if v == "Velocity vs time":
            return {"static": "A stationary target has zero radial velocity at every instant.",
                    "constant_velocity": "The radial velocity is constant and equals the configured value (positive = receding).",
                    "oscillating": "The velocity is the time derivative of the sinusoidal range, peaking at 2π·f_m·x_r when the target passes through R₀."}[mo]
        return ("The Doppler shift is −2v/λ: it mirrors the velocity (negative for a receding target); the exact value (solid) follows the instantaneous carrier of the sweep, "
                "the first-order band-centre value (dotted) is a model.")

    # ---- metrics (at most two, engine values with units)
    def _tgt_metrics(self):
        box = '<div class="ws-metric"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        if not self._tgt_ok():
            why = "not evaluated" if self.current() else "press Run"
            self.w_m1.value = box.format(n="Configured range", v="—", t=why)
            self.w_m2.value = box.format(n="Instantaneous range R(t)", v="—", t=why)
            return
        tg = self._tgt_spec()
        if not tg.enabled:
            self.w_m1.value = box.format(n=f"{tg.id}", v="disabled", t="not part of the scene")
            self.w_m2.value = box.format(n="Contribution", v="none", t="enable it in Advanced settings")
            return
        tid, v, mo = tg.id, self.tgt_view, tg.motion
        d = self._tgt_data("derived") or {}

        def q(src, key):
            x = src.get(f"{tid}.{key}") if hasattr(src, "get") else None
            return x if x is not None and x.status in ("EVALUATED", "MODEL", "DERIVED_CONDITIONAL") and x.value is not None else None
        rn = self._tgt_r0_meaning(tg)[0]
        pos = self._tgt_data(("s4.position", (("quantity", "position"),)))
        r_t = None
        t_eval = 0.5 * self._tgt_record_s()
        if not isinstance(pos, Exception) and pos.evaluated:
            tr = next((t for t in pos.traces() if t.group == tid), None)
            if tr is not None:
                i = int(np.argmin(np.abs(np.asarray(tr.x) - t_eval)))
                r_t, t_eval = float(tr.y[i]), float(tr.x[i])
        m_r0 = box.format(n=f"{rn} (configured)", v=f"{tg.range_m:.3f} m", t=f"{tid} · shared field, also edited in Propagation")
        m_rt = box.format(n=f"Instantaneous range R(t) at t = {t_eval:.3f} s", v=f"{r_t:.3f} m" if r_t is not None else "—", t="configured motion (ground truth)")
        if v in ("Scene geometry", "Position vs time"):
            self.w_m1.value, self.w_m2.value = m_r0, m_rt
        elif v in ("Incident / reflected signals", "Spectra", "Instantaneous frequencies"):
            dl, gm = q(d, "delay_t0_s"), q(d, "gamma_eff_abs")
            self.w_m1.value = box.format(n=f"Round-trip delay τ at t = 0 ({tid})", v=_fmt_s(dl.value) if dl else "—", t="engine value (exact retarded time)")
            self.w_m2.value = box.format(n=f"Effective reflection |Γ_eff| ({tid})", v=f"{gm.value:.3g}" if gm else "—", t="dimensionless · includes the antenna pattern factors")
        elif v == "Displacement vs time":
            pp = q(pos.derived, "displacement_pp_m") if not isinstance(pos, Exception) and pos.evaluated else None
            self.w_m1.value = box.format(n=f"Peak-to-peak displacement ({tid})", v=f"{pp.value * 1e3:.2f} mm" if pp else "—", t="over the shared record (ground truth)")
            if mo == "oscillating":
                self.w_m2.value = box.format(n="Expected excursion 2·x_r", v=f"{2e3 * tg.osc_amplitude_m:.2f} mm", t="a whole mechanical period")
            else:
                self.w_m2.value = m_r0
        else:
            vd = self._tgt_pd("Velocity vs time")
            ok = not isinstance(vd, Exception) and vd.evaluated
            spd, fd = (q(vd.derived, "peak_speed_mps"), q(vd.derived, "peak_doppler_exact_hz")) if ok else (None, None)
            if v == "Velocity vs time":
                self.w_m1.value = box.format(n=f"Peak speed |v| ({tid})", v=f"{spd.value:.3g} m/s" if spd else "—", t="over the shared record (ground truth)")
                if mo == "oscillating":
                    n = tg.osc_frequency_hz * self._tgt_record_s()
                    self.w_m2.value = box.format(n="Mechanical cycles in the record", v=f"{n:.2f}", t=f"f_m = {tg.osc_frequency_hz:g} Hz × {self._tgt_record_s():.2f} s")
                else:
                    sgn = "receding" if tg.velocity_mps > 0 and mo == "constant_velocity" else "approaching" if tg.velocity_mps < 0 and mo == "constant_velocity" else "at rest"
                    self.w_m2.value = box.format(n="Direction", v=sgn, t="v > 0 receding")
            else:
                self.w_m1.value = box.format(n=f"Peak |f_D| exact ({tid})", v=f"{fd.value:.3g} Hz" if fd else "—", t="over the shared record (ground truth)")
                fo = None
                if ok:
                    tr = next((t for t in vd.traces() if t.group == tid and "first order" in t.name), None)
                    if tr is not None:
                        fo = float(np.nanmax(np.abs(np.asarray(tr.y))))
                self.w_m2.value = box.format(n="−2v/λ first order (model)", v=f"{fo:.3g} Hz" if fo is not None else "—", t="peak, at the band-centre wavelength")

    # ---- figure
    def _tgt_png(self) -> bytes:
        fig = self._fig
        fig.clf()
        if not self.current():
            return self._tx_wrapped_message("Settings changed — press Run to compute the targets.")
        b = self._tgt_b4()
        if b is not None and b.status != "EVALUATED":
            up = TGT_BLOCK_NAME.get(self._tgt_upstream(), "")
            return self._tx_wrapped_message(("REFUSED by the model" if b.status == "REFUSED" else f"NOT EVALUATED — the {up} block is refused upstream") +
                                            " — no result is shown for this configuration.\nThe engine verdict and an actionable hint are below the plot.")
        tg = self._tgt_spec()
        if not tg.enabled and self.tgt_view != "Scene geometry":
            return self._tx_wrapped_message(f"{tg.id} is disabled: it is not part of the scene and contributes to no plot.\nEnable it in Advanced settings to examine it.")
        pd = self._tgt_pd()
        if isinstance(pd, Exception):
            return self._tx_wrapped_message(f"The engine could not evaluate this view: {type(pd).__name__}")
        if pd.status != "EVALUATED":
            return self._tx_wrapped_message(f"{pd.status}: {'; '.join(r.text for r in pd.reasons)}")
        v = self.tgt_view
        if v == "Scene geometry":
            return self._tgt_geometry_png(pd)
        if v == "Incident / reflected signals":
            g = self.state.generator
            x0 = float(pd.panels[0].traces[0].x[0])
            part = self._sub("Targets", "part")
            pname = {"real": "real part", "imag": "imaginary part", "abs": "magnitude"}[part]
            zoom = 2.0 * (g.chirp_s + g.idle_s) if g.kind in ("sawtooth", "triangle") and self._sub("Targets", "zoom") == "zoom" else None
            return self._tgt_two_panel_png(pd, "Time t (ms)", 1e3, (f"Incident wave at the target, {pname} (W^½/m)", f"Echo at the radar aperture, {pname} (W^½/m)"),
                                           note=f"engine view window t = {x0 * 1e3:.1f} – {pd.panels[0].traces[0].x[-1] * 1e3:.1f} ms ({self._tgt_window_duration_s(pd) * 1e3:.0f} ms), separate from the "
                                                f"shared {self._tgt_record_s():.2f} s record · {pname} of the complex envelope"
                                                + (f" · zoomed to its first two sweep periods ({zoom * 1e3:.1f} ms)" if zoom else ""),
                                           xlim=(x0 * 1e3, (x0 + zoom) * 1e3) if zoom else None)
        if v == "Spectra":
            db = self._sub("Targets", "scale") == "db"
            unit = "dB re the largest line" if db else "W^½/m"
            return self._tgt_two_panel_png(pd, "Frequency offset f − f_c (Hz)", 1.0, (f"Incident wave spectrum amplitude ({unit})", f"Echo spectrum amplitude ({unit})"),
                                           note="engine view window (separate from the shared record) · amplitude spectrum, Hann window, " + ("dB relative to the largest line of each panel" if db else "linear scale")
                                                + (f" · MASKED instants (stepped record): only the longest unmasked run is transformed (engine option masked = segment), frequency cell {pd.value('resolution_hz'):.0f} Hz"
                                                   if pd.options.get("masked") == "segment" else ""))
        if v == "Instantaneous frequencies":
            return self._tgt_freq_abs_png(pd) if self._sub("Targets", "show") == "absolute" else self._tgt_freq_png(pd)
        return self._tgt_motion_png(pd)

    @staticmethod
    def _tgt_window_duration_s(pd) -> float:
        """Duration of the engine view window of an s4.signals PlotData. The engine publishes `window_duration_s` only for the chirp envelope window; a CW / SFCW record is the whole
        simulated record and has no such derived value (reading it raised an uncaught LabRefusal in Increment 10B.3). Order: the engine value if it exists, else the span of the plotted
        series (n samples at the uniform spacing of the engine x array: n * dt). Nothing is invented: both come from engine data."""
        if "window_duration_s" in pd.derived:
            return float(pd.value("window_duration_s"))
        x = np.asarray(pd.panels[0].traces[0].x, dtype=float)
        return float((x[-1] - x[0]) * x.size / (x.size - 1)) if x.size > 1 else 0.0

    def _tgt_head(self, left, right=None):
        fig = self._fig
        txt = textwrap.fill(left, 100 if right else 150)
        fig.text(0.06, 0.985, txt, ha="left", va="top", fontsize=10, color=THEORY_C)
        if right:
            fig.text(0.99, 0.985, right, ha="right", va="top", fontsize=9, color="#7a4a00",
                     bbox=dict(boxstyle="round,pad=0.25", fc="#fff3d6", ec="#e0b04a"))
        return txt.count("\n") + 1

    def _tgt_geometry_png(self, pd) -> bytes:
        fig, tid = self._fig, self.tgt_target
        gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.04)
        ax, tx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        tx.axis("off")
        ax.set_aspect("equal", adjustable="datalim")
        for t in pd.panels[0].traces:
            y = np.asarray(t.y)
            xs, ys = y.real, y.imag
            sel = t.group == tid
            col = OUT_C if sel else TGT_MUTED
            if t.group == "radar":
                ax.fill(xs, ys, color="#17202b", zorder=5)
                ax.annotate("radar", (0, 0), textcoords="offset points", xytext=(-4, -16), ha="right", fontsize=9, color="#17202b")
            elif t.name.endswith(" range"):
                ax.plot(xs, ys, ls=":", lw=1.2 if sel else 0.9, color=col)
            elif t.name.endswith(" excursion"):
                ax.plot(xs, ys, lw=5 if sel else 3, color=OUT_C if sel else "#8895a5", solid_capstyle="round", zorder=4)
            elif t.name.endswith("(disabled)"):
                ax.plot(xs, ys, color="#9aa4b1", lw=1.4)
                ax.annotate(f"{t.group} (off)", (float(np.mean(xs)), float(np.mean(ys))), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9, color="#7d8794")
            else:
                ax.fill(xs, ys, color=col, alpha=0.9, zorder=5)
                ax.annotate(t.group, (float(np.mean(xs)), float(np.mean(ys))), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9.5,
                            color="#17202b" if sel else "#6b7685", fontweight="bold" if sel else "normal")
        self._tx_axes_style(ax, "Along boresight (m)", "Across boresight (m)")
        ax.margins(0.06)
        mag = float(self._tgt["mag"].value)
        summ = self._tgt_data("summary")
        many = len(summ) > 4
        txt = "Engine scene summary (configured values, ground truth):\n\n" + ("\n" if many else "\n\n").join(textwrap.fill(s, 80 if many else 62, subsequent_indent="   ") for s in summ)
        tx.text(0.0, 1.0, txt, ha="left", va="top", fontsize=7.4 if many else 8.8, color="#273241", transform=tx.transAxes)
        cap = ("thick segment = range excursion over the record: " + (f"magnified ×{mag:g} (DISPLAY ONLY)" if mag > 1.0 else "true size (a small excursion is barely visible)")
               + "\nmarkers and the radar are drawn with a display size; dotted circle = constant range")
        tx.text(0.0, 0.0, "\n".join(textwrap.fill(s, 66) for s in cap.split("\n")), ha="left", va="bottom", fontsize=8.8, color=THEORY_C, transform=tx.transAxes)
        self._tgt_head(f"two-dimensional drawing of a radial (one-dimensional) model · equal axes · {tid} highlighted", "configured scene (ground truth), not a radar estimate")
        self._tx_footer()
        return self._tx_png_bytes(top=0.90, bottom=0.12, left=0.06, right=0.99)

    def _tgt_freq_abs_png(self, pd) -> bytes:
        """Incident (f_TX) and reflected (f_echo of every enabled target) instantaneous frequencies: the engine's absolute view, the examined target highlighted. A sweep is drawn
        over its first sweep periods (axis window on the engine data); the whole record is far too long to resolve a ramp."""
        fig, tid = self._fig, self.tgt_target
        ax = fig.add_subplot(111)
        g = self.state.generator
        n_o = False
        for t in pd.panels[0].traces:
            x, y = np.asarray(t.x), np.asarray(t.values(), dtype=float) / 1e3
            if t.group == "tx":
                ax.plot(x, y, color=IN_C, lw=2.2, label="incident: transmitted f_TX(t) (the wave that reaches the targets)", zorder=4)
            elif t.group == tid:
                ax.plot(x, y, color=OUT_C, lw=1.9, label=f"reflected: echo of {tid} f_echo(t), one round-trip delay later", zorder=3)
            else:
                ax.plot(x, y, color=TGT_MUTED, lw=0.9, label=None if n_o else "reflected: other targets", zorder=2)
                n_o = True
        x0 = float(pd.panels[0].traces[0].x[0])
        win = 3.0 * (g.chirp_s + g.idle_s) if g.kind in ("sawtooth", "triangle") else None
        if win:
            ax.set_xlim(x0, x0 + win)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
        self._tx_axes_style(ax, "Time t (s)", "Frequency (kHz)")
        self._tgt_head((f"first {win * 1e3:.1f} ms of the {self._tgt_record_s():.2f} s record (three sweep periods)" if win else f"whole {self._tgt_record_s():.2f} s record")
                       + " · absolute frequencies of the model",
                       "configured scene (ground truth)")
        self._tx_footer()
        return self._tx_png_bytes(top=0.78, bottom=0.14, left=0.08)

    def _tgt_two_panel_png(self, pd, xlabel, xscale, ylabels, note, xlim=None) -> bytes:
        fig, tid = self._fig, self.tgt_target
        axes = np.atleast_1d(fig.subplots(1, len(pd.panels)))
        # Increment 10B.4: the engine can return ONE panel (the SFCW spectra, option masked = segment, hold the echo spectra only): each panel takes the label of the quantity it IS (by its engine
        # title), never by position
        ylabels = [ylabels[1] if p.title.lower().startswith("echo") else ylabels[0] for p in pd.panels]
        for pan, ax, yl in zip(pd.panels, axes, ylabels):
            drawn_other = False
            for t in pan.traces:
                if t.group == tid:
                    continue
                coh = t.group == "coherent"
                ax.plot(np.asarray(t.x) * xscale, t.values(), color=THEORY_C if coh else TGT_MUTED, lw=1.2 if coh else 0.9, ls="--" if coh else "-",
                        label=("coherent sum of all targets" if coh else ("other targets" if not drawn_other else None)))
                drawn_other = drawn_other or not coh
            for t in pan.traces:
                if t.group == tid:
                    ax.plot(np.asarray(t.x) * xscale, t.values(), color=OUT_C if "echo" in t.name else IN_C, lw=1.8, label=f"{tid} · {self._tgt_spec().name} (engine model)")
            if xlim:
                ax.set_xlim(*xlim)
                m = [(np.asarray(t.x) * xscale >= xlim[0]) & (np.asarray(t.x) * xscale <= xlim[1]) for t in pan.traces]
                top = max(float(np.nanmax(np.abs(t.values()[k]))) for t, k in zip(pan.traces, m) if k.any())
                ax.set_ylim(0.0 if "magnitude" in yl else -1.12 * top, 1.12 * top)
            self._tx_axes_style(ax, xlabel, yl)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.8)
        self._tgt_head(note)
        self._tx_footer()
        return self._tx_png_bytes(top=0.80, bottom=0.14, left=0.08, wspace=0.2)

    def _tgt_freq_png(self, pd) -> bytes:
        fig, tid = self._fig, self.tgt_target
        axes = fig.subplots(1, 2)
        win = dict(pd.default_window).get(0)
        for pan, ax, yl in zip(pd.panels, axes, ("f_echo − f_TX (Hz)", "Doppler part f_D (Hz)")):
            n_o = False
            for t in pan.traces:
                sel = t.group == tid
                model = t.kind == "model_prediction"
                if not sel:
                    if model:
                        continue
                    ax.plot(np.asarray(t.x), t.values(), color=TGT_MUTED, lw=0.9, label=None if n_o else "other targets")
                    n_o = True
                else:
                    lab = f"{tid} −S·τ (model)" if model else (f"{tid} configured motion (ground truth)" if t.kind == "ground_truth" else f"{tid} f_echo − f_TX (engine)")
                    ax.plot(np.asarray(t.x), t.values(), color=THEORY_C if model else OUT_C, lw=1.5 if model else 1.9, ls=":" if model else "-", label=lab)
            if pan is pd.panels[0] and win:
                ax.set_xlim(*win)
            self._tx_axes_style(ax, "Time t (s)", yl)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.8)
        tg = self._tgt_spec()
        right = (f"right panel: whole {self._tgt_record_s():.2f} s record" + (f" · {self._tgt_cycles_text(tg)}" if tg.motion == "oscillating" else ""))
        self._tgt_head(f"left panel: first {win[1] * 1e3:.1f} ms of the {self._tgt_record_s():.2f} s record (engine default window, a few sweep periods)" if win else "", right)
        self._tx_footer()
        return self._tx_png_bytes(top=0.80, bottom=0.14, left=0.08, wspace=0.2)

    def _tgt_motion_png(self, pd) -> bytes:
        """Position / displacement / velocity / Doppler: the engine's ground-truth traces of the examined target over the shared record."""
        fig, tid, v = self._fig, self.tgt_target, self.tgt_view
        tg = self._tgt_spec()
        pan = {"Position vs time": 0, "Displacement vs time": 0, "Velocity vs time": 0, "Doppler vs time": 1}[v]
        pan = pd.panels[pan]
        scale, unit, ttl = {"Position vs time": (1.0, "Range R(t) (m)", ""), "Displacement vs time": (1e3, "Displacement R(t) − R_ref (mm)", ""),
                            "Velocity vs time": (1.0, "Radial velocity v(t) (m/s, > 0 receding)", ""), "Doppler vs time": (1.0, "Doppler shift f_D (Hz)", "")}[v]
        ax = fig.add_subplot(111)
        n_o = False
        for t in pan.traces:
            if t.group == tid:
                continue
            if t.kind == "model_prediction":
                continue
            ax.plot(np.asarray(t.x), t.values() * scale, color=TGT_MUTED, lw=1.0, label=None if n_o else "other targets")
            n_o = True
        peak = 0.0
        for t in pan.traces:
            if t.group != tid:
                continue
            y = t.values() * scale
            peak = max(peak, float(np.nanmax(np.abs(y))))
            if t.kind == "model_prediction":
                ax.plot(np.asarray(t.x), y, color=THEORY_C, lw=1.5, ls=":", label=f"{tid} −2v/λ first order, band centre (model)")
            else:
                ax.plot(np.asarray(t.x), y, color=OUT_C, lw=2.2, label=f"{tid} · {tg.name} configured motion (ground truth)")
        x0, x1 = float(pan.traces[0].x[0]), float(pan.traces[0].x[-1])
        if v == "Position vs time":
            ax.axhline(tg.range_m, color=IN_C, ls="--", lw=1.1, label=f"configured {self._tgt_r0_meaning(tg)[0][0].lower() + self._tgt_r0_meaning(tg)[0][1:]} = {tg.range_m:.3f} m")
            tr = next((t for t in pan.traces if t.group == tid), None)
            if tr is not None:
                i = int(np.argmin(np.abs(np.asarray(tr.x) - 0.5 * self._tgt_record_s())))
                ax.plot([tr.x[i]], [tr.y[i]], "o", color=OUT_C, ms=7, zorder=6)
                ax.annotate(f"R(t) = {tr.y[i]:.3f} m\nat t = {tr.x[i]:.3f} s", (tr.x[i], tr.y[i]), textcoords="offset points", xytext=(14, -42), fontsize=9,
                            color=OUT_C, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d5dbe3"))
        ax.set_xlim(x0, x1)
        if peak == 0.0:
            ax.text(0.5, 0.5, "zero for every instant: this target does not move", transform=ax.transAxes, ha="center", va="center", fontsize=11, color=THEORY_C)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
        self._tx_axes_style(ax, "Time t (s)", unit)
        cyc = self._tgt_cycles_text(tg)
        n = self._tgt_head(f"observation window: the shared record, t = {x0:.3f} – {x1:.3f} s ({self._tgt_record_s():.2f} s)" + (f" · {cyc}" if cyc else ""),
                           "configured motion (ground truth), not a radar estimate")
        self._tx_footer()
        return self._tx_png_bytes(top=0.82 - 0.05 * max(0, n - 2), bottom=0.14)


# ============================================================================================== UI Increment 6: Receiver (RX)
# Engine facade of scope 5: fmcwsim.lab_compute_b (plot_data s5.before_after / s5.spectra / s5.echoes_sum, derived_quantities_s5, controls_s5) on the B5 result of the
# shared lab_chain.ChainRunner. Voltages are PEAK values of complex-envelope phasors relative to the transmitted phase (not RF waveforms): V across R_ref at the antenna
# port and across R_M at the receiver output. Noise quantities are the Stage 4 budget (MODEL, expected values); the only noise realization the engine offers is ONE seeded
# draw for a CW waveform. Nothing is computed here except display arithmetic of engine values (unit scaling, a difference of two engine arrays, axis limits).
RX_VIEWS = {   # view -> (engine plot id, engine display options)
    "Input / output signals": ("s5.before_after", {"noise": "off"}),
    "Input / output spectra": ("s5.spectra", {"noise": "off", "scale": "db"}),
    "Clean vs noisy signal": ("s5.before_after", {"noise": "realization"}),
    "Individual echoes vs combined signal": ("s5.echoes_sum", {"mode": "separate", "plane": "output", "quantity": "voltage", "show_coherent": True, "show_incoherent": True}),
}
RX_DEFAULT_VIEW = "Input / output signals"
RX_BLOCK_NAME = {"B1": "Generator", "B2": "TX", "B3": "Propagation", "B4": "Targets"}
RX_PATTERNS = (("None (factor 1)", "none"), ("Rectangular aperture", "rectangular_aperture"), ("Circular aperture", "circular_aperture"))
RX_LAWS = (("Constant aperture", "constant_aperture"), ("Constant gain", "constant_gain"))
# advanced fields: (path, label, unit); a row is shown only while the engine registry marks the field active for the present state
RX_ADV = (("rx.lna_noise_figure_db", "Amplifier noise figure NF", "dB"), ("rx.antenna_temperature_k", "Antenna noise temperature T_a", "K"),
          ("rx.noise_bandwidth_hz", "Noise bandwidth B_n", "Hz"), ("rx.cable_loss_db", "Cable loss", "dB"), ("rx.gain_dbi", "Receive antenna gain G_r", "dBi"),
          ("rx.law", "Antenna gain law", ""), ("rx.f_ref_hz", "Antenna gain reference frequency", "Hz"), ("rx.phase_stage_rad", "Insertion phase of the chain", "rad"),
          ("rx.matching_r_out_ohm", "Receiver output impedance R_M", "Ω"), ("rx.reference_impedance_ohm", "Reference impedance R_ref", "Ω"),
          ("rx.pattern", "Receive antenna pattern", ""), ("rx.pattern_width_m", "Aperture width a", "m"), ("rx.pattern_height_m", "Aperture height b", "m"),
          ("rx.pattern_diameter_m", "Aperture diameter d", "m"), ("rx.polarization_model", "Polarization model", ""), ("rx.pol_factor", "Polarization loss factor", ""),
          ("rx.pol_tx_state", "TX polarization state", ""), ("rx.pol_tx_angle_deg", "TX linear polarization angle", "deg"),
          ("rx.pol_rx_state", "RX polarization state", ""), ("rx.pol_rx_angle_deg", "RX linear polarization angle", "deg"))
# OPTIONAL engine fields of the RX advanced settings (lab_core: optional=True, None has its own meaning). path -> (presence label, tooltip while absent)
RX_OPTIONAL = {"rx.matching_r_out_ohm": ("Impedance-changing stage present",
                                         "No impedance-changing stage in this configuration (engine value None): the receiver output is at the reference impedance R_ref. "
                                         "Tick to insert the stage (for example a 1:4 transformer) with the output impedance given on the right.")}
RX_EQ = {
    "Input / output signals": r"$$P_{out} = G\,P_{in},\qquad V_{out} = \sqrt{G\,\frac{R_M}{R_{ref}}}\;V_{in}$$",
    "Input / output spectra": r"$$x_{RF}(t) = \mathrm{Re}\{v(t)\,e^{j\varphi_{TX}(t)}\},\qquad |Y(f)| = \sqrt{G\,\frac{R_M}{R_{ref}}}\;|V(f)|,\quad V(f) = \mathcal{F}\{v(t)\}$$",
    "Clean vs noisy signal": r"$$\mathrm{SNR}_{RF} = \frac{P_{av}}{k\,T_{sys}\,B_n},\qquad T_{sys} = T_a + T_e,\quad T_e = (F-1)\,T_0$$",
    "Individual echoes vs combined signal": r"$$v_{sum}(t) = \sum_k v_k(t)\quad(\text{complex phasors: coherent sum})$$",
}
RX_DOMAINS = ("Time", "Frequency")
# DSP views: Increment 9 implemented five (range profile, Doppler spectrum, displacement, motion spectrum, range-Doppler map); Increment 10B.2 completes the nine mandatory
# categories of the original specification (radar data matrix, range-time map, estimated position, spectrogram) and groups the optional products as Display options of the
# relevant view (digitized IF and IF spectrum under the matrix, wrapped / unwrapped phase under the displacement, native CA-CFAR under the range-Doppler map).
# Nothing of the engine's scope-9 plot list is deferred any more.
DSP_DEFERRED_VIEWS = ()
# What the RX spectra transform (engine definition, rx_chain / lab_chain units "V (complex peak, relative to phi_TX(t))"): the TX-referenced complex phasor v(t), with the
# physical RF echo x_RF(t) = Re{v(t) exp(j phi_TX(t))}. Its Fourier lines sit at f_echo - f_TX(t) = -S tau + f_D: a mathematical (dechirped) representation, NOT the physical RF
# spectrum (which occupies f0 ... f0 + B); the physical mixing that produces a measurable beat is the Mixer block (B6).
RX_TXREF_HEAD = ("Fourier transform of the TX-REFERENCED complex phasor v(t) (the echo referred to the instantaneous transmit phase φ_TX(t), engine definition): its lines sit at "
                 "f_echo − f_TX = −S·τ + f_D. A mathematical representation, NOT the physical RF spectrum (which spans f0 … f0 + B); the physical mixing happens in the Mixer")
RX_SNR_TIP = ("RF SNR referred to the antenna port: P_av,signal / (k T_sys B_n) with T_sys = T_a + T_e and B_n = {bn}; coherent signal power, median over the record; a MODEL "
              "(ratio of expected powers at the receiver, before the mixer). It is NOT the SNR after the mixer, the IF filter or the processing.")


class _OptionalRow(W.HBox):
    """Advanced row of an OPTIONAL engine field (presence checkbox + value). Its `description` is the value's label, as for every other advanced row."""

    @property
    def description(self):
        return self.children[1].description


def _fmt_vs(v: float) -> str:
    a = abs(v)
    return f"{v:.3g} V" if a >= 1 else f"{v * 1e3:.3g} mV" if a >= 1e-3 else f"{v * 1e6:.3g} µV" if a >= 1e-6 else f"{v * 1e9:.3g} nV"


def _row_labels_ui(state, n):
    """The engine's labels of the enabled-target rows (lab_compute_b._row_labels, the labels its s5 traces use), in the engine's row order."""
    return B._row_labels(state, n)


class _RxMixin:
    """Receiver (RX) scope of the unified workspace (mixed into LabWorkspace below)."""

    # ------------------------------------------------------------------ widgets
    def _show_rx(self):
        if self._rx is None:
            self._build_rx()
        self.rx_notice = None
        self._sync_rx()
        r = self._rx
        self._set_slots('<div class="ws-title"><h2>Receiver (RX)</h2><span class="role">Collects the echoes of all targets, amplifies them and adds receiver noise.</span></div>',
                        r["ctrls"], r["viewbar"], r["adv"], r["foot"])

    def _build_rx(self):
        r = {}
        rx = self.state.rx
        r["gain"] = _tag(W.FloatSlider(value=rx.lna_gain_db, min=-20.0, max=60.0, step=0.5, readout=False, continuous_update=False,
                                       layout=W.Layout(width="260px")), "ws-rx-gain")
        r["gain_val"] = _tag(W.HTML(), "ws-rx-gain-value")
        r["noise"] = _tag(W.ToggleButtons(options=["On", "Off"], value="On" if rx.noise_enabled else "Off", style={"button_width": "56px"}), "ws-rx-noise")
        r["ctrls"] = (W.HTML('<span class="ws-lbl" title="Gain of the low-noise amplifier. It multiplies the echoes AND the noise already present at its input by the same factor.">'
                             'Receiver (LNA) gain G<sub>LNA</sub></span>'), r["gain"], r["gain_val"],
                      W.HTML('<span class="ws-lbl" title="Declares the receiver thermal-noise budget (antenna noise plus the noise the receiver adds)">Receiver noise</span>'), r["noise"])
        r["view"] = _tag(W.ToggleButtons(options=list(RX_VIEWS), value=self.rx_view, style={"button_width": "235px"}), "ws-rx-view")
        # Time / Frequency display of the echoes view (and of the CW clean-vs-noisy view); shown only where the engine supports it (layout.display, never a children change)
        r["domain"] = _tag(W.ToggleButtons(options=list(RX_DOMAINS), value=self.rx_domain, style={"button_width": "92px"}), "ws-rx-domain")
        r["domain_box"] = W.HBox([W.HTML('<span class="ws-lbl" style="margin-left:14px">Display</span>'), r["domain"]], layout=W.Layout(align_items="center"))
        r["viewbar"] = self._sub_build("RX", W.VBox([W.HBox([W.HTML('<span class="ws-lbl">View</span>'), r["view"]], layout=W.Layout(align_items="center")), r["domain_box"]]))
        r["seed"] = _tag(W.BoundedIntText(value=int(self.state.mixer.noise_seed), min=0, max=2 ** 31 - 1, description="Noise realization seed (shared with the Mixer)",
                                          style={"description_width": "230px"}, layout=W.Layout(width="420px")), "ws-rx-adv-noise_seed")
        r["seed"].observe(lambda c: self._rx_edit("mixer.noise_seed", int(c["new"])), "value")
        r["adv_box"] = W.VBox()
        r["adv"] = _tag(W.Accordion(children=[r["adv_box"]], selected_index=None, layout=W.Layout(margin="6px 16px 0 16px")), "ws-rx-advanced")
        r["fields"] = {}
        r["foot"] = (f'<div class="ws-foot">UI Increment 6 · {SCENARIO_NOTE} · ideal linear receive chain (no saturation, bandwidth limit or delay) · signals are complex-envelope '
                     'phasors relative to the transmitted phase, not RF waveforms · the 0.5 s record is the Fast IF demonstration scene, not a general acquisition for slow-motion '
                     'analysis · results computed by fmcwsim</div>')
        self._rx = r
        r["gain"].observe(lambda c: self._rx_edit("rx.lna_gain_db", float(c["new"])), "value")
        r["noise"].observe(lambda c: self._rx_edit("rx.noise_enabled", c["new"] == "On"), "value")
        r["view"].observe(self._on_rx_view, "value")
        r["domain"].observe(self._on_rx_domain, "value")

    def _make_rx_adv(self, path, label, unit):
        st, lay = {"description_width": "230px"}, W.Layout(width="420px")
        lab = f"{label} ({unit})" if unit else label
        if path in RX_OPTIONAL:
            return self._make_rx_optional(path, label, unit)
        if path == "rx.pattern":
            w = W.Dropdown(options=list(RX_PATTERNS), value="none", description=lab, style=st, layout=lay)
        elif path == "rx.law":
            w = W.Dropdown(options=list(RX_LAWS), value="constant_aperture", description=lab, style=st, layout=lay)
        elif path == "rx.polarization_model":
            w = W.Dropdown(options=["scalar", "states"], value="scalar", description=lab, style=st, layout=lay)
        elif path in ("rx.pol_tx_state", "rx.pol_rx_state"):
            w = W.Dropdown(options=["linear", "RHC", "LHC"], value="linear", description=lab, style=st, layout=lay)
        else:
            w = W.FloatText(description=lab, style=st, layout=lay)
        w.observe(lambda c: self._rx_edit(path, c["new"] if isinstance(c["new"], str) else float(c["new"])), "value")
        self._rx["fields"][path] = _tag(w, "ws-rx-adv-" + path.split(".")[1])
        return w

    def _make_rx_optional(self, path, label, unit):
        """An OPTIONAL engine field (lab_core declares optional=True; None is a meaning of its own, e.g. 'no impedance-changing stage'): a presence checkbox plus the value.
        Unticked writes None through set_field; ticked writes the number shown. The UI never substitutes a number for None (that would add a stage the preset does not have)."""
        present_lab, _tip = RX_OPTIONAL[path]
        cb = _tag(W.Checkbox(value=False, description=present_lab, indent=False, layout=W.Layout(width="300px")), "ws-rx-adv-" + path.split(".")[1] + "-present")
        ft = _tag(W.FloatText(description=f"{label} ({unit})" if unit else label, style={"description_width": "210px"}, layout=W.Layout(width="360px")),
                  "ws-rx-adv-" + path.split(".")[1] + "-value")
        cb.observe(lambda c: self._rx_edit(path, float(ft.value) if c["new"] else None), "value")
        ft.observe(lambda c: self._rx_edit(path, float(c["new"])) if cb.value else None, "value")
        box = _tag(_OptionalRow([cb, ft], layout=W.Layout(align_items="center")), "ws-rx-adv-" + path.split(".")[1])
        self._rx.setdefault("opt", {})[path] = (cb, ft)
        self._rx["fields"][path] = box
        return box

    def _sync_rx_optional(self, path):
        cb, ft = self._rx["opt"][path]
        v = self._get(path)
        cb.value = v is not None
        ft.disabled = v is None
        if v is not None:
            v = round(float(v), 9)
            if ft.value != v:
                ft.value = v
        elif not ft.value:                    # starting value offered when the stage is ticked (R_M = R_ref leaves the voltage unchanged); NOT written while unticked
            ft.value = round(float(self.state.rx.reference_impedance_ohm), 9)
        _set_tip(cb, RX_OPTIONAL[path][1] if v is None else "")

    def _sync_rx(self):
        """Widget values and the advanced rows in line with the shared state (active fields only, per the engine registry), without triggering edits."""
        r, rx = self._rx, self.state.rx
        self._muted = True
        try:
            self._fit(r["gain"], rx.lna_gain_db)
            r["gain"].value = rx.lna_gain_db
            r["noise"].value = "On" if rx.noise_enabled else "Off"
            rows = []
            for path, label, unit in RX_ADV:
                name = path.split(".")[1]
                if not rx.is_active(name):
                    continue
                w = r["fields"].get(path) or self._make_rx_adv(path, label, unit)
                if path in RX_OPTIONAL:
                    self._sync_rx_optional(path)
                    rows.append(w)
                    continue
                v = self._get(path)
                if not isinstance(v, str):
                    v = round(float(v), 9)               # display only: hide binary-float residue (3.0000000000000004)
                if w.value != v:
                    w.value = v
                rows.append(w)
            if rx.noise_enabled:                       # the seed of the engine's ONE noise realization (the lab field mixer.noise_seed, which the receiver view reads as well)
                if r["seed"].value != int(self.state.mixer.noise_seed):
                    r["seed"].value = int(self.state.mixer.noise_seed)
                rows.append(r["seed"])
            r["adv_box"].children = tuple(rows)
        finally:
            self._muted = False
        r["gain_val"].value = f'<span class="ws-val">{rx.lna_gain_db:+.1f} dB</span>'
        r["adv"].set_title(0, f"Advanced settings · {len(rows)} parameters")

    # ------------------------------------------------------------------ state and engine
    def _rx_plain(self, path, exc) -> str:
        """ONE plain sentence for an engine refusal of an RX edit (the engine text goes into the collapsed technical detail)."""
        spec = next((c for c in B.controls_s5(self.state) if c.path == path), None)
        if spec is not None and spec.lo is not None and spec.hi is not None:
            unit = f" {spec.unit}" if spec.unit and spec.unit != "1" else ""
            return f"That value is outside the range the engine allows for this setting ({spec.lo:g} to {spec.hi:g}{unit}); the receiver is unchanged."
        return "That value is not allowed by the engine for this setting; the receiver is unchanged."

    def _rx_edit(self, path, value):
        """A validated LabState edit (lab_core.set_field); a refusal keeps the previous state and shows one plain sentence."""
        if self._muted:
            return
        try:
            new = L.set_field(self.state, path, value)
        except L.LabRefusal as e:
            self.rx_notice = (self._rx_plain(path, e), str(e))
            self._sync_rx()                 # widgets back to the (unchanged) state
            self._render()
            return
        self.rx_notice = None
        self.state = new
        self._sync_rx()
        if self.auto():
            self._compute()
        self._render()

    def _on_rx_view(self, change):
        if self._muted:
            return
        self.rx_view = change["new"]
        self._render()          # never reruns the chain: plot_data reads the cached B5 run

    def _on_rx_domain(self, change):
        if self._muted:
            return
        self.rx_domain = change["new"]
        self._render()          # no chain rerun for B5; the per-target phasors (B6 plane) are cached by their block hash

    def _rx_domain_ok(self) -> bool:
        """Where a Time / Frequency display exists: the echoes view always; the clean-vs-noisy view only for a CW waveform with noise on (the engine's realization)."""
        if self.rx_view == "Individual echoes vs combined signal":
            return True
        return self.rx_view == "Clean vs noisy signal" and self._rx_cw() and self._rx_noise_on()

    def _rx_freq(self) -> bool:
        return self._rx_domain_ok() and self.rx_domain == "Frequency"

    def _rx_target_phasors(self):
        """Per-target COMPLEX phasors at the receiver output, TX-referenced. B5 publishes only their magnitudes; the engine publishes the complex values at the same plane
        (the receiver output = mixer RF input) as B6 target_rf_phasor_v. They are used only after checking, on this state, that they ARE the B5 quantities: their sum equals
        B5's coherent output phasor and their magnitudes equal B5's per-target peaks (to 1e-9 relative), on the same time grid. Returns (t, Z, reason)."""
        h = L.block_hash(self.state, "B6")
        c = getattr(self, "_rx_b6", None)
        if c is None or c[0] != h:
            try:
                run6 = self.runner.run(self.state, "B6", with_truth=False)
            except Exception as e:                   # an engine failure is shown, never hidden
                self._rx_b6 = (h, None, f"{type(e).__name__}: {e}")
                return None, None, self._rx_b6[2]
            b6 = run6.blocks.get("B6")
            if b6 is None or b6.status != "EVALUATED":
                why = "; ".join(r.text for r in b6.reasons) if b6 is not None else "no B6 result"
                self._rx_b6 = (h, None, f"the engine's mixer stage, which publishes the per-target complex phasors, is not evaluated: {why}")
                return None, None, self._rx_b6[2]
            self._rx_b6 = (h, b6, "")
        b6 = self._rx_b6[1]
        if b6 is None:
            return None, None, self._rx_b6[2]
        b5 = self._rx_b5()
        t5, t6 = np.asarray(b5.arrays["t_dense_s"]), np.asarray(b6.arrays["t_dense_s"])
        Z = np.asarray(b6.arrays["target_rf_phasor_v"])
        o, pk = np.asarray(b5.arrays["output_voltage_phasor_v"]), np.asarray(b5.arrays["target_output_voltage_peak_v"])
        ok = np.isfinite(o) & np.all(np.isfinite(Z), axis=0)
        same = (t5.shape == t6.shape and np.array_equal(t5, t6) and Z.shape == pk.shape and ok.any()
                and np.max(np.abs(Z[:, ok].sum(axis=0) - o[ok])) <= 1e-9 * np.max(np.abs(o[ok]))
                and np.max(np.abs(np.abs(Z[:, ok]) - pk[:, ok])) <= 1e-9 * np.max(pk[:, ok]))
        if not same:
            return None, None, "the engine's per-target complex phasors do not match the receiver output of this configuration, so they are not used"
        return t5, Z, ""

    def _rx_spectra_of(self, t, rows):
        """Engine amplitude spectra (lab_compute_b.spectrum_of: Hann window, two-sided, the scene's masked-instant policy, the dense-grid rate) of complex rows on ONE common
        grid; the masked instants of ANY row are masked in ALL rows, so every spectrum uses the same samples (display arithmetic)."""
        b5 = self._rx_b5()
        fs = B._grid_rate(self.state, t)                                    # engine helper (the rate s5.spectra uses)
        masked = B._policy_for_scene(b5.objects["scene"], {"masked": "auto"})  # engine helper (the policy s5.spectra uses)
        bad = ~np.all(np.isfinite(np.asarray(rows)), axis=0)
        out = []
        for x in rows:
            x = np.array(x, dtype=complex)
            x[bad] = np.nan
            out.append(B.spectrum_of(x, fs, window="hann", masked=masked))
        return out, int(np.count_nonzero(bad))

    def _rx_b5(self):
        return self.rx_run.blocks.get("B5") if self.rx_run is not None else None

    def _rx_ok(self):
        b = self._rx_b5()
        return self.current() and b is not None and b.status == "EVALUATED"

    def _rx_own_refusal(self) -> bool:
        """True when the engine validation refuses B5 itself (e.g. an RX aperture below one wavelength), even if a run status names an upstream block."""
        bs = self.rx_run.validation.blocks.get("B5") if self.rx_run is not None else None
        return bs is not None and bs.status == "REFUSED"

    def _rx_upstream(self):
        if self.rx_run is None:
            return None
        for b in ("B1", "B2", "B3", "B4"):
            blk = self.rx_run.blocks.get(b)
            if blk is not None and blk.status == "REFUSED":
                return b
        return None

    def _rx_reason(self) -> str:
        parts = []
        for b in ("B1", "B2", "B3", "B4", "B5"):
            blk = self.rx_run.blocks.get(b) if self.rx_run is not None else None
            if blk is not None and blk.status in ("REFUSED", "NOT_EVALUATED"):
                parts.append(f"{b} {blk.status}: " + "; ".join(r.text for r in blk.reasons))
        bs = self.rx_run.validation.blocks.get("B5") if self.rx_run is not None else None
        if bs is not None and bs.status == "REFUSED":
            parts.append("validation B5 REFUSED: " + "; ".join(f"{f.id}: {f.summary}" for f in bs.findings if f.status == "REFUSED"))
        return " | ".join(parts)

    def _rx_action_sentence(self) -> str:
        up, why, s = self._rx_upstream(), self._rx_reason(), self.state
        if self._rx_own_refusal():
            lam = s.propagation.c_mps / s.generator.f0_hz
            if "L-PATTERN-APERTURE" in why:
                return (f"A receive aperture pattern needs an aperture of at least one wavelength ({lam:g} m in this scaled scene): choose pattern 'none' "
                        "or enlarge the aperture in Advanced settings.")
            return "The engine refuses this receiver configuration: change the setting that was just edited, or press Reset (details below)."
        if up == "B2":
            if "L-PATTERN-FARFIELD" in why:
                return ("The receiver is NOT EVALUATED because the TX block is refused: a target lies inside the far-field distance of the TX aperture. Increase its range, "
                        "or open the TX scope and choose pattern 'none'.")
            return "The receiver is NOT EVALUATED because the TX block is refused: open the TX scope and fix the antenna pattern (e.g. choose 'none'), or press Reset."
        if up is not None:
            nm = RX_BLOCK_NAME[up]
            return f"The receiver is NOT EVALUATED because the {nm} block is refused: open the {nm} scope and change the setting that was just edited, or press Reset."
        return "The receiver could not be evaluated: change the setting that was just edited, or press Reset (details below)."

    # ------------------------------------------------------------------ engine data (cached per render)
    def _rx_data(self, key):
        c = self._rx_cache
        if key in c:
            return c[key]
        if key == "derived":
            try:
                v = B.derived_quantities_s5(self.state, self.rx_run)
            except Exception:
                v = {}
        else:
            pid, opts = key
            try:
                v = B.plot_data(pid, self.state, self.rx_run, dict(opts))
            except Exception as e:                       # an engine failure is shown, never hidden
                v = e
        c[key] = v
        return v

    def _rx_sub_targets(self):
        """The enabled targets, labelled by id and name (the 'Individual target' choice; choosing one never disables another)."""
        return [(f"{t.id} · {t.name.replace(' target', '')}", t.id) for t in self.state.targets.enabled]

    def _rx_sub_single(self) -> bool:
        return self.rx_view == "Individual echoes vs combined signal" and self._sub("RX", "mode") == "single"

    def _rx_mode(self) -> str:
        return self._sub("RX", "mode") if self.rx_view == "Individual echoes vs combined signal" else "separate"

    def _rx_echo_opts(self) -> dict:
        """Engine options of the echoes view: separate (every enabled target + the coherent and incoherent sums), single (ONE target next to the coherent sum), coherent (the combined
        signal only). The scene is the same in the three: every target stays enabled."""
        m = self._rx_mode()
        o = {"mode": m, "show_coherent": True, "show_incoherent": m == "separate"}
        if m == "single":
            o["target"] = self._sub("RX", "target")
        return o

    def _rx_pd(self, view=None):
        v = view or self.rx_view
        pid, opts = RX_VIEWS[v]
        opts = dict(opts)
        if v == "Individual echoes vs combined signal" and v == self.rx_view:
            opts.update(self._rx_echo_opts())
        if v == "Input / output spectra" and v == self.rx_view and self._sub_masked_visible() and self._sub("RX", "masked") != "auto":
            opts["masked"] = self._sub("RX", "masked")             # Increment 10B.4: the engine option for a stepped record (longest unmasked run)
        return self._rx_data((pid, tuple(sorted(opts.items()))))

    def _rx_noisy_spec_pd(self):
        """s5.spectra with the engine's CW realization: clean / ONE noisy draw / budget floor on the noise window (engine panel 2)."""
        return self._rx_data(("s5.spectra", (("noise", "realization"), ("scale", "db"))))

    def _rx_echo_spectra(self) -> dict:
        """Engine spectra of each echo's complex phasor and of the complex coherent sum (B5 output phasor), on one grid, cached per render."""
        c = self._rx_cache
        if "echo_spectra" not in c:
            t, Z, why = self._rx_target_phasors()
            if Z is None:
                c["echo_spectra"] = {"reason": why}
            else:
                o = np.asarray(self._rx_b5().arrays["output_voltage_phasor_v"])
                try:
                    sp, nbad = self._rx_spectra_of(t, list(Z) + [o])
                    c["echo_spectra"] = {"targets": sp[:-1], "coherent": sp[-1], "masked": nbad}
                except Exception as e:                   # an engine refusal of the transform is shown, never hidden
                    c["echo_spectra"] = {"reason": f"the engine could not transform the phasors: {e}"}
        return c["echo_spectra"]

    def _rx_d(self, key):
        x = (self._rx_data("derived") or {}).get(key) if self._rx_ok() else None
        return x if x is not None and x.status in ("EVALUATED", "MODEL", "DERIVED_CONDITIONAL") and x.value is not None else None

    def _rx_noise_on(self) -> bool:
        return bool(self.state.rx.noise_enabled)

    def _rx_cw(self) -> bool:
        return self.state.generator.kind == "cw"

    def _rx_vratio_db(self):
        """Engine value 'output_to_port_peak_db' of s5.spectra: 20 log10 of the output / port VOLTAGE ratio of the largest line."""
        pd = self._rx_pd("Input / output spectra")
        if isinstance(pd, Exception) or pd.status != "EVALUATED":
            return None
        try:
            return float(pd.value("output_to_port_peak_db"))
        except Exception:
            return None

    # ------------------------------------------------------------------ rendering
    def _rx_validity(self):
        """(dot, text, tooltip): the worst engine verdict of B5 AND of the upstream blocks that feed it (an oscillating target keeps the whole chain conditional)."""
        b = self._rx_b5()
        if b is None:
            return "off", "Receiver validity: not computed", ""
        if b.status == "REFUSED" or self._rx_own_refusal():
            return "bad", "Receiver refused by the model", "configuration refused by the engine model (see Technical detail)"
        if b.status == "NOT_EVALUATED":
            nm = RX_BLOCK_NAME.get(self._rx_upstream(), "upstream block")
            return "bad", f"Receiver not evaluated ({nm} refused)", f"the {nm} block is refused by the engine model"
        names = {"B1": "Generator", "B2": "TX", "B3": "Propagation", "B4": "Targets", "B5": "Receiver"}
        sts, tips = [], []
        for k in ("B1", "B2", "B3", "B4", "B5"):
            bs = self.rx_run.validation.blocks.get(k)
            if bs is None:
                continue
            fs = [f for f in bs.findings if not f.informational]
            if fs:
                sts.append(bs.status)
                tips += [f"{names[k]}: {f.summary}" for f in fs]
        st = min([s for s in sts if s in self._ORDER] or ["SUPPORTED"], key=self._ORDER.index)
        dot = {"REFUSED": "bad", "NOT_EVALUATED": "stale", "SUPPORTED": ""}.get(st, "cond")
        word = {"SUPPORTED": "supported", "DERIVED_CONDITIONAL": "conditional", "MODEL": "model-level", "NOT_EVALUATED": "not evaluated"}.get(st, "model-level")
        return dot, f"Receiver validity: {word}", "; ".join(tips)

    def _render_rx(self):
        self._rx_cache = {}
        self._sub_sync("RX")
        vd, vtext, vtip = self._rx_validity()
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            f'<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity" title="{html.escape(vtip)}"><span class="ws-dot {vd}"></span>{vtext}</span></div>')
        b = self._rx_b5()
        bad = self.current() and b is not None and (b.status in ("REFUSED", "NOT_EVALUATED") or self._rx_own_refusal())
        if bad:
            lab = "REFUSED by the model" if (b.status == "REFUSED" or self._rx_own_refusal()) else "NOT EVALUATED — upstream refused"
            self.w_status.value = f'<span class="ws-chip"><span class="ws-dot bad"></span>{lab}</span>'
            self.w_run.layout.display = "none"
        elif self.current():
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed</span>'
            self.w_run.layout.display = None
        parts = []
        if self.rx_notice:
            sentence, detail = self.rx_notice
            det = (f'<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">{html.escape(detail)}</div></details>'
                   if detail else "")
            parts.append(f'<div class="ws-msg lab-tag-ws-rx-notice" style="padding:2px 16px">ⓘ {html.escape(sentence)}{det}</div>')
        if bad:
            parts.append('<div class="ws-msg lab-tag-ws-rx-refusal" style="padding:2px 16px">ⓘ ' + html.escape(self._rx_action_sentence()) +
                         '<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">' +
                         html.escape(self._rx_reason()) + '</div></details></div>')
        if self.rx_view == "Clean vs noisy signal" and not bad and self._rx_ok() and self._rx_noise_on():
            pdn = self._rx_pd()
            if not isinstance(pdn, Exception) and pdn.status != "EVALUATED":
                parts.append('<div class="ws-msg lab-tag-ws-rx-limit" style="padding:2px 16px">ⓘ No noisy trace is available for a swept or stepped waveform: select the CW waveform in '
                             'the Generator to see one seeded noise draw.<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">'
                             + html.escape("; ".join(r.text for r in pdn.reasons)) + "</div></details></div>")
        self.w_msg.value = "".join(parts)
        self._rx["domain_box"].layout.display = None if (self._rx_domain_ok() and not bad and self._rx_ok()) else "none"
        sentence = self._rx_interp()
        self.w_interp.value = f'<span class="ws-interp">ⓘ {sentence}</span>' if sentence else ""
        if self._rx_freq() and self.rx_view == "Individual echoes vs combined signal":
            self.w_eq.value = r"$$V_{sum}(f) = \mathcal{F}\Big\{\sum_k v_k(t)\Big\} = \sum_k V_k(f)\quad(\text{complex spectra add; their magnitudes do not})$$"
        elif self._rx_freq():
            self.w_eq.value = r"$$\text{noise floor per bin} = \sqrt{\mathrm{ENBW}\;E|z|^2\,\Delta f\,/\,B_n},\qquad \text{integration gain} = 10\log_{10}(B_n T_{obs})$$"
        else:
            self.w_eq.value = RX_EQ[self.rx_view]
        self._rx_metrics()
        self.w_plot.value = self._mp_plot("RX")

    def _rx_interp(self) -> str:
        if not self._rx_ok():
            return ""
        v, noise = self.rx_view, self._rx_noise_on()
        g = self._rx_d("total_gain_db")
        gtxt = f"{g.value:+.1f} dB" if g else "the chain gain"
        both = ("; the gain scales the echoes and the input noise alike (it cannot improve the input SNR), and the receiver adds its own noise at its input, referred to the antenna port")
        if v == "Input / output signals":
            rm, rr = self._rx_d("output_impedance_ohm"), self._rx_d("reference_impedance_ohm")
            same_r = rm is not None and rr is not None and np.isclose(float(rm.value), float(rr.value))     # engine values: no impedance-changing stage, or R_M = R_ref
            s = (f"The chain multiplies the coherent echo sum by the power gain {gtxt} (LNA gain minus cable loss); " +
                 ("input and output are measured across the same impedance, so the voltage ratio equals the power gain." if same_r else
                  "the output is also larger in voltage because it is measured across a different impedance."))
            return (s[:-1] + both + ".") if noise else s
        if v == "Input / output spectra":
            s = ("This spectrum is taken of the echo referred to the instantaneous transmit phase, so each target appears at its offset −S·τ + f_D (the comb comes from the "
                 "ramp resets): a mathematical representation of what the receiver carries, not its RF spectrum, and the physical mixing comes later in the Mixer. "
                 "A linear, flat chain scales every line by the same factor and adds no new frequency.")
            return (s[:-1] + both + ".") if noise else s
        if v == "Clean vs noisy signal":
            if not noise:
                return "Receiver noise is off: there is no noise budget to realise, so only the clean signal exists."
            if self._rx_cw() and self._rx_freq():
                return ("Spectra of the clean output and of ONE seeded noisy draw about the fixed carrier: the jagged floor is that single draw, the dashed line is the "
                        "EXPECTED floor per bin (budget); the tone stands far above it because one bin collects only a small part of the noise band.")
            if self._rx_cw():
                return ("One seeded noise draw is added to the clean output; at this scale the noise is tiny against the signal, and raising the gain scales both alike."
                        " Antenna noise is present at the input and the receiver adds its own, both then amplified.")
            return ("The expected noise level (budget) lies many orders of magnitude below the signal at both the port and the output, and the gain scales both levels alike.")
        mode = self._rx_mode()
        if mode == "single":
            return (f"Individual target {self._sub('RX', 'target')}: only its own echo is drawn, next to the combined signal as a thin reference. Choosing it for display does not disable any "
                    "other target: they all stay in the scene and in the combined signal" + (" (the spectrum of the complex sum, not a sum of magnitudes)." if self._rx_freq() else "."))
        if mode == "coherent":
            return ("Combined signal only: the receiver adds the complex phasors of every enabled echo (coherent sum)" +
                    ("; its spectrum is the transform of that complex sum, so lines can reinforce or cancel." if self._rx_freq() else "; it can lie above or below the incoherent magnitude as the echoes drift in and out of phase."))
        if self._rx_freq():
            return ("Each echo of the TX-referenced phasor sits at its own offset −S·τ + f_D; the combined spectrum is the transform of the COMPLEX coherent sum (complex "
                    "spectra add, so lines can reinforce or cancel), never a sum of magnitudes. A mathematical representation: the physical beat is produced in the Mixer.")
        return ("Every echo is in the scene all the time; the receiver adds their complex phasors, so the coherent sum can lie above or below the incoherent "
                "root-sum-square magnitude (an RMS-equivalent of the summed powers, not power in volts) as the echoes drift in and out of phase.")

    def _rx_metrics(self):
        box = '<div class="ws-metric" title="{ti}"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        if not self._rx_ok():
            why = "not evaluated" if self.current() else "press Run"
            self.w_m1.value = box.format(n="Receiver power gain G", v="—", t=why, ti="")
            self.w_m2.value = box.format(n="Output / port voltage", v="—", t=why, ti="")
            return
        v, rx = self.rx_view, self.state.rx
        g = self._rx_d("total_gain_db")
        m_g = box.format(n="Receiver power gain G", v=f"{g.value:+.1f} dB" if g else "—",
                         t=f"LNA {rx.lna_gain_db:+.1f} dB − cable {rx.cable_loss_db:.1f} dB · engine value", ti="Power gain of the whole chain (engine value total_gain_db)")
        snr = self._rx_d("snr_rf_coherent_db_median")
        bn = self._rx_d("noise_bandwidth_hz")
        m_snr = box.format(n="RF SNR at the antenna port", v=f"{snr.value:.1f} dB" if snr else "—",
                           t=f"P/(k·T_sys·B_n), B_n = {_fmt_hz(bn.value) if bn else '—'} · median · model",
                           ti=html.escape(RX_SNR_TIP.format(bn=_fmt_hz(bn.value) if bn else "B_n")))
        if v in ("Input / output signals", "Input / output spectra"):
            self.w_m1.value = m_g
            if self._rx_noise_on() and snr:
                self.w_m2.value = m_snr
            else:
                vr = self._rx_vratio_db()
                rm, rr = self._rx_d("output_impedance_ohm"), self._rx_d("reference_impedance_ohm")
                self.w_m2.value = box.format(n="Output / port voltage ratio", v=f"{vr:+.1f} dB" if vr is not None else "—",
                                             t=(f"20·log10 of the peak voltages · R_M {rm.value:g} Ω vs R_ref {rr.value:g} Ω" if rm and rr else "20·log10 of the peak voltages"),
                                             ti="Equals the power gain only when the two impedances are equal (engine note)")
        elif v == "Clean vs noisy signal" and self._rx_freq():
            pdf = self._rx_noisy_spec_pd()
            ok = not isinstance(pdf, Exception) and pdf.status == "EVALUATED"
            fl = pdf.value("budget_floor_per_bin_v") if ok else None
            ig = pdf.value("coherent_integration_gain_db") if ok else None
            self.w_m1.value = box.format(n="Expected noise floor per bin", v=_fmt_vs(fl) if fl is not None else "—", t="budget (MODEL), Hann window ENBW included",
                                         ti="sqrt(ENBW E|z|^2 df / B_n): expected amplitude-spectrum level per bin of the noise (engine value)")
            self.w_m2.value = box.format(n="Coherent integration gain", v=f"{ig:.1f} dB" if ig is not None else "—", t="10·log10(B_n·T_obs) · model",
                                         ti="The bin-level SNR of a tone exceeds the RF SNR by this factor (engine value)")
        elif v == "Individual echoes vs combined signal" and self._rx_freq():
            fs = self._rx_echo_spectra()
            if fs.get("reason"):
                self.w_m1.value = box.format(n="Frequency resolution", v="—", t="not available", ti="")
                self.w_m2.value = box.format(n="Strongest line of the combined spectrum", v="—", t="not available", ti="")
            else:
                sc = fs["coherent"]
                k = int(np.argmax(sc.amplitude))
                self.w_m1.value = box.format(n="Frequency resolution 1/T_obs", v=_fmt_hz(sc.resolution_hz), t="engine spectrum (Hann, two-sided) of the record",
                                             ti="1 / T_obs of the samples used; zero padding never improves it")
                if self._rx_mode() == "single":
                    tid = self._sub("RX", "target")
                    si = fs["targets"][[t.id for t in self.state.targets.enabled].index(tid)]
                    ks = int(np.argmax(si.amplitude))
                    self.w_m2.value = box.format(n=f"Strongest line of {tid}", v=f"{float(si.freq_hz[ks]):+.0f} Hz",
                                                 t="offset f_echo − f_TX of this echo (TX-referenced)", ti="Frequency of the largest bin of the engine spectrum of this echo")
                else:
                    self.w_m2.value = box.format(n="Strongest line of the combined spectrum", v=f"{float(sc.freq_hz[k]):+.0f} Hz",
                                                 t="offset f_echo − f_TX of the coherent sum (TX-referenced)", ti="Frequency of the largest bin of the engine spectrum of the coherent sum")
        elif v == "Clean vs noisy signal":
            nv = self._rx_d("output_noise_voltage_rms_v")
            self.w_m1.value = box.format(n="Noise rms at the receiver output", v=_fmt_vs(nv.value) if nv else "—",
                                         t="expected value (budget), real waveform across R_M" if nv else "receiver noise is off",
                                         ti="Stage 4 budget: sqrt(N_out R_M) with N_out = G k T_sys B_n (MODEL; not a realization)")
            self.w_m2.value = m_snr if snr else box.format(n="RF SNR at the antenna port", v="—", t="receiver noise is off", ti="")
        else:
            pd = self._rx_pd()
            ok = not isinstance(pd, Exception) and pd.status == "EVALUATED"
            pc = pd.value("coherent_mean_power_w") if ok else None
            ir = pd.value("interference_ratio_db") if ok and "interference_ratio_db" in pd.derived else None
            self.w_m1.value = box.format(n="Coherent mean power at the output", v=_fmt_w(pc) if pc is not None else "—", t="all echoes, mean over the record · engine value",
                                         ti="Mean of the engine's coherent output power over the record")
            self.w_m2.value = box.format(n="Coherent / incoherent mean power", v=f"{ir:+.2f} dB" if ir is not None else "—",
                                         t="interference between the echoes (0 dB for one target)", ti="Engine value interference_ratio_db")

    # ---- figure
    def _rx_png(self) -> bytes:
        fig = self._fig
        fig.clf()
        if not self.current():
            return self._tx_wrapped_message("Settings changed — press Run to compute the receiver.")
        b = self._rx_b5()
        if b is not None and (b.status != "EVALUATED" or self._rx_own_refusal()):
            own = b.status == "REFUSED" or self._rx_own_refusal()
            up = RX_BLOCK_NAME.get(self._rx_upstream(), "")
            return self._tx_wrapped_message(("REFUSED by the model" if own else f"NOT EVALUATED — the {up} block is refused upstream") +
                                            " — no result is shown for this configuration.\nThe engine verdict and an actionable hint are below the plot.")
        v = self.rx_view
        pd = self._rx_pd()
        if isinstance(pd, Exception):
            return self._tx_wrapped_message(f"The engine could not evaluate this view: {type(pd).__name__}")
        if v == "Clean vs noisy signal":
            return self._rx_noisy_freq_png() if self._rx_freq() else self._rx_noisy_png(pd)
        if v == "Individual echoes vs combined signal" and self._rx_freq():
            return self._rx_echoes_freq_png()
        if pd.status != "EVALUATED":
            return self._tx_wrapped_message(f"{pd.status}: {'; '.join(r.text for r in pd.reasons)}")
        if v == "Input / output signals":
            return self._rx_io_png(pd)
        if v == "Input / output spectra":
            return self._rx_spectra_png(pd)
        return self._rx_echoes_png(pd)

    def _rx_gain_badge(self):
        g, vr = self._rx_d("total_gain_db"), self._rx_vratio_db()
        s = f"power gain G = {g.value:+.1f} dB" if g else "power gain: engine value"
        return s + (f" · voltage ×{10 ** (vr / 20):.3g}" if vr is not None else "")

    def _rx_ports(self):
        rr, rm = self._rx_d("reference_impedance_ohm"), self._rx_d("output_impedance_ohm")
        return (f"{rr.value:g} Ω" if rr else "R_ref"), (f"{rm.value:g} Ω" if rm else "R_M")

    def _rx_io_png(self, pd) -> bytes:
        fig = self._fig
        pr, po = self._rx_ports()
        pan = pd.panels[0]
        tr = {t.group: t for t in pan.traces if t.group in ("port", "output")}
        show = self._sub("RX", "show")
        rows = (("port", IN_C, f"input: antenna port (across {pr})", "Input |V| (V)"), ("output", OUT_C, f"output: receiver output after the chain (across {po})", "Output |V| (V)"))
        if show == "both":
            axes = fig.subplots(2, 1, sharex=True)
            for ax, (key, col, lab, yl) in zip(axes, rows):
                t = tr[key]
                y = np.asarray(t.values(), dtype=float)
                ax.plot(np.asarray(t.x), y, color=col, lw=1.6, label=lab)
                top = float(np.nanmax(np.abs(y))) if np.isfinite(y).any() else 1.0
                ax.set_ylim(0, 1.18 * top)
                ax.legend(loc="upper left", frameon=False, fontsize=9.5)
                self._tx_axes_style(ax, "", yl)
            axes[1].set_xlabel("Time t (s)", fontsize=10.5, color="#4a5565")
            axes[1].set_xlim(float(tr["port"].x[0]), float(tr["port"].x[-1]))
            what = "separate voltage axes"
        else:
            ax = fig.add_subplot(111)
            top = 1.0
            for key, col, lab, yl in rows:
                if show in ("overlay", "in" if key == "port" else "out"):
                    y = np.asarray(tr[key].values(), dtype=float)
                    ax.plot(np.asarray(tr[key].x), y, color=col, lw=1.6, label=lab)
            top = max(float(np.nanmax(np.abs(np.asarray(tr[k].values(), dtype=float)))) for k in tr)
            ax.set_ylim(0, 1.18 * top)
            ax.set_xlim(float(tr["port"].x[0]), float(tr["port"].x[-1]))
            ax.legend(loc="upper left", frameon=False, fontsize=9.5)
            self._tx_axes_style(ax, "Time t (s)", "|V| (V)")
            what = "one voltage axis, the same scale for every choice (the output is larger by the chain gain and by the different port impedance)"
        n = self._tgt_head("complex-envelope magnitude |V(t)| of the coherent echo sum, relative to the transmitted phase (not an RF waveform) · whole shared record · " + what,
                           self._rx_gain_badge())
        self._tx_footer("masked instants left blank · computed by fmcwsim · scaled educational scene")
        return self._tx_png_bytes(top=0.87 - 0.03 * (n - 1), bottom=0.11, left=0.08, hspace=0.18)

    def _rx_spectra_png(self, pd) -> bytes:
        fig = self._fig
        pr, po = self._rx_ports()
        ax = fig.add_subplot(111)
        show = self._sub("RX", "show")
        for t in sorted(pd.panels[0].traces, key=lambda t: t.group != "output"):          # output first: the smaller input line stays visible on top
            inp = t.group == "port"
            if show != "both" and (show == "in") != inp:
                continue
            ax.plot(np.asarray(t.x) / 1e3, np.asarray(t.values(), dtype=float), color=IN_C if inp else OUT_C, lw=1.3 if inp else 1.8, alpha=0.9 if inp else 1.0,
                    label=f"input: TX-referenced phasor at the antenna port (across {pr})" if inp else f"output: TX-referenced phasor at the receiver output (across {po})")
        ax.set_ylim(-100, 6)
        ref = (pd.panels[0].traces[0].note or "").split(";")[0].replace("dB re the largest peak shown", "").strip(" ()")
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2, frameon=False, fontsize=9.5)
        self._tx_axes_style(ax, "f_echo − f_TX(t): offset from the instantaneous transmit frequency (kHz) — TX-referenced, not an RF frequency axis",
                            "Amplitude spectrum (dB)")
        res = pd.value("resolution_hz")
        note = next((n.split(": ", 1)[1] for n in pd.notes if "masked instants" in n and n.startswith("port")), "")
        n = self._tgt_head(RX_TXREF_HEAD + f" · two-sided, Hann window, one dB axis for input and output: 0 dB = the largest line ({ref}) (the gain is the vertical shift) · resolution ≈ "
                           f"{_fmt_hz(res)}" + (f" · {note}" if note else ""), self._rx_gain_badge())
        self._tx_footer()
        return self._tx_png_bytes(top=0.80 - 0.03 * (n - 1), bottom=0.14, left=0.08)

    def _rx_echoes_freq_png(self) -> bytes:
        """Spectrum of each echo's complex TX-referenced phasor and of the complex coherent sum: same engine transform, window, grid, masked samples and dB reference."""
        fig = self._fig
        _, po = self._rx_ports()
        fs = self._rx_echo_spectra()
        if fs.get("reason"):
            return self._tx_wrapped_message("LIMITATION — the per-target complex spectra are not available for this configuration:\n" + textwrap.fill(fs["reason"], 110))
        sc = fs["coherent"]
        ref = float(np.max(sc.amplitude))
        ref = max(ref, max(float(np.max(s.amplitude)) for s in fs["targets"]))
        db = lambda a: 20.0 * np.log10(np.maximum(np.asarray(a) / ref, 1e-5))  # noqa: E731  display floor -100 dB (a clip of the display, never of the data)
        ax = fig.add_subplot(111)
        pal = [IN_C, "#2b8a3e", "#7a4fd6", "#b7791f", "#0d8a8a", "#c2255c", "#6b7685", "#5c940d"]
        mode = self._rx_mode()
        ax.plot(np.asarray(sc.freq_hz) / 1e3, db(sc.amplitude), color=OUT_C, lw=2.2 if mode != "single" else 1.2, alpha=0.55, zorder=1,
                label="combined: spectrum of the COHERENT complex sum (not a sum of magnitudes)")
        labs = _row_labels_ui(self.state, len(fs["targets"]))
        ids = [t.id for t in self.state.targets.enabled]
        for k, s in enumerate(fs["targets"]):
            if mode == "coherent" or (mode == "single" and ids[k] != self._sub("RX", "target")):
                continue
            ax.plot(np.asarray(s.freq_hz) / 1e3, db(s.amplitude), color=pal[k % len(pal)], lw=1.1 if mode != "single" else 1.8, zorder=2, label=f"individual: echo {labs[k]}")
        ax.set_ylim(-100, 6)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
        self._tx_axes_style(ax, "f_echo − f_TX(t): offset from the instantaneous transmit frequency (kHz) — TX-referenced, not an RF frequency axis",
                            f"Amplitude spectrum (dB re {_fmt_vs(ref)} peak)")
        n = self._tgt_head(f"receiver output (across {po}) · {RX_TXREF_HEAD} · same engine transform for every curve: two-sided, Hann, resolution ≈ {_fmt_hz(sc.resolution_hz)}, "
                           f"{fs['masked']} masked instants handled identically in all curves (engine policy) · the per-target complex phasors are the engine's values at the "
                           "receiver output (= mixer RF input), checked to sum exactly to the receiver's coherent output", "individual spectra and spectrum of the sum")
        self._tx_footer()
        return self._tx_png_bytes(top=0.70 - 0.03 * (n - 3), bottom=0.14, left=0.08)

    def _rx_noisy_freq_png(self) -> bytes:
        """CW only: the engine's spectra of the clean output and of ONE seeded noisy draw on the noise window, with the expected floor per bin (budget, MODEL)."""
        fig = self._fig
        pdf = self._rx_noisy_spec_pd()
        if isinstance(pdf, Exception) or pdf.status != "EVALUATED":
            why = "; ".join(r.text for r in pdf.reasons) if not isinstance(pdf, Exception) else type(pdf).__name__
            return self._tx_wrapped_message("LIMITATION — the engine provides no noisy spectrum here:\n" + textwrap.fill(why, 110))
        _, po = self._rx_ports()
        pan = pdf.panels[-1]
        ax = fig.add_subplot(111)
        sty = {"output, clean": (IN_C, "-", 2.0, "clean output (deterministic)"), "output, noisy (realization)": (OUT_C, "-", 0.9, "noisy output (ONE seeded draw, realized noise)"),
               "budget floor per bin": (THEORY_C, "--", 1.8, "expected noise floor per bin (budget, MODEL — not a realization)")}
        lo = 0.0
        for t in pan.traces:
            col, ls, lw, lab = sty.get(t.name, (MODEL_C, "-", 1.0, t.name))
            y = np.asarray(t.values(), dtype=float)
            if np.isfinite(y).any():
                lo = min(lo, float(np.nanmin(y)))
            ax.plot(np.asarray(t.x), y, color=col, ls=ls, lw=lw, label=lab, zorder=3 if t.kind == "deterministic_value" else 2)
        ax.set_ylim(max(lo - 8.0, -B.DISPLAY_FLOOR_DB - 8.0), 6)     # the noise floor stays in view (the engine's dB display floor is -DISPLAY_FLOOR_DB)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
        self._tx_axes_style(ax, "Frequency offset from the fixed reference carrier (Hz)", "Amplitude spectrum (dB re the largest line)")
        n = self._tgt_head(f"receiver output (across {po}) on the engine's noise window ({pdf.value('noise_window_s'):.3f} s, seed {pdf.value('noise_seed')}) · CW: the envelope is about a "
                           "FIXED carrier · one draw is jagged (each bin power is random); the dashed line is its expected value", "realized noise vs expected budget")
        self._tx_footer("one draw is not a statistic · computed by fmcwsim · scaled educational scene")
        return self._tx_png_bytes(top=0.78 - 0.03 * (n - 2), bottom=0.14, left=0.08)

    def _rx_echoes_png(self, pd) -> bytes:
        fig = self._fig
        _, po = self._rx_ports()
        ax = fig.add_subplot(111)
        pal = [IN_C, "#2b8a3e", "#7a4fd6", "#b7791f", "#0d8a8a", "#c2255c", "#6b7685", "#5c940d"]
        k = 0
        top = 0.0
        for t in pd.panels[0].traces:
            y = np.asarray(t.values(), dtype=float)
            top = max(top, float(np.nanmax(np.abs(y))) if np.isfinite(y).any() else 0.0)
            if t.group == "coherent":
                ax.plot(np.asarray(t.x), y, color=OUT_C, lw=1.3, alpha=0.85, zorder=1, label="combined: coherent sum (complex phasors)")
            elif t.group == "incoherent":
                ax.plot(np.asarray(t.x), y, color=THEORY_C, lw=2.0, ls=":", zorder=3, label="combined: incoherent √Σ|v_k|² (RMS-equivalent magnitude of the summed powers, not power in volts)")
            else:
                ax.plot(np.asarray(t.x), y, color=pal[k % len(pal)], lw=1.3, label=f"individual: {t.name}")
                k += 1
        ax.set_ylim(0, 1.15 * top)
        ax.set_xlim(float(pd.panels[0].traces[0].x[0]), float(pd.panels[0].traces[0].x[-1]))
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
        self._tx_axes_style(ax, "Time t (s)", "Peak voltage at the output (V)")
        n = self._tgt_head(f"complex-envelope magnitudes at the receiver output (across {po}), one voltage axis · all targets stay in the scene · whole shared record",
                           "individual echoes and combined signal")
        self._tx_footer()
        return self._tx_png_bytes(top=0.78 - 0.03 * (n - 1), bottom=0.14, left=0.08)

    def _rx_noisy_png(self, pd) -> bytes:
        fig = self._fig
        if not self._rx_noise_on():
            return self._tx_wrapped_message("Receiver noise is OFF — there is no noise budget to realise.\nSwitch the receiver noise on to compare the clean and the noisy signal.")
        if pd.status != "EVALUATED":
            return self._rx_budget_png(pd)
        pr, po = self._rx_ports()
        clean = next((t for t in pd.traces() if t.name == "output, clean"), None)
        noisy = next((t for t in pd.traces() if t.kind == "realization"), None)
        bud = next((t for t in pd.traces() if t.name == "noise envelope rms (budget)"), None)
        if clean is None or noisy is None:
            return self._tx_wrapped_message("The engine returned no noise realization for this configuration.")
        axes = fig.subplots(1, 2)
        x = np.asarray(clean.x)
        yc, yn = np.asarray(clean.values(), dtype=float), np.asarray(noisy.values(), dtype=float)
        axes[0].plot(x, yc, color=IN_C, lw=2.2, label="clean output (deterministic)")
        axes[0].plot(x, yn, color=OUT_C, lw=1.0, label="noisy output (ONE seeded draw)")
        axes[0].set_ylim(0, 1.15 * float(np.nanmax(yc)))
        self._tx_axes_style(axes[0], "Time in the noise window (s)", f"Output |V| (V, across {po})")
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9)
        dev = yn - yc
        axes[1].plot(x, dev * 1e6, color=OUT_C, lw=1.0, label="noisy − clean |V| (display difference)")
        self._tx_axes_style(axes[1], "Time in the noise window (s)", "Noisy − clean |V| (µV)")
        axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9)
        brms = pd.value("noise_envelope_rms_budget_v")
        seed = pd.value("noise_seed")
        self._tgt_head(f"left: both traces on ONE voltage axis (they overlap: the noise is tiny) · right: the same data as a difference, in µV · noise window {_fmt_hz(pd.value('noise_fs_hz'))} sampling, "
                       f"{pd.value('noise_window_s'):.3f} s, seed {seed} · complex-envelope magnitude",
                       f"noise envelope rms (budget) = {_fmt_vs(brms)}")
        self._tx_footer("one draw is not a statistic · computed by fmcwsim · scaled educational scene")
        return self._tx_png_bytes(top=0.78, bottom=0.14, left=0.08, wspace=0.22)

    def _rx_budget_png(self, pd) -> bytes:
        """Swept / stepped waveform: the engine provides no noisy trace (its reason is shown); the Stage 4 budget lines of s5.before_after next to the signal are drawn instead."""
        fig = self._fig
        why = "; ".join(r.text for r in pd.reasons)
        bd = self._rx_data(("s5.before_after", (("noise", "off"),)))
        if isinstance(bd, Exception) or bd.status != "EVALUATED":
            return self._tx_wrapped_message("A noisy trace is not provided by the engine for this waveform.")
        pr, po = self._rx_ports()
        ax = fig.add_subplot(111)
        spec = {"port": (IN_C, "-", f"signal at the antenna port (peak, across {pr})"), "output": (OUT_C, "-", f"signal at the receiver output (peak, across {po})")}
        for t in bd.panels[0].traces:
            if t.group in spec:
                col, ls, lab = spec[t.group]
                ax.plot(np.asarray(t.x), np.asarray(t.values(), dtype=float), color=col, ls=ls, lw=1.5, label=lab)
            elif t.group == "budget":
                port = "port" in t.name
                ax.plot(np.asarray(t.x), np.asarray(t.values(), dtype=float), color=IN_C if port else OUT_C, ls=":", lw=2.0,
                        label=("noise rms at the antenna port (expected value, budget)" if port else "noise rms at the receiver output (expected value, budget)"))
        ax.set_yscale("log")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
        self._tx_axes_style(ax, "Time t (s)", "Voltage (V, log scale)")
        ax.set_xlim(float(bd.panels[0].traces[0].x[0]), float(bd.panels[0].traces[0].x[-1]))
        txt = ("LIMITATION: the engine draws a noisy trace for a CW waveform only, not for a swept or stepped one. Shown instead: the signal and the EXPECTED noise level "
               "(a budget, not a realization).")
        n = self._tgt_head(txt, "budget, not a realization")
        self._tx_footer()
        return self._tx_png_bytes(top=0.76 - 0.03 * (n - 2), bottom=0.14, left=0.08)


# ============================================================================================== UI Increment 7: Mixer (B6)
# Engine facade of scope 6: fmcwsim.lab_compute_b (plot_data s6.mixer_out / s6.rf_lo / s6.spectra, derived_quantities_s6, controls_s6, spectrum_of / _grid_rate /
# _policy_for_scene) on the B6 result of the shared lab_chain.ChainRunner. The RF phasors of B5 / B6 are TX-REFERENCED complex peak phasors v(t) with the physical RF
# x_RF(t) = Re{v(t) exp(j phi_TX(t))}; the physical mixing (difference + sum) happens here. The engine exposes the SUM component only for the 'total' output of a scaled scene whose
# dense grid resolves it, and the IF chain REFUSES that output (R-IF-TOTAL): the sum view is therefore a labelled PREVIEW on a separate private configuration (IF bypassed, total
# output, denser sampling), never the shared experiment. Nothing is computed here except display arithmetic of engine values (unit scaling, axis windows, a nearest-line match).
MIX_VIEWS = ("Mixer output in time", "RF and LO inputs", "Input / output spectra", "Sum and difference components", "I/Q signals", "I/Q trajectory")
MIX_DEFAULT_VIEW = MIX_VIEWS[0]
# Increment 10B.1: every view has a Signal sub-selector (a display choice: layout.display of the view bar, never a children change of the plot card); the first option is the accepted layout
MIX_SIGNALS = {"Mixer output in time": ("Output and targets", "Output only", "Individual targets only"),
               "RF and LO inputs": ("RF and LO", "RF only", "LO only", "RF and LO overlaid"),
               "Input / output spectra": ("All spectra", "RF input", "LO input", "RF and LO (physical band)", "Mixer output"),
               "Sum and difference components": ("Time and spectrum", "Total output", "Difference component", "Sum component", "Component spectra"),
               "I/Q signals": ("I and Q overlaid", "I", "Q", "Magnitude |z|", "Phase arg z"),
               "I/Q trajectory": ("Trajectory", "Compare with ideal I/Q")}
MIX_DOMAINS = ("TX-referenced phasors", "Physical RF waveforms")
MIX_ARCH = (("Real", "real"), ("I/Q", "iq"))
MIX_BLOCK_NAME = {"B1": "Generator", "B2": "TX", "B3": "Propagation", "B4": "Targets", "B5": "RX"}
MIX_PREVIEW_OVERSAMPLE = (3, 5, 9)        # dense-grid factors tried by the sum-component preview (the engine refuses a grid that does not resolve the sum term)
MIX_ADV = (   # (path, label, unit, kind, choices); a row is shown only while the engine registry marks the field active for the present state
    ("mixer.model", "Mixer model", "", "choice", (("Multiplier (k_m, A_LO)", "multiplier"), ("Conversion gain (G_c)", "conversion_gain"))),
    ("mixer.k_m_per_v", "Multiplier constant k_m", "1/V", "float", None),
    ("mixer.sum_to_difference_ratio", "Sum / difference amplitude ratio (phenomenological)", "", "float", None),
    ("mixer.if_impedance_ohm", "IF port impedance R_IF", "Ω", "float", None),
    ("mixer.lo_phase_rad", "LO phase θ_LO", "rad", "float", None),
    ("mixer.iq_gain_error", "I/Q gain error", "", "float", None),
    ("mixer.iq_phase_error_rad", "I/Q phase error", "rad", "float", None),
    ("mixer.iq_dc_offset_i_v", "I DC offset", "V", "float", None),
    ("mixer.iq_dc_offset_q_v", "Q DC offset", "V", "float", None),
    ("mixer.output", "Mixer output", "", "choice", (("Difference (accepted by the IF chain)", "difference"), ("Total: sum + difference (refused behind the IF chain)", "total"))),
    ("mixer.rx_delay_s", "Receiver-path delay", "s", "float", None),
    ("mixer.lo_delay_s", "LO-path delay", "s", "float", None),
    ("mixer.noise_mode", "Seeded mixer noise", "", "choice", (("Off", "off"), ("Envelope rate (CW LO)", "envelope"), ("RF rate", "rf"))),
    ("mixer.noise_seed", "Noise seed", "", "int", None),
    ("mixer.noise_additive_density_v2_hz", "Additive noise density", "V²/Hz", "float", None),
    ("mixer.noise_additive_band_hz", "Additive noise band", "Hz", "float", None),
    ("mixer.noise_stage4_budget", "Realize the receiver noise budget (RX)", "", "bool", None),
    ("mixer.leakage_enabled", "Leakage path (ASSUMED educational values)", "", "bool", None),
    ("mixer.leak_mechanism", "Leakage mechanism (ASSUMED)", "", "choice", (("TX-RX coupling", "tx_rx_coupling"), ("LO self-mixing", "lo_self_mixing"))),
    ("mixer.leak_amplitude_v", "Leak amplitude (ASSUMED)", "V", "float", None),
    ("mixer.leak_phase_rad", "Leak phase (ASSUMED)", "rad", "float", None),
    ("mixer.leak_delay_s", "Leak delay (ASSUMED)", "s", "float", None),
    ("mixer.leak_lo_port", "Leak LO port (ASSUMED)", "", "choice", (("I", "i"), ("Q", "q"))),
    ("mixer.feedthrough_enabled", "Post-mixer feedthrough (ASSUMED)", "", "bool", None),
    ("mixer.feed_source", "Feedthrough source (ASSUMED)", "", "choice", (("LO", "lo"), ("RF", "rf"))),
    ("mixer.feed_voltage_ratio", "Feedthrough voltage ratio (ASSUMED)", "", "float", None),
    ("mixer.feed_phase_rad", "Feedthrough phase (ASSUMED)", "rad", "float", None),
)
MIX_EQ = {
    "Mixer output in time": {
        "real": r"$$v_{IF}(t) = g\,\mathrm{Re}\{v(t)\,e^{-j\theta_{LO}}\},\qquad g = \frac{k_m A_{LO}}{2}$$",
        "conversion_gain": r"$$v_{IF}(t) = g\,\mathrm{Re}\{v(t)\,e^{-j\theta_{LO}}\},\qquad g = \sqrt{G_c\,R_{IF}/R_{RF}}$$",
        "iq": r"$$z(t) = I + jQ = g\,v(t)\,e^{-j\theta_{LO}}\qquad(\text{ideal, balanced quadrature})$$"},
    "RF and LO inputs": r"$$x_{RF}(t) = \mathrm{Re}\{v(t)\,e^{j\varphi_{TX}(t)}\},\qquad x_{LO}(t) = A_{LO}\cos\!\big(\varphi_{TX}(t-\tau_{LO}) + \theta_{LO}\big)$$",
    "Input / output spectra": r"$$f_b = f_{echo} - f_{TX} \approx -S\,\tau + f_D\;\;(\text{linear sweep, }\tau \ll T_{ramp}\text{, away from resets}),\qquad f_{sum} \approx f_{echo} + f_{TX} \approx 2\,f_{TX}$$",
    "I/Q signals": r"$$z(t) = I + jQ,\qquad |z| = \sqrt{I^2 + Q^2},\qquad \arg z = \mathrm{atan2}(Q, I)\;\;(\text{wrapped})$$",
    "I/Q trajectory": r"$$\text{ideal: } I = A\cos\theta,\; Q = A\sin\theta \;\Rightarrow\; \text{circle};\qquad \text{gain / phase imbalance} \Rightarrow \text{ellipse};\qquad \text{DC offsets} \Rightarrow \text{shifted centre}$$",
    "Sum and difference components": r"$$A_{RF}\cos\varphi_{RF}\;A_{LO}\cos\varphi_{LO} = \frac{A_{RF}A_{LO}}{2}\Big[\cos(\varphi_{RF}-\varphi_{LO}) + \cos(\varphi_{RF}+\varphi_{LO})\Big]$$",
}
MIX_TXREF_NOTE = ("TX-REFERENCED complex phasor v(t) (relative to the instantaneous transmit phase φ_TX(t), engine definition): its lines sit at f_echo − f_TX ≈ −S·τ + f_D "
                  "(linear sweep, delay small against the ramp, away from resets), "
                  "a mathematical (dechirped) representation, NOT the physical RF spectrum (which spans f0 … f0 + B)")
MIX_PLACEHOLDER_LIMIT = "LIMITATION — "


def _mix_short(name: str) -> str:
    """'difference t1 (oscillating target)' -> 'difference t1' (the id is the label of a per-target trace)."""
    return re.sub(r"\s*\(.*\)\s*$", "", name)


class _MixerMixin:
    """Mixer (B6) scope of the unified workspace (mixed into LabWorkspace below)."""

    # ------------------------------------------------------------------ widgets
    def _show_mix(self):
        if self._mix is None:
            self._build_mix()
        self.mix_notice = None
        self._sync_mix()
        m = self._mix
        self._set_slots('<div class="ws-title"><h2>Mixer</h2><span class="role">Multiplies the received RF by the local oscillator to produce the beat (difference) signal.</span></div>',
                        m["ctrls"], m["viewbar"], m["adv"], m["foot"])

    def _build_mix(self):
        m = {}
        mx = self.state.mixer
        m["arch"] = _tag(W.ToggleButtons(options=list(MIX_ARCH), value=mx.architecture, style={"button_width": "70px"}), "ws-mix-arch")
        m["conv_lbl"] = _tag(W.HTML(), "ws-mix-conv-label")
        m["conv"] = _tag(W.FloatSlider(value=0.5, min=0.05, max=2.0, step=0.05, readout=False, continuous_update=False, layout=W.Layout(width="260px")), "ws-mix-conv")
        m["conv_val"] = _tag(W.HTML(), "ws-mix-conv-value")
        m["ctrls"] = (W.HTML('<span class="ws-lbl" title="Real: one real IF channel (the sign of the beat is lost). I/Q: a complex channel I + jQ (the sign of the beat is kept).">Architecture</span>'),
                      m["arch"], m["conv_lbl"], m["conv"], m["conv_val"])
        m["view"] = _tag(W.ToggleButtons(options=list(MIX_VIEWS), value=self.mix_view, tooltips=list(MIX_VIEWS), style={"button_width": "186px"}), "ws-mix-view")
        m["signal"] = _tag(W.ToggleButtons(options=list(MIX_SIGNALS[self.mix_view]), value=MIX_SIGNALS[self.mix_view][0], style={"button_width": "185px"}), "ws-mix-signal")
        m["signal_box"] = W.HBox([W.HTML('<span class="ws-lbl">Show</span>'), m["signal"]], layout=W.Layout(align_items="center"))
        m["domain"] = _tag(W.ToggleButtons(options=list(MIX_DOMAINS), value=self.mix_domain, style={"button_width": "190px"}), "ws-mix-domain")
        m["domain_box"] = W.HBox([W.HTML('<span class="ws-lbl" style="margin-left:14px">Display</span>'), m["domain"]], layout=W.Layout(align_items="center"))
        m["masked"] = _tag(W.ToggleButtons(options=list(MASKED_OPTIONS), value="auto", style={"button_width": "260px"}), "ws-mix-masked")
        m["masked_box"] = W.HBox([W.HTML('<span class="ws-lbl" style="margin-left:14px">Masked instants</span>'), m["masked"]], layout=W.Layout(align_items="center", display="none"))
        m["viewbar"] = W.VBox([W.HBox([W.HTML('<span class="ws-lbl">View</span>'), m["view"]], layout=W.Layout(align_items="center")), m["signal_box"], m["domain_box"], m["masked_box"],
                               self._mp_build("Mixer")])
        m["adv_box"] = W.VBox()
        m["adv"] = _tag(W.Accordion(children=[m["adv_box"]], selected_index=None, layout=W.Layout(margin="6px 16px 0 16px")), "ws-mix-advanced")
        m["fields"] = {}
        m["foot"] = (f'<div class="ws-foot">UI Increment 7 · {SCENARIO_NOTE} · ideal memoryless mixer, difference-channel output before IF filtering (the IF filter is the next block) · the IF block receives the '
                     'difference channel only · TX-referenced signals are complex phasors relative to the transmitted phase, not RF waveforms · leakage, if enabled, uses ASSUMED educational '
                     'values · the 0.5 s record is the Fast IF demonstration scene, not a general acquisition for slow-motion analysis · results computed by fmcwsim</div>')
        self._mix = m
        m["arch"].observe(lambda c: self._mix_edit("mixer.architecture", c["new"]), "value")
        m["conv"].observe(lambda c: self._mix_edit(self._mix_conv_path(), float(c["new"])), "value")
        m["view"].observe(self._on_mix_view, "value")
        m["signal"].observe(self._on_mix_signal, "value")
        m["domain"].observe(self._on_mix_domain, "value")
        m["masked"].observe(self._on_mix_masked, "value")

    def _on_mix_masked(self, change):
        if self._muted:
            return
        self.mix_masked = change["new"]
        self._render()          # a display choice: the engine option of the spectrum plot, never a chain rerun

    def _mix_masked_opts(self) -> dict:
        """Engine option of the Mixer spectra for a stepped (SFCW) record: the longest unmasked run (Increment 10B.4); empty for the engine's own policy."""
        return {"masked": self.mix_masked} if (self.state.generator.kind == "sfcw" and self.mix_masked != "auto") else {}

    def _mix_conv_path(self) -> str:
        """The second primary control follows the model: the LO amplitude of the multiplier, or the conversion gain of the conversion-gain model."""
        return "mixer.conversion_gain_db" if self.state.mixer.model == "conversion_gain" else "mixer.lo_amplitude_v"

    def _make_mix_adv(self, path, label, unit, kind, choices):
        st, lay = {"description_width": "300px"}, W.Layout(width="760px")
        lab = f"{label} ({unit})" if unit else label
        if kind == "choice":
            w = W.Dropdown(options=list(choices), value=choices[0][1], description=lab, style=st, layout=lay)
            w.observe(lambda c: self._mix_edit(path, c["new"]), "value")
        elif kind == "bool":
            w = W.Checkbox(value=False, description=lab, indent=False, layout=W.Layout(width="560px"))
            w.observe(lambda c: self._mix_edit(path, bool(c["new"])), "value")
        elif kind == "int":
            w = W.BoundedIntText(value=0, min=0, max=2 ** 31 - 1, description=lab, style=st, layout=lay)
            w.observe(lambda c: self._mix_edit(path, int(c["new"])), "value")
        else:
            w = W.FloatText(description=lab, style=st, layout=lay)
            w.observe(lambda c: self._mix_edit(path, float(c["new"])), "value")
        self._mix["fields"][path] = _tag(w, "ws-mix-adv-" + path.split(".")[1])
        return w

    def _sync_mix(self):
        """Widget values, the second primary control and the advanced rows in line with the shared state (active fields only, per the engine registry), without triggering edits."""
        m, mx = self._mix, self.state.mixer
        path = self._mix_conv_path()
        self._muted = True
        try:
            m["arch"].value = mx.architecture
            v = float(getattr(mx, path.split(".")[1]))
            lo, hi, step = ((-30.0, 10.0, 0.5) if path == "mixer.conversion_gain_db" else (0.05, 2.0, 0.05))
            lo, hi = min(lo, v), max(hi, v)
            m["conv"].max = max(m["conv"].max, hi)
            m["conv"].min = lo
            m["conv"].max = hi
            m["conv"].step = step
            m["conv"].value = v
            rows = []
            for p, label, unit, kind, choices in MIX_ADV:
                name = p.split(".")[1]
                if not mx.is_active(name):
                    continue
                w = m["fields"].get(p) or self._make_mix_adv(p, label, unit, kind, choices)
                cur = self._get(p)
                if cur is None:                              # an optional engine field that is unset: show the value the engine uses when it is None
                    cur = 1.0 if name == "sum_to_difference_ratio" else 0.0
                if kind == "float":
                    cur = float(cur)
                if w.value != cur:
                    w.value = cur
                rows.append(w)
            m["adv_box"].children = tuple(rows)
        finally:
            self._muted = False
        if path == "mixer.conversion_gain_db":
            m["conv_lbl"].value = ('<span class="ws-lbl" title="Power conversion gain G_c of the mixer; the voltage conversion is g = sqrt(G_c R_IF / R_RF)">Conversion gain G<sub>c</sub></span>')
            m["conv_val"].value = f'<span class="ws-val">{mx.conversion_gain_db:+.1f} dB</span>'
        else:
            m["conv_lbl"].value = ('<span class="ws-lbl" title="Amplitude of the local oscillator. The voltage conversion of the multiplier is g = k_m A_LO / 2">'
                                   'LO amplitude A<sub>LO</sub></span>')
            m["conv_val"].value = f'<span class="ws-val">{mx.lo_amplitude_v:.2f} V</span>'
        m["adv"].set_title(0, f"Advanced settings · {len(rows)} parameters")

    # ------------------------------------------------------------------ state and engine
    def _mix_plain(self, path, exc) -> str:
        """ONE plain sentence for an engine refusal of a Mixer edit (the engine text goes into the collapsed technical detail)."""
        spec = next((c for c in B.controls_s6(self.state) if c.path == path), None)
        if spec is not None and spec.lo is not None and spec.hi is not None:
            unit = f" {spec.unit}" if spec.unit and spec.unit != "1" else ""
            return f"That value is outside the range the engine allows for this setting ({spec.lo:g} to {spec.hi:g}{unit}); the mixer is unchanged."
        return "That value is not allowed by the engine for this setting; the mixer is unchanged."

    def _mix_edit(self, path, value):
        """A validated LabState edit (lab_core.set_field); a refusal keeps the previous state and shows one plain sentence."""
        if self._muted:
            return
        try:
            new = L.set_field(self.state, path, value)
        except L.LabRefusal as e:
            self.mix_notice = (self._mix_plain(path, e), str(e))
            self._sync_mix()                 # widgets back to the (unchanged) state
            self._render()
            return
        self.mix_notice = None
        self.state = new
        self._sync_mix()
        if self.auto():
            self._compute()
        self._render()

    def _on_mix_view(self, change):
        if self._muted:
            return
        self.mix_view = change["new"]
        self._sync_mix_signal()
        self._render()          # never reruns the chain: plot_data reads the cached B6 run

    def _msig(self) -> str:
        """The selected Signal option of the present Mixer view (the first = the accepted layout)."""
        opts = MIX_SIGNALS[self.mix_view]
        s = self.mix_signal.get(self.mix_view)
        return s if s in opts else opts[0]

    def _sync_mix_signal(self):
        m = self._mix
        was, self._muted = self._muted, True
        try:
            m["signal"].options = list(MIX_SIGNALS[self.mix_view])
            m["signal"].value = self._msig()
        finally:
            self._muted = was

    def _on_mix_signal(self, change):
        if self._muted:
            return
        self.mix_signal[self.mix_view] = change["new"]
        self._render()          # a display choice: never reruns the chain

    def _on_mix_domain(self, change):
        if self._muted:
            return
        self.mix_domain = change["new"]
        self._render()

    def _mix_b6(self):
        return self.mix_run.blocks.get("B6") if self.mix_run is not None else None

    def _mix_own_refusal(self) -> bool:
        b = self._mix_b6()
        bs = self.mix_run.validation.blocks.get("B6") if self.mix_run is not None else None
        return (b is not None and b.status == "REFUSED") or (bs is not None and bs.status == "REFUSED")

    def _mix_ok(self):
        b = self._mix_b6()
        return self.current() and b is not None and b.status == "EVALUATED" and not self._mix_own_refusal()

    def _mix_upstream(self):
        if self.mix_run is None:
            return None
        for b in ("B1", "B2", "B3", "B4", "B5"):
            blk = self.mix_run.blocks.get(b)
            if blk is not None and blk.status == "REFUSED":
                return b
        return None

    def _mix_reason(self) -> str:
        parts = []
        for b in ("B1", "B2", "B3", "B4", "B5", "B6"):
            blk = self.mix_run.blocks.get(b) if self.mix_run is not None else None
            if blk is not None and blk.status in ("REFUSED", "NOT_EVALUATED"):
                parts.append(f"{b} {blk.status}: " + "; ".join(r.text for r in blk.reasons))
        bs = self.mix_run.validation.blocks.get("B6") if self.mix_run is not None else None
        if bs is not None and bs.status == "REFUSED":
            parts.append("validation B6 REFUSED: " + "; ".join(f"{f.id}: {f.summary}" for f in bs.findings if f.status == "REFUSED"))
        return " | ".join(parts)

    def _mix_action_sentence(self) -> str:
        up, why, s = self._mix_upstream(), self._mix_reason(), self.state
        if self._mix_own_refusal():
            if "R-IF-TOTAL" in why or "L-MIXER-TOTAL-UNRESOLVED" in why:
                return "The IF chain accepts only the difference channel, so the total output (difference + sum) is refused: set the mixer output back to 'difference' in Advanced settings."
            if "R-NOISE-ENV-SWEPT" in why:
                return "Envelope-rate mixer noise needs a CW waveform: choose RF-rate noise or switch the mixer noise off in Advanced settings."
            if "L-NOISE-BAND" in why:
                return "Mixer noise needs a declared noise band: set the additive noise band (or a zero noise density) in Advanced settings, or switch the mixer noise off."
            return "The engine refuses this mixer configuration: change the setting that was just edited, or press Reset (details below)."
        if up == "B2":
            if "L-PATTERN-FARFIELD" in why:
                return ("The mixer is NOT EVALUATED because the TX block is refused: a target lies inside the far-field distance of the TX aperture. Increase its range, "
                        "or open the TX scope and choose pattern 'none'.")
            return "The mixer is NOT EVALUATED because the TX block is refused: open the TX scope and fix the antenna pattern (e.g. choose 'none'), or press Reset."
        if up is not None:
            nm = MIX_BLOCK_NAME[up]
            return f"The mixer is NOT EVALUATED because the {nm} block is refused: open the {nm} scope and change the setting that was just edited, or press Reset."
        return "The mixer could not be evaluated: change the setting that was just edited, or press Reset (details below)."

    # ------------------------------------------------------------------ engine data (cached per render)
    def _mix_pd(self, pid, opts=None, state=None, run=None):
        """lab_compute_b.plot_data of a scope-6 plot (on the shared state / run unless a preview state / run is given); an engine failure is returned, never hidden."""
        st = self.state if state is None else state
        rn = self.mix_run if run is None else run
        key = (pid, tuple(sorted((opts or {}).items())), id(rn))
        c = self._mix_cache
        if key not in c:
            try:
                c[key] = B.plot_data(pid, st, rn, dict(opts or {}))
            except Exception as e:
                c[key] = e
        return c[key]

    def _mix_derived(self):
        c = self._mix_cache
        if "derived" not in c:
            try:
                c["derived"] = B.derived_quantities_s6(self.state, self.mix_run) if self._mix_ok() else {}
            except Exception:
                c["derived"] = {}
        return c["derived"]

    def _mix_d(self, key):
        x = self._mix_derived().get(key)
        return x if x is not None and x.status in ("EVALUATED", "MODEL", "DERIVED_CONDITIONAL") and x.value is not None else None

    def _mix_preview(self) -> dict:
        """The SUM-component preview: the engine exposes the sum component only for the 'total' output of a scaled scene whose dense grid resolves it, and the IF chain refuses that
        output. A SEPARATE private configuration (never written into the shared state) is therefore run on its own ChainRunner: the shared state with the IF chain bypassed, mixer
        output 'total' and a denser sampling (record.oversample). Returns {'state', 'run', 'reason'}."""
        if self.state.mixer.output == "total" and not self.state.if_chain.enabled and self._mix_ok():
            return {"state": self.state, "run": self.mix_run, "reason": ""}
        try:
            base = L.set_fields(self.state, [("if_chain.enabled", False), ("mixer.output", "total")])
        except L.LabRefusal as e:
            return {"state": None, "run": None, "reason": str(e)}
        c = getattr(self, "_mix_pv", None)
        if c is not None and c[0] == base:
            return c[1]
        if self._mix_runner is None:
            self._mix_runner = C.ChainRunner()
        res = {"state": None, "run": None, "reason": "no sampling grid resolves the sum term"}
        for ov in MIX_PREVIEW_OVERSAMPLE:
            try:
                st = L.set_field(base, "record.oversample", max(ov, base.record.oversample))
                run = self._mix_runner.run(st, "B6", with_truth=False)
            except Exception as e:
                res = {"state": None, "run": None, "reason": f"{type(e).__name__}: {e}"}
                break
            b = run.blocks.get("B6")
            if b is not None and b.status == "EVALUATED":
                res = {"state": st, "run": run, "reason": ""}
                break
            why = "; ".join(r.text for r in b.reasons) if b is not None and b.reasons else "B6 not evaluated"
            res = {"state": None, "run": None, "reason": why}
            if "L-MIXER-TOTAL-UNRESOLVED" not in why:
                break
        self._mix_pv = (base, res)
        return res

    def _mix_txref_spectrum(self):
        """Engine spectrum (lab_compute_b.spectrum_of: Hann window, two-sided, the scene's masked-instant policy, the dense-grid rate) of the TX-referenced coherent RF phasor of B6."""
        c = self._mix_cache
        if "txref" not in c:
            try:
                b6 = self._mix_b6()
                cfg, _r5 = B._cfg6(b6)
                t = np.asarray(b6.arrays["t_dense_s"])
                c["txref"] = B.spectrum_of(np.asarray(b6.arrays["coherent_rf_phasor_v"]), B._grid_rate(self.state, t), window="hann",
                                           masked=B._policy_for_scene(cfg.scene, {"masked": self._mix_masked_opts().get("masked", "auto")}))
            except Exception as e:
                c["txref"] = e
        return c["txref"]

    @staticmethod
    def _mix_expected(pd) -> dict:
        """{target id: expected complex beat f_b (Hz)} from the engine's simulated-truth annotations of s6.spectra."""
        return {k.split(".")[0]: float(d.value) for k, d in pd.derived.items() if k.endswith(".beat_frequency_expected_hz")}

    # ------------------------------------------------------------------ rendering
    def _mix_validity(self):
        """(dot, text, tooltip): the worst engine verdict of B6 AND of the upstream blocks that feed it (an oscillating target keeps the whole chain conditional)."""
        b = self._mix_b6()
        if b is None:
            return "off", "Mixer validity: not computed", ""
        if b.status == "REFUSED" or self._mix_own_refusal():
            return "bad", "Mixer refused by the model", "configuration refused by the engine model (see Technical detail)"
        if b.status == "NOT_EVALUATED":
            nm = MIX_BLOCK_NAME.get(self._mix_upstream(), "upstream block")
            return "bad", f"Mixer not evaluated ({nm} refused)", f"the {nm} block is refused by the engine model"
        names = {"B1": "Generator", "B2": "TX", "B3": "Propagation", "B4": "Targets", "B5": "Receiver", "B6": "Mixer"}
        sts, tips = [], []
        for k in ("B1", "B2", "B3", "B4", "B5", "B6"):
            bs = self.mix_run.validation.blocks.get(k)
            if bs is None:
                continue
            fs = [f for f in bs.findings if not f.informational]
            if fs:
                sts.append(bs.status)
                tips += [f"{names[k]}: {f.summary}" for f in fs]
        st = min([s for s in sts if s in self._ORDER] or ["SUPPORTED"], key=self._ORDER.index)
        dot = {"REFUSED": "bad", "NOT_EVALUATED": "stale", "SUPPORTED": ""}.get(st, "cond")
        word = {"SUPPORTED": "supported", "DERIVED_CONDITIONAL": "conditional", "MODEL": "model-level", "NOT_EVALUATED": "not evaluated"}.get(st, "model-level")
        return dot, f"Mixer validity: {word}", "; ".join(tips)

    def _mix_domain_ok(self) -> bool:
        return self.mix_view == "RF and LO inputs"

    def _render_mix(self):
        self._mix_cache = {}
        vd, vtext, vtip = self._mix_validity()
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            f'<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity" title="{html.escape(vtip)}"><span class="ws-dot {vd}"></span>{vtext}</span></div>')
        b = self._mix_b6()
        bad = self.current() and b is not None and (b.status in ("REFUSED", "NOT_EVALUATED") or self._mix_own_refusal())
        if bad:
            lab = "REFUSED by the model" if (b.status == "REFUSED" or self._mix_own_refusal()) else "NOT EVALUATED — upstream refused"
            self.w_status.value = f'<span class="ws-chip"><span class="ws-dot bad"></span>{lab}</span>'
            self.w_run.layout.display = "none"
        elif self.current():
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed</span>'
            self.w_run.layout.display = None
        det = '<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">{}</div></details>'
        parts = []
        if self.mix_notice:
            sentence, detail = self.mix_notice
            parts.append(f'<div class="ws-msg lab-tag-ws-mix-notice" style="padding:2px 16px">ⓘ {html.escape(sentence)}{det.format(html.escape(detail)) if detail else ""}</div>')
        if bad:
            parts.append('<div class="ws-msg lab-tag-ws-mix-refusal" style="padding:2px 16px">ⓘ ' + html.escape(self._mix_action_sentence()) + det.format(html.escape(self._mix_reason())) + "</div>")
        if self.state.mixer.output == "total":
            hand = "The mixer output is set to 'total' (difference + sum): the IF chain does not accept it."
        else:
            hand = "Handed to the IF block: the difference channel only; the sum component never reaches the IF filter."
        if not bad:             # a refusal already carries its ONE actionable sentence: no second, overlapping line
            parts.append(f'<div class="ws-msg lab-tag-ws-mix-handoff" style="padding:2px 16px">ⓘ {hand}' +
                         det.format("R-IF-TOTAL: the IF chain filters the difference channel only (ext_if); the engine refuses mixer.output = 'total' while the IF chain is enabled, so the "
                                "sum region is never in the IF input. The sum component is shown only in a separate preview (view 'Sum and difference components').") + "</div>")
        self.w_msg.value = "".join(parts)
        self._mix["domain_box"].layout.display = None if (self._mix_domain_ok() and self._mix_ok()) else "none"
        self._mix["masked_box"].layout.display = None if (self.mix_view == "Input / output spectra" and self.state.generator.kind == "sfcw") else "none"
        sentence = self._mix_interp()
        self.w_interp.value = f'<span class="ws-interp">ⓘ {sentence}</span>' if sentence else ""
        v = self.mix_view
        if v == "Mixer output in time":
            mx = self.state.mixer
            self.w_eq.value = MIX_EQ[v]["iq" if mx.architecture == "iq" else ("conversion_gain" if mx.model == "conversion_gain" else "real")]
        else:
            self.w_eq.value = MIX_EQ[v]
        self._mix_metrics()
        self.w_plot.value = self._mp_plot("Mixer")

    def _mix_interp(self) -> str:
        if not self._mix_ok():
            return ""
        v, mx = self.mix_view, self.state.mixer
        if v == "Mixer output in time":
            g = self._mix_d("voltage_conversion")
            gt = f"g = {g.value:.3g}" if g else "the conversion constant g"
            real = ("; a real mixer shows only |f_b|, so the sign of the beat is lost" if mx.architecture == "real" else "; the I/Q pair keeps the sign of the beat")
            return (f"Physical real mixing of the received RF with the LO produces both a sum term near 2·f_TX and a difference term; the integrated engine path keeps only the "
                    f"difference channel, shown here before IF filtering, at the beat f_b = f_echo − f_TX ≈ −S·τ + f_D (linear sweep, delay small against the ramp, away from "
                    f"resets) scaled by {gt}{real}; the full product is shown in the 'Sum and difference components' preview.")
        if v == "RF and LO inputs":
            if self.mix_domain == "Physical RF waveforms":
                return ("The physical RF waveform and the LO both sweep from f0 to f0 + B; the echo is a delayed copy of the sweep, so the two stay a nearly constant frequency "
                        "apart (the beat) while both sweep: the mixer subtracts their instantaneous frequencies.")
            return ("RF and LO are drawn as TX-referenced complex phasors relative to the transmit phase φ_TX(t): the LO is the constant phasor A_LO·e^{jθ_LO}, the RF carries each "
                    "echo's delay and Doppler; neither curve is the physical RF carrier, which is only reproduced in the physical-waveform display.")
        if v == "Input / output spectra":
            return ("In the physical band RF and LO overlap over the whole sweep; mixing subtracts their instantaneous frequencies, so each echo collapses to a line at |f_b| ≈ |−S·τ + f_D| on a linear sweep "
                    "(a real channel shows ±|f_b| at half amplitude); the TX-referenced phasor already has that line at f_b, so there mixing only takes the real part and scales it by g.")
        if v == "I/Q signals":
            if mx.architecture != "iq":
                return "A real mixer has one channel (I only): select the I/Q architecture to see Q, |z| and the phase."
            return ("Q follows I by a quarter turn of the beat: for f_b > 0 Q peaks after I, for f_b < 0 before it, so the I/Q pair keeps the sign of the beat that one real channel loses. "
                    "Gain imbalance makes Q and I differ in amplitude, a phase error breaks the quarter turn, DC offsets and leakage shift both channels.")
        if v == "I/Q trajectory":
            if mx.architecture != "iq":
                return "A real mixer has no Q: select the I/Q architecture to see the trajectory."
            return ("Q against I on equal scales: a single ideal beat is a circle traversed counter-clockwise for f_b > 0 and clockwise for f_b < 0. Gain or phase imbalance turns it into an ellipse, "
                    "DC offsets and leakage move its centre; several targets add several rotations.")
        pv = self._mix_preview()
        if pv.get("reason"):
            return ""
        return ("Multiplying two cosines gives a difference term at the beat |f_b| and a sum term near 2·f_TX; a real mixer produces both, and only the difference is kept for the IF chain. "
                "This is a preview on a separate configuration: the IF filter is bypassed and the output is 'total'.")

    def _mix_metrics(self):
        box = '<div class="ws-metric" title="{ti}"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        if not self._mix_ok():
            why = "not evaluated" if self.current() else "press Run"
            self.w_m1.value = box.format(n="Voltage conversion g", v="—", t=why, ti="")
            self.w_m2.value = box.format(n="Difference-component peak", v="—", t=why, ti="")
            return
        v, mx = self.mix_view, self.state.mixer
        g = self._mix_d("voltage_conversion")
        if v in ("Mixer output in time", "RF and LO inputs"):
            self.w_m1.value = box.format(n="Voltage conversion g (RF → difference peak)", v=f"{g.value:.3g}" if g else "—",
                                         t=(f"{20 * math.log10(g.value):+.1f} dB · k_m A_LO / 2" if g and g.value > 0 and mx.model == "multiplier" else "engine value") if g else "not available",
                                         ti="Peak of the difference component over the peak of the RF phasor (engine value voltage_conversion)")
            pd = self._mix_pd("s6.mixer_out", {"show_targets": True})
            if v == "Mixer output in time":
                dp = None if isinstance(pd, Exception) or pd.status != "EVALUATED" else pd.value("difference_peak_expected_v")
                self.w_m2.value = box.format(n="Expected difference peak, one ideal target", v=_fmt_vs(dp) if dp is not None else "—", t="g × largest RF phasor · engine value",
                                             ti="g times the largest |coherent RF phasor| of the record (engine value difference_peak_expected_v)")
            else:
                pr = self._mix_pd("s6.rf_lo", {"signal_view": "phasor", "part": "abs"})
                rp = None if isinstance(pr, Exception) or pr.status != "EVALUATED" else pr.value("rf_peak_max_v")
                lo = self._mix_d("lo_amplitude_v")
                self.w_m2.value = box.format(n="Largest RF phasor peak", v=_fmt_vs(rp) if rp is not None else "—",
                                             t=f"LO amplitude {_fmt_vs(lo.value)}" if lo else "no LO amplitude in this model", ti="Engine value rf_peak_max_v of the coherent RF phasor")
        elif v == "Input / output spectra":
            pd = self._mix_pd("s6.spectra", {"scale": "linear", "inputs": True, **self._mix_masked_opts()})
            if isinstance(pd, Exception) or pd.status != "EVALUATED":
                self.w_m1.value = box.format(n="Strongest output line", v="—", t="not available", ti="")
                self.w_m2.value = box.format(n="Expected beat of that target", v="—", t="not available", ti="")
                return
            pk = float(pd.value("peak_line_hz"))
            ex = self._mix_expected(pd)
            self.w_m1.value = box.format(n="Strongest line of the output spectrum", v=f"{abs(pk):.0f} Hz" if mx.architecture == "real" else f"{pk:+.0f} Hz",
                                         t=f"readout of the plotted spectrum · resolution {_fmt_hz(float(pd.value('resolution_hz')))}",
                                         ti="Frequency of the largest bin of the plotted spectrum (engine readout; a real channel shows |f_b|)")
            if ex:
                tid = min(ex, key=lambda k: abs(abs(ex[k]) - abs(pk)))
                self.w_m2.value = box.format(n=f"Expected beat of {tid}", v=f"{abs(ex[tid]):.0f} Hz" if mx.architecture == "real" else f"{ex[tid]:+.0f} Hz",
                                             t="f_b = f_echo − f_TX ≈ −S·τ + f_D (median, simulated truth)",
                                             ti="Median of the simulated beat frequency of the target whose line is nearest to the strongest line; truth annotation, never an estimator input")
            else:
                self.w_m2.value = box.format(n="Expected beat", v="—", t="not available", ti="")
        elif v == "I/Q signals":
            if mx.architecture != "iq":
                self.w_m1.value = box.format(n="Channels", v="I only", t="real architecture: select I/Q for Q", ti="A real mixer has one channel")
                self.w_m2.value = box.format(n="I/Q imbalance", v="needs I/Q", t="select the I/Q architecture", ti="")
                return
            pm = self._mix_pd("s6.mixer_out", {"show_targets": True})
            zm = None if isinstance(pm, Exception) or pm.status != "EVALUATED" else pm.value("max_magnitude_v")
            self.w_m1.value = box.format(n="Largest |z| (noise-free)", v=_fmt_vs(zm) if zm is not None else "—", t="engine value", ti="Largest |I + jQ| of the noise-free signal (engine value max_magnitude_v)")
            self.w_m2.value = box.format(n="I/Q gain / phase error", v=f"{mx.iq_gain_error:+.3g} / {math.degrees(mx.iq_phase_error_rad):+.2f}°",
                                         t="configured imperfections", ti="Configured gain error (relative) and phase error of the I/Q mixer; DC offsets and leakage are in Advanced settings")
        elif v == "I/Q trajectory":
            if mx.architecture != "iq":
                self.w_m1.value = box.format(n="Rotation sense", v="needs I/Q", t="real architecture: select I/Q", ti="")
                self.w_m2.value = box.format(n="Largest radius", v="needs I/Q", t="select the I/Q architecture", ti="")
                return
            pp = self._mix_pd("s6.iq_plane", {"show_signal_only": False})
            ok = not isinstance(pp, Exception) and pp.status == "EVALUATED"
            rot = pp.derived.get("rotation_sense_plotted") if ok else None
            rad = pp.derived.get("radius_max_v") if ok else None
            self.w_m1.value = box.format(n="Rotation sense (plotted)", v=str(rot.value) if rot is not None else "—", t="ccw for f_b > 0, cw for f_b < 0 · readout of the figure", ti="Engine readout rotation_sense_plotted")
            self.w_m2.value = box.format(n="Largest radius |z|", v=_fmt_vs(rad.value) if rad is not None else "—", t="engine value", ti="Engine value radius_max_v")
        else:
            pv = self._mix_preview()
            pdm = self._mix_pd("s6.mixer_out", {}, pv["state"], pv["run"]) if not pv.get("reason") else None
            ok = pdm is not None and not isinstance(pdm, Exception) and pdm.status == "EVALUATED"
            sf = pdm.derived.get("sum_frequency_hz") if ok else None
            sr = pdm.value("sum_to_difference_ratio") if ok else None
            self.w_m1.value = box.format(n="Sum component frequency", v=_fmt_hz(sf.value) if sf is not None and sf.value is not None else "—",
                                         t="≈ f_TX + f_echo, median · preview · simulated truth", ti="Median f_TX + f_echo of the preview (engine annotation sum_frequency_hz, DERIVED_CONDITIONAL)")
            self.w_m2.value = box.format(n="Sum / difference amplitude ratio", v=f"{sr:.3g}" if sr is not None else "—", t="engine value of the preview mixer (1 = ideal multiplier)",
                                         ti="Engine value sum_to_difference_ratio")

    # ---- figure
    def _mix_png(self) -> bytes:
        fig = self._fig
        fig.clf()
        fig.set_size_inches(self._fig_width(), 5.9 if self.mix_view == "I/Q trajectory" else 4.3)
        if not self.current():
            return self._tx_wrapped_message("Settings changed — press Run to compute the mixer.")
        b = self._mix_b6()
        if b is not None and (b.status != "EVALUATED" or self._mix_own_refusal()):
            own = b.status == "REFUSED" or self._mix_own_refusal()
            up = MIX_BLOCK_NAME.get(self._mix_upstream(), "")
            return self._tx_wrapped_message(("REFUSED by the model" if own else f"NOT EVALUATED — the {up} block is refused upstream") +
                                            " — no result is shown for this configuration.\nThe engine verdict and an actionable hint are below the plot.")
        v = self.mix_view
        if v == "Sum and difference components":
            return self._mix_sum_png() if self._msig() == "Time and spectrum" else self._mix_sum_sel_png(self._msig())
        if v in ("I/Q signals", "I/Q trajectory"):
            return self._mix_iq_png(v)
        if v == "Mixer output in time":
            pd = self._mix_pd("s6.mixer_out", {"show_targets": True})
        elif v == "RF and LO inputs":
            pd = (self._mix_pd("s6.rf_lo", {"signal_view": "rf_waveform"}) if self.mix_domain == "Physical RF waveforms"
                  else self._mix_pd("s6.rf_lo", {"signal_view": "phasor", "part": "abs"}))
        else:
            pd = self._mix_pd("s6.spectra", {"scale": "linear", "inputs": True, **self._mix_masked_opts()})
        if isinstance(pd, Exception):
            return self._tx_wrapped_message(f"The engine could not evaluate this view: {type(pd).__name__}")
        if pd.status != "EVALUATED":
            return self._tx_wrapped_message(MIX_PLACEHOLDER_LIMIT + f"the engine provides no data for this display ({pd.status}):\n" +
                                            textwrap.fill("; ".join(r.text for r in pd.reasons), 110))
        if v == "Mixer output in time":
            return self._mix_time_png(pd)
        if v == "RF and LO inputs":
            return self._mix_inputs_png(pd)
        return self._mix_spectra_png(pd)

    def _mix_style(self, t, k):
        """(color, linestyle, linewidth, alpha, label) of one trace of s6.mixer_out; engine names and groups only."""
        pal = [IN_C, "#2b8a3e", "#7a4fd6", "#b7791f", "#0d8a8a", "#c2255c", "#6b7685", "#5c940d"]
        name, grp = t.name, t.group
        if grp in ("targets", "leakage", "feedthrough") or "no leakage" in name:
            return THEORY_C, "--", 1.2, 0.9, name
        if "signal only" in name:
            base = IN_C if grp == "I" else "#7a4fd6" if grp == "Q" else OUT_C
            return base, ":", 1.4, 0.9, name.replace(", signal only", " (noise-free)").replace(" signal only", " (noise-free)")
        if grp == "out":
            return OUT_C, "-", 2.0, 1.0, "mixer output = difference channel (handed to IF)" + (" with noise" if "noise" in name else "")
        if grp == "I":
            return IN_C, "-", 1.8, 1.0, name.replace("I", "I branch", 1) if name.startswith("I") else name
        if grp == "Q":
            return "#7a4fd6", "-", 1.8, 1.0, name.replace("Q", "Q branch", 1) if name.startswith("Q") else name
        return pal[(k + 1) % len(pal)], ":", 1.3, 0.85, _mix_short(name)

    def _mix_time_png(self, pd) -> bytes:
        fig = self._fig
        ax = fig.add_subplot(111)
        pan = pd.panels[0]
        win = dict(pd.default_window).get(0) or (float(pan.traces[0].x[0]), float(pan.traces[0].x[-1]))
        x0, x1 = win
        top = 0.0
        k = 0
        sig = self._msig()
        for t in pan.traces:
            x = np.asarray(t.x)
            y = np.asarray(t.values(), dtype=float)
            col, ls, lw, al, lab = self._mix_style(t, k)
            is_tgt = t.group not in ("out", "I", "Q", "targets", "leakage", "feedthrough") and "signal only" not in t.name
            if is_tgt:
                k += 1
            if (sig == "Output only" and is_tgt) or (sig == "Individual targets only" and not is_tgt):
                continue
            ax.plot(x * 1e3, y, color=col, ls=ls, lw=lw, alpha=al, label=lab, zorder=3 if t.group in ("out", "I", "Q") else 2)
            m = (x >= x0) & (x <= x1) & np.isfinite(y)
            if m.any():
                top = max(top, float(np.max(np.abs(y[m]))))
        ax.set_xlim(x0 * 1e3, x1 * 1e3)
        if top > 0:
            ax.set_ylim(0 if (sig == "Individual targets only" and self.state.mixer.architecture == "iq") else -1.15 * top, 1.15 * top)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
        self._tx_axes_style(ax, "Time t (ms)", f"Voltage across R_IF = {self.state.mixer.if_impedance_ohm:g} Ω (V)")
        arch = self.state.mixer.architecture
        n = self._tgt_head("Difference-channel output (before IF filtering): physical real mixing produces sum + difference terms, the integrated engine path keeps only the "
                           f"difference channel (full product: 'Sum and difference components' preview) · first {(x1 - x0) * 1e3:.1f} ms of the {self._tgt_record_s():.2f} s record (engine default window) · gaps = masked instants (sweep restarts) · "
                           + ("one real channel" if arch == "real" else "I and Q branches"), "difference channel only → IF block")
        self._tx_footer()
        return self._tx_png_bytes(top=0.78 - 0.03 * (n - 1), bottom=0.14, left=0.08)

    def _mix_inputs_png(self, pd) -> bytes:
        fig = self._fig
        phys = self.mix_domain == "Physical RF waveforms"
        sig = self._msig()
        pal = [IN_C, "#2b8a3e", "#7a4fd6", "#b7791f", "#0d8a8a", "#c2255c"]
        if phys:
            rf_p, lo_p = pd.panels[0], pd.panels[1]
            fs = pd.value("window_fs_hz")

            def lines(ax, pan, col):
                for t in pan.traces:
                    ax.plot(np.asarray(t.x) * 1e3, np.asarray(t.values(), dtype=float), color=col, lw=1.2)
            if sig == "RF and LO":
                axes = fig.subplots(2, 1, sharex=True)
                for pan, ax, col, yl in zip(pd.panels, axes, (OUT_C, IN_C), ("RF voltage (V)", "LO voltage (V)")):
                    lines(ax, pan, col)
                    ax.set_title(pan.title, fontsize=10, color="#4a5565", loc="left")
                    self._tx_axes_style(ax, "", yl)
                axes[1].set_xlabel("Time t (ms)", fontsize=10.5, color="#4a5565")
                adj = dict(top=0.84, bottom=0.12, left=0.08, hspace=0.34)
            elif sig in ("RF only", "LO only"):
                ax = fig.add_subplot(111)
                pan, col, yl = (rf_p, OUT_C, "RF voltage (V)") if sig == "RF only" else (lo_p, IN_C, "LO voltage (V)")
                lines(ax, pan, col)
                ax.set_title(pan.title, fontsize=10, color="#4a5565", loc="left")
                self._tx_axes_style(ax, "Time t (ms)", yl)
                adj = dict(top=0.82, bottom=0.14, left=0.08)
            else:                                                       # overlaid: one time axis, the two voltage scales differ (left RF, right LO)
                ax = fig.add_subplot(111)
                ax2 = ax.twinx()
                lines(ax, rf_p, OUT_C)
                lines(ax2, lo_p, IN_C)
                self._tx_axes_style(ax, "Time t (ms)", "RF voltage (V) — left axis")
                self._tx_axes_style(ax2, "Time t (ms)", "LO voltage (V) — right axis")
                ax.yaxis.label.set_color(OUT_C)
                ax2.yaxis.label.set_color(IN_C)
                ax2.spines["right"].set_visible(True)
                ax2.spines["right"].set_color("#c9d1db")
                ax2.grid(False)
                ax.plot([], [], color=OUT_C, label="RF v_RF(t) (left axis)")
                ax.plot([], [], color=IN_C, label="LO v_LO(t) (right axis)")
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
                adj = dict(top=0.80, bottom=0.14, left=0.08, right=0.92)
            n = self._tgt_head(f"PHYSICAL real waveforms (scaled scene only): x_RF(t) = Re{{v e^{{jφ_TX}}}} and x_LO(t) = A_LO cos(φ_TX(t − τ_LO) + θ_LO) · sampled at {_fmt_hz(fs)} · window of "
                               f"{pd.value('window_duration_s') * 1e3:.1f} ms" + (" · overlaid: the RF and LO amplitudes differ, each has its own vertical axis" if sig == "RF and LO overlaid" else ""),
                               "physical waveforms, not TX-referenced")
            self._tx_footer()
            adj["top"] = adj["top"] - 0.03 * (n - 1)
            return self._tx_png_bytes(**adj)
        win = dict(pd.default_window).get(0)
        lo_pan = next((p for p in pd.panels if p.title.startswith("LO")), None)
        rf_pan = next(p for p in pd.panels if p.title.startswith("RF"))
        ph_pan = next(p for p in pd.panels if p.title.startswith("Phase"))

        def draw_rf(ax):
            k = 0
            for t in rf_pan.traces:
                coh = t.group == "coherent"
                ax.plot(np.asarray(t.x) * 1e3, np.asarray(t.values(), dtype=float), color=OUT_C if coh else pal[k % len(pal)], ls="--" if coh else "-", lw=1.5 if coh else 1.2,
                        label="coherent sum" if coh else _mix_short(t.name).replace("RF ", ""))
                k += 0 if coh else 1
            self._tx_axes_style(ax, "Time t (ms)", "|v(t)|, TX-referenced peak (V)")
            ax.set_title("RF phasor at the mixer input", fontsize=10, color="#4a5565", loc="left")
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False, fontsize=8.5)

        def draw_lo(ax):
            if lo_pan is not None:
                for t in lo_pan.traces:
                    ax.plot(np.asarray(t.x) * 1e3, np.asarray(t.values(), dtype=float), color=IN_C, lw=2.0, label="LO amplitude A_LO")
                ax.set_ylim(0, 1.3 * float(np.nanmax(np.asarray(lo_pan.traces[0].values(), dtype=float))))
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False, fontsize=8.5)
            else:
                ax.text(0.5, 0.5, "LIMITATION — the conversion-gain model\nhas no LO amplitude: no LO trace", transform=ax.transAxes, ha="center", va="center", fontsize=10, color=THEORY_C)
            self._tx_axes_style(ax, "Time t (ms)", "LO phasor magnitude |A_LO e^{jθ}| (V)")
            ax.set_title("LO phasor (constant)", fontsize=10, color="#4a5565", loc="left")

        def draw_ph(ax):
            for t in ph_pan.traces:
                if t.group in ("coherent", "delays"):
                    coh = t.group == "coherent"
                    ax.plot(np.asarray(t.x) * 1e3, np.asarray(t.values(), dtype=float), color=OUT_C if coh else THEORY_C, ls="-" if coh else "--", lw=1.4,
                            label="arg(RF) − θ_LO (coherent sum, wrapped)" if coh else "path-delay phase Δ")
            self._tx_axes_style(ax, "Time t (ms)", "Phase (rad)")
            ax.set_title("Phase of the RF relative to the LO", fontsize=10, color="#4a5565", loc="left")
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=1, frameon=False, fontsize=8.5)

        def draw_overlay(ax):
            ax2 = ax.twinx()
            k = 0
            for t in rf_pan.traces:
                coh = t.group == "coherent"
                ax.plot(np.asarray(t.x) * 1e3, np.asarray(t.values(), dtype=float), color=OUT_C if coh else pal[k % len(pal)], ls="--" if coh else "-", lw=1.8 if coh else 1.1,
                        label="RF coherent sum (left axis)" if coh else _mix_short(t.name).replace("RF ", "RF ") + " (left axis)")
                k += 0 if coh else 1
            self._tx_axes_style(ax, "Time t (ms)", "|RF phasor| (V) — left axis")
            if lo_pan is not None:
                for t in lo_pan.traces:
                    ax2.plot(np.asarray(t.x) * 1e3, np.asarray(t.values(), dtype=float), color=IN_C, lw=2.2, label="LO amplitude A_LO (right axis)")
                ax2.set_ylim(0, 1.3 * float(np.nanmax(np.asarray(lo_pan.traces[0].values(), dtype=float))))
                ax2.set_ylabel("|LO phasor| (V) — right axis", fontsize=10.5, color=IN_C)
                ax2.spines["right"].set_visible(True)
                ax2.spines["right"].set_color("#c9d1db")
                ax2.tick_params(colors="#6b7685", labelsize=9.5)
                ax2.grid(False)
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=8.5)
            else:
                ax2.axis("off")
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=8.5)

        if sig == "RF and LO":
            axes = fig.subplots(1, 3)
            draw_rf(axes[0])
            draw_lo(axes[1])
            draw_ph(axes[2])
        elif sig == "RF only":
            axes = fig.subplots(1, 2)
            draw_rf(axes[0])
            draw_ph(axes[1])
        elif sig == "LO only":
            axes = [fig.add_subplot(111)]
            draw_lo(axes[0])
        else:
            axes = [fig.add_subplot(111)]
            draw_overlay(axes[0])
        if win:
            for ax in axes:
                ax.set_xlim(win[0] * 1e3, win[1] * 1e3)
        n = self._tgt_head("TX-REFERENCED complex peak phasors relative to the transmit phase φ_TX(t), baseband equivalent: x_RF = Re{v e^{jφ_TX}} — NOT the physical RF carrier "
                           f"(switch the display for the physical waveforms) · first {(win[1] - win[0]) * 1e3:.1f} ms of the record" if win else "TX-referenced phasors", "TX-referenced, not RF waveforms")
        self._tx_footer()
        if sig == "RF and LO":
            return self._tx_png_bytes(top=0.72 - 0.03 * (n - 2), bottom=0.14, left=0.07, wspace=0.34)
        if sig == "RF only":
            return self._tx_png_bytes(top=0.72 - 0.03 * (n - 2), bottom=0.14, left=0.07, wspace=0.22)
        return self._tx_png_bytes(top=0.72 - 0.03 * (n - 2), bottom=0.14, left=0.08, right=0.92 if sig == "RF and LO overlaid" else 0.99)

    def _mix_spectra_png(self, pd) -> bytes:
        fig = self._fig
        sig = self._msig()
        out_pan = next(p for p in pd.panels if p.figure == 0)
        in_pan = next((p for p in pd.panels if p.figure == 1), None)
        ex = self._mix_expected(pd)
        real = self.state.mixer.architecture == "real"
        pal = {k: c for k, c in zip(ex, [IN_C, "#2b8a3e", "#7a4fd6", "#b7791f", "#0d8a8a", "#c2255c", "#6b7685", "#5c940d"])}
        lim = max([1.7 * abs(f) for f in ex.values()] + [10.0 * float(pd.value("resolution_hz"))]) if ex else 2000.0

        def phys(ax, which="both"):
            # the physical band of RF and LO: the engine's equivalent-baseband spectra of the mixer inputs (offset from the reference carrier f_c)
            if in_pan is not None:
                for t, col in zip(in_pan.traces, (OUT_C, IN_C)):
                    is_rf = "RF" in t.name
                    if (which == "rf" and not is_rf) or (which == "lo" and is_rf):
                        continue
                    ax.plot(np.asarray(t.x) / 1e3, np.asarray(t.values(), dtype=float), color=col, lw=1.6, label="RF input (coherent sum)" if is_rf else "LO input")
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False, fontsize=8.5)
                m = re.search(r"f_c = ([0-9.eE+-]+) Hz", in_pan.xlabel or "")
                fc = float(m.group(1)) if m else None
                self._tx_axes_style(ax, "Offset from the carrier f_c (kHz)" + (f", f_c = {_fmt_hz(fc)}" if fc else ""), "Amplitude spectrum (V)")
            else:
                ax.text(0.5, 0.5, "LIMITATION — the engine provides no input\nspectra for this configuration", transform=ax.transAxes, ha="center", va="center", fontsize=10, color=THEORY_C)
                ax.axis("off")

        def mark(ax, lines_of):
            for tid, f in ex.items():
                for ff in lines_of(f):
                    ax.axvline(ff, color=pal[tid], ls=":", lw=1.2, alpha=0.9)
                    ax.text(ff, 0.985, tid, transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="top", fontsize=8, color=pal[tid])

        def txref(ax):
            sp = self._mix_txref_spectrum()
            if isinstance(sp, Exception):
                ax.text(0.5, 0.5, "LIMITATION — the engine could not transform\nthe TX-referenced phasor", transform=ax.transAxes, ha="center", va="center", fontsize=10, color=THEORY_C)
                ax.axis("off")
                return
            ax.plot(np.asarray(sp.freq_hz), np.asarray(sp.amplitude), color=OUT_C, lw=1.6, label="|V(f)| of the TX-referenced RF phasor")
            self._tx_axes_style(ax, "f_echo − f_TX (Hz) — TX-referenced", "Amplitude spectrum (V peak)")
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False, fontsize=8.5)
            ax.set_xlim(-lim, lim)
            mark(ax, lambda f: (f,))

        def outp(ax):
            ch = out_pan.traces[0]
            ax.plot(np.asarray(ch.x), np.asarray(ch.values(), dtype=float), color=OUT_C, lw=1.6,
                    label="mixer output (real: ± pair, half amplitude)" if real else "mixer output z = I + jQ")
            self._tx_axes_style(ax, "Beat frequency f_b (Hz) — mixer output", "Amplitude spectrum (V)")
            ax.set_xlim(-lim, lim)
            mark(ax, lambda f: (f, -f) if real else (f,))
            ax.plot([], [], color=THEORY_C, ls=":", lw=1.4, label="dotted: expected f_b per target (truth)")
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False, fontsize=8.5, ncol=1)

        plan = {"All spectra": [("① Physical RF and LO bands", lambda a: phys(a)), ("② RF as TX-referenced phasor", txref), ("③ Mixer output (difference channel)", outp)],
                "RF input": [("Physical RF band (equivalent baseband)", lambda a: phys(a, "rf")), ("RF as TX-referenced phasor", txref)],
                "LO input": [("Physical LO band (equivalent baseband)", lambda a: phys(a, "lo"))],
                "RF and LO (physical band)": [("Physical RF and LO bands, overlaid", lambda a: phys(a))],
                "Mixer output": [("Mixer output (difference channel)", outp)]}[sig]
        axes = np.atleast_1d(fig.subplots(1, len(plan)))
        for ax, (title, fn) in zip(axes, plan):
            fn(ax)
            ax.set_title(title, fontsize=10, color="#4a5565", loc="left")
        cap = {"All spectra": ("mixing in the frequency domain, left to right: the physical RF and LO bands → the same RF as a TX-REFERENCED complex phasor (dechirped, lines at f_echo − f_TX ≈ −S·τ + f_D on a linear sweep; "
                               "a mathematical representation, NOT the physical RF spectrum) → the mixer output, where each echo is a line at its beat f_b; sweep restarts add a comb of lines"),
               "RF input": ("RF input: left, the PHYSICAL band (equivalent-baseband spectrum, offset from the reference carrier f_c: the swept RF plateau); right, the same RF as a TX-REFERENCED complex phasor "
                            "(dechirped, lines at f_echo − f_TX ≈ −S·τ + f_D; a mathematical representation, NOT the physical RF spectrum)"),
               "LO input": ("LO input: the PHYSICAL band of the swept local oscillator (equivalent-baseband spectrum, offset from the reference carrier f_c). As a TX-referenced phasor the LO is the constant "
                            "A_LO·e^{jθ_LO}: a single line at 0 Hz, which carries no information of its own"),
               "RF and LO (physical band)": ("Physical bands of the RF and the LO (equivalent baseband, offset from the reference carrier f_c): both sweep the same band, delayed copies of each other; "
                                             "the mixer subtracts their instantaneous frequencies"),
               "Mixer output": ("Mixer output (difference channel, before IF filtering): each echo is a line at its beat f_b (a real channel shows ± |f_b| pairs at half amplitude); "
                                "sweep restarts add a comb of lines; the sum component is not part of this channel (see 'Sum and difference components')")}[sig]
        n = self._tgt_head(cap, "TX-referenced ≠ physical RF spectrum" if sig in ("All spectra", "RF input") else None)
        self._tx_footer("expected lines (dotted): simulated truth, never an estimator input · computed by fmcwsim · scaled educational scene")
        if sig == "All spectra":
            return self._tx_png_bytes(top=0.70 - 0.03 * (n - 3), bottom=0.18, left=0.07, wspace=0.34)
        return self._tx_png_bytes(top=0.72 - 0.03 * (n - 2), bottom=0.18, left=0.07, wspace=0.26)

    def _mix_sum_png(self) -> bytes:
        fig = self._fig
        pv = self._mix_preview()
        if pv.get("reason"):
            return self._tx_wrapped_message(MIX_PLACEHOLDER_LIMIT + "the engine provides no sum component for this configuration:\n" + textwrap.fill(pv["reason"], 110))
        st, run = pv["state"], pv["run"]
        pdm = self._mix_pd("s6.mixer_out", {}, st, run)
        pds = self._mix_pd("s6.spectra", {"scale": "db", "inputs": False}, st, run)
        if isinstance(pdm, Exception) or isinstance(pds, Exception):
            return self._tx_wrapped_message("The engine could not evaluate the sum-component preview.")
        comp = next((p for p in pdm.panels if p.title.startswith("Components")), None) if pdm.status == "EVALUATED" else None
        if comp is None or pds.status != "EVALUATED":
            why = "; ".join(r.text for r in (pdm.reasons + pds.reasons)) or "the components of the total output are not in the result"
            return self._tx_wrapped_message(MIX_PLACEHOLDER_LIMIT + "the engine provides no sum component here:\n" + textwrap.fill(why, 110))
        axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.0]})
        cols = {"difference": IN_C, "sum": OUT_C, "total": THEORY_C}
        labs = {"difference": "difference component (→ IF)", "sum": "sum component (excluded from IF)", "total": "total = difference + sum"}
        tmax = 8e-3
        top = 0.0
        for t in comp.traces:
            x, y = np.asarray(t.x), np.asarray(t.values(), dtype=float)
            axes[0].plot(x * 1e3, y, color=cols.get(t.group, THEORY_C), lw=1.0 if t.group == "total" else 1.6, alpha=0.7 if t.group == "total" else 1.0, label=labs.get(t.group, t.name))
            m = (x <= tmax) & np.isfinite(y)
            top = max(top, float(np.max(np.abs(y[m]))) if m.any() else 0.0)
        axes[0].set_xlim(0, tmax * 1e3)
        axes[0].set_ylim(-1.15 * top, 1.15 * top)
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9)
        self._tx_axes_style(axes[0], "Time t (ms)", f"Voltage across R_IF = {st.mixer.if_impedance_ohm:g} Ω (V)")
        ch = pds.panels[0].traces[0]
        x, y = np.asarray(ch.x), np.asarray(ch.values(), dtype=float)
        real = st.mixer.architecture == "real"
        m = x >= 0 if real else np.ones_like(x, dtype=bool)
        axes[1].plot(x[m] / 1e3, y[m], color=THEORY_C, lw=1.3, label="spectrum of the total output")
        ex = self._mix_expected(pds)
        sf = pdm.derived.get("sum_frequency_hz")
        if sf is not None and sf.value is not None:
            axes[1].axvline(sf.value / 1e3, color=OUT_C, ls="--", lw=1.6, label=f"sum ≈ f_TX + f_echo, sweeps (≈ 2·f_TX); median {_fmt_hz(sf.value)}")
        for tid, f in ex.items():
            axes[1].axvline((abs(f) if real else f) / 1e3, color=IN_C, ls=":", lw=1.2, alpha=0.9)
        if ex:
            axes[1].plot([], [], color=IN_C, ls=":", lw=1.4, label=("expected beats |f_b| (difference component)" if real else "expected beats f_b (difference component)"))
        lo_db = float(np.nanmin(y[m])) if np.isfinite(y[m]).any() else -90.0
        axes[1].set_ylim(max(lo_db - 3.0, -100.0), 5.0)
        axes[1].set_xlim(0 if real else x[m][0] / 1e3, x[m][-1] / 1e3)
        axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9)
        self._tx_axes_style(axes[1], "Frequency f (kHz)" + (" — positive half of a real channel" if real else ""), "Amplitude spectrum (dB re the largest line)")
        n = self._tgt_head(f"PREVIEW on a separate configuration, NOT your experiment: IF filter bypassed, mixer output 'total', sampling {st.record.oversample}× denser so that the sum term is resolved "
                           f"(the engine refuses the total output behind an IF chain, so the shared experiment carries only the difference) · left: first {tmax * 1e3:.0f} ms", "preview · sum excluded from the IF block")
        self._tx_footer("preview configuration (separate from the shared experiment) · computed by fmcwsim · scaled educational scene")
        return self._tx_png_bytes(top=0.74 - 0.03 * (n - 2), bottom=0.14, left=0.08, wspace=0.22)

    def _mix_sum_sel_png(self, sig) -> bytes:
        """One component of the SEPARATE sum / difference preview (total, difference or sum in time), or the spectra of the three components (engine spectrum_of on the engine arrays)."""
        fig = self._fig
        pv = self._mix_preview()
        if pv.get("reason"):
            return self._tx_wrapped_message(MIX_PLACEHOLDER_LIMIT + "the engine provides no sum component for this configuration:\n" + textwrap.fill(pv["reason"], 110))
        st, run = pv["state"], pv["run"]
        pdm = self._mix_pd("s6.mixer_out", {}, st, run)
        comp = None if isinstance(pdm, Exception) or pdm.status != "EVALUATED" else next((p for p in pdm.panels if p.title.startswith("Components")), None)
        if comp is None:
            why = "; ".join(r.text for r in pdm.reasons) if not isinstance(pdm, Exception) else type(pdm).__name__
            return self._tx_wrapped_message(MIX_PLACEHOLDER_LIMIT + "the engine provides no sum component here:\n" + textwrap.fill(why or "the components of the total output are not in the result", 110))
        cols = {"difference": IN_C, "sum": OUT_C, "total": THEORY_C}
        labs = {"difference": "difference component (→ IF)", "sum": "sum component (excluded from IF)", "total": "total = difference + sum"}
        ax = fig.add_subplot(111)
        if sig == "Component spectra":
            try:
                b6 = run.blocks["B6"]
                cfg, _r5 = B._cfg6(b6)
                fsr = B._grid_rate(st, np.asarray(b6.arrays["t_dense_s"]))
                masked = B._policy_for_scene(cfg.scene, {"masked": "auto"})
                sps = {t.group: B.spectrum_of(np.asarray(t.values(), dtype=float), fsr, window="hann", masked=masked) for t in comp.traces}
            except Exception as e:
                return self._tx_wrapped_message(MIX_PLACEHOLDER_LIMIT + f"the engine could not transform the components ({type(e).__name__}: {e})")
            ref = max(float(np.nanmax(np.asarray(s.amplitude))) for s in sps.values())
            floor = 0.0
            for g in ("total", "difference", "sum"):
                if g not in sps:
                    continue
                f, a = np.asarray(sps[g].freq_hz), np.asarray(sps[g].amplitude)
                m = f >= 0
                db = 20.0 * np.log10(np.maximum(a[m], ref * 1e-9) / ref)
                floor = min(floor, float(np.nanmin(db)))
                ax.plot(f[m] / 1e3, db, color=cols[g], lw=1.0 if g == "total" else 1.6, alpha=0.7 if g == "total" else 1.0, label=labs[g])
            sf = pdm.derived.get("sum_frequency_hz")
            if sf is not None and sf.value is not None:
                ax.axvline(sf.value / 1e3, color=OUT_C, ls="--", lw=1.3, label=f"sum ≈ f_TX + f_echo, median {_fmt_hz(sf.value)}")
            pds = self._mix_pd("s6.spectra", {"scale": "db", "inputs": False}, st, run)
            ex = self._mix_expected(pds) if not isinstance(pds, Exception) and pds.status == "EVALUATED" else {}
            for tid, f0 in ex.items():
                ax.axvline(abs(f0) / 1e3, color=IN_C, ls=":", lw=1.1, alpha=0.9)
            if ex:
                ax.plot([], [], color=IN_C, ls=":", label="expected beats |f_b| (difference component)")
            ax.set_ylim(max(floor - 3.0, -80.0), 5.0)
            if sf is not None and sf.value is not None:
                ax.set_xlim(0, 1.6 * sf.value / 1e3)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
            self._tx_axes_style(ax, "Frequency f (kHz) — positive half", "Amplitude spectrum (dB re the largest line)")
            what = "spectra of the difference, sum and total components (Hann window)"
        else:
            g = {"Total output": "total", "Difference component": "difference", "Sum component": "sum"}[sig]
            tmax, top = 8e-3, 0.0
            for t in comp.traces:
                if t.group != g:
                    continue
                x, y = np.asarray(t.x), np.asarray(t.values(), dtype=float)
                ax.plot(x * 1e3, y, color=cols[g], lw=1.5, label=labs[g])
                m = (x <= tmax) & np.isfinite(y)
                top = max(top, float(np.max(np.abs(y[m]))) if m.any() else 0.0)
            ax.set_xlim(0, tmax * 1e3)
            if top > 0:
                ax.set_ylim(-1.15 * top, 1.15 * top)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9)
            self._tx_axes_style(ax, "Time t (ms)", f"Voltage across R_IF = {st.mixer.if_impedance_ohm:g} Ω (V)")
            what = {"total": "TOTAL mixer output (difference + sum, the complete unfiltered product)", "difference": "DIFFERENCE component (slow, at |f_b|: the only part handed to the IF block)",
                    "sum": "SUM component (near f_TX + f_echo ≈ 2·f_TX: excluded from the IF block)"}[g] + f" · first {tmax * 1e3:.0f} ms"
        n = self._tgt_head(f"PREVIEW on a separate configuration, NOT your experiment (IF filter bypassed, mixer output 'total', sampling {st.record.oversample}× denser so that the sum term is resolved): {what}",
                           "preview · sum excluded from the IF block")
        self._tx_footer("preview configuration (separate from the shared experiment) · computed by fmcwsim · scaled educational scene")
        return self._tx_png_bytes(top=(0.68 if sig == "Component spectra" else 0.76) - 0.03 * (n - 2), bottom=0.17, left=0.08)

    # ---- I/Q views (10B.1)
    def _mix_imp_text(self) -> str:
        mx = self.state.mixer
        if not (mx.iq_gain_error or mx.iq_phase_error_rad or mx.iq_dc_offset_i_v or mx.iq_dc_offset_q_v or mx.leakage_enabled):
            return "configured I/Q imperfections: none (ideal quadrature, no offsets, no leakage)"
        parts = [f"gain error {mx.iq_gain_error:+.3g}", f"phase error {math.degrees(mx.iq_phase_error_rad):+.2f}° ({mx.iq_phase_error_rad:+.3g} rad)",
                 f"DC offsets I {mx.iq_dc_offset_i_v:+.3g} V, Q {mx.iq_dc_offset_q_v:+.3g} V"]
        if mx.leakage_enabled:
            parts.append("leakage ON (ASSUMED)")
        return "configured I/Q imperfections (educational values): " + " · ".join(parts)

    def _mix_ideal_run(self) -> dict:
        """The 'ideal I/Q' reference of the trajectory: the SAME scene on a separate private runner with every modelled I/Q imperfection (gain error, phase error, DC offsets, leakage, feedthrough)
        set to zero / off. Never the shared experiment. Returns {'pd', 'reason'}."""
        mx = self.state.mixer
        edits = [("mixer.iq_gain_error", 0.0), ("mixer.iq_phase_error_rad", 0.0), ("mixer.iq_dc_offset_i_v", 0.0), ("mixer.iq_dc_offset_q_v", 0.0)]
        if mx.leakage_enabled:
            edits.append(("mixer.leakage_enabled", False))
        if mx.feedthrough_enabled:
            edits.append(("mixer.feedthrough_enabled", False))
        try:
            base = L.set_fields(self.state, edits)
        except L.LabRefusal as e:
            return {"pd": None, "reason": str(e)}
        if base == self.state:
            return {"pd": None, "reason": "no imperfection is configured: the trajectory is already the ideal one (set a gain or phase error, a DC offset or leakage in Advanced settings)"}
        c = self._mix_ideal
        if c is not None and c[0] == base:
            return c[1]
        if self._mix_runner is None:
            self._mix_runner = C.ChainRunner()
        try:
            run = self._mix_runner.run(base, "B6", with_truth=False)
            b = run.blocks.get("B6")
            if b is None or b.status != "EVALUATED":
                res = {"pd": None, "reason": "; ".join(r.text for r in b.reasons) if b is not None and b.reasons else "the ideal reference is not evaluated"}
            else:
                pdi = B.plot_data("s6.iq_plane", base, run, {"show_signal_only": False})
                res = {"pd": pdi if pdi.status == "EVALUATED" else None, "reason": "" if pdi.status == "EVALUATED" else "; ".join(r.text for r in pdi.reasons)}
        except Exception as e:
            res = {"pd": None, "reason": f"{type(e).__name__}: {e}"}
        self._mix_ideal = (base, res)
        return res

    def _mix_iq_limit(self, v, sig, why) -> bytes:
        return self._tx_wrapped_message(MIX_PLACEHOLDER_LIMIT + "this view needs the I/Q architecture: a real mixer has one real channel (I only) and no Q.\n"
                                        "Select 'I/Q' in the Architecture control to see it.\n" + (f"Engine verdict: {why}" if why else ""))

    def _mix_iq_png(self, v) -> bytes:
        fig, mx = self._fig, self.state.mixer
        sig = self._msig()
        real = mx.architecture != "iq"
        if v == "I/Q signals":
            pid = "s6.iq_overlay" if sig in ("Magnitude |z|", "Phase arg z") else "s6.iq_traces"
            pd = self._mix_pd(pid, {"show_signal_only": True} if pid == "s6.iq_traces" else {})
            if isinstance(pd, Exception):
                return self._tx_wrapped_message(f"The engine could not evaluate this view: {type(pd).__name__}")
            if pd.status != "EVALUATED":
                return self._tx_wrapped_message(MIX_PLACEHOLDER_LIMIT + f"the engine provides no data for this display ({pd.status}):\n" + textwrap.fill("; ".join(r.text for r in pd.reasons), 110))
            if real and sig != "I":
                dv = pd.derived.get("magnitude_phase") or pd.derived.get("q_channel")
                return self._mix_iq_limit(v, sig, str(dv.value) if dv is not None else "")
            ax = fig.add_subplot(111)
            win = dict(pd.default_window).get(0)
            top = 0.0
            if pid == "s6.iq_traces":
                lett = {"I and Q overlaid": ("I", "Q"), "I": ("I",), "Q": ("Q",)}[sig]
                for t in pd.panels[0].traces:
                    letter = t.name[0]
                    if letter not in lett:
                        continue
                    col = IN_C if letter == "I" else "#7a4fd6"
                    sigonly, leak = "signal only" in t.name, "leakage" in t.name
                    x, y = np.asarray(t.x), np.asarray(t.values(), dtype=float)
                    ax.plot(x * 1e3, y, color=col, ls=":" if sigonly else ("--" if leak else "-"), lw=1.3 if (sigonly or leak) else 1.8, alpha=0.9,
                            label=t.name.replace("I (real channel)", "I = real channel").replace("I, signal only", "I (noise-free)").replace("Q, signal only", "Q (noise-free)"))
                    if win:
                        m = (x >= win[0]) & (x <= win[1]) & np.isfinite(y)
                        top = max(top, float(np.max(np.abs(y[m]))) if m.any() else 0.0)
                ylab = {"I and Q overlaid": "I and Q branch voltage (V)", "I": "I branch voltage (V)", "Q": "Q branch voltage (V)"}[sig]
            elif sig == "Magnitude |z|":
                t = pd.panels[0].traces[0]
                x, y = np.asarray(t.x), np.asarray(t.values(), dtype=float)
                ax.plot(x * 1e3, y, color=OUT_C, lw=1.8, label="|z| = |I + jQ|")
                ylab = "Magnitude |z| (V)"
                if win:
                    m = (x >= win[0]) & (x <= win[1]) & np.isfinite(y)
                    top = float(np.max(np.abs(y[m]))) if m.any() else 0.0
                rr = pd.derived.get("magnitude_ripple_ratio")
                if rr is not None:
                    ax.plot([], [], " ", label=f"ripple (max − min)/(max + min) = {rr.value:.3g} (0 for an ideal single target)")
            else:
                t = pd.panels[1].traces[0]
                x, y = np.asarray(t.x), np.asarray(t.values(), dtype=float)
                ax.plot(x * 1e3, y, ".", color="#7a4fd6", ms=2.5, label="arg z, wrapped to (−π, π]")
                ax.set_ylim(-3.6, 3.6)
                ylab = "Phase arg z (rad)"
            if win:
                ax.set_xlim(win[0] * 1e3, win[1] * 1e3)
            if top > 0 and pid == "s6.iq_traces":
                ax.set_ylim(-1.15 * top, 1.15 * top)
            elif top > 0 and sig == "Magnitude |z|":
                ax.set_ylim(0, 1.2 * top)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
            self._tx_axes_style(ax, "Time t (ms)", ylab)
            n = self._tgt_head((f"{'I/Q' if not real else 'real channel = I'} output of the mixer before IF filtering · first {(win[1] - win[0]) * 1e3:.1f} ms of the record (engine default window) · gaps = masked instants · " if win else "")
                               + self._mix_imp_text() + (" · the sign of the beat: Q peaks after I for f_b > 0" if not real else ""),
                               "difference channel only → IF block")
            self._tx_footer()
            return self._tx_png_bytes(top=0.80 - 0.03 * (n - 2), bottom=0.14, left=0.08)
        # ---- I/Q trajectory
        pd = self._mix_pd("s6.iq_plane", {"show_signal_only": False})
        if isinstance(pd, Exception):
            return self._tx_wrapped_message(f"The engine could not evaluate this view: {type(pd).__name__}")
        if pd.status != "EVALUATED":
            return self._tx_wrapped_message(MIX_PLACEHOLDER_LIMIT + f"the engine provides no data for this display ({pd.status}):\n" + textwrap.fill("; ".join(r.text for r in pd.reasons), 110))
        if real:
            dv = pd.derived.get("q_channel")
            return self._mix_iq_limit(v, sig, str(dv.value) if dv is not None else "")
        gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.06)
        ax, tx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        win = dict(pd.default_window).get(0)
        sty = {"z": (OUT_C, "-", 1.5, "mixer output z = I + jQ"), "signal": (IN_C, ":", 1.4, "z, noise-free"), "start": ("#2b8a3e", "-", 1.8, "start (first valid sample)"),
               "offset": (THEORY_C, "-", 1.6, "configured DC offset (γ, κ)"), "leakage": ("#b7791f", "-", 1.6, "leakage term")}
        ideal = None
        if sig == "Compare with ideal I/Q":
            ideal = self._mix_ideal_run()
            if ideal["pd"] is not None:
                for t in ideal["pd"].panels[0].traces:
                    if t.group == "z":
                        zi, ti = np.asarray(t.y), np.asarray(t.x)
                        m = np.isfinite(zi) & ((ti >= win[0]) & (ti <= win[1]) if win else True)
                        ax.plot(zi.real[m], zi.imag[m], color="#6b7685", ls="--", lw=1.3, label="ideal I/Q (same scene, no imbalance / offsets / leakage; separate run)", zorder=2)
        for t in pd.panels[0].traces:
            col, ls, lw, lab = sty.get(t.group, (THEORY_C, "-", 1.2, t.name))
            z = np.asarray(t.y)
            if t.group in ("z", "signal"):
                tt = np.asarray(t.x)
                m = np.isfinite(z) & ((tt >= win[0]) & (tt <= win[1]) if win else True)
            else:
                m = np.isfinite(z)
            ax.plot(z.real[m], z.imag[m], color=col, ls=ls, lw=lw, label=lab, zorder=3 if t.group == "z" else 4)
        ax.axhline(0, color="#c9d1db", lw=0.8)
        ax.axvline(0, color="#c9d1db", lw=0.8)
        ax.set_aspect("equal", adjustable="datalim")                      # EQUAL physical axis scales: a circle stays a circle, an ellipse is a real imbalance
        self._tx_axes_style(ax, "I (V)", "Q (V)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
        tx.axis("off")
        lines = ["Imperfections of the I/Q mixer (engine model)", "",
                 f"gain error        {mx.iq_gain_error:+.3g}", f"phase error       {math.degrees(mx.iq_phase_error_rad):+.2f}°  ({mx.iq_phase_error_rad:+.3g} rad)",
                 f"DC offset I       {mx.iq_dc_offset_i_v:+.3g} V", f"DC offset Q       {mx.iq_dc_offset_q_v:+.3g} V",
                 "leakage           " + ("ON (ASSUMED educational values)" if mx.leakage_enabled else "off"), ""]
        rot, rad = pd.derived.get("rotation_sense_plotted"), pd.derived.get("radius_max_v")
        if rot is not None:
            lines.append(f"rotation sense (plotted): {rot.value}")
        if rad is not None:
            lines.append(f"largest radius: {rad.value:.3g} V")
        lines += ["", "Effect on the curve:", "  gain / phase error  →  ellipse", "  DC offset, leakage  →  shifted centre"]
        ci = pd.derived.get("centre_identifiable")
        if ci is not None:
            lines += ["", textwrap.fill("Engine: " + str(ci.value), 52)]
        if sig == "Compare with ideal I/Q":
            lines += ["", textwrap.fill(("Dashed grey: the ideal trajectory of the same scene (separate run)." if ideal["pd"] is not None else "No ideal reference: " + ideal["reason"]), 52)]
        tx.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=9.5, color="#273241", family="monospace", transform=tx.transAxes)
        n = self._tgt_head("Q against I of the difference-channel output before IF filtering, EQUAL axis scales" + (f" · first {(win[1] - win[0]) * 1e3:.1f} ms (about 5 beat cycles of the plot window)" if win else "")
                           + " · counter-clockwise for f_b > 0 · several targets add several rotations", "I/Q: keeps the sign of the beat")
        self._tx_footer()
        return self._tx_png_bytes(top=0.80 - 0.03 * (n - 2), bottom=0.10, left=0.06, right=0.99)


# ============================================================================================== UI Increment 8: ADC (B8)
# Engine facade of scope 8: fmcwsim.lab_compute_c (plot_data s8_sampling / s8_quantized / s8_spectra / s8_error / s8_transfer, derived_quantities('S8'), controls('S8'),
# adc_examples / apply_adc_example) on the B8 result of the shared lab_chain.ChainRunner. The ADC input is the analog IF output of B7 (B8 'analog_v'; masked sweep-restart instants
# are an explicit 0 V placeholder). The sampling frequency is NOT an ADC field: it is the shared record time base record.fs_hz (an edit recomputes the chain from B3); bits, V_ref
# and the other adc.* fields move B8 only. The 10-bit 5 V / 1.1 V comparison runs on separate private configurations (apply_adc_example), never on the shared experiment.
# Nothing is computed here except display arithmetic of engine arrays (dB scaling, code histogram, unit conversions, axis windows).
ADC_VIEWS = ("Analog vs sampled", "Input vs digitized spectrum", "Quantization error", "Code utilization")
ADC_DEFAULT_VIEW = ADC_VIEWS[0]
ADC_DISPLAYS = ("Active experiment", "Example: 10-bit, 5 V vs 1.1 V")
ADC_BLOCK_NAME = {"B1": "Generator", "B2": "TX", "B3": "Propagation", "B4": "Targets", "B5": "RX", "B6": "Mixer", "B7": "IF"}
ADC_FS_CHOICES = (500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0)     # sampling frequencies offered (Hz); the engine accepts any positive value (record.fs_hz)
ADC_DENSE_REF_HZ = 8000.0          # rate of the analog (dense) grid of the accepted scene: a lower f_s keeps it through record.oversample, so the analog chain stays resolved
ADC_BITS_RANGE = (2, 16)
ADC_ADV = (   # (path, label, unit, kind, choices); a row is shown only while the engine registry marks the field active for the present state
    ("adc.input_range", "Input range", "", "choice", (("Bipolar: −V_ref … +V_ref", "bipolar"), ("Unipolar: 0 … V_ref", "unipolar"))),
    ("adc.offset_v", "DC offset at the converter input", "V", "float", None),
    ("adc.gain_error", "Relative gain error", "", "float", None),
    ("adc.analog_noise_sigma_v", "Analog noise rms at the quantizer input (0 = off)", "V", "optfloat", None),
    ("adc.jitter_sigma_s", "Sampling-instant jitter rms", "s", "float", None),
    ("adc.aperture_t_a_s", "Aperture time", "s", "float", None),
    ("adc.dither_amplitude_lsb", "Dither amplitude", "LSB", "float", None),
    ("adc.dither_subtractive", "Subtractive dither", "", "bool", None),
    ("adc.impairment_seed", "Seed of the random impairments", "", "int", (0, 2 ** 31 - 1)),
    ("adc.clock", "I and Q sampling clocks", "", "choice", (("Common", "common"), ("Independent", "independent"))),
    ("record.n_samples", "Number of samples N of the record", "", "int", (16, 1 << 25)),
    ("record.oversample", "Dense analog grid factor", "", "int", (1, 1024)),
    ("record.t0_s", "Time of the first sample t0", "s", "float", None),
)
ADC_EQ = {
    "Analog vs sampled": r"$$v_k = v_{IF}\!\left(t_0 + \tfrac{k}{f_s}\right),\qquad \hat v_k = \mathrm{code}_k\,\Delta,\qquad \Delta = \mathrm{LSB} = \frac{FS}{2^{N}}$$",
    "Input vs digitized spectrum": r"$$f_{alias} = \left|\,f - f_s\,\mathrm{round}\!\left(\tfrac{f}{f_s}\right)\right|,\qquad \Delta f = \frac{1}{T_{obs}} = \frac{f_s}{N_{samples}}$$",
    "Quantization error": r"$$e_k = \hat v_k - u_k,\qquad |e_k| \le \tfrac{\Delta}{2}\;\;(\text{unclipped}),\qquad \sigma_e^{2} \approx \frac{\Delta^{2}}{12}\;\;(\text{model})$$",
    "Code utilization": r"$$\text{utilization} = \frac{u_{max} - u_{min}}{FS},\qquad FS = 2V_{ref}\;(\text{bipolar})\;\text{or}\;V_{ref}\;(\text{unipolar}),\qquad N_{codes} = 2^{N}$$",
}
ADC_LIMIT = "LIMITATION — "
ADC_FOOT = (f'<div class="ws-foot">UI Increment 8 · {SCENARIO_NOTE} · the converter digitizes the analog IF output of the IF block · simulated converter settings, not the laboratory Arduino · '
            'the 0.5 s record is the Fast IF demonstration scene, not a general acquisition for slow physiological motion · LSB, clipping and error values are engine values, '
            'the quantization-noise power and SQNR models assume a uniform, unclipped error · results computed by fmcwsim</div>')


def _fmt_code(n) -> str:
    return f"{int(n):,}".replace(",", " ")


class _AdcMixin:
    """ADC (B8) scope of the unified workspace (mixed into LabWorkspace below)."""

    # ------------------------------------------------------------------ widgets
    def _show_adc(self):
        if self._adc is None:
            self._build_adc()
        self.adc_notice = None
        self._sync_adc()
        a = self._adc
        self._set_slots('<div class="ws-title"><h2>ADC</h2><span class="role">Samples the IF output at f<sub>s</sub> and rounds each sample to one of 2<sup>N</sup> voltage levels.</span></div>',
                        a["ctrls"], a["viewbar"], a["adv"], ADC_FOOT)

    def _build_adc(self):
        a = {}
        # 10E.1 mockup compliance: f_s is a numeric field with units (the former fixed-value selector offered 500 Hz - 16 kHz only); same engine edit (_adc_fs_apply)
        self._adc = a
        a["fs_field"] = _UnitField(self, _PF_FS, apply=self._adc_fs_apply, caption=self._adc_fs_caption)
        a["fs"], a["fs_unit"] = a["fs_field"].w_num, a["fs_field"].w_unit
        a["bits"] = _tag(W.IntSlider(value=12, min=ADC_BITS_RANGE[0], max=ADC_BITS_RANGE[1], step=1, readout=False, continuous_update=False, layout=W.Layout(width="190px")), "ws-adc-bits")
        a["bits_val"] = _tag(W.HTML(), "ws-adc-bits-value")
        a["vref"] = _tag(W.BoundedFloatText(value=2.0, min=0.05, max=1000.0, step=0.1, layout=W.Layout(width="90px")), "ws-adc-vref")
        a["vref_val"] = _tag(W.HTML(), "ws-adc-vref-value")
        a["ctrls"] = (a["fs_field"].box,
                      W.HTML('<span class="ws-lbl" title="Resolution N of the converter: 2^N codes">Resolution</span>'), a["bits"], a["bits_val"],
                      W.HTML('<span class="ws-lbl" title="Reference voltage: full scale is 2 V_ref (bipolar) or V_ref (unipolar)">Reference V<sub>ref</sub> (V)</span>'), a["vref"], a["vref_val"],
                      a["fs_field"].help_box, a["fs_field"].fb_box)
        a["view"] = _tag(W.ToggleButtons(options=list(ADC_VIEWS), value=self.adc_view, style={"button_width": "195px"}), "ws-adc-view")
        a["display"] = _tag(W.ToggleButtons(options=list(ADC_DISPLAYS), value=self.adc_display, style={"button_width": "215px"}), "ws-adc-display")
        a["display_box"] = W.HBox([W.HTML('<span class="ws-lbl" style="margin-left:14px">Display</span>'), a["display"]], layout=W.Layout(align_items="center"))
        a["viewbar"] = self._sub_build("ADC", W.VBox([W.HBox([W.HTML('<span class="ws-lbl">View</span>'), a["view"]], layout=W.Layout(align_items="center")), a["display_box"]]))
        a["adv_box"] = W.VBox()
        a["adv"] = _tag(W.Accordion(children=[a["adv_box"]], selected_index=None, layout=W.Layout(margin="6px 16px 0 16px")), "ws-adc-advanced")
        a["fields"] = {}
        a["bits"].observe(lambda c: self._adc_edit("adc.n_bits", int(c["new"])), "value")
        a["vref"].observe(lambda c: self._adc_edit("adc.v_ref_v", float(c["new"])), "value")
        a["view"].observe(self._on_adc_view, "value")
        a["display"].observe(self._on_adc_display, "value")

    def _make_adc_adv(self, path, label, unit, kind, choices):
        st, lay = {"description_width": "330px"}, W.Layout(width="780px")
        lab = f"{label} ({unit})" if unit else label
        if kind == "choice":
            w = W.Dropdown(options=list(choices), value=choices[0][1], description=lab, style=st, layout=lay)
            w.observe(lambda c: self._adc_edit(path, c["new"]), "value")
        elif kind == "bool":
            w = W.Checkbox(value=False, description=lab, indent=False, layout=W.Layout(width="560px"))
            w.observe(lambda c: self._adc_edit(path, bool(c["new"])), "value")
        elif kind == "int":
            w = W.BoundedIntText(value=choices[0], min=choices[0], max=choices[1], description=lab, style=st, layout=lay)
            w.observe(lambda c: self._adc_edit(path, int(c["new"])), "value")
        elif kind == "optfloat":
            w = W.FloatText(description=lab, style=st, layout=lay)
            w.observe(lambda c: self._adc_edit(path, None if float(c["new"]) == 0.0 else float(c["new"])), "value")
        else:
            w = W.FloatText(description=lab, style=st, layout=lay)
            w.observe(lambda c: self._adc_edit(path, float(c["new"])), "value")
        self._adc["fields"][path] = _tag(w, "ws-adc-adv-" + path.split(".")[1])
        return w

    def _adc_step_v(self) -> float:
        a = self.state.adc
        return float(_adc_engine.ADCConfig(a.n_bits, a.v_ref_v, a.input_range).step_v)          # engine adc.ADCConfig: 1 LSB = FS / 2^N

    def _sync_adc(self):
        """Widget values and the advanced rows in line with the shared state (active fields only, per the engine registry), without triggering edits."""
        a, st = self._adc, self.state
        ad, rec = st.adc, st.record
        a["fs_field"].sync()                 # 10E.1: the f_s field shows the applied record rate (any engine-valid value, in the selected unit)
        self._muted = True
        try:
            lo, hi = min(ADC_BITS_RANGE[0], ad.n_bits), max(ADC_BITS_RANGE[1], ad.n_bits)
            a["bits"].max = max(a["bits"].max, hi)
            a["bits"].min, a["bits"].max = lo, hi
            a["bits"].value = int(ad.n_bits)
            a["vref"].value = float(ad.v_ref_v)
            rows = []
            hidden = P.inactive_controls("S8", st)                  # the engine's contextual registry (a field that cannot change the result of THIS configuration is hidden)
            for p, label, unit, kind, choices in ADC_ADV:
                blk, name = p.split(".")
                if not getattr(st, blk).is_active(name) or p in hidden:
                    continue
                w = a["fields"].get(p) or self._make_adc_adv(p, label, unit, kind, choices)
                cur = self._get(p)
                if kind in ("float", "optfloat"):
                    cur = 0.0 if cur is None else float(cur)
                if w.value != cur:
                    w.value = cur
                rows.append(w)
            a["adv_box"].children = tuple(rows)
        finally:
            self._muted = False
        lsb = self._adc_step_v()
        a["bits_val"].value = f'<span class="ws-val">{ad.n_bits} bit</span>'
        a["vref_val"].value = f'<span class="ws-val" title="1 LSB = FS / 2^N (engine adc.ADCConfig)">LSB = {_fmt_vs(lsb)}</span>'
        a["adv"].set_title(0, f"Advanced settings · {len(rows)} parameters")

    # ------------------------------------------------------------------ state and engine
    def _adc_plain(self, path) -> str:
        """ONE plain sentence for an engine refusal of an ADC edit (the engine text goes into the collapsed technical detail)."""
        spec = next((c for c in P.controls("S8", self.state) if c.path == path), None)
        if spec is not None and spec.lo is not None and spec.hi is not None:
            unit = f" {spec.unit}" if spec.unit and spec.unit != "1" else ""
            return f"That value is outside the range the engine allows for this setting ({spec.lo:g} to {spec.hi:g}{unit}); the ADC is unchanged."
        return "That value is not allowed by the engine for this setting; the ADC is unchanged."

    def _adc_commit(self, new):
        self.adc_notice = None
        self.state = new
        self._sync_adc()
        if self.auto():
            self._compute()
        self._render()

    def _adc_edit(self, path, value):
        """A validated LabState edit (lab_core.set_field); a refusal keeps the previous state and shows one plain sentence."""
        if self._muted:
            return
        try:
            new = L.set_field(self.state, path, value)
        except L.LabRefusal as e:
            self.adc_notice = (self._adc_plain(path), str(e))
            self._sync_adc()                 # widgets back to the (unchanged) state
            self._render()
            return
        self._adc_commit(new)

    def _adc_fs_edit(self, f: float):
        """The sampling frequency is the shared record time base: f_s, the number of samples (the record duration is kept) and the dense-grid factor (the analog grid is kept at ~8 kHz)
        are written together in one validated set_fields."""
        if self._muted:
            return
        err = self._adc_fs_apply("record.fs_hz", f)        # 10E.1: one implementation for the field and this programmatic path
        if err is not None:
            self.adc_notice = ("That sampling frequency is not allowed by the engine; the ADC is unchanged.", str(err))
            self._sync_adc()
            self._render()

    def _on_adc_view(self, change):
        if self._muted:
            return
        self.adc_view = change["new"]
        self._render()          # never reruns the chain: plot_data reads the cached B8 run

    def _on_adc_display(self, change):
        if self._muted:
            return
        self.adc_display = change["new"]
        self._render()

    def _adc_b8(self):
        return self.adc_run.blocks.get("B8") if self.adc_run is not None else None

    def _adc_own_refusal(self) -> bool:
        b = self._adc_b8()
        bs = self.adc_run.validation.blocks.get("B8") if self.adc_run is not None else None
        return (b is not None and b.status == "REFUSED") or (bs is not None and bs.status == "REFUSED")

    def _adc_ok(self):
        b = self._adc_b8()
        return self.current() and b is not None and b.status == "EVALUATED" and not self._adc_own_refusal()

    def _adc_upstream(self):
        if self.adc_run is None:
            return None
        for b in ("B1", "B2", "B3", "B4", "B5", "B6", "B7"):
            blk = self.adc_run.blocks.get(b)
            if blk is not None and blk.status == "REFUSED":
                return b
        return None

    def _adc_reason(self) -> str:
        parts = []
        for b in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"):
            blk = self.adc_run.blocks.get(b) if self.adc_run is not None else None
            if blk is not None and blk.status in ("REFUSED", "NOT_EVALUATED"):
                parts.append(f"{b} {blk.status}: " + "; ".join(r.text for r in blk.reasons))
        bs = self.adc_run.validation.blocks.get("B8") if self.adc_run is not None else None
        if bs is not None and bs.status == "REFUSED":
            parts.append("validation B8 REFUSED: " + "; ".join(f"{f.id}: {f.summary}" for f in bs.findings if f.status == "REFUSED"))
        return " | ".join(parts)

    def _adc_action_sentence(self) -> str:
        up, why = self._adc_upstream(), self._adc_reason()
        if "R-JITTER-ARRAY" in why or ("t0_s" in why and "guard" in why):
            return ("Sampling jitter and aperture need a dense analog grid (dense grid factor 4 or more) and a first-sample time t0 after their guard samples: "
                    "adjust both in Advanced settings, or switch the jitter and aperture off.")
        if "masked_policy" in why:
            # Increment 10B.4: the engine's own remedy (its refusal text: "shift t0 off the segment boundaries"); the stepped-frequency record has masked instants at the dwell boundaries
            # and the declared policy for a non-chirp waveform is 'refuse' (never filled); the first-sample time t0 is the Advanced field below.
            return ("The engine refuses a record with masked (undefined) samples at the step boundaries of a stepped-frequency waveform instead of filling them: open Advanced settings and set "
                    "'Time of the first sample t0' off the dwell boundaries (for example half a sampling period, 1 / (2 f_s)); no sample is ever unmasked or invented.")
        if self._adc_own_refusal():
            return "The engine refuses this converter configuration: change the setting that was just edited, or press Reset (details below)."
        if up == "B7":
            return ("The ADC is NOT EVALUATED because the IF block is refused (its output bound exceeds the tolerance on this sampling grid): raise the sampling frequency or the dense "
                    "analog grid factor in Advanced settings, or press Reset.")
        if up == "B2":
            if "L-PATTERN-FARFIELD" in why:
                return ("The ADC is NOT EVALUATED because the TX block is refused: a target lies inside the far-field distance of the TX aperture. Increase its range, "
                        "or open the TX scope and choose pattern 'none'.")
            return "The ADC is NOT EVALUATED because the TX block is refused: open the TX scope and fix the antenna pattern (e.g. choose 'none'), or press Reset."
        if up is not None:
            nm = ADC_BLOCK_NAME[up]
            return f"The ADC is NOT EVALUATED because the {nm} block is refused: open the {nm} scope and change the setting that was just edited, or press Reset."
        return "The ADC could not be evaluated: change the setting that was just edited, or press Reset (details below)."

    # ------------------------------------------------------------------ engine data (cached per render)
    def _adc_p(self, b8=None) -> str:
        """Array / derived-name prefix of the shown converter channel: the I channel of an I/Q receiver (the Q converter is identical), '' for the real receiver."""
        b8 = b8 if b8 is not None else self._adc_b8()
        if b8 is not None and "analog_i_v" in b8.arrays:
            return "q_" if self._sub("ADC", "channel") == "Q" else "i_"          # Increment 10B.3: the I or the Q converter (engine option s8_channel)
        return ""

    def _adc_sub_iq(self) -> bool:
        b8 = self._adc_b8()
        return b8 is not None and "analog_i_v" in b8.arrays

    def _adc_pd(self, pid, opts=None, state=None, run=None):
        """lab_compute_c.plot_data of a scope-8 plot (on the shared state / run unless a private example state / run is given); an engine failure is returned, never hidden."""
        st = self.state if state is None else state
        rn = self.adc_run if run is None else run
        o = dict(opts or {})
        pre = self._adc_p(rn.blocks.get("B8") if rn is not None else None)
        if pre:
            o["s8_channel"] = "Q" if pre == "q_" else "I"
        key = (pid, tuple(sorted(o.items())), id(rn))
        c = self._adc_cache
        if key not in c:
            try:
                c[key] = P.plot_data(pid, st, rn, o, explicit=True)
            except Exception as e:
                c[key] = e
        return c[key]

    def _adc_derived(self, state=None, run=None):
        st = self.state if state is None else state
        rn = self.adc_run if run is None else run
        key = ("derived", id(rn))
        c = self._adc_cache
        if key not in c:
            try:
                c[key] = P.derived_quantities("S8", st, rn) if (rn is not None and (state is not None or self._adc_ok())) else {}
            except Exception:
                c[key] = {}
        return c[key]

    def _adc_d(self, name, state=None, run=None):
        """An engine derived row of scope 8 (shown channel first), or None when it is absent / not evaluated."""
        d = self._adc_derived(state, run)
        rn = self.adc_run if run is None else run
        p = self._adc_p(rn.blocks.get("B8") if rn is not None else None)
        x = d.get(p + name) or d.get(name)
        return x if x is not None and x.status in ("EVALUATED", "MODEL", "DERIVED_CONDITIONAL") and x.value is not None else None

    def _adc_arr(self, name, run=None):
        rn = self.adc_run if run is None else run
        b8 = rn.blocks["B8"]
        p = self._adc_p(b8)
        return np.asarray(b8.arrays[p + name if p + name in b8.arrays else name])      # shared arrays (t_nominal_s, masked_indices ...) carry no channel prefix

    def _adc_examples(self) -> list:
        """The two engine examples (10 bit; 5 V and 1.1 V; unipolar, DC bias V_ref / 2) on the present experiment, each on its own private state and runner: never the shared experiment."""
        key = L.block_hash(self.state, "B8")
        c = self._adc_exc
        if c is not None and c[0] == key:
            return c[1]
        if self._adc_runner is None:
            self._adc_runner = C.ChainRunner()
        out = []
        for name in P.ADC_EXAMPLES:
            try:
                st = P.apply_adc_example(self.state, name)
                run = self._adc_runner.run(st, "B8", explicit=True, with_truth=False)
                b = run.blocks.get("B8")
                if b is None or b.status != "EVALUATED":
                    out.append({"name": name, "state": st, "run": None, "reason": "; ".join(r.text for r in b.reasons) if b is not None and b.reasons else "B8 not evaluated"})
                else:
                    out.append({"name": name, "state": st, "run": run, "reason": ""})
            except Exception as e:
                out.append({"name": name, "state": None, "run": None, "reason": f"{type(e).__name__}: {e}"})
        self._adc_exc = (key, out)
        return out

    # ------------------------------------------------------------------ rendering
    def _adc_validity(self):
        """(dot, text, tooltip): the worst engine verdict over B1 ... B8 (an upstream conditional keeps the whole chain conditional)."""
        b = self._adc_b8()
        if b is None:
            return "off", "ADC validity: not computed", ""
        if b.status == "REFUSED" or self._adc_own_refusal():
            return "bad", "ADC refused by the model", "configuration refused by the engine model (see Technical detail)"
        if b.status == "NOT_EVALUATED":
            nm = ADC_BLOCK_NAME.get(self._adc_upstream(), "upstream block")
            return "bad", f"ADC not evaluated ({nm} refused)", f"the {nm} block is refused by the engine model"
        names = {"B1": "Generator", "B2": "TX", "B3": "Propagation", "B4": "Targets", "B5": "Receiver", "B6": "Mixer", "B7": "IF", "B8": "ADC"}
        sts, tips, alias = [], [], False
        for k in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"):
            bs = self.adc_run.validation.blocks.get(k)
            if bs is None:
                continue
            fs = [f for f in bs.findings if not f.informational and f.id != "R-IF-BOUND-TOLERANCE"]
            if fs:
                sts.append(min([f.status for f in fs if f.status in self._ORDER] or ["SUPPORTED"], key=self._ORDER.index))      # the block's own findings (the run-time IF bound is decided by the run)
                tips += [f"{names[k]}: {f.summary}" for f in fs]
                alias = alias or any(f.id == "N-ADC-ALIAS" for f in fs)
        st = min([s for s in sts if s in self._ORDER] or ["SUPPORTED"], key=self._ORDER.index)
        dot = {"REFUSED": "bad", "NOT_EVALUATED": "stale", "SUPPORTED": ""}.get(st, "cond")
        word = {"SUPPORTED": "supported", "DERIVED_CONDITIONAL": "conditional", "MODEL": "model-level", "NOT_EVALUATED": "not evaluated"}.get(st, "model-level")
        if alias:               # engine N-ADC-ALIAS: aliasing is WARNED (beat above f_s/2); what is NOT_EVALUATED is the anti-alias attenuation of the IF chain
            word = "aliasing warned (anti-alias effect not evaluated)"
        return dot, f"ADC validity: {word}", "; ".join(tips)

    def _adc_alias_info(self):
        """(fb_max, alias, f_s/2) of the engine's nominal fastest beat when it exceeds the Nyquist frequency, else None."""
        fb, al, ny, ok = self._adc_d("nominal_beat_max_hz"), self._adc_d("alias_of_fb_max_hz"), self._adc_d("nyquist_hz"), self._adc_d("nyquist_ok")
        if fb is None or al is None or ny is None or ok is None or ok.value:
            return None
        return float(fb.value), float(al.value), float(ny.value)

    def _render_adc(self):
        self._adc_cache = {}
        self._sub_sync("ADC")
        vd, vtext, vtip = self._adc_validity()
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            f'<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity" title="{html.escape(vtip)}"><span class="ws-dot {vd}"></span>{vtext}</span></div>')
        b = self._adc_b8()
        bad = self.current() and b is not None and (b.status in ("REFUSED", "NOT_EVALUATED") or self._adc_own_refusal())
        if bad:
            lab = "REFUSED by the model" if (b.status == "REFUSED" or self._adc_own_refusal()) else "NOT EVALUATED — upstream refused"
            self.w_status.value = f'<span class="ws-chip"><span class="ws-dot bad"></span>{lab}</span>'
            self.w_run.layout.display = "none"
        elif self.current():
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed</span>'
            self.w_run.layout.display = None
        det = '<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">{}</div></details>'
        parts = []
        if self.adc_notice:
            sentence, detail = self.adc_notice
            parts.append(f'<div class="ws-msg lab-tag-ws-adc-notice" style="padding:2px 16px">ⓘ {html.escape(sentence)}{det.format(html.escape(detail)) if detail else ""}</div>')
        if bad:
            parts.append('<div class="ws-msg lab-tag-ws-adc-refusal" style="padding:2px 16px">ⓘ ' + html.escape(self._adc_action_sentence()) + det.format(html.escape(self._adc_reason())) + "</div>")
        else:
            al = self._adc_alias_info() if self._adc_ok() else None
            if al is not None:
                parts.append(f'<div class="ws-msg lab-tag-ws-adc-alias" style="padding:2px 16px">ⓘ Aliasing: the fastest nominal beat ({_fmt_hz(al[0])}) is above f<sub>s</sub>/2 = {_fmt_hz(al[2])}, '
                             f'so it is not recorded at its physical frequency: it appears at {_fmt_hz(al[1])} in the samples.</div>')
            if self._adc_ok() and self._adc_d("unipolar_bias_warning") is not None:
                parts.append('<div class="ws-msg lab-tag-ws-adc-bias" style="padding:2px 16px">ⓘ A zero-mean beat enters a unipolar converter with no DC offset: its negative half is clipped at code 0 — '
                             'set a DC offset of about V<sub>ref</sub>/2 in Advanced settings.</div>')
            parts.append('<div class="ws-msg lab-tag-ws-adc-handoff" style="padding:2px 16px">ⓘ ADC input: the analog IF output. The sampling frequency is the shared record rate, so changing it recomputes '
                         'the whole chain; resolution and reference voltage change the converter only.' +
                         det.format("The B8 array 'analog_v' is the B7 'output_v' (the filtered IF output, or the mixer output when the IF filter is bypassed) with the masked sweep-restart instants "
                                    "replaced by an explicit 0 V placeholder (masked_policy 'placeholder_zero'). record.fs_hz is the authoritative sampling rate of the nominal grid; "
                                    "record.oversample is the factor of the dense analog grid.") + "</div>")
        self.w_msg.value = "".join(parts)
        self._adc["display_box"].layout.display = None if (self.adc_view == "Code utilization" and self._adc_ok()) else "none"
        sentence = self._adc_interp()
        self.w_interp.value = f'<span class="ws-interp">ⓘ {sentence}</span>' if sentence else ""
        self.w_eq.value = ADC_EQ[self.adc_view]
        self._adc_metrics()
        self.w_plot.value = self._mp_plot("ADC")

    def _adc_example_on(self) -> bool:
        return self.adc_view == "Code utilization" and self.adc_display == ADC_DISPLAYS[1] and self._adc_ok()

    def _adc_interp(self) -> str:
        if not self._adc_ok():
            return ""
        v = self.adc_view
        fs, ts, ny, lsb = self._adc_d("sampling_rate_hz"), self._adc_d("sample_period_s"), self._adc_d("nyquist_hz"), self._adc_d("lsb_v")
        nb, cc = self._adc_d("n_bits"), self._adc_d("code_count")
        if v == "Analog vs sampled":
            return (f"The analog IF output (curve, volts) is read at the sampling instants (dots, one every T<sub>s</sub> = {_fmt_s(ts.value) if ts else '1/f_s'}) and each sample is rounded to the nearest of "
                    f"{_fmt_code(cc.value) if cc else '2^N'} voltage levels {_fmt_vs(lsb.value) if lsb else 'LSB'} apart (steps); the integer code (bottom) is the label of that level, "
                    "so volts and codes are different quantities linked by level = code × LSB.")
        if v == "Input vs digitized spectrum":
            res, al = self._adc_pd("s8_spectra"), self._adc_alias_info()
            r = None if isinstance(res, Exception) or res.status != "EVALUATED" else res.derived.get("resolution_hz")
            head = (f"Components below f<sub>s</sub>/2 = {_fmt_hz(ny.value) if ny else 'f_s/2'} keep their frequency; the quantized record differs from the ideal samples only by the "
                    f"quantization noise floor")
            tail = (f"; spectral resolution is 1/T<sub>obs</sub> = {_fmt_hz(r.value)} (Hann window), and not every peak is a target")
            if al is not None:
                return (head + f", while the fastest beat ({_fmt_hz(al[0])}) exceeds f<sub>s</sub>/2 and is folded to the alias at {_fmt_hz(al[1])} — an alias, not the target's physical frequency" + tail + ".")
            return head + tail + "."
        if v == "Quantization error":
            return (f"Each sample is rounded to the nearest level, so the quantization error stays within ±LSB/2 = {_fmt_vs(0.5 * lsb.value) if lsb else '±LSB/2'} while the input is inside the converter range; "
                    "one more bit halves the LSB, a smaller V<sub>ref</sub> also shrinks it but narrows the range, and clipped samples leave that bound.")
        if self._adc_example_on():
            return ("Simulated settings for comparison, not the laboratory Arduino: the same IF output is digitized with 10 bits at V<sub>ref</sub> = 5 V and at 1.1 V (unipolar, bias V<sub>ref</sub>/2). "
                    "The 1.1 V converter has the finer LSB but a smaller range, so it clips a signal that exceeds it; using more of the code range does not by itself improve the physical SNR.")
        return ("The histogram shows which of the available codes the digitized signal visits; a signal that spans little of the range wastes codes, a signal beyond the range is clipped at the end codes. "
                "Using more codes is not by itself a better physical SNR: that also depends on the noise of the signal and the converter.")

    def _adc_metrics(self):
        box = '<div class="ws-metric" title="{ti}"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        if not self._adc_ok():
            why = "not evaluated" if self.current() else "press Run"
            self.w_m1.value = box.format(n="Sampling frequency", v="—", t=why, ti="")
            self.w_m2.value = box.format(n="LSB", v="—", t=why, ti="")
            return
        v = self.adc_view
        fs, ts, ny, lsb, nb = (self._adc_d(k) for k in ("sampling_rate_hz", "sample_period_s", "nyquist_hz", "lsb_v", "n_bits"))
        lsb_box = box.format(n="LSB (1 step)", v=_fmt_vs(lsb.value) if lsb else "—", t=f"{nb.value} bit · FS / 2^N · engine value" if nb else "engine value",
                             ti="1 LSB = full scale / 2^N (engine value lsb_v)")
        if self._adc_example_on():
            ex = self._adc_examples()
            for w, e, nm in ((self.w_m1, ex[0], "5 V"), (self.w_m2, ex[1], "1.1 V")):
                lb = self._adc_d("lsb_v", e["state"], e["run"]) if e["run"] is not None else None
                ns = self._adc_d("n_saturated", e["state"], e["run"]) if e["run"] is not None else None
                w.value = box.format(n=f"LSB, 10 bit at {nm} (example)", v=_fmt_vs(lb.value) if lb else "—", t=(f"{_fmt_code(ns.value)} clipped samples" if ns else "not evaluated"),
                                     ti="Engine value lsb_v of the separate example configuration; clipped = samples beyond the converter range")
            return
        if v == "Analog vs sampled":
            self.w_m1.value = box.format(n="Sampling frequency f_s", v=_fmt_hz(fs.value) if fs else "—", t=f"T_s = {_fmt_s(ts.value)} · engine value" if ts else "engine value",
                                         ti="Sampling rate of the record (engine value sampling_rate_hz)")
            self.w_m2.value = lsb_box
        elif v == "Input vs digitized spectrum":
            rs = self._adc_pd("s8_spectra")
            r = None if isinstance(rs, Exception) or rs.status != "EVALUATED" else rs.derived.get("resolution_hz")
            self.w_m1.value = box.format(n="Nyquist frequency f_s/2", v=_fmt_hz(ny.value) if ny else "—", t=f"resolution 1/T_obs = {_fmt_hz(r.value)}" if r else "engine value",
                                         ti="Highest frequency the samples can represent without folding (engine value nyquist_hz); the spectral resolution is 1/T_obs")
            fb, al = self._adc_d("nominal_beat_max_hz"), self._adc_d("alias_of_fb_max_hz")
            self.w_m2.value = box.format(n="Fastest nominal beat after sampling", v=_fmt_hz(al.value) if al else "—",
                                         t=(f"physical beat {_fmt_hz(fb.value)}" + (" · ALIAS" if self._adc_alias_info() else " · not folded")) if fb else "not available",
                                         ti="Where the nominal largest beat lands after the sampler (engine value alias_of_fb_max_hz, a MODEL); equal to the beat while it is below f_s/2")
        elif v == "Quantization error":
            er, mo = self._adc_d("error_rms_v"), self._adc_d("quantization_noise_rms_v")
            sq, en, ns = self._adc_d("sqnr_measured_db"), self._adc_d("enob_from_measured_sqnr"), self._adc_d("n_saturated")
            self.w_m1.value = box.format(n="SQNR · ENOB (measured)", v=f"{sq.value:.1f} dB" if sq else "—",
                                         t=(f"ENOB {en.value:.2f} bit · MODEL" if en else "ENOB not evaluated by the engine") + (f" · {_fmt_code(ns.value)} clipped" if ns else ""),
                                         ti="Engine values sqnr_measured_db (signal power over the measured error power) and enob_from_measured_sqnr = (SQNR − 1.76) / 6.02; clipped samples are counted in the error")
            self.w_m2.value = box.format(n="Quantization error rms", v=_fmt_vs(er.value) if er else "—",
                                         t=(f"model Δ/√12 = {_fmt_vs(mo.value)}" if mo else "measured on the record") + f" · LSB = {_fmt_vs(lsb.value)}" if lsb else "measured on the record",
                                         ti="rms of level − quantizer input over the record (engine value error_rms_v); the model value assumes a uniform unclipped error")
        else:
            ut, ns = self._adc_d("range_utilization"), self._adc_d("n_saturated")
            codes = self._adc_valid_codes()
            cc = self._adc_d("code_count")
            self.w_m1.value = box.format(n="Range used / clipped samples", v=f"{100 * ut.value:.0f} %" if ut else "—", t=f"{_fmt_code(ns.value)} clipped" if ns else "not available",
                                         ti="(max − min of the quantizer input) / full scale (engine value range_utilization); above 100 % the signal is clipped")
            self.w_m2.value = box.format(n="Distinct codes visited", v=f"{_fmt_code(np.unique(codes).size)} of {_fmt_code(cc.value)}" if cc and codes.size else "—",
                                         t=f"codes {int(codes.min())} … {int(codes.max())}" if codes.size else "", ti="Count of the distinct integer codes in the engine codes array (masked placeholder instants excluded)")

    def _adc_valid_codes(self, run=None) -> np.ndarray:
        """The integer codes of the record without the masked sweep-restart instants (their 0 V placeholder is not part of the signal)."""
        rn = self.adc_run if run is None else run
        b8 = rn.blocks["B8"]
        codes = self._adc_arr("codes", rn)
        keep = np.ones(codes.shape, dtype=bool)
        keep[np.asarray(b8.arrays["masked_indices"], dtype=int)] = False
        return codes[keep]

    # ---- figure
    def _adc_png(self) -> bytes:
        fig = self._fig
        fig.clf()
        if not self.current():
            return self._tx_wrapped_message("Settings changed — press Run to compute the ADC.")
        b = self._adc_b8()
        if b is not None and (b.status != "EVALUATED" or self._adc_own_refusal()):
            own = b.status == "REFUSED" or self._adc_own_refusal()
            up = ADC_BLOCK_NAME.get(self._adc_upstream(), "")
            return self._tx_wrapped_message(("REFUSED by the model" if own else f"NOT EVALUATED — the {up} block is refused upstream") +
                                            " — no result is shown for this configuration.\nThe engine verdict and an actionable hint are below the plot.")
        v = self.adc_view
        if v == "Analog vs sampled":
            return self._adc_time_png()
        if v == "Input vs digitized spectrum":
            return self._adc_spec_png()
        if v == "Quantization error":
            return self._adc_err_png()
        return self._adc_example_png() if self._adc_example_on() else self._adc_codes_png()

    def _adc_bad(self, *pds):
        """A message PNG when a plot the view needs is not EVALUATED (the engine's own reason; never a fabricated curve), else None."""
        for pd in pds:
            if isinstance(pd, Exception):
                return self._tx_wrapped_message(f"The engine could not evaluate this view: {type(pd).__name__}")
            if pd.status != "EVALUATED":
                return self._tx_wrapped_message(ADC_LIMIT + f"the engine provides no data for this display ({pd.status}):\n" + textwrap.fill("; ".join(r.text for r in pd.reasons), 110))
        return None

    @staticmethod
    def _adc_series(pd, prefix):
        return next((s for s in pd.series if s.name.startswith(prefix)), None)

    def _adc_win(self, pd):
        h = pd.x_range_hint
        return (float(h[0]), float(h[1])) if h else (float(pd.series[0].x[0]), float(pd.series[0].x[-1]))

    def _adc_time_png(self) -> bytes:
        ps, pq = self._adc_pd("s8_sampling"), self._adc_pd("s8_quantized")
        bad = self._adc_bad(ps, pq)
        if bad is not None:
            return bad
        fig = self._fig
        lsb = float(self._adc_d("lsb_v").value)
        x0, x1 = self._adc_win(ps)
        an, sm = self._adc_series(ps, "analog"), self._adc_series(ps, "ideal sample")
        lv, cd = self._adc_series(pq, "quantized level"), self._adc_series(pq, "code")
        gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1.0])
        ax1, ax2, axz = fig.add_subplot(gs[0, 0]), None, fig.add_subplot(gs[:, 1])
        ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
        ts = float(self._adc_d("sample_period_s").value)
        ma = (an.x >= x0) & (an.x <= x1)
        ms = (sm.x >= x0) & (sm.x <= x1)
        ax1.plot(an.x[ma] * 1e3, np.real(an.y[ma]), color=IN_C, lw=1.2, alpha=0.8, label="analog IF output (dense grid)" if self.state.record.oversample > 1 else "analog IF output")
        ax1.plot(sm.x[ms] * 1e3, np.real(sm.y[ms]), "o", color=IN_C, ms=4.5, label="samples")
        ax1.step(lv.x[ms] * 1e3, lv.y[ms], where="mid", color=OUT_C, lw=1.8, label="quantized level")
        for r in ps.regions:
            if r.x1 >= x0 and r.x0 <= x1:
                ax1.axvspan((r.x0 - 0.5 * ts) * 1e3, (r.x1 + 0.5 * ts) * 1e3, color="#e8ebf0", zorder=0)
        sig = np.concatenate([np.real(an.y[ma]), np.real(lv.y[ms])])
        smin, smax = float(np.min(sig)), float(np.max(sig))
        lo_lim, hi_lim = (float(u) for u in self._adc_d("no_overload_range_v").value)
        span = max(smax - smin, 1e-12)
        if hi_lim - lo_lim <= 6.0 * span:
            ax1.axhline(hi_lim, color=THEORY_C, ls="--", lw=1.1, label="range limits")
            ax1.axhline(lo_lim, color=THEORY_C, ls="--", lw=1.1)
            ax1.set_ylim(min(lo_lim, smin) - 0.08 * span, max(hi_lim, smax) + 0.08 * span)
        else:
            ax1.set_ylim(smin - 0.12 * span, smax + 0.12 * span)
            ax1.text(0.995, 0.03, f"converter range limits {lo_lim:+.3g} … {hi_lim:+.3g} V are outside this view", transform=ax1.transAxes, ha="right", fontsize=8.5, color=THEORY_C)
        self._tx_axes_style(ax1, "", "Voltage (V)")
        ax1.tick_params(labelbottom=False)
        ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=8.8)
        ax2.step(cd.x[ms] * 1e3, cd.y[ms], where="mid", color=OUT_C, lw=1.6)
        ax2.plot(cd.x[ms] * 1e3, cd.y[ms], "o", color=OUT_C, ms=3.2)
        self._tx_axes_style(ax2, "Time t (ms)", "Integer code")
        sec = ax2.secondary_yaxis("right", functions=(lambda c: c * lsb, lambda u: u / lsb))
        sec.set_ylabel("= code × LSB (V)", fontsize=9.5, color="#4a5565")
        sec.tick_params(colors="#6b7685", labelsize=9)
        ax1.set_xlim(x0 * 1e3, x1 * 1e3)
        # one sample magnified: the quantizer input against its level, in the neighbourhood of the neighbouring levels (display arithmetic on the engine arrays)
        t_n, vin, lvl = self._adc_arr("t_nominal_s"), self._adc_arr("v_input_v"), self._adc_arr("level_v")
        sat = self._adc_arr("saturated").astype(bool)
        mi = np.asarray(self._adc_b8().arrays["masked_indices"], dtype=int)
        ok = np.where((t_n >= x0) & (t_n <= x1) & ~sat)[0]
        ok = np.array([i for i in ok if i not in set(mi.tolist())], dtype=int)
        k = int(ok[min(5, ok.size - 1)]) if ok.size else int(np.searchsorted(t_n, x0))
        axz.axhline(lvl[k], color=OUT_C, lw=2.0, label="quantized level (code × LSB)")
        for j in (-1, 1):
            axz.axhline(lvl[k] + j * lsb, color="#c9d1db", lw=1.0)
        for j in (-0.5, 0.5):
            axz.axhline(lvl[k] + j * lsb, color=THEORY_C, ls=":", lw=1.0)
        axz.plot([0], [vin[k]], "o", color=IN_C, ms=7, label="sample at the quantizer input")
        axz.annotate("", xy=(0, lvl[k]), xytext=(0, vin[k]), arrowprops=dict(arrowstyle="<->", color="#c92a2a", lw=1.4))
        axz.text(0.1, lvl[k] + 0.6 * lsb, f"e = {(lvl[k] - vin[k]) * 1e3:+.3f} mV = {(lvl[k] - vin[k]) / lsb:+.2f} LSB", color="#c92a2a", fontsize=8.5, va="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        axz.set_ylim(lvl[k] - 1.8 * lsb, lvl[k] + 1.8 * lsb)
        axz.set_xlim(-0.5, 0.9)
        axz.set_xticks([])
        axz.set_title(f"one sample magnified (k = {k}, t = {t_n[k] * 1e3:.3f} ms)", fontsize=9.5, color="#4a5565", loc="left")
        axz.text(0.5, 0.02, "grey: neighbouring levels\ndotted: ± LSB/2", transform=axz.transAxes, ha="center", fontsize=8, color=THEORY_C)
        self._tx_axes_style(axz, "", "Voltage (V)")
        axz.legend(loc="upper left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5)
        nb = self._adc_d("n_bits")
        n_in = int(np.count_nonzero(ms))
        n = self._tgt_head(f"Sampled every T_s = {_fmt_s(ts)} (f_s = {_fmt_hz(float(self._adc_d('sampling_rate_hz').value))}) and rounded to one of 2^{nb.value} levels · top: volts · bottom: integer codes "
                           f"(dimensionless; right axis = code × LSB, the engine mapping) · first {n_in} samples · grey: masked instants (0 V placeholder)", "volts and codes on separate axes")
        self._tx_footer()
        return self._tx_png_bytes(top=0.76 - 0.045 * (n - 2), bottom=0.12, left=0.07, right=0.97, hspace=0.12, wspace=0.42)

    def _adc_spec_png(self) -> bytes:
        pd = self._adc_pd("s8_spectra")
        bad = self._adc_bad(pd)
        if bad is not None:
            return bad
        fig = self._fig
        ax = fig.add_subplot(111)
        sp = [s for s in pd.series if s.panel == 0]
        peak = max(float(np.max(np.real(s.y))) for s in sp)
        floor = -140.0
        look = (("analog", "analog IF output (dense grid, before sampling)", "#9aa4b1", 1.0, 0.9), ("ideal samples", "input to the quantizer (ideal samples)", IN_C, 1.4, 0.9),
                ("quantized levels", "digitized (quantized levels)", OUT_C, 1.4, 0.9))
        xmax = 0.0
        for pref, lab, col, lw, al in look:
            s = self._adc_series(pd, pref)
            if s is None:
                continue
            y = 20.0 * np.log10(np.maximum(np.real(s.y), 1e-15))
            ax.plot(s.x / 1e3, np.maximum(y, floor), color=col, lw=lw, alpha=al, label=lab)
            xmax = max(xmax, float(s.x[-1]))
        ny = float(self._adc_d("nyquist_hz").value)
        ax.axvline(ny / 1e3, color=MODEL_C, ls="--", lw=1.6, label=f"Nyquist f_s/2 = {_fmt_hz(ny)}")
        fb, al = self._adc_d("nominal_beat_max_hz"), self._adc_d("alias_of_fb_max_hz")
        info = self._adc_alias_info()
        if fb is not None:
            ax.axvline(fb.value / 1e3, color=THEORY_C, ls=":", lw=1.4, label=f"fastest nominal beat (theory) {_fmt_hz(fb.value)}")
        if info is not None:
            ax.axvline(info[1] / 1e3, color="#c92a2a", ls=":", lw=1.8, label=f"ALIAS of that beat in the samples: {_fmt_hz(info[1])}")
        ax.set_xlim(0, xmax / 1e3)
        ax.set_ylim(floor, 20.0 * math.log10(peak) + 8.0)
        self._tx_axes_style(ax, "Frequency f (kHz)", "Amplitude spectrum (dB re 1 V peak)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.8)
        res = pd.derived.get("resolution_hz")
        n = self._tgt_head(f"Same spectral convention for all curves (one-sided, Hann window, resolution 1/T_obs = {_fmt_hz(res.value) if res else '—'}; zero padding does not improve it) · the sampled "
                           "record ends at f_s/2: anything above it is folded to an ALIAS · peaks are not all targets", "aliases are not physical frequencies" if info is not None else "")
        self._tx_footer()
        return self._tx_png_bytes(top=0.78 - 0.045 * (n - 2), bottom=0.12, left=0.07)

    def _adc_err_png(self) -> bytes:
        pe, ps = self._adc_pd("s8_error"), self._adc_pd("s8_spectra")
        bad = self._adc_bad(pe, ps)
        if bad is not None:
            return bad
        fig = self._fig
        lsb = float(self._adc_d("lsb_v").value)
        axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.25, 1.0]})
        x0, x1 = self._adc_win(pe)
        e = self._adc_series(pe, "quantization error")
        m = (e.x >= x0) & (e.x <= x1)
        el = np.real(e.y[m]) / lsb
        axes[0].vlines(e.x[m] * 1e3, 0, el, color=OUT_C, lw=1.3)
        axes[0].plot(e.x[m] * 1e3, el, "o", color=OUT_C, ms=3.5, label="quantization error e = level − quantizer input")
        axes[0].axhline(0.5, color=THEORY_C, ls="--", lw=1.1, label="± LSB/2 (no-overload bound)")
        axes[0].axhline(-0.5, color=THEORY_C, ls="--", lw=1.1)
        ns = self._adc_d("n_saturated")
        emax = self._adc_d("error_max_abs_v")
        sat = self._adc_arr("saturated").astype(bool)                         # the engine's clip flags (one per sample); a flagged sample leaves the ±LSB/2 bound
        if sat.shape == e.x.shape and sat.any():
            sm = sat & m
            xs = e.x[sm] * 1e3
            ys = np.clip(np.real(e.y[sm]) / lsb, -0.7, 0.7)                  # drawn at the axis edge when its error is beyond the axis
            axes[0].plot(xs, ys, "X", color="#c92a2a", ms=8, mec="white", mew=0.6, zorder=6, ls="none",
                         label=f"saturated (clipped) sample: {int(np.count_nonzero(sm))} in this window of {int(np.count_nonzero(sat))}")
        elif ns is not None and not ns.value:
            axes[0].text(0.5, 0.06, "no saturated samples (engine clip count 0)", transform=axes[0].transAxes, ha="center", fontsize=8.8, color=THEORY_C)
        if ns is not None and ns.value and emax is not None:
            axes[0].set_ylim(-0.75, 0.75)
            axes[0].text(0.5, 0.84, f"{_fmt_code(ns.value)} clipped samples leave ±LSB/2 (largest |e| = {emax.value / lsb:.3g} LSB)", transform=axes[0].transAxes,
                         ha="center", fontsize=8.5, color="#c92a2a", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=7)
        else:
            axes[0].set_ylim(-0.75, 0.75)
        self._tx_axes_style(axes[0], "Time t (ms)", "Error (LSB)")
        sec = axes[0].secondary_yaxis("right", functions=(lambda c: c * lsb, lambda u: u / lsb))
        sec.set_ylabel("Error (V)", fontsize=9.5, color="#4a5565")
        sec.tick_params(colors="#6b7685", labelsize=9)
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.8, ncol=1)
        axes[0].set_xlim(x0 * 1e3, x1 * 1e3)
        psd = self._adc_series(ps, "quantization error PSD")
        axes[1].plot(psd.x / 1e3, 10.0 * np.log10(np.maximum(np.real(psd.y), 1e-40)), color=OUT_C, lw=1.0, alpha=0.9, label="measured error PSD (periodogram)")
        fl = next((h for h in ps.hlines if h.name.startswith("MODEL floor")), None)
        if fl is not None:
            axes[1].axhline(10.0 * math.log10(fl.y), color=MODEL_C, ls="--", lw=1.6, label="MODEL floor Δ²/(6 f_s) (uniform, white error)")
        self._tx_axes_style(axes[1], "Frequency f (kHz)", "Error PSD (dB re 1 V²/Hz)")
        axes[1].set_xlim(0, float(psd.x[-1]) / 1e3)
        axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.8, ncol=1)
        nb, vr = self._adc_d("n_bits"), self._adc_d("v_ref_v")
        n = self._tgt_head(f"Left: error per sample in LSB (right axis: volts), first {int(np.count_nonzero(m))} samples · LSB = {_fmt_vs(lsb)} for {nb.value} bit at V_ref = {vr.value:g} V · "
                           "right: error spectrum against the flat MODEL floor", "measured error vs MODEL")
        self._tx_footer()
        return self._tx_png_bytes(top=0.74 - 0.045 * (n - 2), bottom=0.15, left=0.07, right=0.95, wspace=0.42)

    def _adc_codes_png(self) -> bytes:
        pd = self._adc_pd("s8_transfer")
        bad = self._adc_bad(pd)
        if bad is not None:
            return bad
        fig = self._fig
        d = self._adc_d
        cmin, cmax, cc = int(d("code_min").value), int(d("code_max").value), int(d("code_count").value)
        codes = self._adc_valid_codes()
        axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.2, 1.0]})
        nbin = int(min(256, cc))
        h, edges = np.histogram(codes, bins=nbin, range=(cmin - 0.5, cmax + 0.5))
        axes[0].bar(0.5 * (edges[:-1] + edges[1:]), h, width=np.diff(edges), color=OUT_C, alpha=0.9)
        lo, hi = int(codes.min()), int(codes.max())
        axes[0].axvspan(cmin - 0.5, lo - 0.5, color="#eef0f4", zorder=0)
        axes[0].axvspan(hi + 0.5, cmax + 0.5, color="#eef0f4", zorder=0)
        axes[0].set_xlim(cmin - 0.5, cmax + 0.5)
        ns = d("n_saturated")
        self._tx_axes_style(axes[0], f"Integer code (available {cmin} … {cmax})", "Samples per bin")
        axes[0].set_title(f"code span {lo} … {hi} ({100.0 * (hi - lo + 1) / cc:.0f} % of the range) · clipped samples: {_fmt_code(ns.value) if ns else '—'}",
                          fontsize=9.5, color="#4a5565", loc="left")
        if ns is not None and ns.value:
            axes[0].text(0.5, 0.9, "clipping: samples sit on the end codes", transform=axes[0].transAxes, ha="center", fontsize=9, color="#c92a2a")
        # the converter transfer curve of the engine with the span of the quantizer input
        q = self._adc_series(pd, "quantized level")
        idl = self._adc_series(pd, "ideal line")
        axes[1].plot(idl.x, np.real(idl.y), color="#c9d1db", lw=1.2, label="ideal line (output = input)")
        axes[1].step(q.x, np.real(q.y), where="mid", color=MODEL_C, lw=1.6, label="quantized level (converter transfer)")
        umin, umax = d("quantizer_input_min_v"), d("quantizer_input_max_v")
        if umin is not None and umax is not None:
            axes[1].axvspan(umin.value, umax.value, color=IN_C, alpha=0.14, label=f"span of the quantizer input ({_fmt_vs(umin.value)} … {_fmt_vs(umax.value)})")
        lo_l, hi_l = (float(u) for u in d("no_overload_range_v").value)
        axes[1].axvline(lo_l, color=THEORY_C, ls="--", lw=1.1, label="converter range limits")
        axes[1].axvline(hi_l, color=THEORY_C, ls="--", lw=1.1)
        self._tx_axes_style(axes[1], "Input voltage (V)", "Output level (V)")
        axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5, ncol=1)
        ut = d("range_utilization")
        n = self._tgt_head(f"Left: how often each integer code occurs ({int(self._adc_arr('masked_indices').size)} masked instants not counted; grey = codes never visited) · "
                           f"right: converter transfer curve and the span of the input signal · range used {100 * ut.value:.0f} % of the full scale {_fmt_vs(float(d('full_scale_v').value))}" if ut else
                           "code utilization", "codes are not volts")
        self._tx_footer()
        return self._tx_png_bytes(top=0.70 - 0.045 * (n - 2), bottom=0.15, left=0.07, wspace=0.28)

    def _adc_example_png(self) -> bytes:
        ex = self._adc_examples()
        if any(e["run"] is None for e in ex):
            why = "; ".join(e["reason"] for e in ex if e["run"] is None)
            return self._tx_wrapped_message(ADC_LIMIT + "the engine could not evaluate the 10-bit example configurations here:\n" + textwrap.fill(why, 110))
        fig = self._fig
        axes = fig.subplots(1, 2)
        ymax = 0
        data = []
        for e in ex:
            codes = self._adc_valid_codes(e["run"])
            d = lambda k, e=e: self._adc_d(k, e["state"], e["run"])
            data.append((e, codes, d))
        for ax, (e, codes, d) in zip(axes, data):
            cmin, cmax, cc = int(d("code_min").value), int(d("code_max").value), int(d("code_count").value)
            h, edges = np.histogram(codes, bins=int(min(256, cc)), range=(cmin - 0.5, cmax + 0.5))
            ymax = max(ymax, h.max())
            ax.bar(0.5 * (edges[:-1] + edges[1:]), h, width=np.diff(edges), color=OUT_C if "5 V" in e["name"] else MODEL_C, alpha=0.9)
            lo, hi = int(codes.min()), int(codes.max())
            ax.set_xlim(cmin - 0.5, cmax + 0.5)
            ns, ut, lb = d("n_saturated"), d("range_utilization"), d("lsb_v")
            self._tx_axes_style(ax, f"Integer code ({cmin} … {cmax})", "Samples per bin (own scale)")
            vref = e["state"].adc.v_ref_v
            ax.set_title(f"V_ref = {vref:g} V · LSB = {_fmt_vs(lb.value)} · range used {100 * ut.value:.0f} % · clipped {_fmt_code(ns.value)}", fontsize=9.5, color="#4a5565", loc="left")
            ax.text(0.5, 0.88, f"codes visited {lo} … {hi}", transform=ax.transAxes, ha="center", fontsize=9, color="#4a5565")
            if ns.value:
                ax.text(0.5, 0.80, "clipping at the end codes", transform=ax.transAxes, ha="center", fontsize=9, color="#c92a2a")
        lbs = [d("lsb_v").value for _e, _c, d in data]
        clip = [d("n_saturated").value for _e, _c, d in data]
        n = self._tgt_head("EXAMPLE on separate configurations, NOT your experiment and not the laboratory Arduino: the same IF output digitized by a simulated 10-bit unipolar converter with the "
                           f"DC bias V_ref / 2 at V_ref = 5 V (left) and 1.1 V (right) · the 1.1 V reference has a {lbs[0] / lbs[1]:.2g}× finer LSB but a smaller range" +
                           (" and clips this signal" if clip[1] and not clip[0] else "") + " · a wider code range used does not by itself mean a better physical SNR", "example · simulated settings")
        self._tx_footer("example configurations (separate from the shared experiment) · computed by fmcwsim · scaled educational scene")
        return self._tx_png_bytes(top=0.72 - 0.045 * (n - 2), bottom=0.15, left=0.07, wspace=0.24)


# ============================================================================================== UI Increment 9: DSP (B9)
# Engine facade of scope 9: fmcwsim.lab_compute_c (plot_data s9_range_profile / s9_doppler / s9_displacement / s9_motion_spectrum / s9_rd_map, derived_quantities('S9'),
# controls('S9') / inactive_controls('S9'), offered_plots) on the B9 result of the shared lab_chain.ChainRunner. B9 is cost class 'auto'. The engine computes ONE estimator route per
# run (dsp.route): a view that needs another route is shown as an explicit NOT APPLICABLE placeholder carrying the engine's own reason, never as a result of another route.
# Nothing is computed here except display arithmetic of engine arrays (dB scaling, local-maximum picking of the engine profile, axis windows, the R <-> f_b display mapping from two
# engine values, configured target ranges read from the state as labelled simulated truth).
DSP_VIEWS = {"Radar data matrix": "s9_matrix", "Range profile": "s9_range_profile", "Doppler spectrum": "s9_doppler", "Range-Doppler map": "s9_rd_map",
             "Range-time map": "s9_range_time", "Estimated position": "s9_position", "Displacement": "s9_displacement", "Spectrogram": "s9_spectrogram",
             "Motion spectrum": "s9_motion_spectrum"}
DSP_DEFAULT_VIEW = "Range profile"
DSP_ROUTES = (("Displacement (slow-time phase)", "fmcw_displacement"), ("Range-Doppler", "range_doppler"), ("Range-time", "range_time"), ("Spectrogram (STFT)", "stft_ridge"))
# Increment 10B.4: the CW and SFCW routes of the engine registry; the dropdown lists only those the engine defines for the present waveform (lab_compute_c.ROUTES_BY_WAVEFORM). iq_identifiability
# is deliberately not listed: the original specification names no such product (it stays an engine route reachable by no control).
DSP_ROUTES_ALL = DSP_ROUTES + (("CW displacement (I/Q phase)", "cw_displacement"), ("CW sidebands (oscillation fit)", "cw_sidebands"),
                               ("SFCW range profile (inverse DFT)", "sfcw_profile"), ("SFCW displacement (I/Q phase)", "sfcw_displacement"))
DSP_ROUTE_HIDDEN = ("iq_identifiability",)
# Display sub-options of a view (a display choice only: it never touches the state and never reruns the chain). First entry = the default unless DSP_DISPLAY_DEFAULT says otherwise.
DSP_DISPLAYS = {"Radar data matrix": ("Fast time vs slow time", "Digitized IF vs time", "IF spectrum"),
                "Range-Doppler map": ("Map", "CFAR threshold and detections"),
                "Range-time map": ("Intensity only", "With tracked peak (estimate)", "With simulated truth too"),
                "Displacement": ("Displacement and estimation error", "Unwrapped phase", "Wrapped phase")}
DSP_DISPLAY_DEFAULT = {"Range-time map": "With tracked peak (estimate)"}
DSP_DISPLAY_PID = {("Range-Doppler map", "CFAR threshold and detections"): "s9_cfar"}
DSP_RECORD_DISPLAYS = ("Digitized IF vs time", "IF spectrum")            # products read from the engine arrays of B9 (route independent), not from a scope-9 plot
DSP_STFT_SEGMENTS = (64, 128, 256, 512, 1024)
DSP_STFT_OVERLAPS = ((0.0, "0 %"), (0.25, "25 %"), (0.5, "50 %"), (0.75, "75 %"), (0.875, "87.5 %"))
DSP_STFT_DB = (40.0, 60.0, 80.0)
DSP_CFAR_PFA = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
DSP_CFAR_EDGE = (("Edge cells not evaluated", "not_evaluated"), ("Truncated training window", "truncate"))
DSP_CFAR_RTOL = (("Engine default (1e-3)", 0.0), ("0.1", 0.1), ("1.0 (large power range accepted)", 1.0))        # 0.0 = not passed: the engine's own default
DSP_CFAR_DEFAULTS = {"n_train": 8, "n_guard": 2, "pfa": 1e-4, "edge": "not_evaluated", "rtol": 0.0, "col": None}      # col: Doppler column of the range cut (None = the strongest cell)
DSP_DOPPLER_NFFT = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)     # engine view option s9_doppler_n_fft (Doppler spectrum only); below the chirp count M the engine REFUSES it
DSP_WINDOWS = (("Rectangular", "rectangular"), ("Hann", "hann"), ("Hamming", "hamming"), ("Blackman", "blackman"))
DSP_NFFT = (64, 128, 256, 512, 1024, 2048, 4096)
DSP_BLOCK_NAME = {"B1": "Generator", "B2": "TX", "B3": "Propagation", "B4": "Targets", "B5": "RX", "B6": "Mixer", "B7": "IF", "B8": "ADC"}
DSP_EST_C = "#2f9e44"
DSP_ADV = (   # (path, label, unit, kind, choices, display scale); a row is shown only while the engine registry marks the field active for the present state
    ("dsp.dc", "Static-component treatment", "", "choice", (("None (hypothesis: no static line)", "none"), ("Fit and remove", "fit")), 1.0),
    ("dsp.beat_sign", "Declared beat sign of a real record", "", "choice",
     (("Project convention −sign(S)", "project_convention"), ("None declared", "none"), ("Reversed (contrary hypothesis)", "reversed")), 1.0),
    ("dsp.declared_range_m", "Declared range of the followed bin", "m", "optfloat", None, 1.0),
    ("dsp.keep_start_s", "Kept window start inside each chirp", "ms", "float", None, 1e3),
    ("dsp.keep_stop_s", "Kept window stop inside each chirp", "ms", "float", None, 1e3),
    ("dsp.f_bracket_lo_hz", "Oscillation-fit bracket, lower end", "Hz", "optfloat", None, 1.0),
    ("dsp.f_bracket_hi_hz", "Oscillation-fit bracket, upper end", "Hz", "optfloat", None, 1.0),
    ("dsp.taper_correction", "Amplitude-taper correction (I/Q only)", "", "bool", None, 1.0),
    ("dsp.sfcw_settle_s", "SFCW: start of the settled window of each dwell (declared)", "ms", "optfloat", None, 1e3),         # Increment 10B.4: REQUIRED by the SFCW routes
    ("dsp.sfcw_max_range_m", "SFCW: largest range of interest (declared)", "m", "optfloat", None, 1.0),
)
DSP_EQ = {
    "Range profile": r"$$R = \frac{c\,f_b}{2S},\qquad \Delta R = \frac{c}{2S\,T_{keep}} = \frac{c}{2B_{eff}}\;(B_{eff} = S\,T_{keep} \le B),\qquad \Delta f = \frac{1}{T_{keep}}\;(\text{zero padding changes the grid only})$$",
    "Doppler spectrum": r"$$f_D = -\frac{2v}{\lambda},\qquad \Delta f_D = \frac{1}{M\,T_{rep}},\qquad v_{unamb} = \frac{\lambda}{4\,T_{rep}}$$",
    "Displacement": r"$$x(t_m) = -\frac{\lambda}{4\pi}\,\varphi(t_m),\qquad \varphi = \arg\!\big(\text{followed range bin, chirp } m\big)\;(\text{unwrapped})$$",
    "Motion spectrum": r"$$R(t) = R_{m} + x_r \sin(2\pi f_m t + \phi),\qquad \Delta f = \frac{1}{T_{obs}},\qquad \text{fit needs} \ge 3\text{ periods}$$",
    "Range-Doppler map": r"$$S(R, f_D) = \sum_{m}\sum_{n} w_n\, s[m,n]\; e^{-j2\pi (f_b\, n/f_s + f_D\, m\, T_{rep})}$$",
    "Radar data matrix": r"$$s[n,m] = x\big(t_0 + m\,T_{rep} + n/f_s\big),\qquad n = 0\ldots K-1\;(\text{fast time}),\quad m = 0\ldots M-1\;(\text{slow time})$$",
    "Range-time map": r"$$|X(R,t_m)| = \Big|\sum_{n} w_n\,s[n,m]\,e^{-j2\pi\,\frac{2SR}{c}\,\frac{n}{f_s}}\Big|,\qquad \hat R(t_m) = \arg\max_R |X(R,t_m)|\;(\text{one number per chirp})$$",
    "Estimated position": r"$$\hat R(t_m) = \frac{c\,\hat f_b(t_m)}{2\,|S|}\;(\text{peak of the range profile of chirp } m),\qquad e(t_m) = \hat R(t_m) - R_{sim}(t_m)$$",
    "Spectrogram": r"$$X(t_k,f) = \sum_{n=0}^{L-1} w_n\,x[kH+n]\,e^{-j2\pi f n/f_s},\qquad \Delta f = \frac{f_s}{L},\quad \Delta t = \frac{H}{f_s}\;(L:\text{segment},\,H:\text{hop})$$",
}
DSP_EQ_DISPLAY = {
    ("Radar data matrix", "Digitized IF vs time"): r"$$x[n] = Q\big[x_{IF}(n/f_s)\big],\qquad T_{obs} = \frac{N}{f_s},\qquad \text{kept samples: } t \in [m\,T_{rep}+t_a,\; m\,T_{rep}+t_b)$$",
    ("Radar data matrix", "IF spectrum"): r"$$X(f) = \sum_{n=0}^{N-1} w_n\,x[n]\,e^{-j2\pi f n/f_s},\qquad \Delta f = \frac{1}{T_{obs}},\qquad |f| \le \frac{f_s}{2}$$",
    ("Range-Doppler map", "CFAR threshold and detections"): r"$$T_{ij} = \alpha\,\frac{1}{N}\sum_{k\in\mathrm{train}} P_k,\quad \alpha = N\big(P_{fa}^{-1/N}-1\big),\qquad \text{detect if } P_{ij} > T_{ij}\;(P = |S|^2)$$",
    ("Displacement", "Unwrapped phase"): r"$$\varphi_w(t_m) = \arg\!\big(\text{followed range bin, chirp } m\big)\in(-\pi,\pi],\qquad \varphi = \mathrm{unwrap}(\varphi_w),\quad |\Delta\varphi| < \pi$$",
    ("Displacement", "Wrapped phase"): r"$$\varphi_w = \varphi \bmod 2\pi \in (-\pi,\pi],\qquad |\Delta x| < \frac{\lambda}{4}\ \text{per chirp for a safe unwrap}\quad(\Delta\varphi = 4\pi\,\Delta x/\lambda)$$",
}
DSP_LIMIT = "LIMITATION — "
DSP_FIG_H = 5.6
DSP_FOOT = (f'<div class="ws-foot">UI Increments 9 and 10B.2 · {SCENARIO_NOTE} · the 0.5 s record is the Fast IF demonstration scene (about 41 chirps, one period of the 2 Hz oscillation): '
            'it does not show recovery of slow physiological motion — a 0.2 Hz motion has a 5 s period and the engine asks for at least 3 observed periods · '
            'estimates (green) come from the digitized record, configured values (grey, dotted) are the simulated truth, shown only for comparison · '
            'results computed by fmcwsim</div>')


def _fmt_m(x: float) -> str:
    return f"{x * 1e3:.1f} mm" if abs(x) < 0.1 else f"{x:.2f} m"


class _DspMixin:
    """DSP (B9) scope of the unified workspace (mixed into LabWorkspace below)."""

    # ------------------------------------------------------------------ widgets
    def _show_dsp(self):
        if self._dsp is None:
            self._build_dsp()
        self.dsp_notice = None
        self._sync_dsp()
        a = self._dsp
        self._set_slots('<div class="ws-title"><h2>DSP</h2><span class="role">Turns the digitized beat signal into range, Doppler and motion estimates.</span></div>',
                        a["ctrls"], a["viewbar"], a["adv"], DSP_FOOT)

    def _build_dsp(self):
        a = {}
        a["nfft"] = _tag(W.Dropdown(options=[(str(n), n) for n in DSP_NFFT], value=1024, layout=W.Layout(width="200px")), "ws-dsp-nfft")
        a["window"] = _tag(W.ToggleButtons(options=list(DSP_WINDOWS), value="hann", style={"button_width": "92px"}), "ws-dsp-window")
        a["route"] = _tag(W.Dropdown(options=list(DSP_ROUTES), value="fmcw_displacement", layout=W.Layout(width="230px")), "ws-dsp-route")
        a["ctrls"] = (W.HTML('<span class="ws-lbl" title="Length of the FFT of each chirp. Zero padding (an FFT longer than the kept samples) interpolates the spectrum on a finer grid; '
                             'it never improves the resolution, which is 1/T of the kept window.">FFT size</span>'), a["nfft"],
                      W.HTML('<span class="ws-lbl" title="Spectral window: trades main-lobe width (resolution) against side-lobe leakage.">Window</span>'), a["window"],
                      W.HTML('<span class="ws-lbl" title="The engine computes one estimator route per run. Range-Doppler produces the range-Doppler map; '
                             'the displacement route produces the displacement and motion-spectrum views.">Processing route</span>'), a["route"])
        a["view"] = _tag(W.ToggleButtons(options=list(DSP_VIEWS), value=self.dsp_view, style={"button_width": "auto"}), "ws-dsp-view")
        lbl = lambda t, tip="": W.HTML(f'<span class="ws-lbl" title="{html.escape(tip)}">{t}</span>')
        # contextual rows of the view bar (shown per view through layout.display; the plot card's own children never change)
        a["display"] = _tag(W.ToggleButtons(options=["-"], style={"button_width": "215px"}), "ws-dsp-display")
        a["rep"] = _tag(W.ToggleButtons(options=[("Signal", "signal")], style={"button_width": "150px"}), "ws-dsp-rep")
        a["chirp"] = _tag(W.IntSlider(min=0, max=1, value=0, continuous_update=False, readout=True, layout=W.Layout(width="420px")), "ws-dsp-chirp")
        a["bin_auto"] = _tag(W.Checkbox(value=True, description="Route's own range bin", indent=False, layout=W.Layout(width="190px")), "ws-dsp-bin-auto")
        a["bin_m"] = _tag(W.BoundedFloatText(value=0.9, min=0.0, max=1000.0, step=0.05, layout=W.Layout(width="110px")), "ws-dsp-bin-range")
        a["seg"] = _tag(W.Dropdown(options=[(str(n), n) for n in DSP_STFT_SEGMENTS], value=256, layout=W.Layout(width="110px")), "ws-dsp-seg")
        a["overlap"] = _tag(W.Dropdown(options=[(l, f) for f, l in DSP_STFT_OVERLAPS], value=0.5, layout=W.Layout(width="110px")), "ws-dsp-overlap")
        a["stft_db"] = _tag(W.Dropdown(options=[(f"{d:g} dB", d) for d in DSP_STFT_DB], value=60.0, layout=W.Layout(width="100px")), "ws-dsp-stft-db")
        a["cf_train"] = _tag(W.BoundedIntText(value=DSP_CFAR_DEFAULTS["n_train"], min=1, max=2000, layout=W.Layout(width="90px")), "ws-dsp-cf-train")
        a["cf_guard"] = _tag(W.BoundedIntText(value=DSP_CFAR_DEFAULTS["n_guard"], min=1, max=2000, layout=W.Layout(width="90px")), "ws-dsp-cf-guard")
        a["cf_pfa"] = _tag(W.Dropdown(options=[(f"{p:g}", p) for p in DSP_CFAR_PFA], value=DSP_CFAR_DEFAULTS["pfa"], layout=W.Layout(width="100px")), "ws-dsp-cf-pfa")
        a["cf_edge"] = _tag(W.Dropdown(options=list(DSP_CFAR_EDGE), value="not_evaluated", layout=W.Layout(width="210px")), "ws-dsp-cf-edge")
        a["cf_rtol"] = _tag(W.Dropdown(options=list(DSP_CFAR_RTOL), value=0.0, layout=W.Layout(width="250px")), "ws-dsp-cf-rtol")
        a["dfft"] = _tag(W.Dropdown(options=[("Follow the FFT size above", 0)], value=0, layout=W.Layout(width="290px")), "ws-dsp-dfft")
        a["dfft_info"] = W.HTML("")
        a["cf_col_auto"] = _tag(W.Checkbox(value=True, description="Strongest cell", indent=False, layout=W.Layout(width="140px")), "ws-dsp-cf-col-auto")
        a["cf_col"] = _tag(W.BoundedIntText(value=0, min=0, max=1 << 20, layout=W.Layout(width="100px")), "ws-dsp-cf-col")
        a["cf_run"] = _tag(W.Button(description="Run CFAR ▸", button_style="primary", layout=W.Layout(width="120px")), "ws-dsp-cf-run")
        a["rows"] = {
            "display": W.HBox([lbl("Display", "Another product of the same view; a display choice only, the chain is never rerun."), a["display"]], layout=W.Layout(align_items="center")),
            "rep": W.HBox([lbl("Quantity", "Representation of the digitized samples: signed levels / in-phase / quadrature or magnitude (display arithmetic of the engine array)."), a["rep"]],
                          layout=W.Layout(align_items="center")),
            "chirp": W.HBox([lbl("Chirp", "Selected chirp (slow-time index) of the single-chirp range profile; the mean over all chirps is always drawn too. A display choice: nothing is recomputed upstream."),
                             a["chirp"]], layout=W.Layout(align_items="center")),
            "bin": W.HBox([lbl("Followed range", "Range bin whose slow-time samples give the Doppler spectrum (nearest bin of the range profile)."), a["bin_auto"], a["bin_m"],
                           W.HTML('<span class="ws-lbl">m</span>'),
                           lbl("Doppler FFT size", "Length of the slow-time FFT of this spectrum (engine view option s9_doppler_n_fft). Zero padding (longer than the M chirps) only interpolates the grid: "
                               "the Doppler cell 1/(M T_rep) is unchanged. Fewer points than M would truncate the slow-time record and the engine refuses it. A display choice: nothing upstream moves."),
                           a["dfft"], a["dfft_info"]], layout=W.Layout(align_items="center", flex_flow="row wrap")),
            "stft": W.HBox([lbl("Segment", "Samples per STFT segment (the DSP setting dsp.stft_segment_length): frequency cell = f_s / segment."), a["seg"],
                            lbl("Overlap", "Overlap of consecutive segments: hop = segment x (1 - overlap). Overlap changes the time grid, not the frequency cell."), a["overlap"],
                            lbl("Colour range", "Display floor below the strongest cell (display only)."), a["stft_db"]], layout=W.Layout(align_items="center")),
            "cfar": W.HBox([lbl("Training", "Training cells per side of the cell under test (engine option s9_cfar_n_train)."), a["cf_train"],
                            lbl("Guard", "Guard cells per side: they must cover the zero-padded main lobe of the window or the target hides itself."), a["cf_guard"],
                            lbl("P<sub>fa</sub>", "Design false-alarm probability; the engine states that it is NOT evaluated on this windowed, zero-padded map."), a["cf_pfa"],
                            a["cf_edge"], lbl("Sum tolerance", "Raise only KNOWINGLY: the engine refuses a large power dynamic range by name."), a["cf_rtol"],
                            W.HBox([lbl("Cut at Doppler column", "Doppler column of the range cut (engine option s9_cfar_doppler_index; default: the strongest cell). The engine recomputes the CFAR for a new column, "
                                        "so after changing it press Run CFAR again."), a["cf_col_auto"], a["cf_col"]], layout=W.Layout(align_items="center")), a["cf_run"]],
                           layout=W.Layout(align_items="center", flex_flow="row wrap"))}
        for r in a["rows"].values():
            r.layout.display = "none"
        # 10E.2: the grouped category navigator replaces the flat view row on screen; the former selector stays the (hidden) view state, so the view path is unchanged
        self._dsp = a
        nav = self._dsp_nav_build()
        a["view_row"] = W.HBox([W.HTML('<span class="ws-lbl">View</span>'), a["view"]], layout=W.Layout(align_items="center", display="none"))
        a["viewbar"] = W.VBox([nav, a["trail"], a["card"], a["view_row"], *a["rows"].values(), self._mp_build("DSP"), a["prov"]])
        a["adv_box"] = W.VBox()
        a["adv"] = _tag(W.Accordion(children=[a["adv_box"]], selected_index=None, layout=W.Layout(margin="6px 16px 0 16px")), "ws-dsp-advanced")
        a["fields"] = {}
        self._dsp = a
        a["nfft"].observe(lambda c: self._dsp_edit("dsp.n_fft", int(c["new"])), "value")
        a["window"].observe(lambda c: self._dsp_edit("dsp.window", c["new"]), "value")
        a["route"].observe(lambda c: self._dsp_set_route(c["new"]), "value")
        a["view"].observe(self._on_dsp_view, "value")
        a["display"].observe(self._on_dsp_display, "value")
        a["rep"].observe(lambda c: self._dsp_set_view_opt("rep", c["new"]), "value")
        a["chirp"].observe(lambda c: self._dsp_set_view_opt("chirp", int(c["new"])), "value")
        a["bin_auto"].observe(lambda c: self._dsp_set_view_opt("bin_auto", bool(c["new"])), "value")
        a["bin_m"].observe(lambda c: self._dsp_set_view_opt("bin_m", float(c["new"])), "value")
        a["seg"].observe(lambda c: self._dsp_stft_edit(seg=int(c["new"])), "value")
        a["overlap"].observe(lambda c: self._dsp_stft_edit(overlap=float(c["new"])), "value")
        a["stft_db"].observe(lambda c: self._dsp_set_view_opt("stft_db", float(c["new"])), "value")
        for k in ("cf_train", "cf_guard", "cf_pfa", "cf_edge", "cf_rtol"):
            a[k].observe(lambda c, k=k: self._dsp_set_view_opt(k, c["new"]), "value")
        a["dfft"].observe(lambda c: self._dsp_set_view_opt("dfft", int(c["new"])), "value")
        a["cf_col_auto"].observe(lambda c: self._dsp_set_view_opt("cf_col_auto", bool(c["new"])), "value")
        a["cf_col"].observe(lambda c: self._dsp_set_view_opt("cf_col", int(c["new"])), "value")
        a["cf_run"].on_click(lambda _b: self._dsp_run_cfar())

    def _make_dsp_adv(self, path, label, unit, kind, choices, scale):
        st, lay = {"description_width": "330px"}, W.Layout(width="780px")
        lab = f"{label} ({unit})" if unit else label
        if kind == "choice":
            w = W.Dropdown(options=list(choices), value=choices[0][1], description=lab, style=st, layout=lay)
            w.observe(lambda c: self._dsp_edit(path, c["new"]), "value")
        elif kind == "bool":
            w = W.Checkbox(value=False, description=lab, indent=False, layout=W.Layout(width="560px"))
            w.observe(lambda c: self._dsp_edit(path, bool(c["new"])), "value")
        elif kind == "optfloat":
            w = W.FloatText(description=lab, style=st, layout=lay)
            w.observe(lambda c: self._dsp_edit(path, None if float(c["new"]) == 0.0 else float(c["new"]) / scale), "value")
        else:
            w = W.FloatText(description=lab, style=st, layout=lay)
            w.observe(lambda c: self._dsp_edit(path, float(c["new"]) / scale), "value")
        self._dsp["fields"][path] = _tag(w, "ws-dsp-adv-" + path.split(".")[1])
        return w

    def _dsp_k(self):
        """Samples of the kept window of one chirp (engine value samples_per_chirp; on the spectrogram route the STFT segment length, the length the FFT transforms there), or None
        before the first run."""
        if self.state.dsp.route == "stft_ridge":
            return None if self.state.dsp.stft_segment_length is None else int(self.state.dsp.stft_segment_length)
        d = self._dsp_derived()
        x = d.get("samples_per_chirp")
        return int(x.value) if x is not None and x.value is not None else None

    def _sync_dsp(self):
        """Widget values and the advanced rows in line with the shared state (active fields only, per the engine registry), without triggering edits."""
        a, st = self._dsp, self.state
        dp = st.dsp
        k = self._dsp_k()
        self._muted = True
        try:
            sizes = sorted(set(DSP_NFFT) | ({int(dp.n_fft)} if dp.n_fft is not None else set()))
            opts = [((f"{n} (zero-padded from {k})" if k and n > k else str(n)), n) for n in sizes]
            if list(a["nfft"].options) != opts:
                a["nfft"].options = opts
            if dp.n_fft is not None:
                a["nfft"].value = int(dp.n_fft)
            a["window"].value = dp.window
            routes = self._dsp_route_options()
            if list(a["route"].options) != routes:
                a["route"].options = routes
            a["route"].value = dp.route
            rows = []
            hidden = P.inactive_controls("S9", st)
            for p, label, unit, kind, choices, scale in DSP_ADV:
                _blk, name = p.split(".")
                if not dp.is_active(name) or p in hidden:
                    continue
                w = a["fields"].get(p) or self._make_dsp_adv(p, label, unit, kind, choices, scale)
                cur = getattr(dp, name)
                if kind in ("float", "optfloat"):
                    cur = 0.0 if cur is None else float(cur) * scale
                if w.value != cur:
                    w.value = cur
                rows.append(w)
            a["adv_box"].children = tuple(rows)
            self._sync_dsp_ctx()
        finally:
            self._muted = False
        a["adv"].set_title(0, f"Advanced settings · {len(rows)} parameters")

    # ------------------------------------------------------------------ contextual row of the view bar (display choices, selections, STFT / CFAR controls)
    def _dsp_display_now(self) -> str | None:
        opts = DSP_DISPLAYS.get(self.dsp_view)
        if opts is None:
            return None
        cur = self.dsp_display.get(self.dsp_view)
        return cur if cur in opts else DSP_DISPLAY_DEFAULT.get(self.dsp_view, opts[0])

    def _dsp_rep_options(self):
        return ((("In-phase I (V)", "I"), ("Quadrature Q (V)", "Q"), ("Magnitude |I + jQ| (V)", "mag")) if self._dsp_iq() else
                (("Signed level (V)", "signal"), ("Magnitude |x| (V)", "mag")))

    def _dsp_rep_now(self) -> str:
        keys = [k for _l, k in self._dsp_rep_options()]
        return self.dsp_rep if self.dsp_rep in keys else keys[0]

    def _dsp_n_chirps(self):
        x = self._dsp_d("n_chirps")
        return int(x.value) if x is not None else None

    def _dsp_stft_hop_frac(self) -> float | None:
        dp = self.state.dsp
        if dp.stft_segment_length is None or dp.stft_hop is None:
            return None
        return 1.0 - float(dp.stft_hop) / float(dp.stft_segment_length)

    def _sync_dsp_ctx(self):
        """Widgets of the contextual rows in line with the shared state and the display choices (called with self._muted set)."""
        a, st, v = self._dsp, self.state, self.dsp_view
        disp = self._dsp_display_now()
        if disp is not None:
            opts = list(DSP_DISPLAYS[v])
            if list(a["display"].options) != opts:
                a["display"].options = opts
            a["display"].value = disp
        rep_opts = list(self._dsp_rep_options())
        if list(a["rep"].options) != rep_opts:
            a["rep"].options = rep_opts
        a["rep"].value = self._dsp_rep_now()
        m = self._dsp_n_chirps()
        if m is not None and m >= 1:
            if self.dsp_chirp is not None and not 0 <= self.dsp_chirp < m:
                self.dsp_chirp = None
            a["chirp"].max = max(m - 1, 0)
            a["chirp"].value = m // 2 if self.dsp_chirp is None else self.dsp_chirp
        a["bin_auto"].value = self.dsp_bin_m is None
        a["bin_m"].disabled = self.dsp_bin_m is None
        if self.dsp_bin_m is not None:
            a["bin_m"].value = self.dsp_bin_m
        pdd = self._dsp_pd("s9_doppler") if ((v == "Doppler spectrum" or self.dsp_bin_m is None) and self._dsp_ok()) else None
        if self.dsp_bin_m is None:
            q = self._dsp_pv(pdd, "selected_bin_range_m") if pdd is not None else None
            if q is not None:
                a["bin_m"].value = float(q.value)
        # Doppler FFT size (engine view option s9_doppler_n_fft): zero padding is stated against the number of chirps M, the Doppler cell is the engine value
        dsizes = sorted(set(DSP_DOPPLER_NFFT) | ({int(self.dsp_dfft)} if self.dsp_dfft is not None else set()))
        dopts = [("Follow the FFT size above", 0)] + [((f"{n} (zero-padded from {m} chirps)" if m and n > m else (f"{n} (= {m} chirps, no padding)" if m and n == m else str(n))), n) for n in dsizes]
        if list(a["dfft"].options) != dopts:
            a["dfft"].options = dopts
        a["dfft"].value = 0 if self.dsp_dfft is None else int(self.dsp_dfft)
        res = self._dsp_pv(pdd, "doppler_resolution_hz") if pdd is not None else None
        grid = self._dsp_pv(pdd, "grid_spacing_hz") if pdd is not None else None
        nfft_eff = len(pdd.series[0].x) if (pdd is not None and not isinstance(pdd, Exception) and pdd.status == "EVALUATED" and pdd.series) else None
        a["dfft_info"].value = ("" if res is None else
                                f'<span class="ws-lbl lab-tag-ws-dsp-dfft-info">FFT {nfft_eff} · Doppler cell 1/(M·T<sub>rep</sub>) = {res.value:.2f} Hz with M = {m} chirps '
                                f'(engine value, not changed by zero padding)' + ("" if grid is None else f" · grid spacing {grid.value:.3g} Hz") + "</span>")
        dp = st.dsp
        n_rec = int(st.record.n_samples)
        segs = sorted({s for s in DSP_STFT_SEGMENTS if s <= n_rec} | ({int(dp.stft_segment_length)} if dp.stft_segment_length is not None else set()))
        sopts = [(str(s), s) for s in segs]
        if list(a["seg"].options) != sopts:
            a["seg"].options = sopts
        if dp.stft_segment_length is not None:
            a["seg"].value = int(dp.stft_segment_length)
        fr = self._dsp_stft_hop_frac()
        if fr is not None:
            ovs = [(l, f) for f, l in DSP_STFT_OVERLAPS]
            if not any(abs(f - fr) < 1e-9 for _l, f in ovs):
                ovs = sorted(ovs + [(f"{100 * fr:.1f} % (hop {dp.stft_hop})", fr)], key=lambda t: t[1])
            if list(a["overlap"].options) != ovs:
                a["overlap"].options = ovs
            a["overlap"].value = next(f for _l, f in ovs if abs(f - fr) < 1e-9)
        a["stft_db"].value = self.dsp_stft_db
        c = self.dsp_cfar
        for k, key in (("cf_train", "n_train"), ("cf_guard", "n_guard"), ("cf_pfa", "pfa"), ("cf_edge", "edge"), ("cf_rtol", "rtol")):
            if a[k].value != c[key]:
                a[k].value = c[key]
        a["cf_col_auto"].value = c["col"] is None
        a["cf_col"].disabled = c["col"] is None
        if disp == "CFAR threshold and detections" and self._dsp_ok() and self._dsp_cfar_supported():
            nd = self._dsp_pv(self._dsp_pd("s9_rd_map"), "n_fft_doppler")          # the Doppler columns of the engine map (zero-padded length)
            if nd is not None:
                a["cf_col"].max = max(int(nd.value) - 1, 0)
        if c["col"] is not None:
            a["cf_col"].value = int(c["col"])
        a["cf_run"].disabled = not (self._dsp_ok() and self._dsp_cfar_supported())
        rows = a["rows"]
        show = {"display": disp is not None, "rep": (v == "Radar data matrix" and disp in (DSP_DISPLAYS[v][0], DSP_RECORD_DISPLAYS[0])),
                "chirp": v == "Range profile", "bin": v == "Doppler spectrum", "stft": v == "Spectrogram", "cfar": disp == "CFAR threshold and detections"}
        for k, on in show.items():
            rows[k].layout.display = None if on else "none"

    def _dsp_reset_view_choices(self):
        """Display / selection choices of the DSP view bar (never part of the shared state)."""
        self.dsp_display = {}                 # view -> chosen Display option
        self.dsp_rep = "signal"               # quantity of the matrix / digitized-IF views: signal | I | Q | mag
        self.dsp_chirp = None                 # selected chirp of the range profile (None = the engine default, the middle one)
        self.dsp_bin_m = None                 # followed range of the Doppler spectrum (None = the route's own bin)
        self.dsp_stft_db = 60.0
        self.dsp_dfft = None                  # Doppler FFT size of the Doppler spectrum (engine view option s9_doppler_n_fft; None = follow dsp.n_fft)
        self.dsp_cfar = dict(DSP_CFAR_DEFAULTS)
        self._dsp_cfar_res = None             # (B9 run, CFAR options, PlotData) of the last Run CFAR

    def _dsp_cfar_supported(self) -> bool:
        return P.plot_availability("s9_cfar", self.state)[0]

    # ------------------------------------------------------------------ edits of the view bar (display choices never touch the state; STFT / route edits are validated state edits)
    def _on_dsp_display(self, change):
        if self._muted or change["new"] not in DSP_DISPLAYS.get(self.dsp_view, ()):
            return
        self.dsp_display[self.dsp_view] = change["new"]
        self._render()          # never reruns the chain: a display choice reads the cached B9 run

    def _dsp_set_view_opt(self, key, value):
        """A display / selection choice (chirp, followed range, quantity, colour range, CFAR controls): never a state edit, never a rerun. CFAR controls only mark the CFAR result stale."""
        if self._muted:
            return
        if key == "rep":
            self.dsp_rep = value
        elif key == "chirp":
            m = self._dsp_n_chirps()
            self.dsp_chirp = None if (m is not None and value == m // 2) else value
        elif key == "bin_auto":
            self.dsp_bin_m = None if value else float(self._dsp["bin_m"].value)
        elif key == "bin_m":
            if self.dsp_bin_m is None:
                return
            self.dsp_bin_m = value
        elif key == "stft_db":
            self.dsp_stft_db = value
        elif key == "dfft":
            new = None if not value else int(value)
            if new is not None and self._dsp_ok():
                try:
                    pd = P.plot_data("s9_doppler", self.state, self.dsp_run, {**self._dsp_opts("s9_doppler"), "s9_doppler_n_fft": new}, explicit=True)
                except Exception as e:
                    pd = e
                if isinstance(pd, Exception) or pd.status == "REFUSED":
                    m = self._dsp_n_chirps()
                    self.dsp_notice = (f"The Doppler FFT needs at least one point per chirp ({m} here) and the engine does not allow truncation: the Doppler FFT size is unchanged." if m else
                                       "The engine refuses this Doppler FFT size: it is unchanged.",
                                       f"{type(pd).__name__}: {pd}" if isinstance(pd, Exception) else self._dsp_na_reason(pd))
                    self._render()          # re-syncs the widget to the unchanged option
                    return
            self.dsp_dfft = new
            self.dsp_notice = None
        elif key == "cf_col_auto":
            self.dsp_cfar["col"] = None if value else int(self._dsp["cf_col"].value)
        elif key == "cf_col":
            if self.dsp_cfar["col"] is None:
                return
            self.dsp_cfar["col"] = value
        else:
            self.dsp_cfar[{"cf_train": "n_train", "cf_guard": "n_guard", "cf_pfa": "pfa", "cf_edge": "edge", "cf_rtol": "rtol"}[key]] = value
        self._render()

    def _dsp_default_stft(self):
        n = int(self.state.record.n_samples)
        seg = 256 if n >= 1024 else max(16, n // 4)
        return seg, max(1, seg // 2)

    def _dsp_set_route(self, route):
        """Route choice: a validated state edit. The spectrogram route REQUIRES a declared segment length and hop (the engine refuses it otherwise): they are set together with the route
        to the defaults 256 samples / 50 % overlap when still undeclared."""
        if self._muted:
            return
        self._dsp_card_close(render=False)                           # 10E.2: a pending route card belongs to the previous route
        self._dsp_edit_many(self._dsp_route_edits(route), route)    # 10E.2: the same edits, shared with the route card's pre-check

    def _dsp_declared_defaults(self, route) -> list:
        """Increment 10B.4: the hypotheses a CW / SFCW route REQUIRES are declarations of the caller (the engine refuses the route without them, and their fields are inactive until the route is
        chosen). They are declared together with the route, only while still undeclared, from the scene as the verified reference scenarios do (ref_sfcw_*_scaled_*: settle = half a dwell,
        R_max = 0.99 c / (2 df); ref_cw_*: bracket = 0.75 ... 1.25 f_m of the oscillating target). They are labelled declarations in Advanced settings and can be edited there."""
        st, dp, g = self.state, self.state.dsp, self.state.generator
        out = []
        if route in L.DSP_SFCW_PLAN_ROUTES and g.kind == "sfcw":
            if dp.sfcw_settle_s is None:
                out.append(("dsp.sfcw_settle_s", 0.5 * float(g.sfcw_t_step_s)))
            if dp.sfcw_max_range_m is None:
                out.append(("dsp.sfcw_max_range_m", 0.99 * float(st.propagation.c_mps) / (2.0 * float(g.sfcw_step_hz))))
        if route in L.DSP_BRACKET_REQUIRED and dp.f_bracket_lo_hz is None and dp.f_bracket_hi_hz is None:
            osc = [t for t in st.targets.enabled if t.motion == "oscillating" and t.osc_frequency_hz > 0.0]
            if osc:
                out += [("dsp.f_bracket_lo_hz", 0.75 * float(osc[0].osc_frequency_hz)), ("dsp.f_bracket_hi_hz", 1.25 * float(osc[0].osc_frequency_hz))]
        return out

    def _dsp_stft_edit(self, seg=None, overlap=None):
        if self._muted:
            return
        dp = self.state.dsp
        cur_seg = int(dp.stft_segment_length) if dp.stft_segment_length is not None else self._dsp_default_stft()[0]
        fr = self._dsp_stft_hop_frac()
        fr = 0.5 if fr is None else fr
        new_seg = cur_seg if seg is None else seg
        new_fr = fr if overlap is None else overlap
        hop = max(1, int(round(new_seg * (1.0 - new_fr))))
        edits = []
        if new_seg != dp.stft_segment_length:
            edits.append(("dsp.stft_segment_length", new_seg))
        if hop != dp.stft_hop:
            edits.append(("dsp.stft_hop", hop))
        if edits:
            self._dsp_edit_many(edits, "dsp.stft_segment_length")

    # ------------------------------------------------------------------ state and engine
    def _dsp_plain(self, path, blk=None, cand=None, detail="") -> str:
        """ONE plain sentence for an engine refusal of a DSP edit (the engine text goes into the collapsed technical detail)."""
        why = (" ".join(r.text for r in blk.reasons) if blk is not None else "") + " " + detail
        if any(k in why for k in ("R-REAL-SIGNED", "R-SFCW-DISPLACEMENT-REAL", "R-SFCW-REAL")):
            return ("That route needs the I/Q mixer architecture: a real record has no unique phase (a signed CW / SFCW result or a conjugate-symmetric profile cannot be recovered from it). "
                    "Select the I/Q architecture in the Mixer scope; the DSP settings are unchanged.")
        if "L-DSP-REQUIRED" in why or "L-SFCW-PLAN" in why or "f_bracket" in why:
            return ("The engine refuses the declared hypotheses this route requires (the SFCW plan, or the oscillation bracket of the sideband fit, for the present scene); the DSP settings "
                    "are unchanged: see the technical detail for the engine's own reason.")
        if "L-DSP-NFFT" in why:
            k = self._dsp_k()
            if cand is not None and cand.dsp.route == "stft_ridge" and cand.dsp.stft_segment_length is not None:
                s = int(cand.dsp.stft_segment_length)
                return (f"That setting needs an FFT of at least the {s} samples of one STFT segment, and the engine does not allow truncation: raise the FFT size or choose a shorter "
                        "segment; the DSP settings are unchanged.")
            return (f"That FFT size is shorter than the {k if k else 'kept'} samples of one chirp, and the engine does not allow truncation: choose a size of at least {k if k else 'that'}; "
                    "the DSP settings are unchanged.")
        spec = next((c for c in P.controls("S9", self.state) if c.path == path), None)
        if blk is None and spec is not None and spec.lo is not None and spec.hi is not None:
            unit = f" {spec.unit}" if spec.unit and spec.unit != "1" else ""
            return f"That value is outside the range the engine allows for this setting ({spec.lo:g} to {spec.hi:g}{unit}); the DSP settings are unchanged."
        return "The engine refuses this DSP setting for the present record; the DSP settings are unchanged."

    def _dsp_edit(self, path, value):
        """A validated LabState edit (lab_core.set_field). A refusal (out of range, or a B9 the engine refuses) keeps the previous state and shows one plain sentence."""
        self._dsp_edit_many([(path, value)], path)

    def _dsp_edit_many(self, edits, path):
        """Several validated LabState edits applied together and computed ONCE (the spectrogram route needs its segment length and hop declared with it); `path` names the edit that is
        reported when the engine refuses the result. Nothing is applied unless the whole set is accepted."""
        if self._muted:
            return
        new = self.state
        try:
            for p_, v_ in edits:
                new = L.set_field(new, p_, v_)
        except L.LabRefusal as e:
            self.dsp_notice = (self._dsp_plain(path), str(e))
            self._sync_dsp()
            self._render()
            return
        cand = None
        if L.cost_class("B9", new) == "auto":
            cand = self.runner.run(new, "B9", explicit=True, with_truth=False)
            b, bs = cand.blocks.get("B9"), cand.validation.blocks.get("B9")
            if (b is not None and b.status == "REFUSED") or (bs is not None and bs.status == "REFUSED"):
                detail = "; ".join(r.text for r in b.reasons) if b is not None and b.reasons else "; ".join(f"{f.id}: {f.summary}" for f in bs.findings if f.status == "REFUSED")
                self.dsp_notice = (self._dsp_plain(path, b, new, detail), detail)
                self._sync_dsp()
                self._render()
                return
        self.dsp_notice = None
        self.state = new
        if cand is not None:
            self.dsp_run = cand
        self._sync_dsp()
        self._render()

    def _on_dsp_view(self, change):
        if self._muted:
            return
        self.dsp_view = change["new"]
        self._render()          # never reruns the chain: plot_data reads the cached B9 run

    def _dsp_b9(self):
        return self.dsp_run.blocks.get("B9") if self.dsp_run is not None else None

    def _dsp_own_refusal(self) -> bool:
        b = self._dsp_b9()
        bs = self.dsp_run.validation.blocks.get("B9") if self.dsp_run is not None else None
        return (b is not None and b.status == "REFUSED") or (bs is not None and bs.status == "REFUSED")

    def _dsp_ok(self):
        b = self._dsp_b9()
        return self.current() and b is not None and b.status == "EVALUATED" and not self._dsp_own_refusal()

    def _dsp_upstream(self):
        if self.dsp_run is None:
            return None
        for b in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"):
            blk = self.dsp_run.blocks.get(b)
            if blk is not None and blk.status == "REFUSED":
                return b
        return None

    def _dsp_reason(self) -> str:
        parts = []
        for b in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"):
            blk = self.dsp_run.blocks.get(b) if self.dsp_run is not None else None
            if blk is not None and blk.status in ("REFUSED", "NOT_EVALUATED"):
                parts.append(f"{b} {blk.status}: " + "; ".join(r.text for r in blk.reasons))
        bs = self.dsp_run.validation.blocks.get("B9") if self.dsp_run is not None else None
        if bs is not None and bs.status == "REFUSED":
            parts.append("validation B9 REFUSED: " + "; ".join(f"{f.id}: {f.summary}" for f in bs.findings if f.status == "REFUSED"))
        return " | ".join(parts)

    def _dsp_action_sentence(self) -> str:
        up, why = self._dsp_upstream(), self._dsp_reason()
        if self._dsp_own_refusal() and "L-WHOLE-REPETITIONS" in why:
            return ("The engine needs a whole number of samples in each chirp period (sampling frequency × chirp period must be an integer): choose another sampling frequency "
                    "in the ADC scope, or press Reset.")
        if self._dsp_own_refusal() and "observation_time" in why:
            return ("The displacement route needs at least one full period of the oscillation inside the record, and this record is shorter: use a longer record or a different "
                    "sampling frequency, or choose the Range-Doppler processing route, or press Reset.")
        if self._dsp_own_refusal() and "L-ROUTE-WAVEFORM" in why:
            kind = self.state.generator.kind
            return (f"The processing route {self.state.dsp.route!r} is not defined for the {kind} waveform (engine verdict below). Choose one of the routes the selector lists for this "
                    "waveform; nothing is changed silently.")
        if self._dsp_own_refusal() and any(k in why for k in ("R-REAL-SIGNED", "R-SFCW-DISPLACEMENT-REAL", "R-SFCW-REAL")):
            return "This route needs the I/Q mixer architecture (a real record has no unique phase): select I/Q in the Mixer scope, or choose another route."
        if self._dsp_own_refusal() and "L-DSP-NFFT" in why:
            return ("The FFT size is shorter than the number of samples this route transforms, and the engine does not allow truncation: raise the FFT size above (zero padding "
                    "is allowed) and press Run, or press Reset (details below).")
        if self._dsp_own_refusal():
            return "The engine refuses this DSP configuration: change the setting that was just edited, or press Reset (details below)."
        if up == "B2":
            return "The DSP is NOT EVALUATED because the TX block is refused: open the TX scope and fix the antenna pattern or the target range, or press Reset."
        if up is not None:
            nm = DSP_BLOCK_NAME[up]
            return f"The DSP is NOT EVALUATED because the {nm} block is refused: open the {nm} scope and change the setting that was just edited, or press Reset."
        return "The DSP could not be evaluated: change the setting that was just edited, or press Reset (details below)."

    # ------------------------------------------------------------------ engine data (cached per render)
    def _dsp_pd(self, pid):
        """lab_compute_c.plot_data of a scope-9 plot on the shared state / B9 run; an engine failure is returned, never hidden."""
        opts = self._dsp_opts(pid)
        key = (pid, id(self.dsp_run), tuple(sorted(opts.items(), key=lambda kv: kv[0])), id(self._dsp_cfar_res) if pid == "s9_cfar" else None)
        c = self._dsp_cache
        if key not in c:
            try:
                if pid == "s9_cfar":
                    # declared cost class 'run': computed only by the Run CFAR button (explicit=True); otherwise the engine's own NEEDS_RUN / NOT_APPLICABLE verdict is returned
                    res = self._dsp_cfar_res
                    c[key] = res[2] if res is not None and res[0] is self.dsp_run and res[1] == self._dsp_cfar_key() else P.plot_data(pid, self.state, self.dsp_run, opts, explicit=False)
                else:
                    c[key] = P.plot_data(pid, self.state, self.dsp_run, opts, explicit=True)
            except Exception as e:
                c[key] = e
        return c[key]

    def _dsp_opts(self, pid) -> dict:
        """Engine view options of a plot (selection only: they never enter the state, so no block hash moves and nothing is recomputed upstream)."""
        if pid == "s9_range_profile" and self.dsp_chirp is not None:
            return {"s9_chirp_index": int(self.dsp_chirp)}
        if pid == "s9_doppler":
            o = {}
            if self.dsp_bin_m is not None:
                o["s9_range_m"] = float(self.dsp_bin_m)
            if self.dsp_dfft is not None:
                o["s9_doppler_n_fft"] = int(self.dsp_dfft)
            return o
        if pid == "s9_cfar":
            c = self.dsp_cfar
            o = {"s9_cfar_n_train": int(c["n_train"]), "s9_cfar_n_guard": int(c["n_guard"]), "s9_cfar_pfa": float(c["pfa"]), "s9_cfar_edge": c["edge"]}
            if c["col"] is not None:
                o["s9_cfar_doppler_index"] = int(c["col"])
            if c["rtol"]:
                o["s9_cfar_sum_rtol"] = float(c["rtol"])
            return o
        return {}

    def _dsp_cfar_key(self):
        return tuple(sorted(self._dsp_opts("s9_cfar").items()))

    def _dsp_run_cfar(self):
        """The Run button of the CFAR product (declared cost class 'run'): the ONLY place where plot_data('s9_cfar') is called with explicit=True. Takes a few seconds on the full map."""
        if not (self._dsp_ok() and self._dsp_cfar_supported()):
            return
        opts = self._dsp_opts("s9_cfar")
        try:
            pd = P.plot_data("s9_cfar", self.state, self.dsp_run, opts, explicit=True)
        except Exception as e:           # a bad option: the engine's refusal is shown, never hidden
            pd = e
        self._dsp_cfar_res = (self.dsp_run, self._dsp_cfar_key(), pd)
        self._render()

    def _dsp_derived(self):
        key = ("derived", id(self.dsp_run))
        c = self._dsp_cache
        if key not in c:
            ok = self.dsp_run is not None and self._dsp_b9() is not None and self._dsp_b9().status == "EVALUATED" and self.current()
            try:
                c[key] = P.derived_quantities("S9", self.state, self.dsp_run) if ok else {}
            except Exception:
                c[key] = {}
        return c[key]

    @staticmethod
    def _dsp_val(dmap, name):
        x = dmap.get(name)
        return x if x is not None and x.status in ("EVALUATED", "MODEL", "DERIVED_CONDITIONAL") and x.value is not None else None

    def _dsp_d(self, name):
        return self._dsp_val(self._dsp_derived(), name)

    def _dsp_pv(self, pd, name):
        return None if isinstance(pd, Exception) or pd.status != "EVALUATED" else self._dsp_val(pd.derived, name)

    def _dsp_iq(self) -> bool:
        b8 = self.dsp_run.blocks.get("B8") if self.dsp_run is not None else None
        return b8 is not None and "analog_i_v" in b8.arrays

    def _dsp_alias(self):
        """(fb_max, alias, f_s/2) of the engine's nominal fastest beat when it exceeds the Nyquist frequency (scope-8 derived rows on this run), else None."""
        try:
            d = P.derived_quantities("S8", self.state, self.dsp_run)
        except Exception:
            return None
        p = "i_" if self._dsp_iq() else ""
        g = lambda n: self._dsp_val(d, p + n) or self._dsp_val(d, n)
        fb, al, ny, ok = g("nominal_beat_max_hz"), g("alias_of_fb_max_hz"), g("nyquist_hz"), g("nyquist_ok")
        if fb is None or al is None or ny is None or ok is None or ok.value:
            return None
        return float(fb.value), float(al.value), float(ny.value)

    # ------------------------------------------------------------------ rendering
    def _dsp_validity(self):
        """(dot, text, tooltip): the worst engine verdict over B1 ... B9 (an upstream conditional keeps the whole chain conditional)."""
        b = self._dsp_b9()
        if b is None:
            return "off", "DSP validity: not computed", ""
        if b.status == "REFUSED" or self._dsp_own_refusal():
            return "bad", "DSP refused by the model", "configuration refused by the engine model (see Technical detail)"
        if b.status == "NOT_EVALUATED":
            nm = DSP_BLOCK_NAME.get(self._dsp_upstream(), "upstream block")
            return "bad", f"DSP not evaluated ({nm} refused)", f"the {nm} block is refused by the engine model"
        names = dict(DSP_BLOCK_NAME, B5="Receiver", B9="DSP")
        sts, tips, alias = [], [], False
        for k in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"):
            bs = self.dsp_run.validation.blocks.get(k)
            if bs is None:
                continue
            fs = [f for f in bs.findings if not f.informational and f.id != "R-IF-BOUND-TOLERANCE"]
            if fs:
                sts.append(min([f.status for f in fs if f.status in self._ORDER] or ["SUPPORTED"], key=self._ORDER.index))
                tips += [f"{names[k]}: {f.summary}" for f in fs]
                alias = alias or any(f.id == "N-ADC-ALIAS" for f in fs)
        st = min([s for s in sts if s in self._ORDER] or ["SUPPORTED"], key=self._ORDER.index)
        dot = {"REFUSED": "bad", "NOT_EVALUATED": "stale", "SUPPORTED": ""}.get(st, "cond")
        word = {"SUPPORTED": "supported", "DERIVED_CONDITIONAL": "conditional", "MODEL": "model-level", "NOT_EVALUATED": "not evaluated"}.get(st, "model-level")
        if alias:
            word = "aliasing warned (anti-alias effect not evaluated)"
        return dot, f"DSP validity: {word}", "; ".join(tips)

    def _render_dsp(self):
        self._dsp_cache = {}
        self._sync_dsp()
        self._dsp_nav_sync()                     # 10E.2: category states, route trail, provenance, multi-plot restricted to the current route
        vd, vtext, vtip = self._dsp_validity()
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            f'<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity" title="{html.escape(vtip)}"><span class="ws-dot {vd}"></span>{vtext}</span></div>')
        b = self._dsp_b9()
        bad = self.current() and b is not None and (b.status in ("REFUSED", "NOT_EVALUATED") or self._dsp_own_refusal())
        if bad:
            lab = "REFUSED by the model" if (b.status == "REFUSED" or self._dsp_own_refusal()) else "NOT EVALUATED — upstream refused"
            self.w_status.value = f'<span class="ws-chip"><span class="ws-dot bad"></span>{lab}</span>'
            self.w_run.layout.display = "none"
        elif self.current():
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed</span>'
            self.w_run.layout.display = None
        det = '<details><summary style="cursor:pointer;color:#5f6b7a">Technical detail</summary><div style="font-size:11.5px">{}</div></details>'
        parts = []
        if self.dsp_notice:
            sentence, detail = self.dsp_notice
            parts.append(f'<div class="ws-msg lab-tag-ws-dsp-notice" style="padding:2px 16px">ⓘ {html.escape(sentence)}{det.format(html.escape(detail)) if detail else ""}</div>')
        if bad:
            parts.append('<div class="ws-msg lab-tag-ws-dsp-refusal" style="padding:2px 16px">ⓘ ' + html.escape(self._dsp_action_sentence()) + det.format(html.escape(self._dsp_reason())) + "</div>")
        elif self._dsp_ok():
            if self.dsp_view in ("Displacement", "Motion spectrum") and "insufficient" in self._dsp_motion_status():
                per = self._dsp_d("periods_observed")
                parts.append('<div class="ws-msg lab-tag-ws-dsp-insufficient" style="padding:4px 16px;font-weight:600;color:#8a3b00">⚠ INSUFFICIENT OBSERVATION (engine fit status): '
                             + (f"only {per.value:.1f} period of the motion is in the record, " if per else "")
                             + "the engine needs at least 3 (5 recommended), so these motion estimates are not validated"
                             + ("; the 0.5 s Fast IF record cannot show the recovery of slow physiological motion (0.2 Hz has a 5 s period).</div>"
                                if self.state.name == SCENARIO_PRESET else ".</div>"))
            al = self._dsp_alias()
            if al is not None:
                parts.append(f'<div class="ws-msg lab-tag-ws-dsp-alias" style="padding:2px 16px">ⓘ Aliasing: the fastest nominal beat ({_fmt_hz(al[0])}) is above f<sub>s</sub>/2 = {_fmt_hz(al[2])}, '
                             f'so it is not recorded at its physical frequency: it appears at {_fmt_hz(al[1])} in the samples and maps to a wrong range.</div>')
            parts.append('<div class="ws-msg lab-tag-ws-dsp-handoff" style="padding:2px 16px">ⓘ DSP input: the digitized ADC samples. An FFT size, window, route, STFT or selection change '
                         'reprocesses the existing samples only; the record length, the sampling frequency and everything upstream (ADC, targets, ...) are edited in their own scopes and make the DSP '
                         'stale until it is recomputed.' +
                         det.format("The B9 record is built from the B8 ADC output (levels), the sweep-restart instants are excluded by the kept window of each repetition (dsp.keep_start_s, dsp.keep_stop_s). "
                                    "The engine computes one estimator route (dsp.route) per run; views that need another route are NOT_APPLICABLE.") + "</div>")
            pdv = None if self._dsp_record_view() else self._dsp_view_pd()
            if not isinstance(pdv, Exception) and pdv is not None and pdv.status == "NEEDS_RUN":
                parts.append('<div class="ws-msg lab-tag-ws-dsp-cfar-run" style="padding:2px 16px">ⓘ CA-CFAR is a heavy product (declared cost class \'run\'): set its controls above and press '
                             'Run CFAR; it takes a few seconds and is recomputed only when you press the button again.' + det.format(html.escape(f"{pdv.plot_id} {pdv.status}: {self._dsp_na_reason(pdv)}")) + "</div>")
            elif not isinstance(pdv, Exception) and pdv is not None and pdv.status == "REFUSED" and pdv.plot_id == "s9_cfar":
                parts.append('<div class="ws-msg lab-tag-ws-dsp-na" style="padding:2px 16px">ⓘ The engine REFUSED the CFAR with these settings (usually the power dynamic range of the map: '
                             "see 'Sum tolerance' above and raise it only knowingly)." + det.format(html.escape(f"{pdv.plot_id} {pdv.status}: {self._dsp_na_reason(pdv)}")) + "</div>")
            elif not isinstance(pdv, Exception) and pdv is not None and pdv.status != "EVALUATED":
                parts.append('<div class="ws-msg lab-tag-ws-dsp-na" style="padding:2px 16px">ⓘ This view is not available with the present processing route or settings.' +
                             det.format(html.escape(f"{pdv.plot_id} {pdv.status}: {self._dsp_na_reason(pdv)}")) + "</div>")
            elif pdv is not None and not isinstance(pdv, Exception):
                for w_ in pdv.warnings:
                    if "CA-CFAR guard cells" in w_:
                        parts.append('<div class="ws-msg lab-tag-ws-dsp-cfar-guard" style="padding:2px 16px;color:#8a3b00">⚠ ' + html.escape(w_.replace("s9_cfar_n_guard", "the Guard setting")) + "</div>")
                    elif "after the last complete segment" in w_:
                        parts.append('<div class="ws-msg lab-tag-ws-dsp-stft-coverage" style="padding:2px 16px">ⓘ STFT coverage (engine): ' + html.escape(w_) + "</div>")
            elif isinstance(pdv, Exception) and self.dsp_view == "Range-Doppler map":
                parts.append('<div class="ws-msg lab-tag-ws-dsp-na" style="padding:2px 16px">ⓘ The engine refused these settings.' + det.format(html.escape(f"{type(pdv).__name__}: {pdv}")) + "</div>")
        self.w_msg.value = "".join(parts)
        sentence = self._dsp_interp()
        self.w_interp.value = f'<span class="ws-interp">ⓘ {sentence}</span>' if sentence else ""
        self.w_eq.value = DSP_EQ_DISPLAY.get((self.dsp_view, self._dsp_display_now()), DSP_EQ.get(self.dsp_view))
        self._dsp_metrics()
        self.w_plot.value = self._mp_plot("DSP")

    def _dsp_na_reason(self, pd) -> str:
        return "; ".join(r.text for r in pd.reasons) if pd.reasons else (pd.reason or "")

    def _dsp_pid(self) -> str:
        """The scope-9 plot behind the present view and display choice."""
        return DSP_DISPLAY_PID.get((self.dsp_view, self._dsp_display_now()), DSP_VIEWS[self.dsp_view])

    def _dsp_record_view(self) -> bool:
        """True for the optional products read from the engine arrays of B9 (digitized IF vs time, IF spectrum): available on every route, not a scope-9 plot."""
        return self.dsp_view == "Radar data matrix" and self._dsp_display_now() in DSP_RECORD_DISPLAYS

    def _dsp_view_pd(self):
        return self._dsp_pd(self._dsp_pid())

    def _dsp_route_text(self, pid) -> str:
        """The processing routes (from the engine's own support table) that produce a plot AND are defined for the present waveform, in the wording of the route selector."""
        ok = P.ROUTES_BY_WAVEFORM[self.state.generator.kind]
        names = [f"'{l}'" for l, v in DSP_ROUTES_ALL if v in P.S9_SUPPORT[pid][1] and v in ok] or [f"'{l}'" for l, v in DSP_ROUTES_ALL if v in P.S9_SUPPORT[pid][1]]
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]

    def _dsp_no_route_here(self, pid) -> bool:
        """10B.4 final corrections: True when NO route the engine defines for the present waveform produces this plot (e.g. a range profile for CW); the action
        sentence then says so instead of naming routes of other waveforms, which the route selector does not offer."""
        ok = P.ROUTES_BY_WAVEFORM[self.state.generator.kind]
        return not any(v in P.S9_SUPPORT[pid][1] and v in ok for _l, v in DSP_ROUTES_ALL)

    def _dsp_no_route_text(self) -> str:
        return f"No processing route the engine defines for the {self.state.generator.kind.upper()} waveform produces this view (engine route table)"

    def _dsp_route_options(self):
        """Increment 10B.4: the routes the ENGINE defines for the present waveform (lab_compute_c.ROUTES_BY_WAVEFORM; CW never lists an FMCW route, SFCW never a chirp route), without
        iq_identifiability (not in the original specification). The present route stays listed, labelled when the waveform does not define it, so the state is never changed silently."""
        kind, cur = self.state.generator.kind, self.state.dsp.route
        ok = P.ROUTES_BY_WAVEFORM[kind]
        opts = [(l, v) for l, v in DSP_ROUTES_ALL if v in ok]
        if cur not in [v for _l, v in opts]:
            label = {**dict((v, l) for l, v in DSP_ROUTES_ALL), "none": "No route (record only)", "iq_identifiability": "I/Q identifiability"}.get(cur, cur)
            opts = [(label if cur == "none" else f"{label} (not defined for the {kind} waveform)", cur)] + opts
        return opts

    def _dsp_interp(self) -> str:
        if not self._dsp_ok():
            return ""
        v, disp = self.dsp_view, self._dsp_display_now()
        if self._dsp_record_view():
            return self._dsp_interp_record(disp)
        pd = self._dsp_view_pd()
        if isinstance(pd, Exception):
            return "The engine could not evaluate this view."
        if pd.status == "NEEDS_RUN":
            return "CA-CFAR thresholds the range-Doppler power with a level estimated from neighbouring cells; it is heavy, so it runs only when you press Run CFAR."
        if pd.status == "REFUSED" and pd.plot_id == "s9_cfar":
            return "The engine refused this CFAR configuration, so no threshold and no detection is drawn; the reason is in the technical detail, and the sum tolerance is the usual cause."
        if pd.status != "EVALUATED":
            if self._dsp_no_route_here(self._dsp_pid()):
                return self._dsp_no_route_text() + "; the engine computes one route per run, so nothing of another route is shown here instead."
            return (f"This view needs the processing route {self._dsp_route_text(self._dsp_pid())}; the engine computes one route per run, so nothing of another route is shown here instead.")
        d = lambda n: self._dsp_pv(pd, n)
        new = self._dsp_interp_new(v, disp, pd, d)
        if new is not None:
            return new
        if v == "Range profile":
            res, bn, nf, st_ = d("range_resolution_m"), d("range_bin_spacing_m"), d("n_fft"), d("strongest_line_range_m")
            be = self._dsp_d("bandwidth_effective_hz")
            beff = f" = c/(2B_eff), B_eff = {_fmt_hz(be.value)} being the part of the {_fmt_hz(self.state.generator.bandwidth_hz)} sweep covered by the kept samples" if be else ""
            return (f"Each beat tone becomes a peak at R = c·f<sub>b</sub>/(2S); the range resolution {f'{res.value:.3f} m' if res else ''}{beff} equals the unpadded FFT bin, "
                    f"so zero padding to {int(nf.value) if nf else ''} points only interpolates the curve (grid {_fmt_m(bn.value) if bn else ''}); with a tapered window two equal "
                    f"targets need somewhat more than one cell to separate, weaker targets can hide under the leakage of a stronger one, and a peak is not always a target.")
        if v == "Doppler spectrum":
            r, rv = d("doppler_resolution_hz"), self._dsp_d("velocity_resolution_mps")
            return (f"Across the chirps, the phase of the followed range bin rotates at the Doppler frequency f<sub>D</sub> = −2v/λ; the cell is only {r.value:.2f} Hz"
                    f"{f' ({_fmt_speed(rv.value)})' if rv else ''}, so a speed below one cell cannot be told from zero, and an oscillating target spreads its energy over several cells.")
        if v == "Displacement":
            per, mp, fm, to = self._dsp_d("periods_observed"), self._dsp_motion_status(), self._dsp_d("simulated_oscillation_frequency_hz"), self._dsp_d("observation_time_s")
            return (f"The unwrapped phase of the followed range bin gives the target's displacement (green, an estimate; grey dotted: the simulated motion, truth); the "
                    f"{to.value:g} s record holds only {per.value:.1f} period{'s' if abs(per.value - 1) > 0.05 else ''} of the {fm.value:g} Hz oscillation" + (f" ({mp})" if mp else "") + ", and a 0.2 Hz motion would need 15 s or more.") if (per and fm and to) else \
                "The unwrapped phase of the followed range bin gives the displacement estimate; slow motion needs many observed periods."
        if v == "Motion spectrum":
            pk, fr = d("spectrum_peak_hz"), d("frequency_resolution_hz")
            return (f"The spectrum of the estimated displacement peaks near {pk.value:.2f} Hz (estimate) while the simulated oscillation is at the dotted line; the resolution is only "
                    f"{fr.value:.2f} Hz (1/T<sub>obs</sub>), so one period in the record gives a coarse, biased frequency.") if pk and fr else "The spectrum of the estimated displacement."
        r, rv = d("range_resolution_m"), d("velocity_resolution_mps")
        return (f"The map shows signal strength over range and Doppler; targets closer than the range cell {_fmt_m(r.value) if r else ''} or the velocity cell "
                f"{_fmt_speed(rv.value)} merge into one blob" if rv else "The range-Doppler map.") + ", and zero padding only smooths the picture."

    def _dsp_motion_status(self):
        pm = self._dsp_pd("s9_motion_spectrum")
        fs = self._dsp_pv(pm, "fit_status")
        return str(fs.value).replace("_", " ").lower() if fs else ""

    def _dsp_metrics(self):
        box = '<div class="ws-metric" title="{ti}"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        names = {"Range profile": ("Range resolution", "Strongest line (estimate)"), "Doppler spectrum": ("Doppler resolution", "Doppler at the followed bin (estimate)"),
                 "Displacement": ("Displacement amplitude (estimate)", "Periods observed"), "Motion spectrum": ("Spectral peak (estimate)", "Fitted oscillation (estimate)"),
                 "Range-Doppler map": ("Range resolution", "Velocity resolution"), "Radar data matrix": ("Matrix size", "Chirp period T_rep"),
                 "Range-time map": ("Range resolution", "Chirps in the map"), "Estimated position": ("Position error rms (matched target)", "Range resolution"),
                 "Spectrogram": ("Frequency cell 1/T_seg", "Time step (hop)")}[self.dsp_view]
        v, disp = self.dsp_view, self._dsp_display_now()
        if disp == "CFAR threshold and detections":
            names = ("Detections", "Training cells · design P_fa")
        elif v == "Displacement" and disp in ("Unwrapped phase", "Wrapped phase"):
            names = ("Largest phase step", "Unwrap condition")
        elif disp == "Digitized IF vs time":
            names = ("Samples in the record", "Observation time")
        elif disp == "IF spectrum":
            names = ("Frequency resolution", "Strongest line (estimate)")
        if self._dsp_record_view() and self._dsp_ok():
            self._dsp_metrics_record(box, disp, names)
            return
        pd = self._dsp_view_pd() if self._dsp_ok() else None
        if pd is None or isinstance(pd, Exception) or pd.status != "EVALUATED":
            why = ("press Run" if not self.current() else "not evaluated") if pd is None else ("press Run CFAR" if (not isinstance(pd, Exception) and pd.status == "NEEDS_RUN") else
                                                                                                                                 "refused by the engine" if (not isinstance(pd, Exception) and pd.status == "REFUSED" and pd.plot_id == "s9_cfar") else "not applicable")
            self.w_m1.value = box.format(n=names[0], v="—", t=why, ti="")
            self.w_m2.value = box.format(n=names[1], v="—", t=why, ti="")
            return
        d = lambda n: self._dsp_pv(pd, n)
        if self._dsp_metrics_new(box, v, disp, pd, d, names):
            return
        if v == "Range profile":
            r, bn, s = d("range_resolution_m"), d("range_bin_spacing_m"), d("strongest_line_range_m")
            be = self._dsp_d("bandwidth_effective_hz")
            self.w_m1.value = box.format(n=names[0], v=f"{r.value:.3f} m" if r else "—",
                                         t=(f"c/(2B_eff), B_eff {_fmt_hz(be.value)} · " if be else "") + (f"zero-padded grid {_fmt_m(bn.value)}" if bn else "engine value"),
                                         ti="Engine range_resolution_m = c / (2 |S| T_keep) = c / (2 B_eff): B_eff is the part of the sweep covered by the kept samples, not the "
                                            "configured bandwidth B; it equals the unpadded FFT bin spacing; zero padding does not change it, and a tapered window needs somewhat "
                                            "more than one cell to separate two equal targets")
            self.w_m2.value = box.format(n=names[1], v=_fmt_m(s.value) if s else "—", t="from the record · not interpolated" if s else "not available",
                                         ti="Engine strongest_line_range_m: range of the largest line of the mean profile (an observed estimate, limited by the grid and the cell)")
        elif v == "Doppler spectrum":
            r, f, vel = d("doppler_resolution_hz"), d("doppler_estimate_hz"), d("velocity_estimate_mps")
            self.w_m1.value = box.format(n=names[0], v=f"{r.value:.2f} Hz" if r else "—", t="1/(M·T_rep) · zero padding does not change it", ti="Engine doppler_resolution_hz")
            below = bool(f and r and abs(f.value) < r.value)                # an estimate inside one cell: no precision finer than the cell is claimed
            sub = ("below one cell: not distinguishable from zero" if below else f"= {_fmt_speed(vel.value, True)}") if f and vel else ""
            self.w_m2.value = box.format(n=names[1], v=(f"|f_D| &lt; {_fmt_doppler(r.value)}" if below else _fmt_doppler(f.value, True)) if f else "—", t=sub or "not available",
                                         ti="Engine doppler_estimate_hz / velocity_estimate_mps of the followed range bin (v = −λ f_D / 2, > 0 receding); the effective-wavelength variant is conditional")
        elif v == "Displacement":
            amp, per, fs = self._dsp_d("displacement_amplitude_m"), self._dsp_d("periods_observed"), self._dsp_motion_status()
            self.w_m1.value = box.format(n=names[0], v=_fmt_m(amp.value) if amp else "—", t=(fs or "engine fit") + " · x_r of the fit" if amp else "not available",
                                         ti="Engine displacement_amplitude_m: x_r of the oscillation fit; its status INSUFFICIENT_OBSERVATION means too few periods for a reliable fit")
            self.w_m2.value = box.format(n=names[1], v=f"{per.value:.1f}" if per else "—", t="3 needed, 5 recommended · engine rule", ti="Periods of the oscillation inside the record (engine fit_periods)")
        elif v == "Motion spectrum":
            pk, fr, ft = d("spectrum_peak_hz"), d("frequency_resolution_hz"), d("fit_f_hz")
            self.w_m1.value = box.format(n=names[0], v=f"{pk.value:.2f} Hz" if pk else "—", t=f"resolution {fr.value:.2f} Hz · bias bound not evaluated" if fr else "engine value",
                                         ti="Engine spectrum_peak_hz (interpolated peak); the leakage bias bound is NOT_EVALUATED while the DC lobe overlaps the line")
            self.w_m2.value = box.format(n=names[1], v=f"{ft.value:.2f} Hz" if ft else "—", t=(self._dsp_motion_status() or "engine fit"),
                                         ti="Engine fit_f_hz inside the declared bracket; status as reported by the engine")
        else:
            r, rv = d("range_resolution_m"), d("velocity_resolution_mps")
            self.w_m1.value = box.format(n=names[0], v=_fmt_m(r.value) if r else "—", t="engine value", ti="Engine range_resolution_m of the map")
            self.w_m2.value = box.format(n=names[1], v=_fmt_speed(rv.value) if rv else "—", t="engine value", ti="Engine velocity_resolution_mps = λ / (2 M T_rep)")

    # ---- Increment 10B.2: interpretation and metrics of the added views / displays
    def _dsp_arr(self, name):
        b = self._dsp_b9()
        a = None if b is None else b.arrays.get(name)
        return None if a is None else np.asarray(a)

    def _dsp_position_match(self, pd):
        """(index, truth series, rms) of the simulated target whose range the track follows: the one with the smallest engine rms (position_rms_error_m, evaluation only)."""
        r = pd.derived.get("position_rms_error_m")
        truth = [s for s in pd.series if s.role == "truth"]
        if r is None or not truth:
            return None
        vals = np.atleast_1d(np.asarray(r.value, dtype=float))
        if vals.size != len(truth) or not np.isfinite(vals).any():
            return None
        k = int(np.nanargmin(vals))
        return k, truth[k], float(vals[k])

    def _dsp_match_name(self, s) -> str:
        return self._dsp_tname(s.name.replace("simulated range ", "").strip())

    def _dsp_strongest_line(self):
        """(frequency, amplitude) of the strongest line of the engine record spectrum away from DC (display peak picking, not an engine estimate), or None."""
        f, a = self._dsp_arr("record_spectrum_freq_hz"), self._dsp_arr("record_spectrum_amplitude_v")
        if f is None or a is None or f.size != a.size or f.size < 3:
            return None
        df = float(np.median(np.abs(np.diff(f))))
        keep = np.abs(f) > 3.0 * df
        if not keep.any():
            return None
        i = int(np.flatnonzero(keep)[np.argmax(a[keep])])
        return float(f[i]), float(a[i])

    def _dsp_interp_record(self, disp) -> str:
        if disp == "Digitized IF vs time":
            return ("The digitized samples of the whole record are the input of every estimator: the green bands are the samples each chirp keeps, the gaps are the sweep restart and idle time "
                    "that the processing excludes; the beat tones are hard to read in time, which is why the spectrum and the range profile show them.")
        b9 = self._dsp_b9()
        res = None if b9 is None else b9.derived.get("record_spectrum_resolution_hz")
        return (f"The spectrum of the whole digitized record shows one line per beat tone; its frequency resolution is 1/T<sub>obs</sub>"
                f"{f' = {res.value:.2f} Hz' if res is not None and res.value is not None else ''}, zero padding only interpolates, and a tone above f<sub>s</sub>/2 would fold back "
                f"to a wrong frequency.")

    def _dsp_interp_new(self, v, disp, pd, d):
        kind = self.state.generator.kind
        if v == "Range profile" and kind == "sfcw":
            ru, ra = d("sfcw_range_resolution_m"), d("sfcw_unambiguous_range_m")
            return (f"The profile is the inverse DFT across the stepped frequencies: each target gives a peak at its range, the cell is c/(2NΔf){f' = {ru.value:.3f} m' if ru else ''} and a target beyond the "
                    f"unambiguous range c/(2Δf){f' = {ra.value:.2f} m' if ra else ''} folds onto a nearer one; zero padding only interpolates, and a peak is not always a target.")
        if v == "Doppler spectrum" and kind in ("cw", "sfcw"):
            r = d("doppler_resolution_hz")
            return ("There is no range bin to follow: the Doppler comes from the phase rotation of " + ("the complex CW record" if kind == "cw" else "the SFCW profile from sweep to sweep") +
                    f", f<sub>D</sub> = −2v/λ; the cell is only {r.value:.3g} Hz (1/T<sub>obs</sub>), so a slower motion cannot be told from zero and an oscillation spreads its energy over several cells." if r else
                    "Doppler spectrum of the record.")
        if v == "Displacement" and kind in ("cw", "sfcw") and disp == "Displacement and estimation error":
            per, to = self._dsp_d("periods_observed"), self._dsp_d("observation_time_s")
            return ("The unwrapped phase of " + ("the complex CW record" if kind == "cw" else "the profile bin, sweep by sweep") + " gives the displacement x = −λφ/4π (green, an estimate; grey dotted: the "
                    "simulated motion, truth); a relative displacement, never an absolute range" + (f"; {to.value:g} s observed" if to else "") + (f", {per.value:.1f} periods of the oscillation" if per else "") + ".")
        if v == "Motion spectrum" and self.state.dsp.route == "cw_sidebands":
            return ("An oscillating target phase-modulates the carrier, so the complex CW record has sidebands at multiples of f<sub>m</sub> whose magnitudes follow the Bessel functions |J<sub>k</sub>(β)|, "
                    "β = 4π x<sub>r</sub>/λ; the fit reads f<sub>m</sub> and x<sub>r</sub> from them without needing the static DC line (route cw_sidebands). The engine's status and ambiguity are in the heading.")
        if v == "Radar data matrix":
            iq = self._dsp_iq()
            return ("Each column is one chirp (slow time) and each row one kept sample inside it (fast time): the beat tone of a target is the oscillation down a column, and a target that "
                    "moves changes the phase from one column to the next; the colour is the " + ("in-phase / quadrature / magnitude level" if iq else "signed level of the real record") +
                    " in volts, nothing is interpolated, and the samples excluded around the sweep restart are not part of the matrix.")
        if v == "Range-time map":
            return ("Each column is the range profile of one chirp, so the colour is the echo intensity versus range and time; the green markers are a separate derived product that picks only "
                    "the strongest peak of every chirp, so that track follows one target at a time and can jump to another, and it is not the intensity itself.")
        if v == "Estimated position":
            m = self._dsp_position_match(pd)
            who = f"'{self._dsp_match_name(m[1])}' here" if m else "one of them"
            return (f"The radar reports the range of the strongest peak of each chirp: an absolute distance along the line of sight (within the range cell and the interpolation), not a relative phase; "
                    f"it follows only the strongest echo ({who}) while the simulated ranges of the other targets are drawn for comparison and are not estimated.")
        if v == "Spectrogram":
            r, h = d("stft_resolution_hz"), d("stft_hop_s")
            return (f"Each column is the spectrum of one short segment of the digitized samples, so a beat frequency that changes draws a ridge; a longer segment sharpens the frequency cell "
                    f"({r.value:.1f} Hz here) but blurs the time, overlap only refines the time grid ({_fmt_s(h.value)} step) and zero padding only interpolates; the estimated ridge follows the "
                    "strongest line only." if r and h else "Short-time spectrum of the digitized samples.")
        if disp == "CFAR threshold and detections":
            return ("The threshold is a factor times the mean power of the neighbouring training cells, so it adapts to the local level and a cell above it is a detection; guard cells narrower than "
                    "the zero-padded main lobe let the target's own lobe raise its threshold and hide it, and the design false-alarm probability is not certified on this correlated map.")
        if v == "Displacement" and disp == "Unwrapped phase":
            return ("The unwrapped phase of the followed range bin is the quantity the displacement is scaled from (x = −λ φ / 4π); it is a relative phase, not an absolute position, and a "
                    "true jump above π between two chirps would be mistaken for a smaller one.")
        if v == "Displacement" and disp == "Wrapped phase":
            return ("The phase of the followed range bin is only measured modulo 2π (wrapped, drawn here as the principal value of the engine's unwrapped phase); the unwrap adds back the "
                    "multiples of 2π, which is safe only while the target moves less than λ/4 between chirps.")
        return None

    def _dsp_metrics_record(self, box, disp, names):
        b9 = self._dsp_b9()
        t = self._dsp_arr("record_t_s")
        fs = self._dsp_d("record_fs_hz")
        if disp == "Digitized IF vs time":
            n = self._dsp_d("record_samples")
            tobs = self._dsp_d("observation_time_s")
            self.w_m1.value = box.format(n=names[0], v=f"{int(n.value)}" if n else (f"{t.size}" if t is not None else "—"), t=(f"f_s = {_fmt_hz(fs.value)}" if fs else "engine value") + " · set in the ADC scope",
                                         ti="Samples of the digitized record (engine record_samples); the sampling frequency and the record length belong to the ADC scope")
            self.w_m2.value = box.format(n=names[1], v=_fmt_s(tobs.value) if tobs else "—", t="T_obs · fixes the finest frequency cell", ti="Engine observation_time_s = N / f_s")
        else:
            res = None if b9 is None else b9.derived.get("record_spectrum_resolution_hz")
            line = self._dsp_strongest_line()
            self.w_m1.value = box.format(n=names[0], v=f"{res.value:.2f} Hz" if res is not None and res.value is not None else "—", t="1/T_obs · zero padding does not change it",
                                         ti="Engine record_spectrum_resolution_hz")
            self.w_m2.value = box.format(n=names[1], v=_fmt_hz(abs(line[0])) if line else "—", t="away from DC · picked from the engine spectrum" if line else "not available",
                                         ti="Largest line of the engine record spectrum outside the DC lobe (display peak picking, an observed estimate limited by the grid and the cell)")

    def _dsp_metrics_new(self, box, v, disp, pd, d, names) -> bool:
        kind = self.state.generator.kind
        if v == "Range profile" and kind == "sfcw":
            r, u = d("sfcw_range_resolution_m"), d("sfcw_unambiguous_range_m")
            self.w_m1.value = box.format(n="Range resolution c/(2NΔf)", v=f"{r.value:.3f} m" if r else "—", t="engine value · zero padding does not change it", ti="Engine sfcw_range_resolution_m")
            self.w_m2.value = box.format(n="Unambiguous range c/(2Δf)", v=f"{u.value:.2f} m" if u else "—", t="a target beyond it folds onto a nearer range", ti="Engine sfcw_unambiguous_range_m")
            return True
        if v == "Doppler spectrum" and kind in ("cw", "sfcw"):
            r, f, vel = d("doppler_resolution_hz"), d("doppler_estimate_hz"), d("velocity_estimate_mps")
            self.w_m1.value = box.format(n="Doppler resolution 1/T_obs", v=f"{r.value:.3g} Hz" if r else "—", t="zero padding does not change it", ti="Engine doppler_resolution_hz")
            self.w_m2.value = box.format(n="Doppler line (estimate)", v=f"{f.value:+.3g} Hz" if f else "—", t=(f"= {vel.value:+.3g} m/s" if vel else "the engine gives no single-line estimate here"),
                                         ti="Engine doppler_estimate_hz of the record (v = −λ f_D / 2, > 0 receding)")
            return True
        if v == "Motion spectrum" and self.state.dsp.route == "cw_sidebands":
            f, x = d("sideband_f_hz"), d("sideband_x_r_m")
            self.w_m1.value = box.format(n="Oscillation frequency (sidebands, estimate)", v=f"{f.value:.3f} Hz" if f else "—", t=f"status {d('sideband_status').value}" if d("sideband_status") else "engine fit",
                                         ti="Engine sideband_f_hz from the Bessel sideband lines")
            self.w_m2.value = box.format(n="Displacement amplitude x_r (estimate)", v=_fmt_m(float(x.value)) if x else "—", t=f"{d('sideband_ambiguity_status').value}" if d("sideband_ambiguity_status") else "engine fit",
                                         ti="Engine sideband_x_r_m = λ β / 4π")
            return True
        if v == "Radar data matrix":
            k, m, tr = d("samples_per_chirp"), d("n_chirps"), d("t_rep_s")
            self.w_m1.value = box.format(n=names[0], v=f"{int(k.value)} × {int(m.value)}" if k and m else "—", t="kept samples × chirps (fast × slow time)", ti="Engine samples_per_chirp × n_chirps of the matrix")
            self.w_m2.value = box.format(n=names[1], v=_fmt_s(tr.value) if tr else "—", t="slow-time step · sets the unambiguous Doppler", ti="Engine t_rep_s: the chirp repetition period")
        elif v == "Range-time map":
            r, m, tr = d("range_resolution_m"), d("n_chirps"), d("t_rep_s")
            self.w_m1.value = box.format(n=names[0], v=f"{r.value:.3f} m" if r else "—", t="c/(2B_eff) · zero padding does not change it", ti="Engine range_resolution_m of the range-time map")
            self.w_m2.value = box.format(n=names[1], v=f"{int(m.value)}" if m else "—", t=f"every {_fmt_s(tr.value)}" if tr else "engine value", ti="Chirps (columns) of the map; one range profile per chirp")
        elif v == "Estimated position":
            m = self._dsp_position_match(pd)
            r = d("range_resolution_m")
            self.w_m1.value = box.format(n=names[0], v=_fmt_m(m[2]) if m else "—", t=f"vs '{self._dsp_match_name(m[1])}' · evaluation only" if m else "needs the simulated truth",
                                         ti="Engine position_rms_error_m of the track against the simulated range of the best-matching target (evaluation only; includes the interpolation bias and the range-Doppler coupling)")
            self.w_m2.value = box.format(n=names[1], v=f"{r.value:.3f} m" if r else "—", t="the track is finer than the cell only by interpolation", ti="Engine range_resolution_m")
        elif v == "Spectrogram":
            r, h = d("stft_resolution_hz"), d("stft_hop_s")
            sg, g = d("stft_segment_s"), d("stft_grid_spacing_hz")
            self.w_m1.value = box.format(n=names[0], v=f"{r.value:.2f} Hz" if r else "—", t=(f"segment {_fmt_s(sg.value)}" if sg else "") + (f" · grid {g.value:.2f} Hz (interpolation)" if g else ""),
                                         ti="Engine stft_resolution_hz = f_s / segment length: zero padding and overlap change the grid, not the cell")
            self.w_m2.value = box.format(n=names[1], v=_fmt_s(h.value) if h else "—", t="hop = segment × (1 − overlap)", ti="Engine stft_hop_s")
        elif disp == "CFAR threshold and detections":
            nc, nt, tc, pf = d("n_detected_cells"), d("n_detected_targets_physical"), d("training_cells"), d("pfa_design")
            self.w_m1.value = box.format(n=names[0], v=f"{int(nc.value)} cells · {int(nt.value)} cluster{'s' if nt and int(nt.value) != 1 else ''}" if nc and nt else "—", t="clusters at a physical range · estimates, not certified",
                                         ti="Engine n_detected_cells / n_detected_targets_physical; a cluster is not necessarily one target")
            self.w_m2.value = box.format(n=names[1], v=f"{int(tc.value)} · {pf.value:g}" if tc and pf else "—", t="design P_fa NOT evaluated on this correlated map",
                                         ti="Engine training_cells (per cell under test) and pfa_design; the engine states the design false-alarm probability is NOT_EVALUATED here")
        elif v == "Displacement" and disp in ("Unwrapped phase", "Wrapped phase"):
            ms, cond = d("max_step_rad"), d("unwrap_condition")
            self.w_m1.value = box.format(n=names[0], v=f"{ms.value:.2f} rad" if ms else "—", t="between two chirps · unwrap safe below π", ti="Engine max_step_rad of the unwrapped phase")
            self.w_m2.value = box.format(n=names[1], v=str(cond.value).replace("_", " ").lower() if cond else "—", t="the data cannot prove the unwrap was right", ti="Engine unwrap_condition (ambiguity status)")
        else:
            return False
        return True

    # ---- figure
    def _dsp_png(self) -> bytes:
        fig = self._fig
        fig.clf()
        if not self.current():
            return self._tx_wrapped_message("Settings changed — press Run to compute the DSP.")
        b = self._dsp_b9()
        if b is not None and (b.status != "EVALUATED" or self._dsp_own_refusal()):
            own = b.status == "REFUSED" or self._dsp_own_refusal()
            up = DSP_BLOCK_NAME.get(self._dsp_upstream(), "")
            return self._tx_wrapped_message(("REFUSED by the model" if own else f"NOT EVALUATED — the {up} block is refused upstream") +
                                            " — no result is shown for this configuration.\nThe engine verdict and an actionable hint are below the plot.")
        if self._dsp_record_view():
            return self._dsp_record_png(self._dsp_display_now())
        pd = self._dsp_view_pd()
        if isinstance(pd, Exception):
            return self._tx_wrapped_message(f"The engine could not evaluate this view: {type(pd).__name__}")
        if pd.status == "NEEDS_RUN":
            return self._tx_wrapped_message("CA-CFAR is not computed yet — a heavy product of declared cost class 'run'.\nSet its controls above and press Run CFAR (a few seconds).\n"
                                            "Nothing is computed by switching views.")
        if pd.status != "EVALUATED":
            pid = self._dsp_pid()
            na = pd.status == "NOT_APPLICABLE"
            if not na and pid == "s9_cfar":
                return self._tx_wrapped_message("The engine REFUSED the CFAR with these settings — no detection is shown.\nThe engine's own reason (usually the sum tolerance for a large power range, "
                                                "see 'Sum tolerance') is in the technical detail below the plot.")
            name = self.dsp_view + (f" · {self._dsp_display_now()}" if self._dsp_display_now() else "")
            return self._tx_wrapped_message(("NOT APPLICABLE — " if na else DSP_LIMIT) + f"{name}: the engine does not produce this view with the present settings." +
                                            ((f"\n{self._dsp_no_route_text()}." if self._dsp_no_route_here(pid) else
                                              f"\nChoose the processing route {self._dsp_route_text(pid)} above to see it.") if na else "") +
                                            "\nThe engine's own reason is in the technical detail below the plot.")
        v, disp = self.dsp_view, self._dsp_display_now()
        if disp == "CFAR threshold and detections":
            return self._dsp_cfar_png(pd)
        if v == "Displacement" and disp in ("Unwrapped phase", "Wrapped phase"):
            return self._dsp_phase_png(pd, disp)
        return {"Range profile": self._dsp_range_png, "Doppler spectrum": self._dsp_doppler_png, "Displacement": self._dsp_disp_png, "Motion spectrum": self._dsp_motion_png,
                "Range-Doppler map": self._dsp_rd_png, "Radar data matrix": self._dsp_matrix_png, "Range-time map": self._dsp_rt_png, "Estimated position": self._dsp_pos_png,
                "Spectrogram": self._dsp_stft_png}[v](pd)

    @staticmethod
    def _dsp_top(n, sec=True, rows=1) -> float:
        """Top of the axes (figure fraction) under an n-line header, `rows` legend rows and (optionally) a secondary top axis."""
        return 1.0 - (0.19 * n + 0.1 + 0.21 * rows + 0.1 + (0.6 if sec else 0.05)) / DSP_FIG_H

    @staticmethod
    def _dsp_series(pd, prefix):
        return next((s for s in pd.series if s.name.startswith(prefix)), None)

    @staticmethod
    def _dsp_peaks(x, y, floor_db=-35.0):
        """Local maxima of the engine profile within floor_db of its strongest line (display peak picking, not an engine estimate)."""
        y = np.asarray(y, dtype=float)
        ref = float(np.max(y))
        i = [k for k in range(1, len(y) - 1) if y[k] >= y[k - 1] and y[k] > y[k + 1] and y[k] > ref * 10 ** (floor_db / 20.0)]
        return [(float(x[k]), float(y[k])) for k in i]

    def _dsp_truth_ranges(self):
        """Configured (simulated truth) mean range of every enabled target over the record: R0, plus v·T_obs/2 for a constant-velocity target."""
        t_obs = float(self.state.record.n_samples) / float(self.state.record.fs_hz)
        out = []
        for tg in self.state.targets.enabled:
            r = float(tg.range_m) + (0.5 * float(tg.velocity_mps) * t_obs if tg.motion == "constant_velocity" else 0.0)
            out.append((tg.name, r))
        return out

    def _dsp_sfcw_range_png(self, pd) -> bytes:
        """Increment 10B.4: the SFCW range profile (routes sfcw_profile / sfcw_displacement): the engine's inverse DFT across the steps, with the engine's own peaks, resolution cell and unambiguous
        range; the configured ranges are labelled simulated truth. Display arithmetic only (dB)."""
        fig = self._fig
        ax = fig.add_subplot(111)
        s = pd.series[0]
        x, y = np.asarray(s.x, dtype=float), np.real(np.asarray(s.y))
        db = lambda v: 20.0 * np.log10(np.maximum(np.real(v), 1e-7))
        top = float(np.max(db(y)))
        ax.plot(x, db(y), color=IN_C, lw=1.8, label="SFCW range profile (engine inverse DFT across the steps)")
        ax.set_ylim(top - 75.0, top + 8.0)
        ua = pd.derived["unambiguous_range_m"].value
        for k, (nm, r) in enumerate(self._dsp_truth_ranges()):
            if r <= x[-1]:
                ax.axvline(r, color=THEORY_C, ls=":", lw=1.5, label="configured range (simulated truth)" if k == 0 else None)
                ax.text(r, top - 73.5, f" {nm}: {r:.2f} m (truth)", rotation=90, va="bottom", ha="right", fontsize=8.2, color=THEORY_C)
        for m in pd.markers:
            if m.role == "estimate":
                mx, my = np.asarray(m.x, dtype=float), db(np.asarray(m.y, dtype=float))
                ax.plot(mx, my, "v", color=DSP_EST_C, ms=8, label="profile peaks (engine, estimates)")
                for a_, b_ in zip(mx, my):
                    ax.annotate(f"{a_:.2f} m", (a_, b_), xytext=(4, 7), textcoords="offset points", fontsize=8.8, color=DSP_EST_C, weight="bold")
        for r_ in pd.regions:
            ax.axvspan(r_.x0, r_.x1, color="#e8f3ea", alpha=0.7, zorder=0, label="resolution cell at the strongest peak")
        ax.axvline(ua, color="#c92a2a", ls="--", lw=1.2, label=f"unambiguous range c/(2Δf) = {ua:.2f} m")
        ax.set_xlim(0.0, max(float(x[-1]), ua))
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=8.4)
        self._tx_axes_style(ax, "Range R (m)", "Amplitude (dB re 1 V)")
        d = lambda n: pd.derived[n].value
        n = self._tgt_head(f"Inverse DFT across the {int(d('sfcw_n_steps'))} frequency steps of Δf = {_fmt_hz(d('sfcw_step_hz'))} ({d('window')} window) · resolution c/(2NΔf) = {d('resolution_cell_m'):.3f} m "
                           f"· unambiguous range c/(2Δf) = {ua:.2f} m: a target beyond it folds onto a nearer range · zero padding ×{d('zero_padding_factor'):g} only interpolates (grid {_fmt_m(d('bin_spacing_m'))}) "
                           "· I/Q record, positive ranges", "peaks are not all targets")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, 2), bottom=0.11, left=0.07, right=0.97)

    def _dsp_range_png(self, pd) -> bytes:
        if self.state.generator.kind == "sfcw":
            return self._dsp_sfcw_range_png(pd)
        fig = self._fig
        ax = fig.add_subplot(111)
        sm, sc = self._dsp_series(pd, "mean over chirps"), self._dsp_series(pd, "selected chirp")
        db = lambda y: 20.0 * np.log10(np.maximum(np.real(y), 1e-7))
        top = float(np.max(db(sm.y)))
        kc, mc = self._dsp_pv(pd, "selected_chirp"), self._dsp_n_chirps()
        ax.plot(sc.x, db(sc.y), color="#c9d1db", lw=1.0,
                label=f"selected chirp {int(kc.value)}" + (f" of {mc}" if mc else "") + (" (middle, default)" if self.dsp_chirp is None else "") if kc else "one chirp")
        ax.plot(sm.x, db(sm.y), color=IN_C, lw=1.8, label="mean over the chirps (engine range profile)")
        ax.set_ylim(top - 75.0, top + 8.0)
        tr = self._dsp_truth_ranges()
        xmax = min(float(sm.x[-1]), max(2.2, 1.3 * max([r for _n, r in tr] + [0.5])))
        ax.set_xlim(0.0, xmax)
        for k, (nm, r) in enumerate(tr):
            ax.axvline(r, color=THEORY_C, ls=":", lw=1.5, label="configured range (simulated truth)" if k == 0 else None)
            ax.text(r, top - 73.5, f" {nm}: {r:.2f} m (truth)", rotation=90, va="bottom", ha="right", fontsize=8.2, color=THEORY_C)
        pk = [(x, y) for x, y in self._dsp_peaks(sm.x, np.real(sm.y)) if x <= xmax]
        if pk:
            ax.plot([p[0] for p in pk], [float(db(np.array([p[1]]))[0]) for p in pk], "v", color=DSP_EST_C, ms=8, label="observed peaks (estimates)")
            for x, y in pk:
                ax.annotate(f"{x:.2f} m", (x, float(db(np.array([y]))[0])), xytext=(4, 7), textcoords="offset points", fontsize=8.8, color=DSP_EST_C, weight="bold")
        for r_ in pd.regions:
            ax.axvspan(r_.x0, r_.x1, color="#e8f3ea", alpha=0.7, zorder=0, label="resolution cell at the strongest line")
        for vl in pd.vlines:
            if vl.name.startswith("declared"):
                ax.axvline(vl.x, color=MODEL_C, ls="--", lw=1.3, label="declared range of the followed bin (a setting, not an estimate)")
        k = float(pd.derived["range_bin_spacing_m"].value) / float(pd.derived["range_grid_spacing_hz"].value)         # m per Hz: the engine grid of this plot, R = c f_b / (2 S)
        sec = ax.secondary_xaxis("top", functions=(lambda R: R / k, lambda f: f * k))
        sec.set_xlabel("Beat frequency f_b (Hz) = 2 S R / c", fontsize=9.5, color="#4a5565")
        sec.tick_params(colors="#6b7685", labelsize=9)
        sec.spines["top"].set_color("#c9d1db")
        self._tx_axes_style(ax, "Range R (m)", "Amplitude (dB re 1 V)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.2), ncol=3, frameon=False, fontsize=8.4)
        d = lambda n: pd.derived[n].value
        iq = self._dsp_iq()
        be = self._dsp_d("bandwidth_effective_hz")
        st0 = self.state
        full = st0.propagation.c_mps / (2.0 * st0.generator.bandwidth_hz) if st0.generator.bandwidth_hz else None    # display arithmetic: the full-sweep limit, for comparison only
        n = self._tgt_head(f"Spectrum of the digitized samples ({d('window')} window, {int(d('samples_per_chirp'))} kept samples per chirp) · resolution c/(2B_eff) = {d('range_resolution_m'):.3f} m"
                           + (f" with B_eff = |S|·T_keep = {_fmt_hz(be.value)} swept by the kept samples (the full {_fmt_hz(st0.generator.bandwidth_hz)} sweep would give {full:.3f} m)" if be and full else "")
                           + ", "
                           f"FFT {int(d('n_fft'))} only interpolates (grid {_fmt_m(d('range_bin_spacing_m'))}) · "
                           + ("I/Q record: signed f_b kept, positive half shown" if iq else "real record: only |f_b| observed (sign by convention −sign(S))") +
                           f" · beats above f_s/2 fold: R_max = {_fmt_m(d('range_max_m'))}", "peaks are not all targets")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, True, 2), bottom=0.11, left=0.07, right=0.97)

    def _dsp_doppler_png(self, pd) -> bytes:
        fig = self._fig
        ax = fig.add_subplot(111)
        s = pd.series[0]
        x = np.asarray(s.x)
        y = np.real(np.asarray(s.y))
        kind = self.state.generator.kind
        lim = min(15.0, float(np.max(np.abs(x))))
        ax.plot(x, y, "o-", color=IN_C, lw=1.4, ms=4, label="Doppler spectrum of the followed range bin" if kind in ("sawtooth", "triangle") else
                ("Doppler spectrum of the CW record" if kind == "cw" else "Doppler spectrum of the SFCW sweep-to-sweep phasor"))
        k = 0
        for vl in pd.vlines:
            if vl.role == "truth" and abs(vl.x) <= lim:
                nm = vl.name.replace("mean simulated Doppler ", "")
                ax.axvline(vl.x, color=THEORY_C, ls=":", lw=1.5, label="configured mean Doppler of each target (simulated truth)" if k == 0 else None)
                k += 1
        for m in pd.markers:
            if m.role == "estimate":
                ax.plot(m.x, m.y, "v", color=DSP_EST_C, ms=9, label="estimated Doppler line (estimate)")
                v, cell = pd.derived.get("velocity_estimate_mps"), pd.derived.get("doppler_resolution_hz")
                inside = cell is not None and cell.value and abs(float(m.x[0])) < float(cell.value)
                ax.annotate((f"|f_D| < {_fmt_doppler(cell.value)} (below one cell)" if inside else
                             _fmt_doppler(m.x[0], True) + (f" = {_fmt_speed(v.value, True)}" if v is not None else "")), (float(m.x[0]), float(m.y[0])), xytext=(12, -4),
                            textcoords="offset points", fontsize=9, color=DSP_EST_C, weight="bold")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(0.0, float(np.max(y)) * 1.3)
        if s.x2 is not None:
            x2 = np.asarray(s.x2, dtype=float)
            a = (x2[-1] - x2[0]) / (x[-1] - x[0])
            b = x2[0] - a * x[0]
            sec = ax.secondary_xaxis("top", functions=(lambda f: a * f + b, lambda v_: (v_ - b) / a))
            sec.set_xlabel("Radial speed v (m/s) = −λ f_D / 2  (> 0 receding)", fontsize=9.5, color="#4a5565")
            sec.tick_params(colors="#6b7685", labelsize=9)
            sec.spines["top"].set_color("#c9d1db")
        self._tx_axes_style(ax, "Doppler frequency f_D (Hz)", "Amplitude (V)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.2), ncol=3, frameon=False, fontsize=8.6)
        d = lambda n: pd.derived[n].value
        nyq = pd.derived.get("doppler_unambiguous_hz")
        grid = pd.derived.get("grid_spacing_hz")
        if "selected_bin_range_m" in pd.derived:
            n = self._tgt_head(f"Slow-time FFT of the followed range bin ({d('selected_bin_range_m'):.2f} m, window {d('window')}) over {int(d('n_chirps'))} chirps · Doppler cell 1/(M T_rep) = "
                               f"{d('doppler_resolution_hz'):.2f} Hz (unchanged by zero padding) · FFT {len(x)} points, grid {d('grid_spacing_hz'):.3g} Hz · axis zoomed to ±{lim:g} Hz of the ±{nyq.value:.1f} Hz unambiguous span · an oscillation of a few Hz in "
                               "a record of half a second is about one period, not a steady speed", "resolution limited")
        else:           # Increment 10B.4: CW and SFCW records have no range bin to follow
            what = ("complex CW record (I/Q phase of the single carrier)" if kind == "cw" else "phasor of the settled dwells of each SFCW sweep, sweep by sweep")
            n = self._tgt_head(f"FFT of the {what}, window {d('window')}, T_obs = {_fmt_s(d('observation_time_s'))} · Doppler cell 1/T_obs = {d('doppler_resolution_hz'):.3g} Hz (unchanged by zero padding) · "
                               f"FFT {len(x)} points" + (f", grid {grid.value:.3g} Hz" if grid is not None else "") + f" · axis ±{lim:g} Hz of the ±{nyq.value:.1f} Hz unambiguous span · no range bin is followed", "resolution limited")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n), bottom=0.11, left=0.07, right=0.97)

    def _dsp_tname(self, tid) -> str:
        return next((t.name for t in self.state.targets.targets if t.id == tid), tid)

    def _dsp_disp_png(self, pd) -> bytes:
        fig = self._fig
        axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]})
        est = self._dsp_series(pd, "estimated displacement")
        for s in pd.series:
            if s.role == "truth":
                axes[0].plot(s.x, s.y * 1e3, color="#9aa4b1", ls=":", lw=1.4 + (0.6 if "t1" in s.name else 0))
        axes[0].plot([], [], color="#9aa4b1", ls=":", lw=1.6, label="simulated displacement of each target, mean removed (truth)")
        axes[0].plot(est.x, est.y * 1e3, "o-", color=DSP_EST_C, lw=1.8, ms=4, label="displacement estimated from the phase (estimate)")
        res = self._dsp_series(pd, "estimate minus")
        axes[1].plot(res.x, res.y * 1e3, "o-", color=OUT_C, lw=1.2, ms=3, label="estimate − simulated, oscillating target")
        self._tx_axes_style(axes[0], "", "Displacement (mm)")
        axes[0].tick_params(labelbottom=False)
        self._tx_axes_style(axes[1], "Time t (s)", "Difference (mm)")
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.6)
        axes[1].legend(loc="upper right", frameon=False, fontsize=8.4)
        fs = self._dsp_motion_status()
        per = self._dsp_d("periods_observed")
        kind = self.state.generator.kind
        what = {"cw": "Phase of the complex CW record, sample by sample", "sfcw": "Phase of the SFCW profile bin, sweep by sweep"}.get(kind, "Phase of the followed range bin, chirp by chirp")
        n = self._tgt_head(what + " (x = −λ φ / 4π, unwrapped) · the grey curves include the other targets and are NOT part of the estimate · "
                           + (f"observed {per.value:.1f} period of the oscillation in the record" if per else "few periods in the record") + (f" · engine status: {fs.upper()}" if fs else ""),
                           "needs ≥ 3 periods")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, 1), bottom=0.11, left=0.07, right=0.97, hspace=0.1)

    def _dsp_sideband_png(self, pd) -> bytes:
        """Increment 10B.4: route cw_sidebands. The engine's sideband lines |J_k(beta)| of the I/Q CW record at multiples of the oscillation frequency, the simulated frequency as truth, and the
        engine's fitted frequency / displacement amplitude as estimates (DC-immune route). Display arithmetic only (mm)."""
        fig = self._fig
        ax = fig.add_subplot(111)
        s = pd.series[0]
        x, y = np.asarray(s.x, dtype=float), np.real(np.asarray(s.y))
        ax.vlines(x, 0.0, y, color=IN_C, lw=2.2, label="sideband line magnitudes |J_k| (V), engine fit input")
        ax.plot(x, y, "o", color=IN_C, ms=5)
        for v in pd.vlines:
            if v.role == "truth":
                ax.axvline(float(v.x), color=THEORY_C, ls=":", lw=1.6, label="simulated oscillation frequency f_m (truth)")
                ax.axvline(-float(v.x), color=THEORY_C, ls=":", lw=1.0)
        d = lambda n: pd.derived.get(n)
        fm = d("sideband_f_hz")
        if fm is not None and fm.value is not None:
            ax.axvline(float(fm.value), color=DSP_EST_C, ls="--", lw=1.4, label=f"fitted oscillation frequency {float(fm.value):.3f} Hz (estimate)")
        ax.set_ylim(0.0, float(np.max(y)) * 1.3)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.6)
        self._tx_axes_style(ax, "Frequency offset from the carrier line (Hz)", "Line magnitude |J_k| (V)")
        xr, beta, st_, am = d("sideband_x_r_m"), d("sideband_beta_rad"), d("sideband_status"), d("sideband_ambiguity_status")
        n = self._tgt_head("Sideband lines of the complex CW record at multiples of f_m (route cw_sidebands, immune to the static DC line) · fitted displacement amplitude "
                           + (f"x_r = {_fmt_m(float(xr.value))}" if xr is not None and xr.value is not None else "x_r unavailable") + (f", β = 4π x_r/λ = {float(beta.value):.3f} rad" if beta is not None and beta.value is not None else "")
                           + (f" · engine status {str(st_.value)} / {str(am.value)}" if st_ is not None and am is not None else ""), "estimates from the sidebands")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, 2), bottom=0.11, left=0.07, right=0.97)

    def _dsp_motion_png(self, pd) -> bytes:
        if self.state.dsp.route == "cw_sidebands":
            return self._dsp_sideband_png(pd)
        fig = self._fig
        ax = fig.add_subplot(111)
        s = pd.series[0]
        ax.plot(s.x, s.y * 1e3, "o-", color=IN_C, lw=1.5, ms=3.5, label="spectrum of the estimated displacement (zero-padded grid)")
        for m in pd.markers:
            col = {"truth": THEORY_C, "estimate": DSP_EST_C}.get(m.role, MODEL_C)
            if m.role == "truth":
                ax.axvline(float(m.x[0]), color=THEORY_C, ls=":", lw=1.6, label="simulated oscillation frequency (truth)")
            elif m.name == "spectral peak":
                # frequency only: the engine's interpolated peak amplitude comes from its own interpolation and is not a point of the plotted zero-padded curve
                ax.axvline(float(m.x[0]), color=col, ls="-.", lw=1.4, label=f"spectral peak frequency {float(m.x[0]):.2f} Hz (engine, interpolated estimate)")
            else:
                ax.axvline(float(m.x[0]), color=col, ls="--", lw=1.4, label="fitted oscillation frequency (estimate)")
        fr = pd.derived["frequency_resolution_hz"].value
        ax.axvspan(0.0, fr, color="#fdecec", alpha=0.7, zorder=0, label=f"below the resolution 1/T_obs = {fr:.2f} Hz")
        ax.set_xlim(0.0, 12.0)
        self._tx_axes_style(ax, "Motion frequency (Hz)", "Displacement amplitude (mm)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.6)
        fit_p, fs = self._dsp_pv(pd, "fit_periods"), self._dsp_motion_status()
        n = self._tgt_head(f"Spectrum of the estimated displacement, resolution 1/T_obs = {fr:.2f} Hz (zero padding only interpolates: grid {pd.derived['grid_spacing_hz'].value:.2f} Hz) · "
                           + (f"{fit_p.value:.1f} period observed" if fit_p else "few periods observed") + (f" · fit status {fs.upper()}" if fs else "") +
                           " · a line below 3 resolution cells overlaps the DC lobe: its bias is not evaluated", "slow motion needs a long record")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, 3), bottom=0.11, left=0.07, right=0.97)

    def _dsp_rd_png(self, pd) -> bytes:
        fig = self._fig
        ax = fig.add_subplot(111)
        im = pd.images[0]
        z = np.abs(np.asarray(im.z))
        dyn = float(self._dsp_pv(pd, "color_range_db").value[1] - self._dsp_pv(pd, "color_range_db").value[0]) if self._dsp_pv(pd, "color_range_db") else 60.0
        zdb = 20.0 * np.log10(np.maximum(z / float(np.max(z)), 1e-9))
        mesh = ax.pcolormesh(np.asarray(im.x), np.asarray(im.y), zdb, shading="auto", cmap="viridis", vmin=-abs(dyn), vmax=0.0, rasterized=True)
        cb = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.03)
        cb.set_label("dB re strongest cell", fontsize=9.5, color="#4a5565")
        cb.ax.tick_params(labelsize=9)
        for m in pd.markers:
            if m.role == "estimate":
                ax.plot(m.x, m.y, "v", color="#ffffff", mec=DSP_EST_C, mew=1.6, ms=10, label="map peaks (estimates)")
            elif m.role == "truth":
                ax.plot(m.x, m.y, "o", mfc="none", mec="#ffffff", mew=1.5, ms=11)
        ax.plot([], [], "o", mfc="none", mec="#6b7685", mew=1.5, ms=9, label="configured position (simulated truth)")
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        ax.legend(uniq.values(), uniq.keys(), loc="lower left", bbox_to_anchor=(0, 1.2), ncol=2, frameon=False, fontsize=8.8)
        xl = 15.0
        ax.set_xlim(-xl, xl)
        ax.set_ylim(0.0, 2.4)
        vr, dr = self._dsp_pv(pd, "velocity_resolution_mps"), self._dsp_pv(pd, "doppler_resolution_hz")
        if vr and dr:
            kv = float(vr.value) / float(dr.value)
            sec = ax.secondary_xaxis("top", functions=(lambda f: -kv * f, lambda v_: -v_ / kv))
            sec.set_xlabel("Radial speed v (m/s)  (> 0 receding)", fontsize=9.5, color="#4a5565")
            sec.tick_params(colors="#6b7685", labelsize=9)
            sec.spines["top"].set_color("#c9d1db")
        sec.spines["top"].set_color("#c9d1db")
        self._tx_axes_style(ax, "Doppler frequency f_D (Hz)", "Range R (m)")
        ax.grid(False)
        d = lambda n_: pd.derived[n_].value
        n = self._tgt_head(f"2-D FFT over fast time and slow time ({int(d('n_chirps'))} chirps) · range cell {_fmt_m(d('range_resolution_m'))}, velocity cell {_fmt_speed(d('velocity_resolution_mps'))} · "
                           f"zoom of the full map (Doppler ±{xl:g} Hz, range 0–2.4 m) · weaker targets are masked by the leakage of a strong one", "zero padding only smooths")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n), bottom=0.11, left=0.07, right=0.93)      # room for the colorbar ticks and its dB label


class _Dsp10b2Mixin:
    """Figures of Increment 10B.2 (the four added mandatory DSP views and the optional products). Engine arrays are only scaled for display (dB, magnitude / I / Q of a complex
    array, axis windows, wrap of the engine's unwrapped phase); no estimate, no detection and no CFAR is computed here."""

    @staticmethod
    def _dsp_rep_apply(z, rep):
        z = np.asarray(z)
        if rep == "I":
            return np.real(z), "In-phase I (V)", True
        if rep == "Q":
            return np.imag(z), "Quadrature Q (V)", True
        if rep == "mag":
            return np.abs(z), "Magnitude (V)", False
        return np.real(z), "Signed ADC level (V)", True

    @staticmethod
    def _dsp_db(z, floor=1e-12):
        z = np.abs(np.asarray(z, dtype=float))
        return 20.0 * np.log10(np.maximum(z / max(float(np.max(z)), floor), 1e-9))

    def _dsp_ylim_range(self, pd=None):
        tr = [r for _n, r in self._dsp_truth_ranges()]
        return max(2.2, 1.3 * max(tr + [0.5]))

    def _dsp_matrix_png(self, pd) -> bytes:
        fig = self._fig
        ax = fig.add_subplot(111)
        im = pd.images[0]
        z = np.asarray(im.z)
        x, y = np.asarray(im.x, dtype=float), np.asarray(im.y, dtype=float)
        rep = self._dsp_rep_now()
        q, lab, signed = self._dsp_rep_apply(z, rep)
        tr_ = self._dsp_pv(pd, "t_rep_s")
        dx = float(tr_.value) if tr_ else (float(x[1] - x[0]) if x.size > 1 else 1.0)
        dy = float(y[1] - y[0]) if y.size > 1 else 1.0
        vmax = float(np.max(np.abs(q))) or 1.0
        mesh = ax.imshow(q, origin="lower", aspect="auto", interpolation="nearest", cmap="RdBu_r" if signed else "viridis", vmin=-vmax if signed else 0.0, vmax=vmax,
                         extent=[x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2])
        cb = fig.colorbar(mesh, ax=ax, pad=0.1, fraction=0.03)
        cb.set_label(lab + (" · symmetric about 0" if signed else " · from 0"), fontsize=9.5, color="#4a5565")
        cb.ax.tick_params(labelsize=9)
        fs = self._dsp_d("record_fs_hz")
        sec = ax.secondary_xaxis("top", functions=(lambda t: (t - x[0]) / dx, lambda m: m * dx + x[0]))
        sec.set_xlabel("Chirp index m (slow time)", fontsize=9.5, color="#4a5565")
        sec.tick_params(colors="#6b7685", labelsize=9)
        sec.spines["top"].set_color("#c9d1db")
        if fs:
            sy = ax.secondary_yaxis("right", functions=(lambda t: t * float(fs.value), lambda n: n / float(fs.value)))
            sy.set_ylabel("Sample n inside the chirp (fast time)", fontsize=9.5, color="#4a5565")
            sy.tick_params(colors="#6b7685", labelsize=9)
        self._tx_axes_style(ax, "Slow time: start of the kept window of each chirp (s)", "Fast time inside the kept window (s)")
        ax.grid(False)
        d = lambda n_: pd.derived[n_].value
        iq = np.iscomplexobj(z)
        n = self._tgt_head(f"Digitized samples as a matrix: {int(d('n_chirps'))} columns = chirps (slow time, step T_rep = {_fmt_s(d('t_rep_s'))}), {int(d('n_fast'))} rows = the kept samples of each chirp "
                           f"(fast time, step 1/f_s) · colour = {lab} · " + ("I/Q record: choose I, Q or the magnitude" if iq else "real record: signed levels; the magnitude discards the sign") +
                           " · samples excluded around the sweep restart are not in the matrix and nothing is interpolated", "acquired samples, not a grid")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, True, 0), bottom=0.11, left=0.07, right=0.93)

    def _dsp_record_png(self, disp) -> bytes:
        fig = self._fig
        fs = self._dsp_d("record_fs_hz")
        if disp == "Digitized IF vs time":
            t, s = self._dsp_arr("record_t_s"), self._dsp_arr("record_samples")
            if t is None or s is None:
                return self._tx_wrapped_message("The engine holds no digitized record for this configuration.")
            rep = self._dsp_rep_now()
            q, lab, _signed = self._dsp_rep_apply(s, rep)
            axes = fig.subplots(2, 1)
            tr_, dp = self._dsp_d("t_rep_s"), self.state.dsp
            z_end = float(t[0]) + (3.2 * float(tr_.value) if tr_ else 0.04 * float(t[-1] - t[0]) / 0.5)
            for k, ax in enumerate(axes):
                sel = np.ones_like(t, dtype=bool) if k == 0 else (t <= z_end)
                ax.plot(t[sel], q[sel], color=IN_C, lw=0.8 if k == 0 else 1.2, marker="." if k else None, ms=3, label="digitized IF samples (ADC output levels)")
                if tr_ and dp.keep_start_s is not None and dp.keep_stop_s is not None:
                    mrep = int(round(float(self._dsp_d("n_chirps").value))) if self._dsp_d("n_chirps") else 0
                    for m in range(mrep):
                        t0 = m * float(tr_.value) + float(dp.keep_start_s)
                        if k == 1 and t0 > z_end:
                            break
                        ax.axvspan(t0, m * float(tr_.value) + float(dp.keep_stop_s), color="#dff0e3", alpha=0.85, zorder=0, label="samples kept by the DSP in each chirp" if m == 0 else None)
                self._tx_axes_style(ax, "Time t (s)" if k else "", lab)
            axes[1].set_xlim(float(t[0]), z_end)
            axes[0].set_title("whole record", fontsize=9.5, color="#4a5565", loc="left")
            axes[1].set_title(f"zoom on the first chirps (the dots are the acquired samples{f', f_s = {_fmt_hz(fs.value)}' if fs else ''})", fontsize=9.5, color="#4a5565", loc="left")
            axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncol=2, frameon=False, fontsize=8.6)
            n = self._tgt_head("The digitized IF record that every estimator receives (output levels of the converter, not volts at the input) · white gaps between green bands: sweep restart and idle time "
                               "excluded by the kept window · " + ("I/Q record" if np.iscomplexobj(s) else "real record: only the signed beat samples") +
                               " · the record length and sampling frequency are set in the ADC scope", "acquired samples")
            self._tx_footer()
            return self._tx_png_bytes(top=self._dsp_top(n, False, 1) - 0.04, bottom=0.1, left=0.07, right=0.97, hspace=0.42)
        f, a = self._dsp_arr("record_spectrum_freq_hz"), self._dsp_arr("record_spectrum_amplitude_v")
        if f is None or a is None:
            return self._tx_wrapped_message("The engine could not evaluate the record spectrum for this configuration (see the technical detail).")
        ax = fig.add_subplot(111)
        db = 20.0 * np.log10(np.maximum(a, 1e-7))
        top = float(np.max(db))
        ax.plot(f, db, color=IN_C, lw=1.2, label="amplitude spectrum of the digitized record")
        nyq = float(fs.value) / 2.0 if fs else float(np.max(np.abs(f)))
        ax.axvline(nyq, color="#c92a2a", ls="--", lw=1.1, label="Nyquist frequency f_s/2")
        if np.min(f) < 0:
            ax.axvline(-nyq, color="#c92a2a", ls="--", lw=1.1)
        cand = [p for p in sorted(self._dsp_peaks(f, a, floor_db=-40.0), key=lambda p: -p[1]) if abs(p[0]) > 3.0 * float(np.median(np.abs(np.diff(f))))]
        pk = []
        for p in cand:                     # the strongest lines, at least 4 % of the span apart so that their labels do not overlap
            if all(abs(p[0] - q[0]) > 0.04 * float(np.max(f) - np.min(f)) for q in pk):
                pk.append(p)
            if len(pk) == 4:
                break
        if pk:
            ax.plot([p[0] for p in pk], [20.0 * np.log10(max(p[1], 1e-7)) for p in pk], "v", color=DSP_EST_C, ms=8, label="observed lines (estimates)")
            for x_, y_ in pk:
                ax.annotate(_fmt_hz(abs(x_)) if np.min(f) >= 0 else f"{x_:+.0f} Hz", (x_, 20.0 * np.log10(max(y_, 1e-7))), xytext=(4, 7), textcoords="offset points", fontsize=8.8, color=DSP_EST_C, weight="bold")
        ax.set_ylim(top - 90.0, top + 8.0)
        ax.set_xlim(float(np.min(f)), float(np.max(f)))
        self._tx_axes_style(ax, "Frequency f (Hz)", "Amplitude (dB re 1 V)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.6)
        b9 = self._dsp_b9()
        res = b9.derived.get("record_spectrum_resolution_hz")
        nf = b9.derived.get("record_spectrum_n_fft")
        n = self._tgt_head(f"Spectrum of the whole digitized record ({self.state.dsp.window if self.state.dsp.route != 'none' else 'hann'} window, FFT {int(nf.value) if nf is not None else ''}) · resolution "
                           f"1/T_obs = {res.value:.2f} Hz, zero padding only interpolates · " + ("I/Q record: signed frequencies" if np.min(f) < 0 else "real record: one-sided, only |f_b| is observed (sign by convention)") +
                           " · beats above f_s/2 fold to a wrong frequency", "frequency, not range")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, 1), bottom=0.11, left=0.07, right=0.97)

    def _dsp_rt_png(self, pd) -> bytes:
        fig = self._fig
        ax = fig.add_subplot(111)
        disp = self._dsp_display_now()
        im = pd.images[0]
        zdb = self._dsp_db(im.z)
        x, y = np.asarray(im.x, dtype=float), np.asarray(im.y, dtype=float)
        dyn = 60.0
        mesh = ax.pcolormesh(x, y, zdb, shading="auto", cmap="viridis", vmin=-dyn, vmax=0.0, rasterized=True)
        cb = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.03)
        cb.set_label("amplitude, dB re strongest cell (60 dB range)", fontsize=9.5, color="#4a5565")
        cb.ax.tick_params(labelsize=9)
        ymax = min(float(y[-1]), self._dsp_ylim_range())
        ax.set_ylim(0.0, ymax)
        ax.set_xlim(float(x[0]), float(x[-1]))
        trk = self._dsp_series(pd, "estimated peak track")
        if disp != "Intensity only" and trk is not None:
            ax.plot(trk.x, trk.y, "v", color="#ffffff", mec=DSP_EST_C, mew=1.6, ms=7, label="strongest peak of each chirp, refined (tracked trajectory, estimate)")
        if disp == "With simulated truth too":
            for k, s in enumerate([s for s in pd.series if s.role == "truth"]):
                ax.plot(s.x, s.y, color="#e5e9f0", ls=":", lw=1.8, label="simulated range of each target (truth)" if k == 0 else None)
                ax.text(float(s.x[0]) + 0.004, float(s.y[0]) + 0.02, self._dsp_tname(s.name.replace("simulated range ", "").strip()), color="#ffffff", fontsize=8.5, va="bottom", ha="left",
                        bbox=dict(boxstyle="round,pad=0.12", fc="#1f2937", ec="none", alpha=0.65))
        if disp != "Intensity only":
            h, l = ax.get_legend_handles_labels()
            if h:
                ax.legend(h, l, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.8)
        self._tx_axes_style(ax, "Slow time t (centre of the kept window of each chirp) (s)", "Range R (m)")
        ax.grid(False)
        d = lambda n_: pd.derived[n_].value
        n = self._tgt_head(f"Range profiles of every chirp stacked along slow time ({int(d('n_chirps'))} chirps, range cell c/(2B_eff) = {d('range_resolution_m'):.3f} m, zero padding only interpolates) · "
                           f"the colour is the echo AMPLITUDE (intensity); " + {"Intensity only": "no trajectory is drawn",
                                                                                "With tracked peak (estimate)": "the markers are a separate estimate: ONE peak per chirp, a trajectory, not the intensity",
                                                                                "With simulated truth too": "markers: estimate · dotted lines: simulated truth, for comparison only"}[disp] +
                           f" · zoom to 0–{ymax:.1f} m of the full range axis", "intensity ≠ trajectory")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, 1 if disp != "Intensity only" else 0), bottom=0.11, left=0.07, right=0.93)

    def _dsp_pos_png(self, pd) -> bytes:
        fig = self._fig
        axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]})
        est = self._dsp_series(pd, "estimated position")
        truth = [s for s in pd.series if s.role == "truth"]
        m = self._dsp_position_match(pd)
        for k, s in enumerate(truth):
            on = m is not None and s is m[1]
            axes[0].plot(s.x, s.y, color="#9aa4b1", ls=":", lw=2.0 if on else 1.3, label="simulated range of each target (truth)" if k == 0 else None)
            axes[0].text(float(s.x[0]), float(s.y[0]) + 0.025, self._dsp_tname(s.name.replace("simulated range ", "").strip()), color=THEORY_C, fontsize=8.5, va="bottom", ha="left")
        axes[0].plot(est.x, est.y, "o", color=DSP_EST_C, ms=4.5, label="range of the strongest peak of each chirp, refined (estimate)")
        ok = np.isfinite(np.asarray(est.y, dtype=float))
        if m is not None:
            err = np.asarray(est.y, dtype=float) - np.asarray(m[1].y, dtype=float)
            axes[1].plot(est.x, err * 1e3, "o-", color=OUT_C, lw=1.2, ms=3, label=f"estimate − simulated range of '{self._dsp_match_name(m[1])}' (evaluation only)")
            axes[1].axhline(0.0, color="#c9d1db", lw=1.0)
            axes[1].legend(loc="upper right", frameon=False, fontsize=8.4)
        self._tx_axes_style(axes[0], "", "Range R (m)")
        axes[0].tick_params(labelbottom=False)
        self._tx_axes_style(axes[1], "Time t (s)", "Difference (mm)")
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.6)
        r = pd.derived["range_resolution_m"].value
        n = self._tgt_head("Radar-derived range along the line of sight, chirp by chirp: absolute (R = c f_b / 2S, from the beat frequency) within the range cell "
                           f"({r:.3f} m) and the interpolation, unlike the displacement view, which is only a relative phase · the track follows ONE peak (the strongest); the other simulated "
                           "ranges are not estimated · truth is drawn after the estimate and never feeds it", "one peak only")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, 1), bottom=0.11, left=0.07, right=0.93, hspace=0.1)

    def _dsp_stft_png(self, pd) -> bytes:
        fig = self._fig
        ax = fig.add_subplot(111)
        im = pd.images[0]
        zdb = self._dsp_db(im.z)
        x, y = np.asarray(im.x, dtype=float), np.asarray(im.y, dtype=float)
        dyn = float(self.dsp_stft_db)
        mesh = ax.pcolormesh(x, y, zdb, shading="auto", cmap="viridis", vmin=-dyn, vmax=0.0, rasterized=True)
        cb = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.03)
        cb.set_label(f"STFT amplitude, dB re strongest cell ({dyn:g} dB range)", fontsize=9.5, color="#4a5565")
        cb.ax.tick_params(labelsize=9)
        theory = [s for s in pd.series if s.role == "theory"]
        signed = float(np.min(y)) < 0
        for k, s in enumerate(theory):
            yy = np.asarray(s.y, dtype=float) if signed else np.abs(np.asarray(s.y, dtype=float))
            ax.plot(s.x, yy, color="#e5e9f0", ls=":", lw=1.6, label=("theoretical beat frequency of each target (simulated scene)" if signed else "theoretical |beat frequency| of each target (simulated scene)") if k == 0 else None)
            ax.text(float(s.x[0]) + 0.004, float(yy[0]) + 12.0, self._dsp_tname(s.name.replace("theory beat ", "").replace("theory Doppler ", "").strip()), color="#ffffff", fontsize=8.3, va="bottom",
                    ha="left", bbox=dict(boxstyle="round,pad=0.12", fc="#1f2937", ec="none", alpha=0.65))
        rg = self._dsp_series(pd, "estimated ridge")
        if rg is not None:
            ax.plot(rg.x, rg.y, "o", color="#ffffff", mec=DSP_EST_C, mew=1.5, ms=5.5, label="estimated ridge: strongest line of each segment (estimate)")
        allf = np.concatenate([np.abs(np.asarray(s.y, dtype=float)) for s in theory]) if theory else np.array([])
        r = pd.derived["stft_resolution_hz"].value
        ymax = float(np.max(np.abs(y)))
        if allf.size:
            ymax = min(ymax, max(1.6 * float(np.max(allf)), 6.0 * r))
        ax.set_ylim(-ymax if signed else 0.0, ymax)
        ax.set_xlim(float(x[0]), float(x[-1]))
        h, l = ax.get_legend_handles_labels()
        if h:
            ax.legend(h, l, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.8)
        self._tx_axes_style(ax, "Time t (centre of each segment) (s)", "Frequency f (Hz)")
        ax.grid(False)
        dp = self.state.dsp
        d = lambda n_: pd.derived[n_].value
        n = self._tgt_head(f"STFT of the DIGITIZED record (the only signal this route transforms) · segment {int(dp.stft_segment_length)} samples = {_fmt_s(d('stft_segment_s'))}, hop {int(dp.stft_hop)} "
                           f"({_fmt_s(d('stft_hop_s'))}, overlap {100 * (1 - dp.stft_hop / dp.stft_segment_length):.1f} %), window {dp.window}, FFT {int(dp.n_fft) if dp.n_fft is not None else int(y.size)} · frequency cell f_s/L = {r:.2f} Hz "
                           f"(grid {d('stft_grid_spacing_hz'):.2f} Hz is only interpolation) · " + ("I/Q record: signed frequencies" if signed else "real record: only |f_b| (0 … f_s/2)")
                           + (f" · zoom to ±{ymax:.0f} Hz" if signed else f" · zoom to 0–{ymax:.0f} Hz"), "time ↔ frequency trade-off")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, 1), bottom=0.11, left=0.07, right=0.93)

    def _dsp_cfar_png(self, pd) -> bytes:
        fig = self._fig
        gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.28)
        ax, rc = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        pw = next(i for i in pd.images if i.name == "cell power")
        z = np.asarray(pw.z, dtype=float)
        ref = float(np.nanmax(z)) or 1.0
        x, y = np.asarray(pw.x, dtype=float), np.asarray(pw.y, dtype=float)
        dyn = 60.0
        mesh = ax.pcolormesh(x, y, 10.0 * np.log10(np.maximum(z / ref, 1e-9)), shading="auto", cmap="viridis", vmin=-dyn, vmax=0.0, rasterized=True)
        cb = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.04)
        cb.set_label("cell power, dB re strongest cell", fontsize=9.5, color="#4a5565")
        cb.ax.tick_params(labelsize=9)
        for mk in pd.markers:
            if mk.name == "detected cells":
                ax.plot(mk.x, mk.y, ".", color="#ffffff", ms=2, alpha=0.6)
                ax.plot([], [], "s", color="#ffffff", mec="#6b7685", ms=8, label="cells above the threshold (CFAR detections)")
            elif mk.name.startswith("detected targets"):
                ax.plot(mk.x, mk.y, "v", color="#ffffff", mec=DSP_EST_C, mew=1.6, ms=10, label="detected clusters (estimates)")
        xl = 15.0
        ax.set_xlim(-xl, xl)
        ax.set_ylim(0.0, 2.4)
        self._tx_axes_style(ax, "Doppler frequency f_D (Hz)", "Apparent range R (m)")
        ax.grid(False)
        h, l = ax.get_legend_handles_labels()
        if h:
            ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=8.6, markerscale=1.0)
        ch = pd.children[0] if pd.children else None
        if ch is not None:
            pcut, tcut = self._dsp_series(ch, "cell power"), self._dsp_series(ch, "CA-CFAR threshold")
            dB = lambda a: 10.0 * np.log10(np.maximum(np.asarray(a, dtype=float) / ref, 1e-9))
            rc.plot(pcut.x, dB(pcut.y), color=IN_C, lw=1.4, label="cell power")
            rc.plot(tcut.x, dB(tcut.y), color=OUT_C, lw=1.4, label="CA-CFAR threshold")
            for mk in ch.markers:
                rc.plot(mk.x, dB(mk.y), "v", color=DSP_EST_C, ms=8, label="detections (estimate)")
            rc.set_xlim(0.0, 2.4)
            fd = ch.derived.get("doppler_hz")
            rc.set_ylim(-dyn - 5.0, 5.0)
            self._tx_axes_style(rc, "Apparent range R (m)", "Power (dB re strongest cell)")
            rc.set_title(f"range cut at f_D = {fd.value:+.2f} Hz (threshold NaN where not evaluated)" if fd is not None else "range cut", fontsize=9.3, color="#4a5565", loc="left")
            rc.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, frameon=False, fontsize=8.6)
        d = lambda n_: pd.derived[n_].value
        c = self.dsp_cfar
        n = self._tgt_head(f"CA-CFAR on the range-Doppler power (native engine detector) · {c['n_train']} training and {c['n_guard']} guard cells per side, design P_fa {c['pfa']:g}, edge: "
                           f"{'truncated window' if c['edge'] == 'truncate' else 'not evaluated'} · threshold = α × mean(training cells), α = {d('threshold_factor_alpha'):.3g} · "
                           "the design P_fa is NOT evaluated on this windowed, zero-padded map and no probability of detection is certified; the detections are cells, not necessarily targets",
                           "detector, not a certificate")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, 2) - 0.02, bottom=0.11, left=0.07, right=0.97)

    def _dsp_phase_png(self, pd, disp) -> bytes:
        fig = self._fig
        t, phi = self._dsp_arr("disp.displacement_t_s"), self._dsp_arr("disp.phase_unwrapped_rad")
        if t is None or phi is None:
            return self._tx_wrapped_message("The engine holds no phase series for this configuration.")
        lam = self._dsp_pv(pd, "wavelength_m")
        if disp == "Wrapped phase":
            axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0]})
            wr = np.angle(np.exp(1j * phi))
            axes[0].plot(t, wr, "o", color=DSP_EST_C, ms=4.5, label="wrapped phase (principal value, estimate)")
            for s_ in (np.pi, -np.pi):
                axes[0].axhline(s_, color="#c92a2a", ls="--", lw=1.0)
            axes[0].set_ylim(-1.25 * np.pi, 1.25 * np.pi)
            axes[0].set_yticks([-np.pi, 0.0, np.pi])
            axes[0].set_yticklabels(["−π", "0", "π"])
            axes[1].plot(t, phi, "o-", color=IN_C, lw=1.3, ms=3.5, label="unwrapped phase (engine, estimate)")
            self._tx_axes_style(axes[0], "", "Wrapped phase (rad)")
            axes[0].tick_params(labelbottom=False)
            self._tx_axes_style(axes[1], "Time t (s)", "Unwrapped phase (rad)")
            axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=8.6)
            axes[1].legend(loc="upper right", frameon=False, fontsize=8.6)
            what = ("the wrapped phase is the principal value (−π, π] of the engine's unwrapped phase; " +
                    ("here it never leaves (−π, π], so the unwrap added no turn" if float(np.max(np.abs(phi))) < np.pi else "its 2π jumps are where the unwrap has to add a turn"))
            rows = 1
        else:
            ax = fig.add_subplot(111)
            ax.plot(t, phi, "o-", color=IN_C, lw=1.5, ms=4, label="unwrapped phase of the followed range bin (estimate)" if self.state.generator.kind in ("sawtooth", "triangle") else
                    "unwrapped phase of the record (estimate)")
            self._tx_axes_style(ax, "Time t (s)", "Unwrapped phase (rad)")
            if lam:
                k = -float(lam.value) / (4.0 * np.pi) * 1e3
                sy = ax.secondary_yaxis("right", functions=(lambda p: k * p, lambda xmm: xmm / k))
                sy.set_ylabel("Displacement x = −λ φ / 4π (mm)", fontsize=9.3, color="#4a5565")
                sy.tick_params(colors="#6b7685", labelsize=9)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=8.6)
            what = "the unwrapped phase is the quantity the displacement is scaled from (right axis)"
            rows = 1
        ms, cond = self._dsp_pv(pd, "max_step_rad"), self._dsp_pv(pd, "unwrap_condition")
        unit_ = {"cw": f"Phase of the complex CW record, one value per sample ({len(t)} samples)", "sfcw": f"Phase of the SFCW profile bin, one value per sweep ({len(t)} sweeps)"}.get(
            self.state.generator.kind, f"Phase of the followed range bin, one value per chirp ({len(t)} chirps)")
        n = self._tgt_head(f"{unit_} · {what} · largest step between two {dict(cw='samples', sfcw='sweeps').get(self.state.generator.kind, 'chirps')} "
                           f"{ms.value:.2f} rad (safe unwrap needs < π)" + (f" · unwrap condition: {str(cond.value).replace('_', ' ').lower()}" if cond else "") +
                           " · a relative phase, not an absolute position", "needs ≥ 3 periods for motion")
        self._tx_footer()
        return self._tx_png_bytes(top=self._dsp_top(n, False, rows), bottom=0.11, left=0.07, right=0.93 if (lam and disp != "Wrapped phase") else 0.97, hspace=0.12)


# ============================================================================================== UI Increment 10B.3: sub-selectors of the six first scopes
# Generator, TX, Propagation, Targets, RX and ADC get the same kind of display sub-selector the Mixer / IF / DSP scopes already have (a row of the VIEW bar: shown or hidden with
# layout.display only, never a children change of the plot card). A sub-selector is a DISPLAY choice: it never edits the state and never reruns the chain; it chooses an engine plot
# option (window, part, scale, mode ...), which signal of an engine plot is drawn, or an axis window on engine data. Nothing is computed here.
SUB_TAG = {"Generator": "gen", "TX": "tx", "Propagation": "prop", "Targets": "tgt", "RX": "rx", "ADC": "adc"}
GEN_PERIODS = tuple((f"{n} period{'s' if n > 1 else ''}", n) for n in (1, 2, 3, 5, 10))
GEN_ZOOMS = (("5 cycles", 5.0), ("20 cycles", 20.0), ("100 cycles", 100.0), ("Whole window", "all"))
GEN_AMPS = (("Unit amplitude (1 V)", "unit"), ("Scaled by A_in", "a_in"))
GEN_QUANTITIES = (("Amplitude spectrum (dB re 1 V)", "amplitude"), ("Power spectral density (dB re 1 V²/Hz)", "psd"))
GEN_REPRESENTATIONS = (("Complex envelope about f_c (equivalent)", "envelope"), ("Baseband envelope (equivalent)", "baseband"), ("Real RF carrier (physical)", "rf"))
GEN_OBS_PERIODS = (1, 2, 4, 8)
TX_SHOW_SIG = (("Input and output overlaid", "both"), ("Input only", "in"), ("Output only", "out"))
TX_SHOW_SPEC = (("Input and output overlaid", "both"), ("Input only", "in"), ("Output only", "out"))
PROP_SHOW_SIG = (("Transmitted and delayed overlaid", "both"), ("Transmitted only", "tx"), ("Delayed only", "echo"), ("Delayed, with attenuation (range equation)", "atten"))
PROP_ZOOMS = (("About 4 round-trip delays", "close"), ("About 12 round-trip delays", "medium"), ("Full engine window", "full"))
PROP_SHOW_FREQ = (("Frequencies and difference", "base"), ("Delay and Doppler parts", "decomp"))
PROP_SHOW_POWER = (("Power density (W/m²)", "density"), ("Density and received echo power (W)", "received"))        # Increment 10B.4: the received power is the B5 product, in W, on its own axis
TGT_PARTS = (("Real part", "real"), ("Imaginary part", "imag"), ("Magnitude", "abs"))
TGT_ZOOMS = (("Two sweep periods", "zoom"), ("Full engine window", "full"))
TGT_SCALES = (("Linear amplitude", "linear"), ("dB re the largest line", "db"))
TGT_FREQ_SHOW = (("Echo minus transmitted", "offset"), ("Incident and reflected frequencies", "absolute"))
RX_SHOW_SIG = (("Input and output (two panels)", "both"), ("Input only", "in"), ("Output only", "out"), ("Input and output overlaid", "overlay"))
RX_SHOW_SPEC = (("Input and output overlaid", "both"), ("Input only", "in"), ("Output only", "out"))
RX_MODES = (("Separate and combined", "separate"), ("Individual target", "single"), ("Combined only", "coherent"))
ADC_CHANNELS = (("I channel", "I"), ("Q channel", "Q"))
# Increment 10B.4: the engine's own masked-instant option of the spectrum plots (s4 / s5 / s6 .spectra `masked`). A stepped-frequency (SFCW) record has masked instants at the dwell boundaries and the declared
# policy of a non-chirp waveform is 'refuse' (the engine never fills them). 'segment' is the engine option that transforms the longest unmasked run only (stated in the engine notes, coarser resolution);
# 'placeholder_zero' (explicit zeros) is deliberately NOT offered. Shown only for the waveform that needs it.
MASKED_OPTIONS = (("Engine policy (refuses a stepped record)", "auto"), ("Longest unmasked run only", "segment"))
SUB10 = {    # scope -> view ("*" = every view) -> ((key, label, options or the name of a method returning them, name of a visibility method or None), ...)
    "Generator": {"Instantaneous frequency": (("periods", "Periods shown", GEN_PERIODS, "_gen_sub_repeating"),),
                  "Generated signal": (("zoom", "Time zoom", GEN_ZOOMS, None), ("amp", "Amplitude", GEN_AMPS, None)),
                  "Spectrum": (("quantity", "Normalization", GEN_QUANTITIES, None),)},
    "TX": {"Input / output signals": (("show", "Show", TX_SHOW_SIG, None),), "Input / output spectra": (("show", "Show", TX_SHOW_SPEC, None),)},
    "Propagation": {"Transmitted / delayed signals": (("show", "Show", PROP_SHOW_SIG, None), ("zoom", "Time zoom", PROP_ZOOMS, None)),
                    "Power vs distance": (("show", "Show", PROP_SHOW_POWER, None),),
                    "Instantaneous frequency": (("show", "Show", PROP_SHOW_FREQ, None), ("span", "Time span", "_prop_span_options", None))},
    "Targets": {"Incident / reflected signals": (("part", "Part", TGT_PARTS, None), ("zoom", "Time window", TGT_ZOOMS, None)),
                "Spectra": (("scale", "Scale", TGT_SCALES, None), ("masked", "Masked instants", MASKED_OPTIONS, "_sub_masked_visible")),
                "Instantaneous frequencies": (("show", "Show", TGT_FREQ_SHOW, None),)},
    "RX": {"Input / output signals": (("show", "Show", RX_SHOW_SIG, None),),
           "Input / output spectra": (("show", "Show", RX_SHOW_SPEC, None), ("masked", "Masked instants", MASKED_OPTIONS, "_sub_masked_visible")),
           "Individual echoes vs combined signal": (("mode", "Contributions", RX_MODES, None), ("target", "Target", "_rx_sub_targets", "_rx_sub_single"))},
    "ADC": {"*": (("channel", "Converter channel", ADC_CHANNELS, "_adc_sub_iq"),)},
}
SUB_DEFAULT = {("Generator", "Instantaneous frequency", "periods"): 3, ("Generator", "Generated signal", "zoom"): 20.0,
               ("Generator", "Spectrum", "quantity"): "amplitude", ("Propagation", "Instantaneous frequency", "show"): "base"}


# ---- Increment 10B.3 (multi-plot): several plots of one scope shown together in ONE image ------------------------------------------------------------------------------------
# A "Plots shown" row (one toggle per view = show / hide) and a "Layout" row (Single / Side by side / Stacked) in the view bar of the six scopes. Each selected view is rendered by the
# scope's EXISTING per-view renderer (the view attribute is set for the duration of the call and restored) on the same cached run, to PNG bytes; the bitmaps are then concatenated into
# ONE PNG that goes to the single plot Image. Nothing is recomputed by the display choice: the chain is never rerun and each panel keeps its own axes, units and legend.
MP_SCOPES = SUB_TAG
# Increment 10B.4: the same multi-plot component for Mixer, IF and DSP. Kept apart from MP_SCOPES (the six scopes with display sub-selector rows of 10B.3, a pinned list) and merged in MP_ALL.
MP_NEW_SCOPES = {"Mixer": "mix", "IF": "if", "DSP": "dsp"}
MP_ALL = {**MP_SCOPES, **MP_NEW_SCOPES}
MP_VIEW_ATTR = {"Generator": "gen_view", "TX": "tx_view", "Propagation": "prop_view", "Targets": "tgt_view", "RX": "rx_view", "ADC": "adc_view", "Mixer": "mix_view", "IF": "view",
                "DSP": "dsp_view"}
MP_MAX = 4                                    # most plots shown together (stacked); side by side shows exactly 2
MP_GAP = 8                                      # px of the separator between two panels
MP_GAP_RGBA = (226, 231, 238, 255)
MP_SIDE_FIGSIZE = (11.0, 4.3)                   # figure size of ONE panel of a side-by-side layout (the single / stacked panels keep the standard 12.8 x 4.3 in)
MP_LAYOUTS = (("Single plot", "single"), ("Side by side (2)", "side"), (f"Stacked (2-{MP_MAX})", "stack"))
MP_LAYOUT_NAME = {"side": "side by side", "stack": "stacked"}


def mp_compose(pngs, layout) -> bytes:
    """ONE PNG from the PNG bitmaps of the panels: side by side (horizontal) or stacked (vertical), separated by a MP_GAP px strip. Pure bitmap concatenation."""
    from PIL import Image
    arrs = [np.asarray(Image.open(io.BytesIO(b)).convert("RGBA")) for b in pngs]
    axis = 1 if layout == "side" else 0
    cross = {a.shape[1 - axis] for a in arrs}
    if len(cross) != 1:
        # Increment 10B.4: panels of different natural height (Mixer / IF I/Q trajectory, DSP) are padded with the white card background to the tallest (or widest) one: pure bitmap padding
        n = max(cross)
        pad = lambda a: a if a.shape[1 - axis] == n else np.concatenate([a, np.full(((n - a.shape[0]) if axis == 1 else a.shape[0], a.shape[1] if axis == 1 else (n - a.shape[1]), 4), 255, dtype=np.uint8)], axis=1 - axis)
        arrs = [pad(a) for a in arrs]
    gap_shape = (arrs[0].shape[0], MP_GAP, 4) if axis == 1 else (MP_GAP, arrs[0].shape[1], 4)
    gap = np.empty(gap_shape, dtype=np.uint8)
    gap[...] = MP_GAP_RGBA
    parts = []
    for i, a in enumerate(arrs):
        if i:
            parts.append(gap)
        parts.append(a)
    buf = io.BytesIO()
    Image.fromarray(np.concatenate(parts, axis=axis)).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class _Sub10b3Mixin:
    """Display sub-selectors of Generator, TX, Propagation, Targets, RX and ADC (Increment 10B.3)."""

    # ------------------------------------------------------------------ multi-plot selection and layout
    def _mp_views(self, scope):
        return list({"Generator": GEN_VIEWS, "TX": TX_VIEWS, "Propagation": PROP_VIEWS, "Targets": TGT_VIEWS, "RX": RX_VIEWS, "ADC": ADC_VIEWS, "Mixer": MIX_VIEWS, "IF": VIEWS,
                     "DSP": DSP_VIEWS}[scope])

    def _mp_view(self, scope):
        return getattr(self, MP_VIEW_ATTR[scope])

    def _mp_view_widget(self, scope):
        if scope == "IF":
            return self.w_view
        w = getattr(self, "_" + MP_ALL[scope])
        return None if w is None else w["view"]

    def _mp_set_primary(self, scope, v):
        """Make `v` the primary view (the one of the view selector, the metrics, the interpretation and the equation); the selector follows without any event."""
        setattr(self, MP_VIEW_ATTR[scope], v)
        w = self._mp_view_widget(scope)
        if w is not None:
            was, self._muted = self._muted, True
            try:
                w.value = v
            finally:
                self._muted = was
        if scope == "Mixer":
            self._sync_mix_signal()                  # the Signal row follows the new primary view (its own stored choice)
        elif scope == "IF":
            self._sync_sig()
            self._sync_if_zoom()
        self._mp_st(scope)["primary"] = v

    def _mp_st(self, scope):
        st = self._mp.get(scope)
        if st is None:
            v = self._mp_view(scope)
            st = self._mp[scope] = {"sel": [v], "layout": "single", "primary": v}
        return st

    def _mp_panels(self, scope):
        """The views drawn now, in the scope's view order: the primary view alone for the Single layout (and while fewer than 2 are selected)."""
        st = self._mp_st(scope)
        if st["layout"] == "single" or len(st["sel"]) < 2:
            return [self._mp_view(scope)]
        return list(st["sel"])[: 2 if st["layout"] == "side" else MP_MAX]

    def _mp_norm(self, scope):
        """The view selector is the primary view: a change of it (any layout) is folded into the selection before drawing."""
        st, v = self._mp_st(scope), self._mp_view(scope)
        if v == st["primary"]:
            return
        if st["layout"] == "single":
            st["sel"] = [v]
        elif v not in st["sel"]:
            sel = list(st["sel"])
            if len(sel) >= (2 if st["layout"] == "side" else MP_MAX):
                sel.remove(st["primary"]) if st["primary"] in sel else sel.pop(0)       # the new primary view takes the place of the old one
            sel.append(v)
            st["sel"] = [x for x in self._mp_views(scope) if x in sel]
        st["primary"] = v

    def _mp_build(self, scope):
        tag, tbs = MP_ALL[scope], {}
        for i, v in enumerate(self._mp_views(scope)):
            tb = _tag(W.ToggleButton(value=False, description=v, tooltip=f"Show or hide this plot: {v}", layout=W.Layout(width="auto", margin="1px 3px 1px 0")), f"ws-mp-{tag}-plot-{i}")
            tb.observe(lambda c, s=scope, vv=v: self._on_mp_plot(s, vv, c), "value")
            tbs[v] = tb
        lay = _tag(W.ToggleButtons(options=list(MP_LAYOUTS), value="single", style={"button_width": "140px"}), f"ws-mp-{tag}-layout")
        lay.observe(lambda c, s=scope: self._on_mp_layout(s, c), "value")
        note = _tag(W.HTML(), f"ws-mp-{tag}-note")
        row1 = W.HBox([W.HTML('<span class="ws-lbl" style="margin-right:6px">Plots shown</span>'), W.Box(list(tbs.values()), layout=W.Layout(flex_flow="row wrap"))],
                      layout=W.Layout(align_items="center"))
        row2 = W.HBox([W.HTML('<span class="ws-lbl" style="margin-right:6px">Layout</span>'), lay, note], layout=W.Layout(align_items="center"))
        self._mpw[scope] = {"plots": tbs, "layout": lay, "note": note}
        self._mp_sync(scope)
        return W.VBox([row1, row2])

    def _mp_sync(self, scope, note=None):
        w = self._mpw.get(scope)
        if w is None:
            return
        st = self._mp_st(scope)
        was, self._muted = self._muted, True
        try:
            for v, tb in w["plots"].items():
                tb.value = v in st["sel"]
                tb.button_style = "info" if v in st["sel"] else ""
            w["layout"].value = st["layout"]
        finally:
            self._muted = was
        if note is not None:
            w["note"].value = f'<span class="ws-lbl" style="margin-left:10px">{html.escape(note)}</span>' if note else ""

    def _on_mp_plot(self, scope, view, change):
        if self._muted:
            return
        st, on = self._mp_st(scope), bool(change["new"])
        sel = list(st["sel"])
        if on and view not in sel:
            if len(sel) >= MP_MAX:
                return self._mp_sync(scope, f"At most {MP_MAX} plots can be shown together: hide one first.")
            sel.append(view)
        elif not on and view in sel:
            if len(sel) == 1:
                return self._mp_sync(scope, "At least one plot must stay selected.")
            sel.remove(view)
        else:
            return
        st["sel"] = [x for x in self._mp_views(scope) if x in sel]
        n = len(st["sel"])
        if n == 1:
            st["layout"] = "single"
        elif st["layout"] == "single":
            st["layout"] = "side" if n == 2 else "stack"
        elif st["layout"] == "side" and n > 2:
            st["layout"] = "stack"
        if self._mp_view(scope) not in st["sel"]:
            self._mp_set_primary(scope, st["sel"][0])
        self._mp_sync(scope, "")
        self._render()          # a display choice: never reruns the chain

    def _on_mp_layout(self, scope, change):
        if self._muted:
            return
        st, new = self._mp_st(scope), change["new"]
        sel, views, prim = list(st["sel"]), self._mp_views(scope), self._mp_view(scope)
        if new == "single":
            sel = [prim]
        elif new == "side" and len(sel) > 2:
            return self._mp_sync(scope, f"Side by side shows exactly 2 plots ({len(sel)} are selected): hide some, or use the stacked layout.")
        elif len(sel) == 1:
            pool = views if scope != "DSP" else [x for x in views if x in self._dsp_mp_allowed() or x == prim]     # 10E.2: DSP never mixes routes
            if len(pool) < 2:
                return self._mp_sync(scope, "The present route produces only this view: switch route for other views.")
            sel.append(pool[(pool.index(prim) + 1) % len(pool)])            # a layout of several plots needs a second one: the next view is added (hide it again at will)
        st["sel"] = [x for x in views if x in sel]
        st["layout"] = new
        self._mp_sync(scope, "")
        self._render()

    def _mp_reset(self):
        self._mp = {}
        for sc in self._mpw:
            self._mp_sync(sc, "")

    def _mp_plot(self, scope) -> bytes:
        """The PNG for the plot Image: the single renderer's bytes unchanged for one plot, else ONE composed image of the selected plots' renderer outputs."""
        attr = MP_VIEW_ATTR[scope]
        fn = (lambda: self._figure_png(self.current())) if scope == "IF" else getattr(self, f"_{MP_ALL[scope]}_png")
        panels = self._mp_panels(scope)
        self._mp_last = None
        if len(panels) < 2:
            return fn()
        layout, primary = self._mp_st(scope)["layout"], self._mp_view(scope)
        fig = self._fig
        w0, h0 = fig.get_size_inches()
        out = {}
        try:
            if layout == "side":
                fig.set_size_inches(MP_SIDE_FIGSIZE[0], h0 if scope in MP_NEW_SCOPES else MP_SIDE_FIGSIZE[1])
                self._mp_width = MP_SIDE_FIGSIZE[0]
            for v in [x for x in panels if x != primary] + [primary]:          # the primary view is drawn last: the figure then holds it
                setattr(self, attr, v)
                out[v] = fn()
        finally:
            setattr(self, attr, primary)
            self._mp_width = None
            fig.set_size_inches(w0, h0)
        self._mp_last = [(v, out[v]) for v in panels]                # the renderer outputs before composition
        return mp_compose([b for _v, b in self._mp_last], layout)

    def _if_plot_png(self, cur) -> bytes:
        return self._mp_plot("IF")

    def _mp_header(self, scope):
        panels = self._mp_panels(scope)
        if len(panels) < 2:
            return
        prim = self._mp_view(scope)
        names = " | ".join(html.escape(v) + (" (primary)" if v == prim else "") for v in panels)
        chip = f'<span class="ws-chip lab-tag-ws-mp-chip"><span class="k">Plots</span>{MP_LAYOUT_NAME[self._mp_st(scope)["layout"]]}: {names}</span>'
        h = self.w_header.value
        self.w_header.value = (h[:-6] + chip + "</div>") if h.endswith("</div>") else h + chip

    def _sub_view(self, scope):
        return {"Generator": self.gen_view, "TX": self.tx_view, "Propagation": self.prop_view, "Targets": self.tgt_view, "RX": self.rx_view, "ADC": self.adc_view}[scope]

    @staticmethod
    def _sub_specs(scope, view):
        return tuple(SUB10[scope].get(view, ())) + tuple(SUB10[scope].get("*", ()))

    def _sub_options(self, spec):
        o = spec[2]
        return list(getattr(self, o)()) if isinstance(o, str) else list(o)

    def _sub_build(self, scope, viewbar):
        """The view bar of a scope with its (initially hidden) sub-selector rows; the widgets are created once and reused."""
        n = max(len(self._sub_specs(scope, v)) for v in list(SUB10[scope]) + [None])
        slots = []
        for i in range(n):
            lbl = W.HTML()
            tb = _tag(W.ToggleButtons(options=[("-", "-")], value="-"), f"ws-sub-{SUB_TAG[scope]}-{i}")
            box = W.HBox([lbl, tb], layout=W.Layout(align_items="center", display="none"))
            tb.observe(lambda c, s=scope, k=i: self._on_sub(s, k, c), "value")
            slots.append({"box": box, "lbl": lbl, "tb": tb, "spec": None})
        self._subw[scope] = slots
        return W.VBox([viewbar] + [s["box"] for s in slots] + [self._mp_build(scope)])

    def _sub_val(self, scope, view, spec, options=None):
        options = options if options is not None else self._sub_options(spec)
        vals = [o[1] for o in options]
        if not vals:
            return None
        cur = self.sub_sel.get((scope, view, spec[0]))
        if cur in vals:
            return cur
        d = SUB_DEFAULT.get((scope, view, spec[0]))
        return d if d in vals else vals[0]

    def _sub(self, scope, key):
        """The selected option value of sub-selector `key` of the present view of `scope` (the default while it was never touched)."""
        view = self._sub_view(scope)
        spec = next(s for s in self._sub_specs(scope, view) if s[0] == key)
        return self._sub_val(scope, view, spec)

    def _sub_masked_visible(self) -> bool:
        """The 'Masked instants' row exists only for the waveform whose declared engine policy refuses the masked dwell boundaries: stepped frequency (SFCW)."""
        return self.state.generator.kind == "sfcw"

    def _sub_visible(self, scope, key) -> bool:
        view = self._sub_view(scope)
        spec = next((s for s in self._sub_specs(scope, view) if s[0] == key), None)
        return spec is not None and (spec[3] is None or bool(getattr(self, spec[3])()))

    def _sub_sync(self, scope):
        """Put the sub-selector rows of the present view of `scope` in line with the display choices (layout.display only), without triggering anything."""
        slots = self._subw.get(scope)
        if slots is None:
            return
        view = self._sub_view(scope)
        specs = self._sub_specs(scope, view)
        was, self._muted = self._muted, True
        try:
            for i, slot in enumerate(slots):
                if i >= len(specs):
                    slot["box"].layout.display = "none"
                    slot["spec"] = None
                    continue
                spec = specs[i]
                options = self._sub_options(spec)
                slot["spec"] = (view, spec[0])
                slot["lbl"].value = f'<span class="ws-lbl" style="margin-right:6px">{spec[1]}</span>'
                if list(slot["tb"].options) != options:
                    slot["tb"].options = options
                    slot["tb"].style.button_width = f"{max(60, 8 * max((len(o[0]) for o in options), default=6) + 16)}px"
                cur = self._sub_val(scope, view, spec, options)
                if cur is not None:
                    slot["tb"].value = cur
                slot["box"].layout.display = None if (spec[3] is None or bool(getattr(self, spec[3])())) and options else "none"
        finally:
            self._muted = was

    def _on_sub(self, scope, i, change):
        if self._muted:
            return
        sp = self._subw[scope][i]["spec"]
        if sp is None:
            return
        self.sub_sel[(scope, sp[0], sp[1])] = change["new"]
        self._render()          # a display choice: never reruns the chain

    def _sub_reset(self):
        self.sub_sel = {}
        for scope in self._subw:
            self._sub_sync(scope)


# ============================================================================================== UI Increment 10C: Global comparative oscilloscope
# A multichannel COMPARISON instrument over the results the shared chain already computed. Nothing scientific is computed here:
#   * every channel is a copy of an ENGINE ARRAY of the shared ChainRunner result (time domain) or of an ENGINE SPECTRUM product (plot_data of the owning scope,
#     or lab_compute_b.spectrum_of on the engine phasors exactly as the RX scope does), wrapped in a lab_core.Trace;
#   * the selection rules, normalisation, notes and STALE watermark are those of the engine model fmcwsim.lab_oscilloscope.Oscilloscope (same domain only, one y unit
#     in overlay, planes alone, at most MAX_CHANNELS traces, nothing resampled), fed through a private lab_ui.TraceRegistry;
#   * the figure, the nearest-sample readout and the window / cursor are lab_ui.build_figure / lab_ui.readout (no pyplot, no interactive framework).
# Added UI rule (physical validity): in OVERLAY only channels of ONE signal representation family share the axis (equivalent envelope / TX-referenced phasor /
# baseband IF voltage incl. its quantized samples); other combinations are refused by name and can be STACKED.
from fmcwsim import lab_oscilloscope as O  # noqa: E402
from fmcwsim import lab_ui as LU  # noqa: E402

OSC_SCOPE = "Oscilloscope"
OSC_DOMAINS = ("Time", "Frequency")
OSC_LAYOUTS = (("Overlay (one axis)", "overlay"), ("Stacked (one panel per channel)", "stack"))
OSC_NORMS = (("None (physical units)", "none"), ("Peak: y / max|y| (unit 1)", "peak"), ("Range: (y − min) / (max − min) (unit 1)", "range"))
OSC_PARTS = (("Real part (I for an I/Q signal)", "real"), ("Imaginary part (Q for an I/Q signal)", "imag"), ("Magnitude |·|", "abs"), ("dB: 20·log10|·|", "db20"),
             ("Phase (rad)", "phase_rad"))
OSC_PART_SUFFIX = {"real": "", "imag": " [imag]", "abs": " [|·|]", "db20": " [dB]", "phase_rad": " [phase]"}
OSC_REP = {"env": "equivalent complex envelope about f_c (generator / TX), not the RF carrier",
           "txref": "TX-referenced complex phasor (relative to φ_TX(t)): not an RF waveform",
           "if": "physical baseband IF voltage (mixer output, IF filter, ADC input)",
           "adc": "quantized ADC levels at the sampling instants (discrete samples)"}
OSC_FAMILY = {"env": "equivalent envelope", "txref": "TX-referenced phasor", "if": "baseband IF voltage", "adc": "baseband IF voltage"}
# key -> (label, signal-plane block, representation, plane (Q vs I), data block whose result holds the array)
OSC_SOURCES = {
    "gen": ("Signal generator output", "B1", "env", False, "B1"),
    "tx_in": ("Transmitter input", "B2", "env", False, "B2"),
    "tx_out": ("Transmitter output", "B2", "env", False, "B2"),
    "echo": ("Individual target echo", "B5", "txref", False, "B6"),
    "rx_in": ("Combined received signal (antenna port)", "B5", "txref", False, "B5"),
    "rx_out": ("Receiver output", "B5", "txref", False, "B5"),
    "mix": ("Mixer output", "B6", "if", False, "B6"),
    "if_in": ("Analog IF filter input", "B7", "if", False, "B7"),
    "if_out": ("Analog IF filter output", "B7", "if", False, "B7"),
    "adc_in": ("ADC input (analog)", "B8", "if", False, "B8"),
    "adc_q": ("ADC quantized output (levels)", "B8", "adc", False, "B8"),
    "mix_iq": ("Mixer output, I/Q plane (Q vs I)", "B6", "if", True, "B6"),
    "if_iq": ("IF filter output, I/Q plane (Q vs I)", "B7", "if", True, "B7"),
}
OSC_DEFAULT = (("if_in", None, "real"), ("if_out", None, "real"))          # first opening: the filtering effect (IF input vs output, overlaid)
OSC_MAX = O.MAX_CHANNELS
OSC_FIG_PX = 1408                                                           # the width of the other scopes' PNG (12.8 in at 110 dpi)


class _OscMixin:
    """Global comparative oscilloscope (UI Increment 10C), mixed into LabWorkspace. Display only: no control here writes the LabState."""

    # ------------------------------------------------------------------ state
    def _osc_init(self):
        self._osc = None
        self.osc_run = None
        self._osc_cache = {}
        self._osc_seq = 0
        self.osc_channels = []                   # [{"id", "src", "target", "part", "enabled"}] in display order (display choices, never a state edit)
        self.osc_domain = "Time"
        self.osc_layout = "overlay"
        self.osc_norm = "none"
        self.osc_window = {"Time": None, "Frequency": None}       # (x0, x1) in SI, None = the full common extent
        self.osc_cursor = {"Time": None, "Frequency": None}       # SI position of the cursor, None = no cursor
        self.osc_yauto = True
        self.osc_ylim = (0.0, 1.0)
        self.osc_shared = False                  # stacked panels on one shared y scale (same unit only)
        self.osc_notice = ""
        self.osc_last = {}                       # the last assembly: spec, rows, notes, readout (for tests and the browser check)
        for src, tgt, part in OSC_DEFAULT:
            self._osc_new_channel(src, tgt, part)

    def _osc_new_channel(self, src, target, part):
        self._osc_seq += 1
        ch = {"id": f"ch{self._osc_seq}", "src": src, "target": target, "part": part, "enabled": True}
        self.osc_channels.append(ch)
        return ch

    # ------------------------------------------------------------------ engine data (copies of engine arrays / spectra; nothing computed here)
    def _osc_targets(self):
        st = self.osc_run.state if self.osc_run is not None else self.state
        return [(t.id, t.name) for t in st.targets.enabled]

    def _osc_label(self, ch, info=None):
        lab = OSC_SOURCES[ch["src"]][0]
        if ch["src"] == "echo":
            lab = f"Echo {ch['target']}"
        if not OSC_SOURCES[ch["src"]][3]:
            cplx = info.get("complex") if info else None
            if ch["part"] != "real" or cplx:
                lab += OSC_PART_SUFFIX[ch["part"]] or " [real]"
        return lab

    def _osc_block(self, blk):
        """(status, reason) of an engine block of the oscilloscope's result: OK / NOT COMPUTED / REFUSED / NOT APPLICABLE (not requested, e.g. the IF chain bypassed) / NOT EVALUATED."""
        run = self.osc_run
        if run is None:
            return "NOT COMPUTED", "no result yet: press Run"
        b = run.blocks.get(blk)
        if b is None:
            return "NOT EVALUATED", f"the engine did not evaluate block {blk}"
        why = "; ".join(r.text for r in b.reasons) if b.reasons else ""
        if b.status == "EVALUATED":
            return "OK", ""
        if b.status == "REFUSED":
            return "REFUSED", why or f"block {blk} refused by the engine model"
        if b.status == "NOT_REQUESTED":
            if blk == "B7" and not run.state.if_chain.enabled:
                return "NOT APPLICABLE", ("the IF filter is bypassed (Filter Off in the IF block): there is no filter input or output; the mixer output goes straight "
                                          "to the ADC (compare 'Mixer output' with 'ADC input')")
            return "NOT APPLICABLE", why or f"block {blk} is not part of this configuration"
        return "NOT EVALUATED", why or f"block {blk} is not evaluated (an upstream block is refused)"

    def _osc_time(self, ch):
        """(t, y, provenance, reason) of the TIME representation of a channel from the engine arrays; y None with a reason when the engine has no such array."""
        src, run = ch["src"], self.osc_run
        a = lambda blk: run.blocks[blk].arrays                     # noqa: E731
        if src == "gen":
            return a("B1")["window_t_s"], a("B1")["window_signal_v"], "B1 window_signal_v (unit-amplitude generator, complex envelope)", ""
        if src in ("tx_in", "tx_out"):
            k = "tx_before_signal_v" if src == "tx_in" else "tx_after_signal_v"
            return a("B2")["tx_window_t_s"], a("B2")[k], f"B2 {k} (complex envelope)", ""
        if src == "echo":
            ids = [t for t, _n in self._osc_targets()]
            if ch["target"] not in ids:
                return None, None, "", f"target {ch['target']!r} is not an enabled target of this configuration"
            k = ids.index(ch["target"])
            Z = np.asarray(a("B6")["target_rf_phasor_v"])
            o5, m5 = np.asarray(a("B5")["output_voltage_phasor_v"]), np.asarray(a("B5")["target_output_voltage_peak_v"])
            ok = np.isfinite(o5) & np.all(np.isfinite(Z), axis=0)
            scale = float(np.nanmax(np.abs(o5))) or 1.0
            same = (Z.shape == m5.shape and np.array_equal(np.asarray(a("B6")["t_dense_s"]), np.asarray(a("B5")["t_dense_s"]))
                    and np.allclose(Z.sum(axis=0)[ok], o5[ok], rtol=1e-9, atol=1e-9 * scale) and np.allclose(np.abs(Z)[:, ok], m5[:, ok], rtol=1e-9, atol=1e-9 * scale))
            if not same:                                             # the same check as the RX scope: they must BE the B5 quantities on this state
                return None, None, "", "the engine's per-target phasors (B6) do not match the receiver's own result (B5) for this configuration: not shown"
            return a("B6")["t_dense_s"], Z[k], \
                f"B6 target_rf_phasor_v[{ch['target']}] (per-target complex phasor at the receiver output = mixer RF input; checked: sum = B5 output phasor, |.| = B5 peaks)", ""
        if src in ("rx_in", "rx_out"):
            k = "port_voltage_phasor_v" if src == "rx_in" else "output_voltage_phasor_v"
            return a("B5")["t_dense_s"], a("B5")[k], f"B5 {k} (TX-referenced complex peak phasor)", ""
        iq = run.state.mixer.architecture == "iq"
        if src in ("mix", "mix_iq"):
            if src == "mix_iq" and not iq:
                return None, None, "", "a REAL mixer has one channel: there is no quadrature (Q) signal and no I/Q plane (select the I/Q architecture in the Mixer)"
            return a("B6")["t_dense_s"], a("B6")["z_v" if iq else "if_v"], ("B6 z_v (complex I + jQ)" if iq else "B6 if_v (real IF channel)"), ""
        if src in ("if_in", "if_out", "if_iq"):
            if src == "if_iq" and not iq:
                return None, None, "", "a REAL mixer has one channel: there is no I/Q plane after the IF filter (select the I/Q architecture in the Mixer)"
            b7 = a("B7")
            if not iq:
                k = "input_v" if src == "if_in" else "output_v"
                return b7["t_dense_s"], b7[k], f"B7 {k} (real)", ""
            if src == "if_in":                                       # the engine publishes the two input channels; I + jQ is their complex representation
                return b7["t_dense_s"], np.asarray(b7["input_i_v"]) + 1j * np.asarray(b7["input_q_v"]), "B7 input_i_v + j·input_q_v (engine I and Q arrays)", ""
            return b7["t_dense_s"], b7["output_z_v"], "B7 output_z_v (complex I + jQ)", ""
        b8 = a("B8")
        if src == "adc_in":
            if iq:
                return b8["t_dense_s"], np.asarray(b8["analog_i_v"]) + 1j * np.asarray(b8["analog_q_v"]), "B8 analog_i_v + j·analog_q_v (engine I and Q arrays)", ""
            return b8["t_dense_s"], b8["analog_v"], "B8 analog_v (analog input of the ADC)", ""
        y = np.array(b8["record_samples"], copy=True)                # the engine's digitized record (levels; complex I + jQ levels for I/Q)
        valid = np.asarray(b8["record_valid"], dtype=bool)
        y = y.astype(complex if np.iscomplexobj(y) else float)
        y[~valid] = np.nan                                           # engine validity mask: masked samples are gaps, never values
        return b8["record_t_s"], y, "B8 record_samples at record_t_s (quantized levels; samples the engine marks invalid are gaps)", ""

    def _osc_spectrum_pd(self, kind):
        """Engine spectrum products, cached per result: plot_data of the owning scope."""
        key = ("pd", kind, id(self.osc_run))
        c = self._osc_cache
        if key not in c:
            st, run = self.osc_run.state, self.osc_run
            try:
                if kind == "b1":
                    c[key] = A.plot_data(A.S1_SPECTRUM, st, run)
                elif kind == "b2":
                    c[key] = A.plot_data(A.S2_SPECTRA, st, run)
                elif kind == "s6":
                    c[key] = B.plot_data("s6.spectra", st, run, {})
                elif kind == "s7":
                    c[key] = P.plot_data("s7_spectrum", st, run, None, explicit=True)
                else:
                    c[key] = P.plot_data("s8_spectra", st, run, None, explicit=True)
            except Exception as e:                                  # an engine failure is shown, never hidden
                c[key] = e
        return c[key]

    @staticmethod
    def _osc_series(pd):
        """[(name, x, y, kind)] of an engine PlotData of any facade (lab_compute_a / _c: series; lab_compute_b: panels of traces)."""
        if hasattr(pd, "series") and pd.series is not None and not callable(pd.series):
            return [(s.name, np.asarray(s.x, dtype=float), np.asarray(s.y), getattr(s, "kind", "")) for s in pd.series]
        return [(t.name, np.asarray(t.x, dtype=float), np.asarray(t.values()), t.kind) for p in pd.panels for t in p.traces]

    def _osc_freq(self, ch):
        """(f, amplitude, provenance, reason) of the FREQUENCY representation of a channel: an engine spectrum product; None with a reason when the engine provides none."""
        src = ch["src"]
        if OSC_SOURCES[src][3]:
            return None, None, "", "an I/Q plane (Q versus I) has no frequency-domain representation; choose the complex mixer / IF channel instead"
        if src in ("echo", "rx_in", "rx_out"):                       # the RX scope's engine spectra: lab_compute_b.spectrum_of of the engine phasors (Hann, two-sided)
            t, z, prov, why = self._osc_time(ch)
            if z is None:
                return None, None, "", why
            key = ("sp", src, ch["target"], id(self.osc_run))
            c = self._osc_cache
            if key not in c:
                try:
                    st = self.osc_run.state
                    t = np.asarray(t)
                    fs = B._grid_rate(st, t)
                    masked = B._policy_for_scene(self.osc_run.blocks["B5"].objects["scene"], {"masked": "auto"})
                    c[key] = B.spectrum_of(np.array(z, dtype=complex), fs, window="hann", masked=masked)
                except Exception as e:
                    c[key] = e
            sp = c[key]
            if isinstance(sp, Exception):
                return None, None, "", f"the engine refused the spectrum of this signal: {sp}"
            return sp.freq_hz, sp.amplitude, f"lab_compute_b.spectrum_of({prov.split(' (')[0]}) · Hann, two-sided, offset f_echo − f_TX (TX-referenced)", ""
        kind, name = {"gen": ("b1", "amplitude spectrum"), "tx_in": ("b2", "before TX spectrum"), "tx_out": ("b2", "after TX spectrum"), "mix": ("s6", None),
                      "if_in": ("s7", "input"), "if_out": ("s7", "output"), "adc_in": ("s8", "ideal samples (before quantization)"),
                      "adc_q": ("s8", "quantized levels (after digitization)")}[src]
        pd = self._osc_spectrum_pd(kind)
        if isinstance(pd, Exception):
            return None, None, "", f"the engine could not evaluate the spectrum: {type(pd).__name__}: {pd}"
        if pd.status != "EVALUATED":
            return None, None, "", f"{pd.status}: " + "; ".join(r.text for r in pd.reasons)
        ser = self._osc_series(pd)
        if kind == "s6":
            ser = [s for s in ser if s[3] == "deterministic_value"]
        else:
            ser = [s for s in ser if s[0] == name]
        if not ser:
            return None, None, "", "the engine spectrum product holds no such series for this configuration"
        nm, f, y, _k = ser[0]
        pid = {"b1": "b1.spectrum", "b2": "b2.spectra", "s6": "s6.spectra", "s7": "s7_spectrum", "s8": "s8_spectra"}[kind]
        what = {"b1": "offset f − f_c of the envelope", "b2": "offset f − f_c of the envelope", "s6": "beat frequency", "s7": "beat frequency (engine IF spectrum)",
                "s8": "beat frequency (digitized record)"}[kind]
        return f, y, f"engine plot {pid} · series '{nm}' · {what}", ""

    # 10C spectral comparability check: the engine spectrum products use DIFFERENT estimators. Verified on the default scene (same signal: B7 input_v == B6 if_v):
    # s6.spectra = spectrum_of, TWO-sided (a real tone reads A/2 at +-f), Hann, whole 0.5 s record (N = 4000, 81 masked instants as 0 V), cell 2 Hz;
    # s7_spectrum = amplitude_spectrum, ONE-sided for a real channel (a real tone reads A), Hann, longest unmasked run only (79 samples, 9.9 ms), cell 101 Hz.
    # The same t2 line reads 0.267 V and 0.741 V: one amplitude axis would mislead. No native option gives them one convention (sidedness is fixed in both).
    # Rule: in the frequency domain an OVERLAY holds channels of ONE engine spectrum product only; other products are compared STACKED, each panel naming its estimator.
    OSC_PRODUCT = {"gen": "b1.spectrum", "tx_in": "b2.spectra", "tx_out": "b2.spectra", "echo": "spectrum_of", "rx_in": "spectrum_of", "rx_out": "spectrum_of",
                   "mix": "s6.spectra", "if_in": "s7_spectrum", "if_out": "s7_spectrum", "adc_in": "s8_spectra", "adc_q": "s8_spectra"}

    def _osc_conv(self, src):
        """(engine spectrum product, its estimator in words, from the engine's own metadata) of a frequency-domain channel."""
        pid = self.OSC_PRODUCT[src]
        iq = self.osc_run.state.mixer.architecture == "iq"
        n = int(self.osc_run.state.record.n_samples)
        T = n / float(self.osc_run.state.record.fs_hz)
        if pid in ("b1.spectrum", "b2.spectra"):
            return pid, f"{pid}: amplitude spectrum of the complex envelope (two-sided offset f − f_c) on the engine's short view window"
        if pid == "spectrum_of":
            return pid, (f"lab_compute_b.spectrum_of: amplitude, two-sided (TX-referenced offset), Hann, whole record ({n} samples, {T:g} s), masked instants per the scene policy")
        if pid == "s6.spectra":
            pd = self._osc_spectrum_pd("s6")
            res = pd.derived.get("resolution_hz") if not isinstance(pd, Exception) else None
            r = getattr(res, "value", res)
            side = "TWO-sided" + ("" if iq else " (a real tone reads A/2 at ±f)")
            return pid, (f"s6.spectra: amplitude, {side}, Hann, whole record ({n} samples, {T:g} s, masked instants as 0 V)"
                         + (f", cell {float(r):g} Hz" if r is not None else ""))
        if pid == "s7_spectrum":
            pd = self._osc_spectrum_pd("s7")
            note = next((x for x in getattr(pd, "notes", ()) if "longest" in x or "whole record" in x), "") if not isinstance(pd, Exception) else ""
            m = re.search(r"\((\d+) samples, (\d+) excluded.*?f_s/N = ([0-9.eE+-]+) Hz", note)
            where = (f"longest unmasked run only ({m.group(1)} samples, {int(m.group(1)) / float(self.osc_run.state.record.fs_hz) * 1e3:.3g} ms; {m.group(2)} excluded), "
                     f"cell {float(m.group(3)):.4g} Hz") if m else "longest unmasked run only"
            return pid, f"s7_spectrum: amplitude, {'two-sided' if iq else 'ONE-sided (a real tone reads A)'}, Hann, {where}"
        return pid, (f"s8_spectra: amplitude, {'two-sided' if iq else 'ONE-sided (a real tone reads A)'}, Hann, whole digitized record ({n} samples at the nominal instants), "
                     f"cell {1.0 / T:g} Hz")

    def _osc_info(self, ch):
        """Everything about ONE channel in the present domain: status, reason, provenance, the lab_core.Trace (or None), stale flag."""
        src = ch["src"]
        label0, plane_blk, rep, plane, dep = OSC_SOURCES[src]
        info = {"rep": rep, "plane": plane, "block": plane_blk, "dep": dep, "trace": None, "stale": False, "prov": "", "complex": False}
        st, why = self._osc_block(dep)
        if st != "OK":
            info.update(status=st, reason=why)
            return info
        info["stale"] = L.block_hash(self.osc_run.state, dep) != L.block_hash(self.state, dep)
        key = ("tr", src, ch["target"], self.osc_domain, id(self.osc_run))
        c = self._osc_cache
        if key not in c:
            try:
                c[key] = self._osc_time(ch) if self.osc_domain == "Time" else self._osc_freq(ch)
            except Exception as e:                                  # an engine array that does not exist for this configuration is stated, never invented
                c[key] = (None, None, "", f"the engine result has no such signal for this configuration ({type(e).__name__}: {e})")
        x, y, prov, why = c[key]
        if y is None:
            info.update(status="NOT APPLICABLE", reason=why)
            return info
        y = np.asarray(y)
        info["complex"] = bool(np.iscomplexobj(y))
        info["prov"] = prov
        lab = self._osc_label(ch, info)
        kind = "estimate" if (src == "adc_q" and self.osc_domain == "Time") else "deterministic_value"    # lab_ui draws 'estimate' with sample markers: ADC levels are discrete samples
        try:
            info["trace"] = L.Trace(O._safe_name(lab), np.asarray(x, dtype=float), y, "s" if self.osc_domain == "Time" else "Hz", "V", plane_blk, kind)
        except L.LabRefusal as e:
            info.update(status="NOT APPLICABLE", reason=f"the engine array cannot be drawn as one trace: {e}")
            return info
        info.update(status="STALE" if info["stale"] else "CURRENT", reason="", label=lab)
        if self.osc_domain == "Frequency":
            info["conv"] = self._osc_conv(src)
        return info

    # ------------------------------------------------------------------ assembly through the engine oscilloscope model
    def _osc_assemble(self):
        """The drawn figure: every enabled, available channel is published in a private lab_ui.TraceRegistry and ADDED to an engine Oscilloscope in list order;
        a channel the engine model (or the representation rule) refuses is listed with the reason and not drawn. Returns the assembly dict."""
        reg = LU.TraceRegistry()
        osc = O.Oscilloscope(reg, lambda: self.state, max_channels=OSC_MAX)
        osc.set_mode(self.osc_layout)
        osc.set_normalization(self.osc_norm)
        rows, fam, drawn = [], None, []
        for ch in self.osc_channels:
            info = self._osc_info(ch)
            lab = info.get("label") or self._osc_label(ch, info)
            if not ch["enabled"]:
                rows.append((ch, "HIDDEN", "switched off (the channel stays in the list)", info, lab))
                continue
            if info["trace"] is None:
                rows.append((ch, info["status"], info["reason"], info, lab))
                continue
            tr = info["trace"]
            line = LU.LineSpec(tr, label=lab, transform="real", plane=info["plane"])
            reg.publish(ch["id"], LU.FigureSpec(f"osc.{ch['src']}", lab, (LU.PanelSpec((line,)),), block=info["block"]), stale=info["stale"])
            f = OSC_FAMILY[info["rep"]]
            if self.osc_layout == "overlay" and fam is not None and f != fam:
                reg.withdraw(ch["id"])
                rows.append((ch, "NOT DRAWN", f"overlay refused: this channel's representation is '{f}' ({OSC_REP[info['rep']]}) and the axis already holds "
                                              f"'{fam}'; one shared axis would mislead. Use 'Stacked', or switch one channel off", info, lab))
                continue
            if self.osc_layout == "overlay" and drawn and info.get("conv") and drawn[0][1].get("conv") and info["conv"][0] != drawn[0][1]["conv"][0]:
                reg.withdraw(ch["id"])
                rows.append((ch, "NOT DRAWN", f"overlay refused: different spectral estimators, so the amplitudes are not on one scale. This channel: {info['conv'][1]}. "
                                              f"Already on the axis: {drawn[0][1]['conv'][1]}. Use 'Stacked' (each panel states its estimator), or compare channels of one "
                                              "engine spectrum product", info, lab))
                continue
            try:
                osc.add(f"{ch['id']}/{lab}", "as_displayed" if info["plane"] else ch["part"])
            except L.LabRefusal as e:
                reg.withdraw(ch["id"])
                rows.append((ch, "NOT DRAWN", f"refused by the oscilloscope model ({e.parameter}): {e}", info, lab))
                continue
            fam = f if fam is None else fam
            drawn.append((ch, info, lab))
            rows.append((ch, info["status"], "", info, lab))
        out = {"rows": rows, "drawn": drawn, "spec": None, "notes": (), "overlay": None, "error": "", "osc": osc}
        if osc.selection:
            res = osc.refresh(pull=False)
            out.update(spec=res["spec"], notes=res["notes"], overlay=res["overlay"], error=res["error"])
            if out["spec"] is not None:
                out["spec"] = self._osc_scaled(out["spec"], out)
            convs = [i.get("conv") for _c, i, _l in drawn]
            if self.osc_domain == "Frequency" and out["spec"] is not None and all(convs):
                sp = out["spec"]
                if self.osc_layout == "stack" and len(sp.panels) == len(convs):
                    out["spec"] = LU.FigureSpec(sp.plot_id, sp.title, tuple(dataclasses.replace(p, title=f"{lab} — {cv[1]}") for p, cv, (_c, _i, lab) in zip(sp.panels, convs, drawn)),
                                                sp.xlabel, sp.x_log, sp.block)
                    if len({c[0] for c in convs}) > 1:
                        out["notes"] = tuple(out["notes"]) + ("the panels use DIFFERENT spectral estimators (named in each panel title: sidedness, observation window and "
                                                              "resolution differ): compare line positions and shapes across panels; read amplitudes only within one panel",)
                else:
                    out["notes"] = tuple(out["notes"]) + (f"one spectral estimator for every trace on this axis: {convs[0][1]}",)
        return out

    def _osc_scaled(self, spec, out):
        """Manual y limits / one shared y scale for stacked panels (display only; same unit required)."""
        if spec.is_plane:
            return spec
        panels = list(spec.panels)
        if not self.osc_yauto:
            lo, hi = self.osc_ylim
            return LU.FigureSpec(spec.plot_id, spec.title, tuple(dataclasses.replace(p, ylim=(lo, hi)) for p in panels), spec.xlabel, spec.x_log, spec.block)
        if self.osc_layout == "stack" and self.osc_shared and len(panels) > 1:
            units = {l.y_unit() for p in panels for l in p.lines}
            if len(units) > 1:
                out["notes"] = tuple(out["notes"]) + (f"one shared y scale refused: the panels have different units {sorted(units)}; each panel keeps its own scale",)
                return spec
            x0, x1 = self._osc_xlim(spec) or spec.x_extent()
            vals = []
            for p in panels:
                for l in p.lines:
                    m = (l.trace.x >= x0) & (l.trace.x <= x1)
                    v = l.values()[m]
                    vals.append(v[np.isfinite(v)])
            cat = np.concatenate(vals) if vals else np.array([])
            if cat.size:
                lo, hi = float(cat.min()), float(cat.max())
                pad = 0.06 * (hi - lo) if hi > lo else (abs(hi) * 0.06 or 1.0)
                return LU.FigureSpec(spec.plot_id, spec.title, tuple(dataclasses.replace(p, ylim=(lo - pad, hi + pad)) for p in panels), spec.xlabel, spec.x_log, spec.block)
        return spec

    def _osc_xlim(self, spec):
        w = self.osc_window[self.osc_domain]
        if w is None:
            return None
        return (float(w[0]), float(w[1])) if w[1] > w[0] else None

    # ------------------------------------------------------------------ widgets
    def _show_osc(self):
        if self._osc is None:
            self._build_osc()
        o = self._osc
        self._set_slots('<div class="ws-title"><h2>Global comparative oscilloscope</h2><span class="role">Compares signals at different points of the radar chain, '
                        'from the results already computed.</span></div>', o["ctrls"], o["viewbar"], o["adv"], o["foot"])

    def _build_osc(self):
        o = {}
        st_ = {"description_width": "initial"}
        o["domain"] = _tag(W.ToggleButtons(options=list(OSC_DOMAINS), value=self.osc_domain, style={"button_width": "110px"}), "ws-osc-domain")
        o["layout"] = _tag(W.ToggleButtons(options=list(OSC_LAYOUTS), value=self.osc_layout, style={"button_width": "235px"}), "ws-osc-layout")
        o["ctrls"] = (W.HTML('<span class="ws-lbl" title="Time: engine arrays against time. Frequency: engine spectrum products (only where the engine provides one).">Domain</span>'),
                      o["domain"], W.HTML('<span class="ws-lbl" style="margin-left:12px">Comparison</span>'), o["layout"])
        o["src"] = _tag(W.Dropdown(options=[(f"{v[0]} · {v[1]}", k) for k, v in OSC_SOURCES.items()], value="mix", description="Signal",
                                   style=st_, layout=W.Layout(width="400px")), "ws-osc-source")
        o["target"] = _tag(W.Dropdown(options=[(f"{i} ({n})", i) for i, n in self._osc_targets()] or [("(no target)", "")], description="Target", style=st_,
                                      layout=W.Layout(width="260px", display="none")), "ws-osc-target")
        o["part"] = _tag(W.Dropdown(options=list(OSC_PARTS), value="real", description="View as", style=st_, layout=W.Layout(width="330px")), "ws-osc-part")
        o["add"] = _tag(W.Button(description="Add channel", button_style="primary", layout=W.Layout(width="120px"),
                                 tooltip=f"display only: the radar configuration is not changed (at most {OSC_MAX} channels, the engine oscilloscope limit)"), "ws-osc-add")
        o["count"] = _tag(W.HTML(), "ws-osc-count")
        o["rows"] = _tag(W.VBox(layout=W.Layout(margin="2px 0 4px 0")), "ws-osc-channels")
        o["rowsw"] = {}
        o["norm"] = _tag(W.Dropdown(options=list(OSC_NORMS), value=self.osc_norm, description="Normalization", style=st_, layout=W.Layout(width="420px")), "ws-osc-norm")
        o["x0"] = _tag(W.FloatText(description="Window from", style=st_, layout=W.Layout(width="200px")), "ws-osc-x0")
        o["x1"] = _tag(W.FloatText(description="to", style=st_, layout=W.Layout(width="150px")), "ws-osc-x1")
        o["xunit"] = W.HTML()
        o["zin"] = _tag(W.Button(description="Zoom in ×2", layout=W.Layout(width="105px")), "ws-osc-zoom-in")
        o["zout"] = _tag(W.Button(description="Zoom out ×2", layout=W.Layout(width="110px")), "ws-osc-zoom-out")
        o["full"] = _tag(W.Button(description="Full range", layout=W.Layout(width="100px")), "ws-osc-full")
        o["cur_on"] = _tag(W.Checkbox(value=False, description="Cursor (nearest-sample readout)", indent=False, layout=W.Layout(width="250px")), "ws-osc-cursor-on")
        o["cur"] = _tag(W.FloatText(description="at", style=st_, layout=W.Layout(width="170px")), "ws-osc-cursor")
        o["prev"] = _tag(W.Button(description="◀ sample", layout=W.Layout(width="90px"), tooltip="move to the previous sample of the first drawn channel"), "ws-osc-prev")
        o["next"] = _tag(W.Button(description="sample ▶", layout=W.Layout(width="90px"), tooltip="move to the next sample of the first drawn channel"), "ws-osc-next")
        o["readout"] = _tag(W.HTML(), "ws-osc-readout")
        o["notes"] = _tag(W.HTML(), "ws-osc-notes")
        row = lambda *c: W.HBox(list(c), layout=W.Layout(align_items="center", flex_flow="row wrap"))   # noqa: E731
        o["viewbar"] = W.VBox([row(W.HTML('<span class="ws-lbl">Add</span>'), o["src"], o["target"], o["part"], o["add"], o["count"]),
                               o["rows"],
                               row(W.HTML('<span class="ws-lbl">Scale</span>'), o["norm"]),
                               row(W.HTML('<span class="ws-lbl">Zoom</span>'), o["x0"], o["x1"], o["xunit"], o["zin"], o["zout"], o["full"]),
                               row(W.HTML('<span class="ws-lbl">Inspect</span>'), o["cur_on"], o["cur"], o["prev"], o["next"]),
                               o["readout"], o["notes"]])
        o["yauto"] = _tag(W.ToggleButtons(options=[("Automatic", True), ("Manual", False)], value=True, style={"button_width": "100px"}), "ws-osc-yauto")
        o["ylo"] = _tag(W.FloatText(value=0.0, description="y min (displayed unit, SI)", style={"description_width": "190px"}, layout=W.Layout(width="320px")), "ws-osc-ylo")
        o["yhi"] = _tag(W.FloatText(value=1.0, description="y max (displayed unit, SI)", style={"description_width": "190px"}, layout=W.Layout(width="320px")), "ws-osc-yhi")
        o["shared"] = _tag(W.Checkbox(value=False, description="Stacked: one shared y scale for all panels (same unit only)", indent=False, layout=W.Layout(width="520px")),
                           "ws-osc-shared")
        o["adv_box"] = W.VBox([row(W.HTML('<span class="ws-lbl">y axis</span>'), o["yauto"]), row(o["ylo"], o["yhi"]), o["shared"],
                               W.HTML('<div class="ws-lbl" style="max-width:1100px">Rules of the instrument (engine oscilloscope model): only channels of the same domain share '
                                      'the x axis; an overlay needs one y unit and one signal representation; I/Q planes are drawn alone; nothing is resampled, aligned or '
                                      'interpolated; each curve keeps its own sample grid. Changing what is shown never recomputes the chain.</div>')])
        o["adv"] = _tag(W.Accordion(children=[o["adv_box"]], selected_index=None, layout=W.Layout(margin="6px 16px 0 16px")), "ws-osc-advanced")
        o["adv"].set_title(0, "Advanced settings · axis scaling")
        o["foot"] = ('<div class="ws-foot">UI Increment 10C · global comparative oscilloscope · every trace is an engine array or engine spectrum of the shared chain result '
                     '(copied, never recomputed or resampled) · selection rules, normalisation and notes from fmcwsim.lab_oscilloscope · results computed by fmcwsim</div>')
        self._osc = o
        o["domain"].observe(lambda c: self._osc_set("osc_domain", c["new"]), "value")
        o["layout"].observe(self._osc_on_layout, "value")
        o["norm"].observe(self._osc_on_norm, "value")
        o["src"].observe(lambda c: self._osc_sync_add(), "value")
        o["add"].on_click(lambda _b: self._osc_add())
        for k in ("x0", "x1"):
            o[k].observe(lambda c: self._osc_on_window(), "value")
        o["zin"].on_click(lambda _b: self._osc_zoom(0.5))
        o["zout"].on_click(lambda _b: self._osc_zoom(2.0))
        o["full"].on_click(lambda _b: self._osc_zoom(None))
        o["cur_on"].observe(lambda c: self._osc_on_cursor(), "value")
        o["cur"].observe(lambda c: self._osc_on_cursor(), "value")
        o["prev"].on_click(lambda _b: self._osc_step(-1))
        o["next"].on_click(lambda _b: self._osc_step(+1))
        o["yauto"].observe(lambda c: self._osc_on_y(), "value")
        o["ylo"].observe(lambda c: self._osc_on_y(), "value")
        o["yhi"].observe(lambda c: self._osc_on_y(), "value")
        o["shared"].observe(lambda c: self._osc_set("osc_shared", bool(c["new"])), "value")
        self._osc_sync_add()

    def _osc_row(self, ch):
        """The widgets of one channel row (built once per channel)."""
        rw = self._osc["rowsw"].get(ch["id"])
        if rw is None:
            cb = _tag(W.Checkbox(value=ch["enabled"], description="", indent=False, layout=W.Layout(width="28px")), f"ws-osc-on-{ch['id']}")
            txt = _tag(W.HTML(), f"ws-osc-row-{ch['id']}")
            rm = _tag(W.Button(description="Remove", layout=W.Layout(width="80px")), f"ws-osc-remove-{ch['id']}")
            cb.observe(lambda c, i=ch["id"]: self._osc_toggle(i, bool(c["new"])), "value")
            rm.on_click(lambda _b, i=ch["id"]: self._osc_remove(i))
            rw = (W.HBox([cb, rm, txt], layout=W.Layout(align_items="center")), cb, txt, rm)
            self._osc["rowsw"][ch["id"]] = rw
        return rw

    def _osc_sync_rows(self):
        o = self._osc
        new = [ch for ch in self.osc_channels if ch["id"] not in o["rowsw"]]
        o["rows"].children = tuple(self._osc_row(ch)[0] for ch in self.osc_channels)
        if new:                                                      # 10D.2: freshly created row widgets (Colab / ipywidgets 7.x state race)
            self._resync_later(o["rows"])
        n = len(self.osc_channels)
        o["count"].value = (f'<span class="ws-lbl">{n} / {OSC_MAX} channels'
                            + (' · limit reached (the engine oscilloscope draws at most 8 traces): remove one to add another' if n >= OSC_MAX else "") + "</span>")
        o["add"].disabled = n >= OSC_MAX

    def _osc_sync_add(self):
        o = self._osc
        src = o["src"].value
        o["target"].layout.display = None if src == "echo" else "none"
        tg = self._osc_targets()
        opts = [(f"{i} ({n})", i) for i, n in tg] or [("(no enabled target)", "")]
        if [v for _l, v in o["target"].options] != [v for _l, v in opts]:
            o["target"].options = opts
        o["part"].layout.display = "none" if OSC_SOURCES[src][3] else None

    # ------------------------------------------------------------------ display actions (never a state edit, never a recomputation)
    def _osc_set(self, attr, value):
        if self._muted:
            return
        setattr(self, attr, value)
        self.osc_notice = ""
        self._render()

    def _osc_on_layout(self, change):
        if self._muted:
            return
        self.osc_layout = change["new"]
        self.osc_notice = ""
        self._render()

    def _osc_on_norm(self, change):
        if self._muted:
            return
        self.osc_norm = change["new"]
        self.osc_notice = ""
        self._render()

    def _osc_add(self):
        o = self._osc
        if len(self.osc_channels) >= OSC_MAX:
            self.osc_notice = f"At most {OSC_MAX} channels can be compared (the engine oscilloscope limit): remove one first."
            return self._render()
        src = o["src"].value
        tgt = o["target"].value if src == "echo" else None
        if src == "echo" and not tgt:
            self.osc_notice = "There is no enabled target whose echo could be shown."
            return self._render()
        part = "real" if OSC_SOURCES[src][3] else o["part"].value
        if any(c["src"] == src and c["target"] == tgt and c["part"] == part for c in self.osc_channels):
            self.osc_notice = "This channel is already in the list."
            return self._render()
        self._osc_new_channel(src, tgt, part)
        self.osc_notice = ""
        self._render()

    def _osc_remove(self, cid):
        self.osc_channels = [c for c in self.osc_channels if c["id"] != cid]
        self._osc["rowsw"].pop(cid, None)
        self.osc_notice = ""
        self._render()

    def _osc_toggle(self, cid, on):
        if self._muted:
            return
        for c in self.osc_channels:
            if c["id"] == cid:
                c["enabled"] = on
        self._render()

    def _osc_xscale(self):
        return (1e3, "ms") if self.osc_domain == "Time" else (1.0, "Hz")

    def _osc_on_window(self):
        if self._muted:
            return
        f, _u = self._osc_xscale()
        x0, x1 = float(self._osc["x0"].value) / f, float(self._osc["x1"].value) / f
        if not x1 > x0:
            self.osc_notice = "The window needs 'from' < 'to'; the previous window is kept."
        else:
            self.osc_window[self.osc_domain] = (x0, x1)
            self.osc_notice = ""
        self._render()

    def _osc_zoom(self, factor):
        spec = self.osc_last.get("spec")
        if factor is None or spec is None:
            self.osc_window[self.osc_domain] = None
        else:
            x0, x1 = self._osc_xlim(spec) or spec.x_extent()
            c, h = 0.5 * (x0 + x1), 0.5 * (x1 - x0) * factor
            self.osc_window[self.osc_domain] = (c - h, c + h)
        self.osc_notice = ""
        self._render()

    def _osc_on_cursor(self):
        if self._muted:
            return
        o = self._osc
        f, _u = self._osc_xscale()
        if not o["cur_on"].value:
            self.osc_cursor[self.osc_domain] = None
        else:
            v = float(o["cur"].value) / f
            if v == 0.0 and self.osc_cursor[self.osc_domain] is None and self.osc_last.get("spec") is not None:
                x0, x1 = self._osc_xlim(self.osc_last["spec"]) or self.osc_last["spec"].x_extent()
                v = 0.5 * (x0 + x1)                                   # first activation: the centre of the window
            self.osc_cursor[self.osc_domain] = v
        self._render()

    def _osc_step(self, k):
        spec = self.osc_last.get("spec")
        if spec is None:
            return
        x = np.asarray(spec.lines()[0].trace.x)
        cur = self.osc_cursor[self.osc_domain]
        if cur is None:
            x0, x1 = self._osc_xlim(spec) or spec.x_extent()
            cur = 0.5 * (x0 + x1)
        j = int(np.clip(LU._nearest(x, cur) + k, 0, x.size - 1))
        self.osc_cursor[self.osc_domain] = float(x[j])
        self._render()

    def _osc_on_y(self):
        if self._muted:
            return
        o = self._osc
        self.osc_yauto = bool(o["yauto"].value)
        lo, hi = float(o["ylo"].value), float(o["yhi"].value)
        if not self.osc_yauto and not hi > lo:
            self.osc_notice = "Manual y limits need y min < y max; the automatic scale is kept."
            self.osc_yauto = True
        else:
            self.osc_ylim = (lo, hi)
            self.osc_notice = ""
        self._render()

    # ------------------------------------------------------------------ rendering
    def _osc_current(self) -> bool:
        return self.osc_run is not None and L.block_hash(self.osc_run.state, "B8") == L.block_hash(self.state, "B8")

    def _osc_sync_widgets(self, out):
        """Widget values in line with the display state (without triggering actions)."""
        o = self._osc
        f, u = self._osc_xscale()
        spec = out["spec"]
        self._muted = True
        try:
            o["domain"].value = self.osc_domain
            o["layout"].value = self.osc_layout
            o["norm"].value = self.osc_norm
            o["xunit"].value = f'<span class="ws-lbl">{u}</span>'
            if spec is not None:
                x0, x1 = self._osc_xlim(spec) or spec.x_extent()
                o["x0"].value, o["x1"].value = round(x0 * f, 9), round(x1 * f, 9)
            cur = self.osc_cursor[self.osc_domain]
            o["cur_on"].value = cur is not None
            o["cur"].value = round(cur * f, 9) if cur is not None else 0.0     # no value of the other domain is ever shown in this domain's unit
            o["cur"].description = f"at ({u})"
            for ch in self.osc_channels:
                self._osc_row(ch)[1].value = ch["enabled"]
        finally:
            self._muted = False
        self._osc_sync_add()

    def _osc_row_html(self, ch, status, reason, info, lab):
        col = {"CURRENT": "#1a7f37", "STALE": "#b26b00", "HIDDEN": "#6b7685"}.get(status, "#b3261e")
        sw = f'<span style="color:{LU.color_for(lab)}">&#9632;</span> ' if status in ("CURRENT", "STALE") else ""
        prov = info.get("prov") or ""
        rep = OSC_REP[info["rep"]] if not info["plane"] else "I/Q plane: Q versus I, equal scales (" + OSC_REP[info["rep"]] + ")"
        detail = html.escape(reason) if reason else html.escape(f"{OSC_SOURCES[ch['src']][1]} · {rep}" + (f" · engine source: {prov}" if prov else ""))
        return (f'<span style="font-size:12.5px">{sw}<b>{html.escape(lab)}</b> &nbsp;<span style="color:{col};font-weight:600">{status}</span>'
                f' &nbsp;<span style="color:#5f6b7a">{detail}</span></span>')

    def _osc_png(self, out) -> bytes:
        spec = out["spec"]
        if spec is None:
            if not self.osc_channels:
                return self._tx_wrapped_message("No channel yet — choose a signal above and press 'Add channel'.")
            if all(r[1] == "HIDDEN" for r in out["rows"]):
                return self._tx_wrapped_message("Every channel is switched off — tick a channel to draw it.")
            if out["error"]:
                return self._tx_wrapped_message("Nothing can be drawn: " + out["error"])
            return self._tx_wrapped_message("No selected channel can be drawn with the present settings — the reason is given next to each channel above.")
        xl = self._osc_xlim(spec)
        cur = self.osc_cursor[self.osc_domain]
        fig = LU.build_figure(spec, xlim=xl, cursor_x=cur, overlay=out["overlay"], size_px=(OSC_FIG_PX, 0), dpi=100)
        O._clean_empty_unit_labels(fig)
        fig.text(0.995, 0.005, scenario_fig_note("copies of engine arrays / spectra · computed by fmcwsim · scaled educational scene", self.state),
                 ha="right", va="bottom", fontsize=8, color="#a3adb9")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        return buf.getvalue()

    def _render_osc(self):
        self._osc_cache = {k: v for k, v in self._osc_cache.items() if k[-1] == id(self.osc_run)}      # drop the copies of an older result
        out = self._osc_assemble()
        self.osc_last = out
        o = self._osc
        self._osc_sync_rows()
        for ch, status, reason, info, lab in out["rows"]:
            self._osc_row(ch)[2].value = self._osc_row_html(ch, status, reason, info, lab)
        self._osc_sync_widgets(out)
        n_draw = len(out["drawn"])
        n_stale = sum(1 for r in out["rows"] if r[1] == "STALE")
        n_bad = sum(1 for r in out["rows"] if r[1] not in ("CURRENT", "STALE", "HIDDEN"))
        dot = "bad" if n_draw == 0 and self.osc_channels else ("stale" if n_stale else ("cond" if n_bad else ""))
        txt = f"Oscilloscope: {n_draw} drawn" + (f" · {n_stale} STALE" if n_stale else "") + (f" · {n_bad} not drawn" if n_bad else "")
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            '<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity"><span class="ws-dot {dot}"></span>{txt}</span></div>')
        if self.osc_run is None:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>NOT COMPUTED — press Run</span>'
            self.w_run.layout.display = None
        elif self._osc_current():
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed upstream</span>'
            self.w_run.layout.display = None
        msgs = [self.osc_notice] if self.osc_notice else []
        if out["overlay"]:
            msgs.append("STALE: at least one drawn channel belongs to a result of an older configuration (watermark); press Run to recompute the chain.")
        self.w_msg.value = "".join(f'<div class="ws-msg lab-tag-ws-osc-message" style="padding:2px 16px">ⓘ {html.escape(m)}</div>' for m in msgs)
        notes = list(out["notes"])
        o["notes"].value = ("" if not notes else '<div class="ws-lbl" style="max-width:1300px">' + "".join(f"• {html.escape(n)}<br>" for n in notes) + "</div>")
        spec, cur = out["spec"], self.osc_cursor[self.osc_domain]
        rows = LU.readout(spec, cur) if spec is not None and cur is not None else []
        out["readout"] = rows
        o["readout"].value = (LU.readout_html(rows, cur, spec.x_unit, out["overlay"], self._osc_xlim(spec) or spec.x_extent())
                              if rows else ('<span class="ws-lbl">Tick "Cursor" to read the nearest sample of every drawn channel (no interpolation).</span>' if spec is not None else ""))
        self.w_interp.value = ('<span class="ws-interp">ⓘ Each channel is a copy of a signal the chain already computed. Overlay compares signals of one kind on one axis; '
                               'stacked panels compare different stages one under the other on the same time or frequency axis. Changing what is shown never recomputes the chain.</span>')
        self.w_eq.value = (r"$$y_{\mathrm{norm}} = y / \max|y| \quad\text{(peak)},\qquad y_{\mathrm{norm}} = \frac{y - \min y}{\max y - \min y}\quad\text{(range)}$$"
                           if self.osc_norm != "none" else r"$$\text{display only: no equation is evaluated by the oscilloscope}$$")
        box = '<div class="ws-metric"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        self.w_m1.value = box.format(n="Channels drawn", v=f"{n_draw} / {len(self.osc_channels)}", t=f"at most {OSC_MAX} (engine oscilloscope)")
        if spec is not None:
            x0, x1 = self._osc_xlim(spec) or spec.x_extent()
            self.w_m2.value = box.format(n="Window", v=f"{LU.eng_format(x1 - x0, spec.x_unit)}", t=f"{LU.eng_format(x0, spec.x_unit)} … {LU.eng_format(x1, spec.x_unit)}")
        else:
            self.w_m2.value = box.format(n="Window", v="—", t="nothing drawn")
        self.w_plot.value = self._osc_png(out)

    def _osc_reset_display(self):
        self._osc_cache = {}
        self.osc_channels = []
        self._osc_seq = 0
        self.osc_domain, self.osc_layout, self.osc_norm = "Time", "overlay", "none"
        self.osc_window = {"Time": None, "Frequency": None}
        self.osc_cursor = {"Time": None, "Frequency": None}
        self.osc_yauto, self.osc_ylim, self.osc_shared, self.osc_notice = True, (0.0, 1.0), False, ""
        for src, tgt, part in OSC_DEFAULT:
            self._osc_new_channel(src, tgt, part)
        if self._osc is not None:
            self._osc["rowsw"].clear()
            self._muted = True
            try:
                self._osc["yauto"].value = True
                self._osc["shared"].value = False
            finally:
                self._muted = False
            self._osc["adv"].selected_index = None


# ============================================================================================== UI Increment 10E.1: physical-scale configuration and parameter controls
# Approved design: ui_workspace/mockups_10e1/mockup_10e1.html (commit 939d63e). Nothing here is a new physical model: the two configurations are accepted engine scenes
# (default_state() and the preset PHYSICAL_PRESET), every edit goes through lab_core.set_field (LabRefusal = engine input domain) and every coupled verdict is the engine's own
# lab_core.validate() finding. The observation ADVISORY of the DSP scope displays the engine's own motion-fit observation policy (dsp_motion.observation_conditions:
# fewer than 1 period REFUSED at run, 3 needed, 5 recommended; POLICY values, not certified thresholds): it never refuses, never certifies an estimate, and the
# 3-period (15 s at 0.2 Hz) guideline is stated as requiring scientific verification.
CONFIG_OPTIONS = (("Educational · scaled", "educational"), ("Physical · laboratory", "physical"))
UNIT_SETS = {"Hz": (("Hz", 1.0), ("kHz", 1e3), ("MHz", 1e6), ("GHz", 1e9)), "s": (("µs", 1e-6), ("ms", 1e-3), ("s", 1.0))}
# primary physical fields of the Generator in a lab-class scene: (path, label, unit family, initial unit, convenience slider range or None, state-dependent restrictions)
_PF_F0 = ("generator.f0_hz", "Carrier f<sub>0</sub> (start)", "Hz", "GHz", None,
          "antenna apertures must span at least one wavelength (TX / RX patterns); far-field distances and RF-rate noise use the highest frequency f<sub>0</sub> + B")
_PF_BW = ("generator.bandwidth_hz", "Bandwidth B", "Hz", "MHz", (1.0e6, 2.0e9),
          "the beat frequency must stay below f<sub>s</sub>/2 (ADC aliasing finding); the receiver far-field distance R ≥ max(2d²/λ, 10λ) uses λ at f<sub>0</sub> + B")
_PF_TC = ("generator.chirp_s", "Ramp duration T<sub>c</sub>", "s", "ms", None,
          "the DSP kept window must end within T<sub>rep</sub>; the DSP routes expect whole repetitions (T<sub>rep</sub>·f<sub>s</sub> an integer)")
_PF_DF = ("generator.sfcw_step_hz", "Frequency step Δf", "Hz", "MHz", None, "the SFCW plan of the DSP routes needs R<sub>max</sub> &lt; c/(2Δf)")
_PF_TS = ("generator.sfcw_t_step_s", "Step duration", "s", "ms", None, "the IF settling policy judges every dwell (SFCW)")
PHYS_GEN = {"sawtooth": (_PF_F0, _PF_BW, _PF_TC), "triangle": (_PF_F0, _PF_BW, _PF_TC), "cw": (_PF_F0,), "sfcw": (_PF_F0, _PF_DF, _PF_TS)}
# 10E.1 mockup-compliance fixes: ADC sampling frequency and IF cutoff as numeric fields with units (both configurations)
_PF_FS = ("record.fs_hz", "Sampling frequency f<sub>s</sub>", "Hz", "kHz", None,
          "f<sub>s</sub> is the record time base shared by the whole chain (an edit recomputes it from Propagation; the record duration is kept by rescaling N and the analog grid "
          "factor is set as before); the fastest beat must stay below f<sub>s</sub>/2 (ADC aliasing finding); the dense record must fit the engine memory bound; the DSP routes "
          "expect whole repetitions (T<sub>rep</sub>·f<sub>s</sub> an integer)")
_PF_FC = ("if_chain.lpf_fc_hz", "Cutoff frequency f<sub>c</sub>", "Hz", "kHz", (CUTOFF_MIN_HZ, CUTOFF_MAX_HZ),
          "the engine designs the filter for the record sampling (IF filter design checks); the IF output bound is judged at run (R-IF-BOUND-TOLERANCE); only the difference "
          "channel reaches the IF (R-IF-TOTAL)")
CHAIN_SKIP = ("R-IF-BOUND-TOLERANCE", "L-UPSTREAM-REFUSED")      # decided only at run (the IF chip says so) / folded into the affected blocks
BLOCK_SCOPE = {v: k for k, v in SCOPE_BLOCK.items()}
OBS_ROUTES = ("cw_displacement", "cw_sidebands", "fmcw_displacement", "sfcw_displacement")
OBS_SHOW = ("REFUSED", "INSUFFICIENT")      # engine periods_status shown as an advisory (below dsp_motion.PERIODS_MIN = 3 periods); MARGINAL / ADEQUATE: nothing shown
from fmcwsim import dsp_motion as _dm  # noqa: E402  (engine observation policy, read only)


def _fmt_q(v, fam: str) -> str:
    """A quantity with the largest unit of its family that keeps it >= 1 (display only; the state keeps SI values)."""
    units = UNIT_SETS[fam]
    name, s = units[0]
    for n, sc in units:
        if abs(v) >= sc:
            name, s = n, sc
    return f"{v / s:.6g} {name}"


def _fmt_len(m: float) -> str:
    return f"{m * 100:.2f} cm" if abs(m) < 1.0 else f"{m:.4g} m"


class _UnitField:
    """10E.1: one physical parameter as a numeric field with a unit selector (the engine always receives SI values; changing the unit re-expresses the SAME quantity),
    an optional logarithmic convenience slider that never overwrites or misrepresents the state, an on-demand (i) help with the engine input domain, the reference
    example, the UI range and the state-dependent restrictions, and the inline feedback of a refused edit (with an explicit boundary correction where the engine
    domain has a closed bound)."""

    def __init__(self, ws, spec, apply=None, caption=None, slider=None):
        self.ws = ws
        self.path, self.label, self.fam, self.unit, self.srange, self.dep = spec
        self._apply_fn = apply or ws._phys_apply          # (path, SI value) -> None on success, the LabRefusal otherwise (state unchanged)
        self._cap_fn = caption or ws._phys_caption
        self.units = dict(UNIT_SETS[self.fam])
        self.plain = re.sub(r"<[^>]+>", "", self.label)
        self._mute = False
        self._bound = self._req = None
        key = self.path.split(".")[1]
        self.w_info = _tag(W.ToggleButton(value=False, description="i", tooltip=f"Ranges of {self.plain}", layout=W.Layout(width="22px", height="22px")), f"ws-info-{key}")
        self.w_info.add_class("ws-ib")
        self.w_num = _tag(W.FloatText(layout=W.Layout(width="112px")), f"ws-num-{key}")
        self.w_unit = _tag(W.Dropdown(options=list(self.units), value=self.unit, layout=W.Layout(width="74px")), f"ws-unit-{key}")
        row = [self.w_num, self.w_unit]
        self.w_sl = None
        if slider is not None:                             # an existing logarithmic slider becomes the optional convenience control (its edits come through here only)
            self.w_sl = slider
            row.append(self.w_sl)
        elif self.srange:
            lo, hi = self.srange
            self.w_sl = _tag(W.FloatLogSlider(value=lo, base=10, min=math.log10(lo), max=math.log10(hi), step=0.01, readout=False, continuous_update=False,
                                              layout=W.Layout(width="170px")), f"ws-slider-{key}")
            row.append(self.w_sl)
        self.w_cap = _tag(W.HTML(), f"ws-cap-{key}")
        self.box = W.VBox([W.HBox([W.HTML(f'<span class="ws-lbl">{self.label}</span>'), self.w_info], layout=W.Layout(align_items="center")),
                           W.HBox(row, layout=W.Layout(align_items="center")), self.w_cap], layout=W.Layout(margin="0 16px 0 0"))
        self.w_help = _tag(W.HTML(), f"ws-help-{key}")
        self.w_close = _tag(W.Button(description="×", tooltip="Close", layout=W.Layout(width="30px")), f"ws-help-close-{key}")
        self.help_box = W.HBox([self.w_help, self.w_close], layout=W.Layout(width="100%", display="none", align_items="flex-start"))
        self.w_fb = _tag(W.HTML(), f"ws-feedback-{key}")
        self.w_use = _tag(W.Button(button_style="primary", layout=W.Layout(width="auto")), f"ws-use-bound-{key}")
        self.w_keep = _tag(W.Button(layout=W.Layout(width="auto")), f"ws-keep-{key}")
        self.offer = W.HBox([self.w_use, self.w_keep], layout=W.Layout(display="none"))
        self.fb_box = W.VBox([self.w_fb, self.offer], layout=W.Layout(width="100%", display="none"))
        self.w_info.observe(lambda c: setattr(self.help_box.layout, "display", None if c["new"] else "none"), "value")
        self.w_close.on_click(lambda _b: setattr(self.w_info, "value", False))
        self.w_num.observe(self._on_num, "value")
        self.w_unit.observe(self._on_unit, "value")
        if self.w_sl is not None:
            self.w_sl.observe(self._on_slider, "value")
        self.w_use.on_click(lambda _b: self._use_bound())
        self.w_keep.on_click(lambda _b: self.clear_feedback())

    def fmt(self, v) -> str:
        return _fmt_q(float(v), self.fam)

    def value(self) -> float:
        return float(self.ws._get(self.path))

    def sync(self):
        """Field, slider and caption in line with the state, without any edit (the slider shows an out-of-range value at its rail, dimmed and labelled)."""
        v, s = self.value(), self.units[self.unit]
        cap = self._cap_fn(self.path)
        self._mute = True
        was, self.ws._muted = self.ws._muted, True
        try:
            self.w_num.value = float(f"{v / s:.12g}")
            if self.w_sl is not None:
                lo, hi = self.srange
                inside = lo <= v <= hi
                if self.w_sl.min != math.log10(lo) or self.w_sl.max != math.log10(hi):     # the convenience rail stays the UI range (never widened, never clipping the state)
                    self.w_sl.min, self.w_sl.max = -300.0, 300.0
                    self.w_sl.min, self.w_sl.max = math.log10(lo), math.log10(hi)
                self.w_sl.value = min(max(v, lo), hi)
                (self.w_sl.remove_class if inside else self.w_sl.add_class)("ws-offscale")
                if not inside:
                    cap = f"▸ beyond the slider range ({self.fmt(lo)} – {self.fmt(hi)}) · the typed value is kept"
        finally:
            self._mute = False
            self.ws._muted = was
        self.w_cap.value = f'<span class="ws-cap">{cap}</span>'
        self.w_help.value = self.ws._phys_help(self)

    def _on_unit(self, change):
        self.unit = change["new"]
        self.sync()                          # the same quantity in another unit: never an edit

    def _on_num(self, change):
        if self._mute or self.ws._muted:
            return
        try:
            req = float(change["new"]) * self.units[self.unit]
        except (TypeError, ValueError):
            return
        if math.isclose(req, self.value(), rel_tol=1e-12, abs_tol=0.0):
            return
        self._apply(req)

    def _on_slider(self, change):
        if self._mute or self.ws._muted:
            return
        new, v = float(change["new"]), self.value()
        lo, hi = self.srange
        if abs(math.log10(new) - math.log10(min(max(v, lo), hi))) <= 0.0051:
            return                           # a front-end snap of the present value to the slider grid (or its rail): never an edit
        self._apply(new)

    def _apply(self, req):
        err = self._apply_fn(self.path, req)
        if err is None:
            self.clear_feedback()
        else:
            self._refused(req, err)

    def _refused(self, req, err):
        lo, lo_open, hi, hi_open = self.ws._phys_domain(self.path)
        cur = self.value()
        above = hi is not None and (req > hi or (hi_open and req >= hi))
        below = lo is not None and (req < lo or (lo_open and req <= lo))
        self._bound = (hi if above and not hi_open else lo if below and not lo_open else None)
        self._req = req
        det = f'<details><summary>Details</summary><code>{html.escape(str(err))}</code></details>'
        if above or below:
            head = (f"⊘ {self.plain} = {self.fmt(req)} is outside the engine input domain ({self.ws._phys_domain_text(self.path, self.fam)}). "
                    f"<b>Not applied</b>: still {self.fmt(cur)}.")
        else:
            head = f"⊘ {self.plain} = {self.fmt(req)} was refused by the engine model. <b>Not applied</b>: still {self.fmt(cur)}."
        self.w_fb.value = f'<div class="ws-fb bad">{head} {det}</div>'
        if self._bound is not None:
            self.w_use.description = f"Use {self.fmt(self._bound)} (engine domain limit)"
            self.w_keep.description = f"Keep {self.fmt(cur)}"
            self.offer.layout.display = None
        else:
            self.offer.layout.display = "none"
        self.fb_box.layout.display = None
        self.sync()

    def _use_bound(self):
        b, req = self._bound, self._req
        if b is None:
            return
        err = self._apply_fn(self.path, b)
        if err is not None:
            self._refused(b, err)
            return
        self._bound = None
        self.offer.layout.display = "none"
        self.w_fb.value = (f'<div class="ws-fb info">ⓘ applied {self.fmt(b)} · requested {self.fmt(req)} — the limit of the engine input domain, '
                           'not a certified operating limit</div>')
        self.fb_box.layout.display = None

    def clear_feedback(self):
        self._bound = None
        self.w_fb.value = ""
        self.offer.layout.display = "none"
        self.fb_box.layout.display = "none"


class _PhysMixin:
    """UI Increment 10E.1 (mixed into LabWorkspace): Educational / Physical configuration selector, unit-aware Generator fields of a lab-class scene, the chain-level
    engine verdict strip with the affected blocks, and the DSP observation advisory."""

    def _phys_init(self, st):
        self.config = "physical" if st.name == PHYSICAL_PRESET else "educational"
        self._cfg_pending = None
        self._loaded = None                  # the state as loaded (configuration / Reset): later differences are the user's unsaved edits
        self._dom_cache = {}
        self._val_cache = (None, None)
        self._ref_cache = None

    def _reference_state(self) -> L.LabState:
        return L.preset_state(PHYSICAL_PRESET) if self.config == "physical" else default_state()

    def _phys_reference(self) -> L.LabState:
        if self._ref_cache is None:
            self._ref_cache = L.preset_state(PHYSICAL_PRESET)
        return self._ref_cache

    def _phys_build(self):
        hdr = next(w for w in self.widget.children if isinstance(w, W.HBox) and self.w_header in w.children)
        self.w_config = _tag(W.ToggleButtons(options=list(CONFIG_OPTIONS), value=self.config, style={"button_width": "152px"},
                                             tooltips=["Fast IF demonstration: illustrative scaled scene (c = 1000 m/s)",
                                                       f"Engine-accepted reference preset {PHYSICAL_PRESET}: laboratory-class EXAMPLE values, not a validated experiment"]), "ws-config")
        hdr.children = (self.w_header, W.HBox([self.w_config, self.w_reset], layout=W.Layout(align_items="center", flex="0 0 auto")))
        self.w_cfm_text = _tag(W.HTML(), "ws-config-confirm-text")
        self.w_cfm_load = _tag(W.Button(description="Load configuration", button_style="primary", layout=W.Layout(width="auto")), "ws-config-load")
        self.w_cfm_keep = _tag(W.Button(description="Keep current configuration", layout=W.Layout(width="auto")), "ws-config-keep")
        self.w_cfm = W.HBox([self.w_cfm_text, self.w_cfm_load, self.w_cfm_keep], layout=W.Layout(display="none", align_items="center", padding="4px 16px", flex_flow="row wrap"))
        self.w_cfm.add_class("ws-confirm")
        self.w_chain = _tag(W.HTML(), "ws-chain-findings")
        self.w_obs_btn = _tag(W.Button(layout=W.Layout(width="auto", display="none")), "ws-obs-reference")
        self.w_chain_box = W.VBox([self.w_chain, self.w_obs_btn], layout=W.Layout(padding="0 16px", display="none"))
        root = list(self.widget.children)
        root.insert(root.index(hdr) + 1, self.w_cfm)
        root.insert(root.index(self._ctrls_box) + 1, self.w_chain_box)
        self.widget.children = tuple(root)
        # IF cutoff: numeric field with units; the accepted logarithmic slider w_cutoff stays as the optional convenience control, its edits now pass through the field
        # (a value outside 100 Hz - 3.9 kHz is typed, kept and shown; the slider never overwrites it)
        self.w_cutoff.unobserve_all("value")
        self._if_fc = _UnitField(self, _PF_FC, apply=self._if_fc_apply, caption=self._if_fc_caption, slider=self.w_cutoff)
        ch = list(self._ctrls_box.children)
        i = ch.index(self.w_cutoff)
        ch[i - 1:i + 2] = [self._if_fc.box]                                  # the former label, slider and value text
        self._ctrls_box.children = tuple(ch) + (self._if_fc.help_box, self._if_fc.fb_box)
        self._if_fc.sync()
        self.w_config.observe(self._on_config, "value")
        self.w_cfm_load.on_click(lambda _b: self.load_configuration(self._cfg_pending))
        self.w_cfm_keep.on_click(lambda _b: self._cfg_keep())
        self.w_obs_btn.on_click(lambda _b: self._obs_use_reference())

    # ------------------------------------------------------------------ configuration
    def _edited(self) -> list:
        """Fields (registry doc text) whose value differs from the state as loaded; local / display-only fields (view windows) are not edits."""
        if self._loaded is None:
            return []
        a, b = L.to_flat(self._loaded), L.to_flat(self.state)
        reg = {**L.field_registry(self._loaded), **L.field_registry(self.state)}
        out = []
        for k in sorted(set(a) | set(b)):
            if k in ("mode", "scale", "name") or a.get(k) == b.get(k):
                continue
            fi = reg.get(k)
            if fi is not None and (fi.local or fi.display_only):
                continue
            tgt = re.match(r"targets\[([^\]]+)\]", k)
            out.append((f"{tgt.group(1)}: " if tgt else "") + (fi.doc if fi is not None and fi.doc else k))
        return out

    def _on_config(self, change):
        if self._muted:
            return
        target = change["new"]
        if target == self.config:
            return
        edits = self._edited()
        if not edits:
            self.load_configuration(target)
            return
        self._cfg_pending = target
        self._muted = True
        try:
            self.w_config.value = self.config          # the selector keeps showing the configuration really loaded until the user decides
        finally:
            self._muted = False
        dest = dict((v, k) for k, v in CONFIG_OPTIONS)[target]
        shown = "; ".join(edits[:3]) + (f"; … {len(edits) - 3} more" if len(edits) > 3 else "")
        n = len(edits)
        self.w_cfm_text.value = (f'<span>ⓘ Loading <b>{dest}</b> replaces the current configuration with its reference scene; your {n} unsaved edit{"s" if n != 1 else ""} '
                                 f'({html.escape(shown)}) {"are" if n != 1 else "is"} discarded.</span>')
        self.w_cfm.layout.display = None

    def _cfg_keep(self):
        self._cfg_pending = None
        self.w_cfm.layout.display = "none"

    def load_configuration(self, cfg: str):
        """Load the reference scene of a configuration ('educational' = the Fast IF demonstration, 'physical' = PHYSICAL_PRESET) as a whole scene (Reset of that configuration)."""
        if cfg not in dict((v, k) for k, v in CONFIG_OPTIONS):
            raise ValueError(f"cfg must be one of {[v for _k, v in CONFIG_OPTIONS]}")
        self._cfg_pending = None
        self.w_cfm.layout.display = "none"
        self.config = cfg
        self._muted = True
        try:
            self.w_config.value = cfg
        finally:
            self._muted = False
        self.reset()

    # ------------------------------------------------------------------ engine domain and help
    def _phys_domain(self, path):
        """(lo, lo_open, hi, hi_open) of a field from the engine registry; a bound is closed when the engine accepts the bound value itself (lab_core.set_field)."""
        if path not in self._dom_cache:
            fi = L.field_registry(self.state)[path]
            opn = []
            for b in (fi.lo, fi.hi):
                if b is None:
                    opn.append(None)
                    continue
                try:
                    L.set_field(self.state, path, b)
                    opn.append(False)
                except L.LabRefusal:
                    opn.append(True)
            self._dom_cache[path] = (fi.lo, opn[0], fi.hi, opn[1])
        return self._dom_cache[path]

    def _phys_domain_text(self, path, fam) -> str:
        lo, lo_open, hi, hi_open = self._phys_domain(path)
        parts = []
        if lo is not None:
            parts.append(f"{'>' if lo_open else '≥'} {_fmt_q(lo, fam)}")
        if hi is not None:
            parts.append(f"{'<' if hi_open else '≤'} {_fmt_q(hi, fam)}")
        return " and ".join(parts) or "any value"

    def _phys_help(self, f) -> str:
        refst = self._phys_reference() if self.config == "physical" else default_state()
        ref = getattr(getattr(refst, f.path.split(".")[0]), f.path.split(".")[1])
        where = (f"engine-accepted preset {PHYSICAL_PRESET}; not a validated experiment" if self.config == "physical"
                 else "Fast IF demonstration scene (illustrative scaled scene)")
        ui = (f"slider {f.fmt(f.srange[0])} – {f.fmt(f.srange[1])} (logarithmic); any value can be typed" if f.srange else "numeric field only; any unit")
        rows = ((f'<span class="ws-tag dom">ENGINE DOMAIN</span>', f"{self._phys_domain_text(f.path, f.fam)} — accepted input, <b>not</b> an operating limit"),
                (f'<span class="ws-tag ex">REFERENCE EXAMPLE</span>', f"{f.fmt(ref)} ({where})"),
                (f'<span class="ws-tag ui">UI RANGE</span>', ui),
                (f'<span class="ws-tag st">STATE-DEPENDENT</span>', f"{f.dep} — judged by the engine for the present scene (block validity)"))
        return (f'<div><b>{f.label} · ranges</b></div>' + "".join(f'<div>{t}{x}</div>' for t, x in rows))

    def _phys_caption(self, path) -> str:
        g, c = self.state.generator, self.state.propagation.c_mps
        if path == "generator.f0_hz":
            return f"λ<sub>0</sub> = c/f<sub>0</sub> = {_fmt_len(c / g.f0_hz)}"
        if path == "generator.bandwidth_hz":
            return f"sweep to f<sub>0</sub> + B = {_fmt_q(g.f0_hz + g.bandwidth_hz, 'Hz')}"
        if path == "generator.chirp_s":
            T = self._gen_t_rep()
            return f"reset {_fmt_q(g.idle_s, 's') if g.idle_s else '0 s'} · T<sub>rep</sub> = {_fmt_q(T, 's')}" if T else ""
        if path == "generator.sfcw_step_hz":
            return f"N = {g.sfcw_n_steps} steps · synthetic span {_fmt_q(g.sfcw_n_steps * g.sfcw_step_hz, 'Hz')}"
        return ""

    def _phys_apply(self, path, value):
        """A Generator edit from a unit field: None on success; the LabRefusal (state unchanged) otherwise."""
        try:
            new = self._gen_apply_obs(self._gen_view_window(L.set_field(self.state, path, value)))
        except L.LabRefusal as e:
            return e
        self.message = ""
        self.state = new
        self._sync_generator()
        if self.auto():
            self._compute()
        self._render()
        return None

    def _adc_fs_apply(self, path, f):
        """ADC sampling-frequency field: the same engine edit as the former selector (record.fs_hz, the record duration kept through n_samples, the dense-grid factor),
        validated by lab_core; None on success, the LabRefusal (state unchanged) otherwise."""
        r = self.state.record
        try:
            L.set_field(self.state, "record.fs_hz", float(f))             # the engine input domain of f_s first (f_s > 0)
            new = L.set_fields(self.state, [("record.fs_hz", float(f)), ("record.n_samples", max(16, int(round(f * r.n_samples / r.fs_hz)))),
                                            ("record.oversample", max(1, int(round(ADC_DENSE_REF_HZ / f))))])
        except L.LabRefusal as e:
            return e
        self._adc_commit(new)
        return None

    def _adc_fs_caption(self, path) -> str:
        r = self.state.record
        return f"T<sub>s</sub> = {_fmt_q(1.0 / r.fs_hz, 's')} · N = {_fmt_code(r.n_samples)} · record {r.n_samples / r.fs_hz:g} s"

    def _if_fc_apply(self, path, v):
        """IF cutoff field: the accepted IF edit (lab_core.set_field), None on success, the LabRefusal (state unchanged) otherwise."""
        try:
            new = L.set_field(self.state, path, float(v))
        except L.LabRefusal as e:
            return e
        self.message = ""
        self.state = new
        if self.auto():
            self._compute()
        self._render()
        return None

    def _if_fc_caption(self, path) -> str:
        ic = self.state.if_chain
        return (f"{ic.lpf_family} order {ic.lpf_order}" if ic.enabled else "filter Off: the cutoff applies when the filter is On")

    # ------------------------------------------------------------------ chain verdict and observation advisory
    def _phys_validate(self):
        if self._val_cache[0] is not self.state:
            self._val_cache = (self.state, L.validate(self.state))
        return self._val_cache[1]

    def _phys_sync_built(self):
        for built, sync in ((self._gen, self._sync_generator), (self._tx, self._sync_tx), (self._prop, self._sync_prop), (self._tgt, self._sync_tgt),
                            (self._rx, self._sync_rx), (self._mix, self._sync_mix), (self._adc, self._sync_adc), (self._dsp, self._sync_dsp)):
            if built is not None:
                sync()

    def _obs_advisory(self):
        """(text, reference duration or None) of the DSP observation advisory, or None. It displays the engine's motion-fit observation policy for the CONFIGURED
        (declared) slowest oscillation (dsp_motion.observation_conditions); it is not a validate() refusal and never certifies an estimate."""
        st = self.state
        if self.scope != "DSP" or st.dsp.route not in OBS_ROUTES:
            return None
        osc = [t for t in st.targets.enabled if t.motion == "oscillating" and t.osc_frequency_hz > 0]
        if not osc:
            return None
        f = min(t.osc_frequency_hz for t in osc)
        T = st.record.n_samples / st.record.fs_hz
        oc = _dm.observation_conditions(T, 1.0 / st.record.fs_hz, f)
        if oc.periods_status not in OBS_SHOW:
            return None
        tmin, trec = oc.t_obs_min_s
        ref = self._phys_reference().record
        Tref = ref.n_samples / ref.fs_hz
        offer = Tref if self.config == "physical" and T < Tref else None
        text = (f'ⓘ <b>Observation advisory</b> (planning check, not a validate() refusal): the configured {f:g} Hz oscillation has a <b>{oc.period_s:g} s period</b>; '
                f'this {T:g} s record covers {oc.periods:.2g} period{"s" if abs(oc.periods - 1) > 1e-9 else ""} (frequency cell 1/T<sub>obs</sub> = '
                f'{oc.frequency_resolution_hz:.3g} Hz). The engine motion-fit policy (dsp_motion) rates it <b>{oc.periods_status}</b>: below 1 period the fit is refused at run; '
                f'<b>{tmin:g} s</b> ({_dm.PERIODS_MIN:g} periods) needed, {trec:g} s ({_dm.PERIODS_RECOMMENDED:g}) recommended — policy values, not certified thresholds; '
                f'the {tmin:g} s guideline <i>requires scientific verification</i>.'
                + (f' The {Tref:g} s reference preset is an example, not proof of estimation accuracy.' if self.config == "physical" else "")
                + ' Observing several periods shows the oscillation; it does not by itself mean that its amplitude and frequency are estimated correctly.')
        return text, offer

    def _obs_use_reference(self):
        ref = self._phys_reference().record
        Tref = ref.n_samples / ref.fs_hz
        n = int(round(Tref * self.state.record.fs_hz))
        try:
            new = L.set_field(self.state, "record.n_samples", n)
        except L.LabRefusal as e:
            self.message = f"Refused by the engine model: {e}"
            self._render()
            return
        self.message = ""
        self.state = new
        self._phys_sync_built()
        if not self.current() and self.auto():
            self._compute()
        self._render()

    def _phys_render(self):
        """Chain-level engine verdict (only while a REFUSED / NOT EVALUATED combination finding exists), navigation flags and the DSP observation advisory."""
        if not hasattr(self, "w_chain_box"):
            return
        if getattr(self, "_if_fc", None) is not None:
            self._if_fc.sync()                   # the IF cutoff field / slider always show the applied state (Reset, configuration load, slider edits)
        if self._adc is not None and "fs_field" in self._adc:
            self._adc["fs_field"].sync()
        rep = self._phys_validate()
        fs = [f for f in rep.findings if f.status in ("REFUSED", "NOT_EVALUATED") and not f.informational and f.id not in CHAIN_SKIP]
        sev = {}
        for f in fs:
            sev[f.block] = "bad" if f.status == "REFUSED" or sev.get(f.block) == "bad" else "warn"
        if fs:
            for f in rep.findings:
                if f.id == "L-UPSTREAM-REFUSED":
                    sev.setdefault(f.block, "warn")
        for sc, btn in self._nav.items():
            s = sev.get(SCOPE_BLOCK.get(sc))
            btn.remove_class("ws-flag-bad")
            btn.remove_class("ws-flag-warn")
            if s:
                btn.add_class(f"ws-flag-{s}")
        parts = []
        if fs:
            by_id = {}
            for f in fs:
                by_id.setdefault(f.id, []).append(f)
            lines, det = [], []
            for fid, group in by_id.items():
                names = ", ".join(dict.fromkeys(BLOCK_SCOPE.get(f.block, f.block) for f in group))
                stt = "refused" if any(f.status == "REFUSED" for f in group) else "not evaluated"
                summ = group[0].summary.split(": the engine")[0]
                lines.append(f"<b>{names}</b> {stt}: {html.escape(summ[:220])}")
                for f in group:
                    det.append(f"<div><code>{f.id}</code> · {f.block} · {f.status} · {html.escape(f.summary)}"
                               + (f" · controls: <code>{html.escape(', '.join(f.controls))}</code>" if f.controls else "")
                               + (f"<br><span class='ws-cap'>{html.escape(f.reason)}</span>" if f.reason else "") + "</div>")
            aff = ", ".join(BLOCK_SCOPE.get(b, b) for b in sorted(sev))
            cls = "bad" if any(f.status == "REFUSED" for f in fs) else "warn"
            parts.append(f'<div class="ws-fb {cls} lab-tag-ws-chain-verdict">{"⊘" if cls == "bad" else "⚠"} Engine verdict: {" · ".join(lines)} · affected: {aff} '
                         f'<details><summary>Details</summary>{"".join(det)}</details></div>')
        adv = self._obs_advisory()
        if adv is not None:
            parts.append(f'<div class="ws-fb info lab-tag-ws-obs-advisory">{adv[0]}</div>')
        self.w_chain.value = "".join(parts)
        self.w_chain_box.layout.display = None if parts else "none"
        offer = adv[1] if adv is not None else None
        self.w_obs_btn.description = f"Use {offer:g} s reference preset" if offer else ""
        self.w_obs_btn.layout.display = None if offer else "none"


# ============================================================================================== UI Increment 10E.2: route-aware DSP visualization navigation
# Approved design: ui_workspace/mockups_10e2/mockup_10e2.html (commit fd49be1). The nine designer categories are grouped (CFAR stays a display of the Range-Doppler map); each category's
# state is derived from the engine's own static table (lab_compute_c.S9_SUPPORT, ROUTES_BY_WAVEFORM), the B9 run status and the engine verdicts (lab_core.validate, the motion-fit
# status). A category of another route opens an inline route card with a READ-ONLY pre-check of the complete proposed state (lab_core.set_field + validate); nothing changes until the
# student accepts. No result of one route is ever shown for another; nothing is cached across routes; no new estimator.
DSP_GROUPS = (("Acquired signal", ("Radar data matrix",)),
              ("Range and Doppler", ("Range profile", "Doppler spectrum", "Range-Doppler map", "Range-time map", "Estimated position")),
              ("Motion", ("Displacement", "Spectrogram", "Motion spectrum")))
DSP_CAT_NUM = {"Radar data matrix": 1, "Range profile": 2, "Doppler spectrum": 3, "Range-Doppler map": 4, "Range-time map": 5, "Estimated position": 6, "Displacement": 7,
               "Spectrogram": 8, "Motion spectrum": 9}
DSP_CAT_TEXT = {"cur": "CURRENT: computed for this scene by the present route (estimates; computed does not mean scientifically certified)",
                "route": "needs another processing route: click to see which and switch",
                "stale": "STALE: settings changed — press Run (the previous result is not shown as current)",
                "na": "NOT APPLICABLE to this waveform (engine route table): no route produces it",
                "insuf": "computed, INSUFFICIENT observation (engine motion-fit status): not a validated estimate",
                "bad": "REFUSED by the engine for the present settings"}
DSP_POSITION_NOTE = "strongest-peak tracking estimate, not a certified multi-target localization"


class _Dsp10e2Mixin:
    """UI Increment 10E.2 (mixed into LabWorkspace): grouped DSP category navigator, inline route card with the engine pre-check, session route trail, provenance line, and the
    multi-plot restricted to the products of the current route."""

    def _dsp_nav_build(self):
        a = self._dsp
        a["cats"] = {}
        groups = []
        for title, views in DSP_GROUPS:
            btns = []
            for v in views:
                b = _tag(W.Button(description=f"{v.replace('-', '–', 1) if v in ('Range-Doppler map', 'Range-time map') else v}  {DSP_CAT_NUM[v]}",
                                  layout=W.Layout(width="auto", margin="1px 4px 1px 0")), f"ws-dsp-cat-{DSP_CAT_NUM[v]}")
                b.add_class("ws-cat")
                b.on_click(lambda _b, vv=v: self._dsp_nav_click(vv))
                a["cats"][v] = b
                btns.append(b)
            groups.append(W.VBox([W.HTML(f'<span class="ws-gt">{title}</span>'), W.HBox(btns, layout=W.Layout(flex_flow="row wrap"))], layout=W.Layout(margin="0 16px 2px 0")))
        a["legend"] = W.HTML('<span class="ws-cat-legend"><i class="cur"></i>current route · CURRENT <i class="route"></i>another route <i class="stale"></i>STALE · Run '
                             '<i class="insuf"></i>INSUFFICIENT observation <i class="bad"></i>REFUSED <i class="na"></i>not applicable · numbers = designer categories 1–9</span>')
        a["trail"] = _tag(W.HTML(), "ws-dsp-trail")
        a["card_html"] = _tag(W.HTML(), "ws-dsp-route-card")
        a["card_go"] = _tag(W.Button(button_style="primary", layout=W.Layout(width="auto")), "ws-dsp-card-switch")
        a["card_stay"] = _tag(W.Button(description="Stay on the present route", layout=W.Layout(width="auto")), "ws-dsp-card-stay")
        a["card"] = W.VBox([a["card_html"], W.HBox([a["card_go"], a["card_stay"]])], layout=W.Layout(display="none", margin="6px 0"))
        a["card"].add_class("ws-rcard")
        a["prov"] = _tag(W.HTML(), "ws-dsp-provenance")
        a["card_go"].on_click(lambda _b: self._dsp_card_go())
        a["card_stay"].on_click(lambda _b: self._dsp_card_close())
        self._dsp_card_plan = None
        if not hasattr(self, "dsp_trail"):
            self.dsp_trail = []
        return W.VBox([W.HBox(groups, layout=W.Layout(flex_flow="row wrap")), a["legend"]])

    # ------------------------------------------------------------------ category states (engine table, run status, engine verdicts)
    def _dsp_produces(self, v, route=None) -> bool:
        pid, kind = DSP_VIEWS[v], self.state.generator.kind
        route = self.state.dsp.route if route is None else route
        wf, routes = P.S9_SUPPORT[pid]
        return kind in wf and route in routes and route in P.ROUTES_BY_WAVEFORM[kind]

    def _dsp_routes_for(self, v) -> list:
        """Routes (selector order) that produce category `v` AND are defined for the present waveform (engine tables)."""
        pid, kind = DSP_VIEWS[v], self.state.generator.kind
        wf, routes = P.S9_SUPPORT[pid]
        if kind not in wf:
            return []
        return [r for _l, r in DSP_ROUTES_ALL if r in routes and r in P.ROUTES_BY_WAVEFORM[kind]]

    def _dsp_record_cat(self, v) -> bool:
        """The radar-data-matrix category stays reachable through its route-independent record displays (digitized IF vs time, IF spectrum) when the route has no chirp matrix."""
        return v == "Radar data matrix" and not self._dsp_produces(v) and self.state.dsp.route != "none"

    def _dsp_run_state(self) -> str:
        """'bad' (engine verdict REFUSED, or a refused run), 'stale' (needs Run) or 'cur' for the present route's products."""
        rep = self._phys_validate()
        bs = rep.blocks.get("B9")
        if bs is not None and bs.status == "REFUSED":
            return "bad"
        if not self.current():
            return "stale"
        b = self._dsp_b9()
        if self._dsp_upstream() or self._dsp_own_refusal() or (b is not None and b.status in ("REFUSED", "NOT_EVALUATED")):
            return "bad"
        return "cur"

    def _dsp_cat_state(self, v) -> str:
        if self._dsp_produces(v) or self._dsp_record_cat(v):
            s = self._dsp_run_state()
            if s == "cur" and v in ("Displacement", "Motion spectrum") and self.state.dsp.route in OBS_ROUTES and "insufficient" in self._dsp_motion_status():
                return "insuf"
            return s
        return "route" if self._dsp_routes_for(v) else "na"

    def _dsp_mp_allowed(self) -> list:
        """Live multi-plot: only categories the CURRENT route produces (plus the route-independent record displays of the radar data matrix)."""
        return [v for v in DSP_VIEWS if self._dsp_produces(v) or self._dsp_record_cat(v)]

    def _dsp_nav_sync(self):
        a = self._dsp
        if a is None or "cats" not in a:
            return
        r = self.state.dsp.route
        if not self.dsp_trail or self.dsp_trail[-1] != r:
            self.dsp_trail.append(r)
        states = {}
        for v, b in a["cats"].items():
            s = states[v] = self._dsp_cat_state(v)
            for c in ("cur", "route", "stale", "na", "insuf", "bad", "on"):
                b.remove_class(f"ws-cat-{c}")
            b.add_class(f"ws-cat-{s}")
            if v == self.dsp_view:
                b.add_class("ws-cat-on")
            tip = DSP_CAT_TEXT[s]
            if s == "route":
                tip += " (" + ", ".join(self._dsp_route_label(x) for x in self._dsp_routes_for(v)) + ")"
            if self._dsp_record_cat(v):
                tip += " · record displays only (digitized IF vs time, IF spectrum): the chirp matrix needs a chirp route"
            if v == "Estimated position":
                tip += " · " + DSP_POSITION_NOTE
            b.tooltip = tip
        # multi-plot: only products of the current route (selection pruned, other toggles hidden)
        allowed = self._dsp_mp_allowed()
        w = self._mpw.get("DSP")
        if w is not None:
            for v, tb in w["plots"].items():
                tb.layout.display = None if v in allowed else "none"
            st = self._mp_st("DSP")
            sel = [x for x in st["sel"] if x in allowed] or [self.dsp_view]
            if sel != st["sel"]:
                st["sel"] = sel
                if len(sel) == 1:
                    st["layout"] = "single"
                elif st["layout"] == "side" and len(sel) > 2:
                    st["layout"] = "stack"
        # session trail of the routes actually selected; the other routes of this waveform listed apart
        seq = []
        for x in self.dsp_trail:
            if not seq or seq[-1] != x:
                seq.append(x)
        names = [f'<span class="ws-trail-t{" cur" if i == len(seq) - 1 else ""}">{html.escape(self._dsp_route_label(x))}'
                 f'{" · current" if i == len(seq) - 1 else " (selected earlier)"}</span>' for i, x in enumerate(seq)]
        others = [self._dsp_route_label(x) for _l, x in DSP_ROUTES_ALL if x in P.ROUTES_BY_WAVEFORM[self.state.generator.kind] and x not in seq]
        a["trail"].value = ('<div class="ws-trail"><span class="ws-lbl">Routes visited</span> ' + ' <span class="ar">→</span> '.join(names)
                            + (' <span class="ws-lbl" style="margin-left:12px">Other routes</span> ' + " ".join(f'<span class="ws-trail-t other">{html.escape(o)} · not selected yet</span>' for o in others) if others else "")
                            + ' <span class="ws-cap">returning to an earlier route is a normal switch: its earlier results are not kept</span></div>')
        # provenance of the drawn result
        dp, rs = self.state.dsp, self._dsp_run_state()
        bs = self._phys_validate().blocks.get("B9")
        parts = [f"route: {r}", f"FFT {dp.n_fft}" if dp.n_fft is not None else "FFT —", dp.window]
        if r == "stft_ridge" and dp.stft_segment_length is not None:
            parts.append(f"STFT segment {dp.stft_segment_length} / hop {dp.stft_hop}")
        parts.append({"cur": "run: CURRENT for this scene", "stale": "run: STALE — press Run", "bad": "run: REFUSED by the engine"}[rs])
        if bs is not None:
            parts.append(f"validity: {bs.status.replace('_', ' ').lower()} (computed is not certified)")
        a["prov"].value = '<div class="ws-prov">' + "".join(f"<span>{html.escape(p)}</span>" for p in parts) + "</div>"

    @staticmethod
    def _dsp_route_label(r) -> str:
        return {**{v: l for l, v in DSP_ROUTES_ALL}, "none": "No route (record only)"}.get(r, r)

    # ------------------------------------------------------------------ navigation and the route card
    def _dsp_nav_click(self, v):
        s = self._dsp_cat_state(v)
        if s in ("route", "na"):
            self._dsp_card_open(v)
            return
        self._dsp_card_close(render=False)
        if self._dsp_record_cat(v) and self._dsp_display_now_for(v) not in DSP_RECORD_DISPLAYS:
            self.dsp_display[v] = DSP_RECORD_DISPLAYS[0]          # the route-independent record display (the chirp matrix needs a chirp route)
        if v == self.dsp_view:
            self._render()
            return
        self._dsp["view"].value = v                                # the existing view path (display choice: never reruns the chain)

    def _dsp_display_now_for(self, v):
        opts = DSP_DISPLAYS.get(v)
        if opts is None:
            return None
        cur = self.dsp_display.get(v)
        return cur if cur in opts else DSP_DISPLAY_DEFAULT.get(v, opts[0])

    def _dsp_route_edits(self, route) -> list:
        """The edits of a route choice (the route + the declarations the engine requires with it: STFT segment / hop, CW bracket, SFCW plan), as the route selector applies them."""
        edits = [("dsp.route", route)] + self._dsp_declared_defaults(route)
        if route == "stft_ridge":
            dp = self.state.dsp
            seg = int(dp.stft_segment_length) if dp.stft_segment_length is not None else self._dsp_default_stft()[0]
            if dp.stft_segment_length is None:
                edits.append(("dsp.stft_segment_length", seg))
            if dp.stft_hop is None:
                edits.append(("dsp.stft_hop", max(1, seg // 2)))
        return edits

    def _dsp_precheck(self, edits):
        """READ-ONLY engine pre-check of the complete proposed state: (candidate state or None, B9 REFUSED findings, LabRefusal or None). Nothing is applied."""
        new = self.state
        try:
            for p_, v_ in edits:
                new = L.set_field(new, p_, v_)
        except L.LabRefusal as e:
            return None, [], e
        rep = L.validate(new)
        return new, [f for f in rep.findings if f.block == "B9" and f.status == "REFUSED"], None

    def _dsp_card_open(self, v):
        a, kind = self._dsp, self.state.generator.kind
        routes = self._dsp_routes_for(v)
        name = v.replace("-", "–", 1) if v in ("Range-Doppler map", "Range-time map") else v
        cur = self._dsp_route_label(self.state.dsp.route)
        if not routes:
            ok, status, _par, reason = P.plot_availability(DSP_VIEWS[v], self.state)
            a["card_html"].value = (f'<div class="ws-rc"><b>{html.escape(name)} is NOT APPLICABLE to the {kind.upper()} waveform</b><br>{html.escape(reason)}'
                                    '<br><span class="ws-cap">No processing route the engine defines for this waveform produces it, so no switch is offered.</span></div>')
            a["card_go"].layout.display = "none"
            a["card_stay"].description = "Close"
            self._dsp_card_plan = None
            a["card"].layout.display = None
            return
        route = routes[0]
        base = self._dsp_route_edits(route)
        cand, refused, err = self._dsp_precheck(base)
        edits, fix = base, None
        if err is None and refused and {f.id for f in refused} == {"L-DSP-NFFT-DOPPLER"}:
            n0 = int(self.state.dsp.n_fft or 0)
            for n in DSP_NFFT:                                      # the smallest FFT size of the existing list that the SAME pre-check accepts with the route (complete state)
                if n <= n0:
                    continue
                c2, r2, e2 = self._dsp_precheck(base + [("dsp.n_fft", n)])
                if e2 is None and not r2:
                    edits, fix, cand = base + [("dsp.n_fft", n)], n, c2
                    break
        accepted = err is None and (not refused or fix is not None)
        lines = [f'<div class="ws-rc"><b>{html.escape(name)} needs the <i>{html.escape(self._dsp_route_label(route))}</i> processing route</b>'
                 + (f' <span class="ws-cap">(also produced by: {", ".join(html.escape(self._dsp_route_label(x)) for x in routes[1:])})</span>' if routes[1:] else ""),
                 f"Present route: <b>{html.escape(cur)}</b> — its results are <b>not</b> reused for this view (another algorithm, another product)."]
        if v == "Estimated position":
            lines.append(f"Estimated position is a {DSP_POSITION_NOTE}.")
        if cand is not None:
            same = all(L.block_hash(cand, b) == L.block_hash(self.state, b) for b in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"))
            changed = ", ".join(sorted({p for p, _v in edits}))
            lines.append(f"Switching edits only DSP settings ({html.escape(changed)}); the radar scene Generator → ADC is "
                         + ("<b>unchanged</b> (block hashes B1–B8 identical)" if same else "<b>changed</b>") + "; the DSP block B9 is recomputed.")
            cc = L.cost_class("B9", cand)
            lines.append("Run: <b>computed at once</b> on switching (engine cost class <i>auto</i>)." if cc == "auto"
                         else "Run: <b>required</b> after switching (engine cost class <i>run</i>): the view stays STALE until you press Run.")
        if err is not None:
            lines.append(f'<div class="ws-fb bad">⊘ The engine refuses the proposed settings: {html.escape(str(err))}</div>')
        elif refused and fix is None:
            lines.append('<div class="ws-fb bad">⊘ Engine pre-check of the switched scene: REFUSED — ' + "; ".join(f"{html.escape(f.summary)} <span class='ws-cap'>{f.id}</span>" for f in refused)
                         + "<br>No automatic correction is offered; change the named setting first.</div>")
        elif fix is not None:
            lines.append('<div class="ws-fb bad">⊘ Engine pre-check with the present FFT size: REFUSED — ' + "; ".join(f"{html.escape(f.summary)} <span class='ws-cap'>{f.id}</span>" for f in refused)
                         + f"<br>FFT size {fix} (the smallest of the existing list) passes the same pre-check together with the route: it is proposed, not applied.</div>")
        else:
            lines.append('<div class="ws-fb info">ⓘ Engine pre-check of the switched scene: accepted (B9 ' + html.escape(L.validate(cand).blocks["B9"].status.replace("_", " ").lower())
                         + "). A pre-check is not proof that the computation will succeed.</div>")
        a["card_html"].value = "<br>".join(lines[:2]) + "<br>" + "<br>".join(lines[2:]) + "</div>"
        self._dsp_card_plan = {"view": v, "route": route, "edits": edits} if accepted else None
        a["card_go"].description = f"Switch to {self._dsp_route_label(route)}" + (f" (FFT size {fix})" if fix else "")
        a["card_go"].layout.display = None if accepted else "none"
        a["card_stay"].description = "Stay on the present route"
        a["card"].layout.display = None

    def _dsp_card_close(self, render=True):
        a = self._dsp
        if a is None or "card" not in a:
            return
        a["card"].layout.display = "none"
        self._dsp_card_plan = None
        if render:
            self._render()

    def _dsp_card_go(self):
        plan = self._dsp_card_plan
        if not plan:
            return
        old = self.state
        self._dsp_edit_many(plan["edits"], "dsp.route")             # ONE validated edit of the complete proposed state (computed once when the cost class is auto)
        if self.state is old or self.state.dsp.route != plan["route"]:
            return                                                   # refused: the previous route and its result stay
        self._dsp["card"].layout.display = "none"
        self._dsp_card_plan = None
        self._mp_set_primary("DSP", plan["view"])
        self._render()


class LabWorkspace(_Dsp10e2Mixin, _PhysMixin, _OscMixin, _Sub10b3Mixin, _Dsp10b2Mixin, _DspMixin, _AdcMixin, _MixerMixin, _RxMixin, _TargetsMixin, _PropMixin, _TxMixin, IFWorkspace):
    """The unified laboratory workspace: one selected block at a time (Generator / VCO and Analog IF are operational; the other blocks and the
    global oscilloscope are not yet available). One shared LabState; the IF part is the accepted Increment-1 code."""

    def __init__(self, state: L.LabState | None = None, scope: str = "Generator"):
        if scope not in OPERATIONAL:
            raise ValueError(f"scope must be one of {OPERATIONAL}")
        self.scope = scope
        self._mpw = {}              # Increment 10B.3 multi-plot widgets per scope (plots shown / layout / note)
        self._mp = {}               # per scope: selected views, layout (single / side / stack) and primary view (display choices, never a state edit)
        self._mp_last = None        # (view, PNG bytes) of the panels of the last composed image, before composition
        self._subw = {}             # Increment 10B.3 display sub-selector rows per scope (built with the scope, never eagerly)
        self.sub_sel = {}           # (scope, view, key) -> the selected option value (a display choice, never a state edit)
        self.gen_obs_periods = None  # observation window of the generator view in repetitions chosen by the user (None: the engine suggestion, 2)
        self._gen = None            # generator widgets, built on first selection (never eagerly)
        self._tx = None             # TX widgets, built on first selection (never eagerly)
        self._prop = None           # Propagation widgets, built on first selection (never eagerly)
        self.prop_run = None
        self.prop_view = PROP_DEFAULT_VIEW
        self.prop_target = None     # id of the examined target (a display choice, never a state edit)
        self._prop_zoom_cache = None
        self._tgt = None            # Targets widgets, built on first selection (never eagerly)
        self.tgt_run = None
        self.tgt_view = TGT_DEFAULT_VIEW
        self.tgt_target = None      # id of the examined target (a display choice, never a state edit)
        self.tgt_notice = None      # (plain sentence, engine technical detail) of the last target-editor action / refusal
        self._tgt_cache = {}
        self._rx = None             # RX widgets, built on first selection (never eagerly)
        self.rx_run = None
        self.rx_view = RX_DEFAULT_VIEW
        self.rx_domain = "Time"     # Time / Frequency display of the echoes view (and of the CW clean-vs-noisy view)
        self._rx_b6 = None          # (B6 hash, B6 result or None, reason): per-target complex phasors at the receiver output
        self.rx_notice = None       # (plain sentence, engine technical detail) of the last refused RX edit
        self._rx_cache = {}
        self._mix = None            # Mixer widgets, built on first selection (never eagerly)
        self.mix_run = None
        self.mix_view = MIX_DEFAULT_VIEW
        self.mix_domain = MIX_DOMAINS[0]     # TX-referenced / physical display of the RF and LO inputs view
        self.mix_signal = {}        # per Mixer view: the selected Signal option (a display choice)
        self.mix_masked = "auto"    # Increment 10B.4: masked-instant option of the Mixer spectra (SFCW only): auto = the engine policy, segment = longest unmasked run
        self._mix_ideal = None      # (base state, ideal-I/Q result) of the separate 'Compare with ideal I/Q' run
        self.mix_notice = None      # (plain sentence, engine technical detail) of the last refused Mixer edit
        self._mix_cache = {}
        self._mix_pv = None         # (preview base state, preview result) of the separate sum-component preview
        self._mix_runner = None     # private runner of that preview (never the shared one)
        self._adc = None            # ADC widgets, built on first selection (never eagerly)
        self.adc_run = None
        self.adc_view = ADC_DEFAULT_VIEW
        self.adc_display = ADC_DISPLAYS[0]     # active experiment / 10-bit 5 V vs 1.1 V example (Code utilization view only)
        self.adc_notice = None      # (plain sentence, engine technical detail) of the last refused ADC edit
        self._adc_cache = {}
        self._adc_exc = None        # (B8 hash, [example configurations with their results]) of the separate 5 V / 1.1 V example
        self._adc_runner = None     # private runner of that example (never the shared one)
        self._dsp = None            # DSP widgets, built on first selection (never eagerly)
        self.dsp_run = None
        self.dsp_view = DSP_DEFAULT_VIEW
        self.dsp_notice = None      # (plain sentence, engine technical detail) of the last refused DSP edit
        self._dsp_cache = {}
        self._dsp_reset_view_choices()
        self.tx_run = None
        self.tx_view = TX_DEFAULT_VIEW
        self._ex_runner = None      # separate runner for the lab-class example preview (never the shared one)
        self._ex_cache = None
        self.gen_run = None
        self.gen_view = "Instantaneous frequency"
        self._osc_init()            # Increment 10C: global oscilloscope display state (widgets built on first selection, never eagerly)
        st = state if state is not None else default_state()
        self.prop_target = st.targets.enabled[0].id if st.targets.enabled else None
        self.tgt_target = st.targets.targets[0].id
        self._phys_init(st)         # Increment 10E.1: configuration (educational / physical) and the as-loaded snapshot
        super().__init__(self._gen_view_window(st))
        self._loaded = self.state
        self._phys_render()

    # ------------------------------------------------------------------ shell
    def _build(self):
        super()._build()
        self.w_attr = _tag(W.HTML(ATTRIBUTION_HTML), "ws-attribution")        # footer of the workspace: constant across scopes (_set_slots never replaces it)
        self.widget.children = tuple(self.widget.children) + (self.w_attr,)
        self._phys_build()          # Increment 10E.1: configuration selector in the header, its confirmation strip, the chain verdict strip below the controls
        self._if_title = self.w_title.value
        self._if_foot = self.w_foot.value
        self._if_viewbar = W.VBox([self._card.children[0], self._mp_build("IF")])          # Increment 10B.4: the multi-plot rows join the IF view bar (the card's own children never change)
        # Navigation fix: the plot card keeps CONSTANT children (a fixed view-bar slot + the one plot Image). Replacing the card's children on every
        # block change made the widget front-end destroy and re-create the Image view, which first loaded the previous block's PNG and was updated
        # at once with the new one, revoking a blob: URL still loading (intermittent net::ERR_FILE_NOT_FOUND). Only the slot's content is swapped now.
        self._viewbar_slot = W.Box([self._if_viewbar])
        self._card.children = (self._viewbar_slot, self.w_plot)
        self._if_adv = self.w_adv
        self._if_ctrls = tuple(self._ctrls_box.children)
        self._nav["Generator"].disabled = False
        self._nav["TX"].disabled = False
        self._nav["Propagation"].disabled = False
        self._nav["Targets"].disabled = False
        self._nav["RX"].disabled = False
        self._nav["Mixer"].disabled = False
        self._nav["ADC"].disabled = False
        self._nav["DSP"].disabled = False
        for b, btn in self._nav.items():
            if b not in OPERATIONAL:
                btn.tooltip = "Not yet available"
            btn.on_click(lambda _b, name=b: self.select(name) if name in OPERATIONAL else None)
        self._scope_btn.disabled = False                      # Increment 10C: the global comparative oscilloscope is operational
        self._scope_btn.tooltip = "Compare signals at different points of the radar chain"
        self._scope_btn.on_click(lambda _b: self.select(OSC_SCOPE))
        self.w_nav_note.value = ('<span class="ws-lbl">Generator / VCO, TX, Propagation, Targets, RX, Mixer, IF, ADC and DSP are operational; the Global oscilloscope '
                                 'compares their signals.</span>')
        if self.scope == "Generator":
            self._show_generator()
        elif self.scope == "TX":
            self._show_tx()
        elif self.scope == "Propagation":
            self._show_prop()
        elif self.scope == "Targets":
            self._show_tgt()
        elif self.scope == "RX":
            self._show_rx()
        elif self.scope == "Mixer":
            self._show_mix()
        elif self.scope == "ADC":
            self._show_adc()
        elif self.scope == "DSP":
            self._show_dsp()

    def select(self, scope: str):
        """Show ONE block. The shared state is kept; a block whose engine result is stale is recomputed when its cost class is 'auto', else it is shown STALE."""
        if scope not in OPERATIONAL + (OSC_SCOPE,) or scope == self.scope:
            return
        self.scope = scope
        self.message = ""
        if scope == OSC_SCOPE:
            self._show_osc()
        elif scope == "Generator":
            self._show_generator()
        elif scope == "TX":
            self._show_tx()
        elif scope == "Propagation":
            self._show_prop()
        elif scope == "Targets":
            self._show_tgt()
        elif scope == "RX":
            self._show_rx()
        elif scope == "Mixer":
            self._show_mix()
        elif scope == "ADC":
            self._show_adc()
        elif scope == "DSP":
            self._show_dsp()
        else:
            self._show_if()
        if not self.current() and self.auto():
            self._compute()
        self._render()
        self._resync_later(self._ctrls_box, self._viewbar_slot, self._active_adv())    # 10D.2: Colab / ipywidgets 7.x frontend state race (see _resync_later)

    def _resync_later(self, *roots, delays=(0.5, 2.0)) -> int:
        """10D.2 Colab correction. Observed in real Colab (ipywidgets 7.7.1): when a block is opened for the first time, the frontend can drop the state updates of widget
        models it is still creating (the oscilloscope's channel rows and window fields stayed empty although Python held the right values; a later send_state() fixed
        them). This re-sends the full state of the widgets under `roots` shortly AFTER the callback has returned (the kernel's own event loop), when the browser models
        exist. Only with ipywidgets < 8 (the validated 8.x path is untouched) and only inside a running kernel loop; returns the number of widgets scheduled."""
        if int(str(W.__version__).split(".")[0]) >= 8:
            return 0
        try:
            import asyncio
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return 0
        found, seen = [], set()

        def walk(w):
            if id(w) in seen or not isinstance(w, W.Widget):
                return
            seen.add(id(w))
            found.append(w)
            for c in getattr(w, "children", ()) or ():
                walk(c)
        for r in roots:
            walk(r)

        def resend():
            for w in found:
                try:
                    if getattr(w, "comm", None) is not None:
                        w.send_state()
                except Exception:                                    # a widget closed meanwhile: nothing to re-send
                    pass
        for d in delays:
            loop.call_later(d, resend)
        return len(found)

    def _set_slots(self, title, ctrls, viewbar, adv, foot):
        self.w_title.value = title
        self._ctrls_box.children = ctrls
        self._viewbar_slot.children = (viewbar,)          # the card's own children (slot, plot) never change: the plot Image view is kept
        root = list(self.widget.children)
        root[root.index(self._active_adv())] = adv
        self.widget.children = tuple(root)
        self._foot_raw = foot                              # 10E.1: re-applied after a configuration load (the scene notes follow the scene really held)
        self.w_foot.value = scenario_foot(foot, self.state)
        self._fig.set_size_inches(12.8, DSP_FIG_H if self.scope == "DSP" else 4.3)          # the same Figure object; only the DSP plots need the extra height
        for b, btn in self._nav.items():
            (btn.add_class if b == self.scope else btn.remove_class)("ws-sel")
        (self._scope_btn.add_class if self.scope == OSC_SCOPE else self._scope_btn.remove_class)("ws-sel")

    def _active_adv(self):
        for w in self.widget.children:
            if isinstance(w, W.Accordion):
                return w
        raise RuntimeError("no advanced section")

    def _show_if(self):
        self._set_slots(self._if_title, self._if_ctrls, self._if_viewbar, self._if_adv, self._if_foot)

    def _show_generator(self):
        if self._gen is None:
            self._build_generator()
        g = self._gen
        self._set_slots('<div class="ws-title"><h2>Signal generator / VCO</h2><span class="role">Creates the radar waveform: how the transmitted frequency evolves with time.</span></div>',
                        g["ctrls"], g["viewbar"], g["adv"], g["foot"])

    # ------------------------------------------------------------------ generator widgets
    def _build_generator(self):
        g = {}
        kind = self.state.generator.kind
        g["kind"] = _tag(W.ToggleButtons(options=GEN_KINDS, value=kind, style={"button_width": "128px"}), "ws-gen-kind")
        g["p2_label"] = _tag(W.HTML(), "ws-gen-p2-label")
        g["p2"] = _tag(W.FloatLogSlider(value=1000.0, base=10, min=2, max=4, step=0.01, readout=False, continuous_update=False,
                                        layout=W.Layout(width="240px")), "ws-gen-p2")
        g["p2_val"] = _tag(W.HTML(), "ws-gen-p2-value")
        g["wf_lbl"] = W.HTML('<span class="ws-lbl">Waveform</span>')
        g["ctrls_edu"] = (g["wf_lbl"], g["kind"], g["p2_label"], g["p2"], g["p2_val"])
        g["ctrls"] = g["ctrls_edu"]
        g["phys"] = {}              # 10E.1: unit fields of a lab-class scene, built on first need, one per engine path
        g["view"] = _tag(W.ToggleButtons(options=list(GEN_VIEWS), value=self.gen_view, style={"button_width": "170px"}), "ws-gen-view")
        g["viewbar"] = self._sub_build("Generator", W.HBox([W.HTML('<span class="ws-lbl">View</span>'), g["view"]], layout=W.Layout(align_items="center")))
        g["obs"] = _tag(W.Dropdown(options=[(f"{k} period{'s' if k > 1 else ''}", k) for k in GEN_OBS_PERIODS], value=GEN_OBS_PERIODS[1],
                                   description="Observation window of the view (periods)", style={"description_width": "230px"}, layout=W.Layout(width="400px")), "ws-gen-adv-observation")
        g["obs"].observe(lambda c: self._gen_obs_edit(int(c["new"])), "value")
        g["adv_box"] = W.VBox()
        g["adv"] = _tag(W.Accordion(children=[g["adv_box"]], selected_index=None, layout=W.Layout(margin="6px 16px 0 16px")), "ws-gen-advanced")
        g["fields"] = {}
        g["foot"] = (f'<div class="ws-foot">UI Increment 2 · {SCENARIO_NOTE} · the generated signal is shown as its complex envelope about a '
                     'reference carrier (engine representation), never as an undersampled RF carrier · results computed by fmcwsim</div>')
        self._gen = g
        g["kind"].observe(lambda c: self._gen_edit("generator.kind", c["new"]), "value")
        g["p2"].observe(lambda c: self._gen_edit(GEN_P2[self.state.generator.kind][0], float(c["new"])), "value")
        g["view"].observe(self._on_gen_view, "value")
        self._sync_generator()

    def _sync_generator(self):
        """Put the widget values / bounds / advanced rows in line with the state, without triggering edits."""
        g, gen = self._gen, self.state.generator
        path, label, lo, hi = GEN_P2[gen.kind]
        phys = self.state.scale == "lab_class_example"          # 10E.1: a lab-class scene gets unit-aware numeric fields instead of the educational slider
        self._muted = True
        try:
            g["kind"].value = gen.kind
            if not phys:
                v = float(self._get(path))
                lo, hi = min(lo, v), max(hi, v)                     # 10E.1: the rail is widened to the value, never clipped (no misrepresented position)
                if math.log10(lo) > g["p2"].max:
                    g["p2"].max = math.log10(hi)
                    g["p2"].min = math.log10(lo)
                else:
                    g["p2"].min = math.log10(lo)
                    g["p2"].max = math.log10(hi)
                g["p2"].value = v
        finally:
            self._muted = False
        g["p2_label"].value = f'<span class="ws-lbl">{label}</span>'
        g["p2_val"].value = f'<span class="ws-val">{_fmt_hz(self._get(path))}</span>'
        primary = ()
        if phys:
            fields = []
            for spec in PHYS_GEN[gen.kind]:
                f = g["phys"].get(spec[0])
                if f is None:
                    f = g["phys"][spec[0]] = _UnitField(self, spec)
                    self._resync_later(f.box, f.help_box, f.fb_box)          # 10D.2 rule for widgets created after the block was opened (no-op with ipywidgets 8)
                f.sync()
                fields.append(f)
            primary = tuple(f.path for f in fields)
            g["ctrls"] = (g["wf_lbl"], g["kind"]) + tuple(f.box for f in fields) + tuple(f.help_box for f in fields) + tuple(f.fb_box for f in fields)
        else:
            g["ctrls"] = g["ctrls_edu"]
        if self.scope == "Generator" and self._ctrls_box.children != g["ctrls"]:
            self._ctrls_box.children = g["ctrls"]
        rows = []
        for fpath, flabel, scale, unit in GEN_ADV:
            blk, name = fpath.split(".")
            if fpath == (None if phys else path) or fpath in primary or (blk == "generator" and not gen.is_active(name)):
                continue
            w = g["fields"].get(fpath) or self._make_adv(fpath, flabel, scale, unit)
            self._muted = True
            try:
                v = self._get(fpath)
                w.value = v if scale is None else float(v) * scale
            finally:
                self._muted = False
            rows.append(w)
        T = self._gen_t_rep()
        snapshot = T is not None and gen.spectrum_n_samples < max(1, round(gen.spectrum_fs_hz * T))      # 10E.1: the engine view window is a SNAPSHOT (< 1 repetition)
        if T is not None and not snapshot:        # observation window of the view in periods (view-local engine fields spectrum_fs_hz / spectrum_n_samples)
            self._muted = True
            try:
                M = max(1, round(gen.spectrum_fs_hz * T))
                k = round(gen.spectrum_n_samples / M)
                opts = sorted(set(GEN_OBS_PERIODS) | {k})
                g["obs"].options = [(f"{n} period{'s' if n > 1 else ''}", n) for n in opts]
                g["obs"].value = k
            finally:
                self._muted = False
            rows.append(g["obs"])
        g["adv_box"].children = tuple(rows)
        g["adv"].set_title(0, f"Advanced settings · {len(rows)} parameters")

    def _gen_t_rep(self):
        """The repetition period of a repeating waveform (engine waveform object), None for CW (no period)."""
        try:
            T = float(C.build_waveform(self.state).T_rep)
        except Exception:
            return None
        return T if math.isfinite(T) and T > 0 else None

    def _gen_sub_repeating(self) -> bool:
        return self._gen_t_rep() is not None

    def _gen_apply_obs(self, st):
        """Keep the observation window chosen by the user (k repetitions) after the view fields were refitted by the engine helper suggest_view."""
        k, T = self.gen_obs_periods, self._gen_t_rep()
        if k is None or T is None:
            return st
        try:
            return L.set_field(st, "generator.spectrum_n_samples", int(k * max(1, round(st.generator.spectrum_fs_hz * T))))
        except L.LabRefusal:
            self.gen_obs_periods = None
            return st

    def _gen_obs_edit(self, k):
        if self._muted:
            return
        T = self._gen_t_rep()
        if T is None:
            return
        self.gen_obs_periods = None if k == 2 else k
        try:
            new = self._gen_apply_obs(self._gen_view_window(self.state)) if k != 2 else self._gen_view_window(self.state)
        except L.LabRefusal as e:
            self.message = f"Refused by the engine model: {e}"
            self.gen_obs_periods = None
            self._sync_generator()
            self._render()
            return
        self.message = ""
        self.state = new
        self._sync_generator()
        if self.auto():
            self._compute()
        self._render()

    def _make_adv(self, fpath, flabel, scale, unit):
        st = {"description_width": "230px"}
        lay = W.Layout(width="400px")
        lab = f"{flabel} ({unit})" if unit else flabel
        if fpath == "generator.spectrum_representation":
            w = W.Dropdown(options=list(GEN_REPRESENTATIONS), value="envelope", description=lab, style=st, layout=lay)
            w.observe(lambda c: self._gen_edit(fpath, c["new"]), "value")
        elif fpath == "generator.phase_model":
            w = W.Dropdown(options=["vco", "reset", "continuous", "coherent"], description=lab, style=st, layout=lay)
            w.observe(lambda c: self._gen_edit(fpath, c["new"]), "value")
        elif fpath == "generator.sfcw_n_steps":
            w = W.BoundedIntText(min=2, max=64, description=lab, style=st, layout=lay)
            w.observe(lambda c: self._gen_edit(fpath, int(c["new"])), "value")
        else:
            w = W.FloatText(description=lab, style=st, layout=lay)
            w.observe(lambda c, s=scale: self._gen_edit(fpath, float(c["new"]) / s), "value")
        self._gen["fields"][fpath] = _tag(w, "ws-gen-adv-" + fpath.split(".")[1])
        return w

    def _get(self, path):
        blk, name = path.split(".")
        return getattr(getattr(self.state, blk), name)

    @staticmethod
    def _gen_view_window(st):
        """The generator VIEW window fitted to the scene by the engine helper (lab_compute_a.suggest_view: display-only B1 fields; B7 hash unchanged)."""
        return L.set_fields(st, A.suggest_view(st).items())

    def _gen_edit(self, path, value):
        if self._muted:
            return
        try:
            new = L.set_field(self.state, path, value)
            if path == "generator.kind":
                if value == "sfcw":
                    new = L.set_fields(new, A.suggest_sfcw_plan(new).items())       # engine's scaled stepped-frequency plan
                if new.generator.phase_model != GEN_PHASE_MODEL[value]:
                    new = L.set_field(new, "generator.phase_model", GEN_PHASE_MODEL[value])
            new = self._gen_apply_obs(self._gen_view_window(new))
        except L.LabRefusal as e:
            self.message = f"Refused by the engine model: {e}"
            self._sync_generator()
            self._render()
            return
        self.message = ("SFCW step plan from the engine helper suggest_sfcw_plan; phase model 'coherent' as in the scaled SFCW reference presets."
                        if path == "generator.kind" and value == "sfcw" else "")
        self.state = new
        self._sync_generator()
        if self.auto():
            self._compute()
        self._render()

    def _on_gen_view(self, change):
        if self._muted:
            return
        self.gen_view = change["new"]
        self._render()          # never reruns the engine: plot_data reads the cached B1 run

    # ------------------------------------------------------------------ dispatch
    def auto(self) -> bool:
        return L.cost_class("B8" if self.scope == OSC_SCOPE else SCOPE_BLOCK[self.scope], self.state) == "auto"

    def _compute(self, force=False):
        if self.scope == OSC_SCOPE:                          # Increment 10C: the shared chain up to the ADC (B9 is not an observation point of the oscilloscope)
            self.osc_run = self.runner.run(self.state, "B8", explicit=True, with_truth=False)
            return
        if self.scope == "IF":
            return super()._compute(force)
        if self.scope == "TX":
            self.tx_run = self.runner.run(self.state, "B2", with_truth=False)
            return
        if self.scope == "Propagation":
            self.prop_run = self.runner.run(self.state, "B3", with_truth=False)
            return
        if self.scope == "Targets":
            self.tgt_run = self.runner.run(self.state, "B4", with_truth=False)
            return
        if self.scope == "RX":
            self.rx_run = self.runner.run(self.state, "B5", with_truth=False)
            return
        if self.scope == "Mixer":
            self.mix_run = self.runner.run(self.state, "B6", with_truth=False)
            return
        if self.scope == "ADC":
            self.adc_run = self.runner.run(self.state, "B8", explicit=True, with_truth=False)
            return
        if self.scope == "DSP":
            self.dsp_run = self.runner.run(self.state, "B9", explicit=True, with_truth=False)
            return
        self.gen_run = self.runner.run(self.state, "B1", with_truth=False)

    def current(self) -> bool:
        if self.scope == OSC_SCOPE:
            return self._osc_current()
        if self.scope == "IF":
            return super().current()
        if self.scope == "TX":
            return self.tx_run is not None and L.block_hash(self.tx_run.state, "B2") == L.block_hash(self.state, "B2")
        if self.scope == "Propagation":
            return self.prop_run is not None and L.block_hash(self.prop_run.state, "B3") == L.block_hash(self.state, "B3")
        if self.scope == "Targets":
            return self.tgt_run is not None and L.block_hash(self.tgt_run.state, "B4") == L.block_hash(self.state, "B4")
        if self.scope == "RX":
            return self.rx_run is not None and L.block_hash(self.rx_run.state, "B5") == L.block_hash(self.state, "B5")
        if self.scope == "Mixer":
            return self.mix_run is not None and L.block_hash(self.mix_run.state, "B6") == L.block_hash(self.state, "B6")
        if self.scope == "ADC":
            return self.adc_run is not None and L.block_hash(self.adc_run.state, "B8") == L.block_hash(self.state, "B8")
        if self.scope == "DSP":
            return self.dsp_run is not None and L.block_hash(self.dsp_run.state, "B9") == L.block_hash(self.state, "B9")
        return self.gen_run is not None and L.block_hash(self.gen_run.state, "B1") == L.block_hash(self.state, "B1")

    def reset(self):
        """Back to the reference scene of the selected configuration (10E.1: the Fast IF demonstration, or PHYSICAL_PRESET in the Physical configuration)."""
        self.state = self._gen_view_window(self._reference_state())
        self.gen_obs_periods = None
        self._cfg_pending = None
        self.w_cfm.layout.display = "none"
        if self._gen is not None:
            for f in self._gen.get("phys", {}).values():
                f.clear_feedback()
        self.sub_sel = {}
        self.gen_view = "Instantaneous frequency"
        if self._gen is not None:
            self._muted = True
            try:
                self._gen["view"].value = self.gen_view
            finally:
                self._muted = False
            self._sync_generator()
        self.tx_view = TX_DEFAULT_VIEW
        self._ex_cache = None
        if self._tx is not None:
            self._muted = True
            try:
                self._tx["view"].value = self.tx_view
                self._tx["example"].value = False
            finally:
                self._muted = False
            self._tx["adv"].selected_index = None
            self._sync_tx()
        self.prop_view = PROP_DEFAULT_VIEW
        self.prop_target = self.state.targets.enabled[0].id if self.state.targets.enabled else None
        self._prop_zoom_cache = None
        if self._prop is not None:
            self._muted = True
            try:
                self._prop["view"].value = self.prop_view
            finally:
                self._muted = False
            self._prop["adv"].selected_index = None
            self._sync_prop()
        self.tgt_view = TGT_DEFAULT_VIEW
        self.tgt_target = self.state.targets.targets[0].id
        self.tgt_notice = None
        if self._tgt is not None:
            self._muted = True
            try:
                self._tgt["view"].value = self.tgt_view
                self._tgt["mag"].value = 1.0
            finally:
                self._muted = False
            self._tgt["adv"].selected_index = None
            self._sync_tgt()
        self.rx_view = RX_DEFAULT_VIEW
        self.rx_domain = "Time"
        self.rx_notice = None
        if self._rx is not None:
            self._muted = True
            try:
                self._rx["view"].value = self.rx_view
                self._rx["domain"].value = self.rx_domain
            finally:
                self._muted = False
            self._rx["adv"].selected_index = None
            self._sync_rx()
        self.mix_view = MIX_DEFAULT_VIEW
        self.mix_domain = MIX_DOMAINS[0]
        self.mix_signal = {}
        self.mix_masked = "auto"
        self.mix_notice = None
        if self._mix is not None:
            self._muted = True
            try:
                self._mix["view"].value = self.mix_view
                self._mix["domain"].value = self.mix_domain
                self._mix["masked"].value = self.mix_masked
            finally:
                self._muted = False
            self._sync_mix_signal()
            self._mix["adv"].selected_index = None
            self._sync_mix()
        self.adc_view = ADC_DEFAULT_VIEW
        self.adc_display = ADC_DISPLAYS[0]
        self.adc_notice = None
        self._adc_exc = None
        if self._adc is not None:
            self._muted = True
            try:
                self._adc["view"].value = self.adc_view
                self._adc["display"].value = self.adc_display
            finally:
                self._muted = False
            self._adc["adv"].selected_index = None
            self._sync_adc()
        self.dsp_view = DSP_DEFAULT_VIEW
        self.dsp_notice = None
        self._dsp_reset_view_choices()
        self.dsp_trail = []                     # 10E.2: a new scene starts a new route trail
        if self._dsp is not None:
            self._dsp_card_close(render=False)
            self._muted = True
            try:
                self._dsp["view"].value = self.dsp_view
            finally:
                self._muted = False
            self._dsp["adv"].selected_index = None
            self._sync_dsp()
        self._osc_reset_display()
        scope, self.scope = self.scope, "IF"
        super().reset()                         # accepted IF reset (computes B7, renders the IF part)
        self.state = self._gen_view_window(self.state)
        self._loaded = self.state               # 10E.1: the as-loaded snapshot (later differences are unsaved edits)
        self.scope = scope
        if getattr(self, "_foot_raw", None) is not None:
            self.w_foot.value = scenario_foot(self._foot_raw, self.state)   # 10E.1: footnote of the scene really held after Reset / configuration load
        if self._gen is not None:
            self._sync_generator()              # 10E.1: the Generator controls follow the scale of the reference scene (unit fields for a lab-class scene)
        if scope in ("Generator", "TX", "Propagation", "Targets", "RX", "Mixer", "ADC", "DSP", OSC_SCOPE):
            self._compute()
        self._mp_reset()
        for sc in self._subw:
            self._sub_sync(sc)
        self._render()

    def _render(self):
        sc = self.scope
        if sc in MP_ALL:
            self._mp_norm(sc)
        self._render_scope()
        if sc in MP_ALL:
            self._mp_header(sc)
            self._mp_sync(sc)
        self._phys_render()                     # 10E.1: chain verdict strip, navigation flags, DSP observation advisory

    def _render_scope(self):
        if self.scope == OSC_SCOPE:
            return self._render_osc()
        if self.scope == "IF":
            return super()._render()
        if self.scope == "TX":
            return self._render_tx()
        if self.scope == "Propagation":
            return self._render_prop()
        if self.scope == "Targets":
            return self._render_tgt()
        if self.scope == "RX":
            return self._render_rx()
        if self.scope == "Mixer":
            return self._render_mix()
        if self.scope == "ADC":
            return self._render_adc()
        if self.scope == "DSP":
            return self._render_dsp()
        self._render_generator()

    # ------------------------------------------------------------------ generator rendering
    def _gen_validity(self):
        if self.gen_run is None or "B1" not in self.gen_run.blocks:
            return "off", "Generator validity: not computed", ""
        blk = self.gen_run.blocks["B1"]
        if blk.status == "REFUSED":
            return "bad", "Generator refused by the model", blk.reasons[0].text if blk.reasons else ""
        bs = self.gen_run.validation.blocks.get("B1")
        fs = [f for f in (bs.findings if bs else ())]
        st = bs.status if bs is not None else "NOT_EVALUATED"
        dot = {"REFUSED": "bad", "NOT_EVALUATED": "stale", "SUPPORTED": ""}.get(st, "cond")
        return dot, f"Generator validity: {st.replace('_', ' ').lower()}", "; ".join(f.summary for f in fs)

    def _render_generator(self):
        gen = self.state.generator
        self._sub_sync("Generator")
        vd, vtext, vtip = self._gen_validity()
        vtip = vtip.replace('"', "'")
        self.w_header.value = (
            '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            '<span class="ws-logo">FMCW EduSim<small>virtual radar laboratory</small></span>'
            f'<span class="ws-chip lab-tag-ws-scenario" title="{html.escape(scenario_texts(self.state)[1])}"><span class="k">Scenario</span>{html.escape(scenario_texts(self.state)[0])}</span>'
            f'<span class="ws-chip"><span class="k">Mode</span>Integrated chain</span>'
            f'<span class="ws-chip lab-tag-ws-validity" title="{vtip}"><span class="ws-dot {vd}"></span>{vtext}</span></div>')
        if self.current():
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot"></span>Computed · CURRENT</span>'
            self.w_run.layout.display = "none"
        else:
            self.w_status.value = '<span class="ws-chip"><span class="ws-dot stale"></span>STALE — settings changed</span>'
            self.w_run.layout.display = None
        self.w_msg.value = f'<div class="ws-msg" style="padding:2px 16px">ⓘ {self.message}</div>' if self.message else ""
        v = self.gen_view
        text = GEN_INTERP.get((v, gen.kind), GEN_INTERP.get((v, None), ""))
        if v == "Generated signal" and gen.spectrum_representation == "rf":
            text = ("The real RF carrier cos φ(t), the physical signal: it oscillates at f(t) itself. The engine samples it above the Nyquist rate and refuses an undersampled carrier, "
                    "so no aliased waveform is ever drawn as a valid carrier.")
        elif v == "Generated signal":
            text += " This is an equivalent (baseband) representation, not the RF carrier; the physical carrier is available in Advanced settings."
        elif v == "Spectrum" and self.current() and self._sub("Generator", "quantity") == "psd":
            text += " Normalization: power spectral density of the windowed record, dB re 1 V²/Hz."
        if v == "Spectrum" and self.current():
            pd_ = self._gen_pd()
            snap = self._gen_snapshot(pd_) if pd_.status == "EVALUATED" else None
            if snap is not None:                  # 10E.1: a short-time snapshot is interpreted as such, never as the spectrum of the whole sweep
                text = snap["text"]
        self.w_interp.value = f'<span class="ws-interp">ⓘ {text}</span>'
        self.w_eq.value = GEN_EQ.get((v, gen.kind), GEN_EQ.get((v, None), ""))
        self._gen_metrics()
        self.w_plot.value = self._mp_plot("Generator")

    def _gen_metrics(self):
        box = '<div class="ws-metric"><div class="n">{n}</div><div class="v">{v}</div><div class="t">{t}</div></div>'
        kind = self.state.generator.kind
        d = A.derived_quantities("scope1_generation", self.state, self.gen_run) if self.current() else {}

        def val(key, fmt):
            q = d.get(key)
            return fmt(q.value) if q is not None and q.status == "EVALUATED" and q.value is not None else "—"
        lab = self.state.scale == "lab_class_example"                 # 10E.1: physical-scale units and the scene really held (never "scaled scene" for a lab-class scene)
        scene = "lab-class reference scene" if lab else "scaled scene"
        fq = (lambda x: _fmt_q(x, "Hz")) if lab else _fmt_hz
        if kind in ("sawtooth", "triangle"):
            m1 = ("Chirp slope", val("slope", (lambda x: f"{x / 1e9:.4g} MHz/ms") if lab else (lambda x: f"{x / 1e3:.0f} kHz/s")), "engine value")
            m2 = ("Range resolution", val("range_resolution", lambda x: f"{x:.3f} m"), scene)
        elif kind == "cw":
            m1 = ("Carrier frequency", val("f_centre", fq), "engine value")
            m2 = ("Wavelength", val("wavelength", lambda x: f"{x:.3f} m"), scene)
        else:
            m1 = ("Synthetic bandwidth", val("sfcw_synthetic_bandwidth", fq), "N · Δf")
            m2 = ("Unambiguous range", val("unambiguous_range", lambda x: f"{x:.2f} m"), scene)
        self.w_m1.value = box.format(n=m1[0], v=m1[1], t=m1[2])
        self.w_m2.value = box.format(n=m2[0], v=m2[1], t=m2[2])

    def _gen_png(self) -> bytes:
        fig = self._fig
        fig.clf()
        if not self.current():
            self._message_fig("Settings changed — press Run to compute the generator.")
            return self._png()
        pd = self._gen_pd()
        if pd.status != "EVALUATED":
            self._message_fig(f"{pd.status}: {'; '.join(r.text for r in pd.reasons) if pd.reasons else ''}")
            return self._png()
        ax = fig.add_subplot(111)
        if self.gen_view == "Instantaneous frequency":
            # 10E.1 display units: kHz for the scaled scene (unchanged); MHz / GHz when the engine frequencies reach them (lab-class scene), axis fitted to the sweep
            fmax = max([float(np.nanmax(np.abs(_vals(s)))) for s in pd.series if s.panel == 0] or [0.0])
            un, us = ("GHz", 1e9) if fmax >= 1e9 else ("MHz", 1e6) if fmax >= 1e6 else ("kHz", 1e3)
            for s in pd.series:
                if s.panel == 0:
                    ax.plot(np.asarray(s.x) * 1e3, _vals(s) / us, color=IN_C, lw=2.2, label="instantaneous frequency f(t)")
            for a in pd.annotations:
                if a.kind == "hline" and a.y is not None:
                    ax.axhline(a.y / us, color=THEORY_C, ls="--", lw=1)
                    ax.text(ax.get_xlim()[0], a.y / us, f" {a.name} = {_fmt_hz(a.y) if us == 1e3 else _fmt_q(a.y, 'Hz')}", color=THEORY_C, fontsize=9, va="bottom")
            T = self._gen_t_rep()
            if T is not None:                                      # the repetition boundaries of the observed periods (display marks of the engine window)
                t0, t1 = pd.window["t_start_s"], pd.window["t_stop_s"]
                k = 1
                while t0 + k * T < t1 - 1e-12 and k < 12:
                    ax.axvline((t0 + k * T) * 1e3, color="#c9d1db", ls=":", lw=1)
                    k += 1
                ax.set_title(f"{pd.window['repetitions_shown']:.0f} period{'s' if pd.window['repetitions_shown'] > 1.5 else ''} observed · period T = {T * 1e3:.2f} ms (dotted lines)",
                             fontsize=9.5, color=THEORY_C, loc="right")
            else:
                ax.set_title("CW has no period: the engine shows 1 ms of the constant frequency", fontsize=9.5, color=THEORY_C, loc="right")
            lo, hi = ax.get_ylim()
            if us == 1e3:
                ax.set_ylim(min(0, lo), hi + 0.08 * (hi - lo + 1e-9))
            else:
                ax.set_ylim(lo - 0.08 * (hi - lo + 1e-12), hi + 0.08 * (hi - lo + 1e-12))
                ax.ticklabel_format(axis="y", useOffset=False, style="plain")
            self._style(ax, "Time t (ms)", f"Frequency f ({un})")
        elif self.gen_view == "Generated signal":
            fc = pd.window.get("f_c_hz")
            rep = pd.window.get("representation")
            amp = f"× A_in = {_fmt_v(self.state.tx.a_in_v)}" if self._sub("Generator", "amp") == "a_in" else "unit amplitude, 1 V"
            cyc = pd.window.get("drawn_cycles")
            part = f" · first {cyc:.0f} cycles" if cyc else " · whole window"
            if rep == "rf":
                for s in pd.series:
                    ax.plot(np.asarray(s.x) * 1e3, _vals(s), color=IN_C, lw=1.4, marker="o", ms=2.5, label="physical RF signal s(t)")
                ax.set_title(f"PHYSICAL: real RF carrier, f_s = {_fmt_hz(pd.window['fs_hz'])} (never undersampled) · {amp}{part}",
                             fontsize=9, color=THEORY_C, loc="right")
                self._style(ax, "Time t (ms)", "Signal s(t) (V)")
            else:
                for s, col in zip(pd.series, (IN_C, "#7a4fd6")):
                    lab = "I (real part)" if "real" in s.name else "Q (imaginary part)" if "imag" in s.name else s.name
                    ax.plot(np.asarray(s.x) * 1e3, _vals(s), color=col, lw=1.6, marker="o", ms=2.5, label=lab)
                fcs = _fmt_hz(fc) if fc is None or abs(fc) < 1e6 else _fmt_q(fc, "Hz")          # 10E.1 display units of a lab-class carrier
                ax.set_title(f"EQUIVALENT: complex envelope about f_c = {fcs}, not the RF carrier · {amp}{part}", fontsize=9, color=THEORY_C, loc="right")
                self._style(ax, "Time t (ms)", "Envelope parts (V)")
        else:
            fc = pd.window.get("f_c_hz") or 0.0
            psd = self._sub("Generator", "quantity") == "psd"
            lines = [s for s in pd.series if s.style != "stem"]
            peak = max((np.nanmax(_vals(s)) for s in lines), default=0.0)
            floor = peak - 80.0                          # 80 dB display range below the strongest bin (display only)
            xmax = max([float(np.nanmax(np.abs(np.asarray(s.x) + fc))) for s in pd.series if len(s.x)] or [0.0])
            un, us = ("GHz", 1e9) if xmax >= 1e9 else ("MHz", 1e6) if xmax >= 1e6 else ("kHz", 1e3)      # 10E.1 display units (kHz: scaled scene, unchanged)
            fh = _fmt_hz if us == 1e3 else (lambda x: _fmt_q(x, "Hz"))
            for s in lines:
                if "MODEL" in s.name:
                    ax.plot((np.asarray(s.x) + fc) / us, _vals(s), color=MODEL_C, lw=1.6, ls="--", label="band-density MODEL (rectangular window)")
                else:
                    ax.plot((np.asarray(s.x) + fc) / us, np.maximum(_vals(s), floor), color=OUT_C, lw=1.8,
                            label="power spectral density (modified periodogram)" if psd else "amplitude spectrum (Hann window)")
            for s in pd.series:
                if s.style == "stem":
                    ax.vlines((np.asarray(s.x) + fc) / us, floor, _vals(s), color=MODEL_C, lw=0.8, alpha=0.45, label="Fourier-series lines (model)")
            for a in pd.annotations:
                if a.kind == "vline" and a.x is not None:
                    ax.axvline((a.x + fc) / us, color=THEORY_C, ls="--", lw=1)
            ax.set_ylim(floor, peak + 5)
            if us != 1e3:
                ax.ticklabel_format(axis="x", useOffset=False, style="plain")
            where = "RF-equivalent axis f_c + f" if pd.window.get("representation") != "rf" else "absolute RF axis"
            ax.set_title(f"{where} (f_c = {fh(fc)}) · resolution 1/T_obs = {fh(pd.value('resolution_cell'))} · dashed: nominal band edges", fontsize=9.5, color=THEORY_C, loc="right")
            snap = self._gen_snapshot(pd)
            if snap is not None:                 # 10E.1: the engine view window is a short-time SNAPSHOT of one repetition: say so in the figure (engine values only)
                ax.text(0.99, 0.97, snap["fig"], transform=ax.transAxes, fontsize=8.8, va="top", ha="right", color="#7a5410",
                        bbox=dict(boxstyle="round,pad=0.35", fc="#fff8e6", ec="#f0dfb0"))
            self._style(ax, f"Frequency f ({un})", "Power spectral density (dB re 1 V²/Hz)" if psd else "Amplitude spectrum (dB re 1 V, |DFT| / Σw)")
        return self._png()

    def _gen_snapshot(self, pd):
        """10E.1: {'fig', 'text'} describing a SHORT-TIME SNAPSHOT spectrum (the engine view window covers less than one repetition: lab_compute_a.suggest_view keeps a
        4096-sample window when whole repetitions do not fit), from the engine's own derived values (view_window, view_cover, resolution_cell, f_min / f_max, slope);
        None for a whole-repetition window. Display arithmetic only: swept band in the window = |S| T_obs."""
        try:
            cover, tw, res = float(pd.value("view_cover")), float(pd.value("view_window")), float(pd.value("resolution_cell"))
            fmin, fmax = float(pd.value("f_min")), float(pd.value("f_max"))
        except Exception:
            return None
        if not cover < 1.0:
            return None
        g = self.state.generator
        T = self._gen_t_rep()
        d = A.derived_quantities("scope1_generation", self.state, self.gen_run)
        sl = d.get("slope")
        S = abs(float(sl.value)) if sl is not None and sl.status == "EVALUATED" and sl.value is not None else None
        fs, nmax = float(g.spectrum_fs_hz), L.field_registry(self.state)["generator.spectrum_n_samples"].hi
        need = int(math.ceil(fs * T)) if T else None
        swept = S * tw if S is not None else None
        rel = ("less than" if swept < res else "more than") if swept is not None else ""
        span = _fmt_q(fmax - fmin, "Hz")
        fig = (f"SHORT-TIME SNAPSHOT (engine view window): T_obs = {_fmt_q(tw, 's')} = {cover * 100:.3g} % of one repetition"
               + (f"\nswept within the window |S|·T_obs ≈ {_fmt_q(swept, 'Hz')}, {rel} the resolution 1/T_obs = {_fmt_q(res, 'Hz')}" if swept is not None else "")
               + f"\nNOT the spectrum of the full {span} sweep (dashed lines: its nominal band edges)")
        text = (f"Short-time snapshot: the engine's view window is {_fmt_q(tw, 's')} ({cover * 100:.3g} % of one {_fmt_q(T, 's')} repetition) of complex-envelope samples at "
                f"{_fmt_q(fs, 'Hz')} about the reference carrier (not RF-carrier sampling)."
                + (f" Within it the frequency changes by only ≈ {_fmt_q(swept, 'Hz')}, {rel} the {_fmt_q(res, 'Hz')} resolution cell, so the spectrum is essentially one line at the "
                   f"instantaneous frequency of the window" if swept is not None else "")
                + f". It does NOT represent the {span} chirp: the dashed lines only mark the band edges of the full sweep. "
                + (f"A whole repetition at this view rate would need {_fmt_code(need)} samples; the engine allows at most {_fmt_code(nmax)} for the view, so no full-sweep "
                   "spectrum is shown." if need else ""))
        return {"fig": fig, "text": text}

    def _gen_pd(self):
        """The engine plot of the selected view with the options chosen by the display sub-selectors (periods: the closed-form law re-evaluated by the engine on a longer window;
        time zoom: the engine's cycles-drawn option; normalization: the engine's quantity option). The chain is never rerun."""
        v, opts = self.gen_view, {}
        if v == "Instantaneous frequency":
            n, T = self._sub("Generator", "periods"), self._gen_t_rep()
            if T is not None and n != 3:
                a = float(np.asarray(self.gen_run.blocks["B1"].arrays["law_t_s"])[0])
                opts = {"t_start_s": a, "t_stop_s": a + n * T, "n_points": int(max(1201, 400 * n))}
        elif v == "Generated signal":
            z = self._sub("Generator", "zoom")
            opts = {"n_cycles": None if z == "all" else float(z), "scale_by_a_in": self._sub("Generator", "amp") == "a_in"}
        else:
            opts = {"quantity": self._sub("Generator", "quantity")}
        return A.plot_data(GEN_VIEWS[v], self.state, self.gen_run, opts)


def launch(state: L.LabState | None = None, scope: str = "Generator", report=None):
    """Create the unified workspace and display it (one root widget, one plot image, one selected block).
    10D.1 portability: `report` is the fmcwsim.lab_ui.guard_setup() environment report of the launch cell. The widget is displayed through lab_ui.show (a text/plain fallback
    for a frontend without a widget manager); an environment that is not usable (ipywidgets missing / too old, a numeric library below its floor) shows the engine's
    degraded message and builds nothing (returns None)."""
    from fmcwsim import lab_ui as _LU
    if report is not None and not report.usable:
        _LU.show(None, report=report)
        return None
    ws = LabWorkspace(state, scope)
    _LU.show(ws.widget, "FMCW EduSim laboratory workspace: this frontend shows no interactive widgets (a widget manager is needed: JupyterLab / Notebook 7 / "
                        "Colab). Run the launch cell in such a frontend.")
    return ws
