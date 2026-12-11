"""FMCW EduSim - unified interactive workspace on the accepted IF architecture (baseline b683c6a). SYNTHETIC. UI layer only.

The accepted IF scope (if_proto.IFPrototype) is kept unchanged. The other eight scopes reuse its shell (header, toolbar, navigation, left / right panels,
plot cards, Colab iframe rendering, light theme) and are DECLARED, not re-implemented:
  * plots: the engine plot ids of each scope, drawn by one generic renderer (engine PlotData -> plotly; nothing is computed here);
  * controls: the engine field registry (lab_core.field_registry: kind, unit, limits, choices) - a few primary fields per scope, every other ACTIVE field of the
    scope in the collapsed Advanced section; every edit goes through lab_core.set_field (validated; a refusal keeps the state and is reported);
  * runs: lab_chain.ChainRunner up to the scope's block (cached upstream), the engine cost class decides automatic run or Update; CURRENT / STALE by the
    engine block hash; one shared scenario for all scopes.
Theory / ground truth / estimate are kept apart with the engine's own trace kinds."""
from __future__ import annotations

import html
import math
import re

import ipywidgets as W
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fmcwsim import lab_compute_a as A
from fmcwsim import lab_compute_b as B
from fmcwsim import lab_compute_c as P
from fmcwsim import lab_core as L

import if_plotly as FP
import if_proto as PF

_tag = PF._tag

# scope -> (block, [(plot id, title)], [primary field paths; '{t}' = the selected target], [advanced field prefixes], intro)
SCOPES = {
    "Generator": ("B1", [("b1.inst_frequency", "Instantaneous frequency"), ("b1.signal", "Generated signal"), ("b1.spectrum", "Spectrum")],
                  ["generator.kind", "generator.f0_hz", "generator.bandwidth_hz", "generator.chirp_s", "generator.sfcw_step_hz", "generator.sfcw_n_steps",
                   "generator.sfcw_t_step_s"], ["generator."], "The waveform that every block downstream receives."),
    "TX": ("B2", [("b2.signals", "Input / output signals"), ("b2.spectra", "Input / output spectra"), ("b2.pattern", "Antenna radiation pattern")],
           ["tx.a_in_v", "tx.gain_db", "tx.line_loss_db", "tx.pattern"], ["tx."], "Amplifier, feed line and antenna of the transmitter."),
    "Propagation": ("B3", [("b3.signals", "Transmitted / delayed signals"), ("b3.power_distance", "Power vs distance"), ("b3.frequencies", "Instantaneous frequency")],
                    ["propagation.delay_model", "targets[{t}].range_m"], ["propagation."], "Delay and spreading loss between radar and target."),
    "Targets": ("B4", [("s4.geometry", "Scene geometry"), ("s4.signals", "Incident / reflected signals"), ("s4.inst_freq", "Instantaneous frequencies"),
                       ("s4.spectra", "Spectra"), ("s4.position", "Position vs time"), ("s4.velocity_doppler", "Velocity and Doppler")],
                ["targets[{t}].enabled", "targets[{t}].motion", "targets[{t}].range_m", "targets[{t}].velocity_mps", "targets[{t}].osc_amplitude_m",
                 "targets[{t}].osc_frequency_hz"], ["targets[{t}]."], "Each target and its motion (simulated truth, not an estimate)."),
    "RX": ("B5", [("s5.echoes_sum", "Echoes and their sum"), ("s5.before_after", "Input / output signals"), ("s5.spectra", "Spectra")],
           ["rx.lna_gain_db", "rx.cable_loss_db", "rx.noise_enabled"], ["rx."], "Receiving antenna, amplifier and noise."),
    "Mixer": ("B6", [("s6.mixer_out", "Mixer output"), ("s6.rf_lo", "RF and LO inputs"), ("s6.spectra", "Spectra"), ("s6.iq_traces", "I / Q signals"),
                     ("s6.iq_overlay", "I / Q overlay"), ("s6.iq_plane", "I/Q trajectory")],
              ["mixer.architecture", "mixer.model", "mixer.conversion_gain_db", "mixer.lo_amplitude_v"], ["mixer."], "Mixing the echo with the local oscillator: the beat."),
    "ADC": ("B8", [("s8_sampling", "Analog signal and samples"), ("s8_quantized", "Quantized samples"), ("s8_spectra", "Input / digitized spectra"),
                   ("s8_error", "Quantization error"), ("s8_transfer", "Transfer characteristic")],
            ["record.fs_hz", "adc.n_bits", "adc.v_ref_v", "adc.input_range"], ["adc.", "record."], "Sampling and quantization of the IF output."),
    "DSP": ("B9", [("s9_matrix", "Radar data matrix"), ("s9_range_profile", "Range profile"), ("s9_doppler", "Doppler spectrum"), ("s9_rd_map", "Range-Doppler map"),
                   ("s9_range_time", "Range-time map"), ("s9_position", "Estimated position"), ("s9_displacement", "Displacement"),
                   ("s9_spectrogram", "Spectrogram"), ("s9_motion_spectrum", "Motion spectrum"), ("s9_cfar", "CFAR detections")],
            ["dsp.route", "dsp.window", "dsp.n_fft"], ["dsp."], "Range, Doppler and motion estimates from the digitized record."),
}
SCOPE_TITLE = {"Generator": "Scope 1 — Signal generator", "TX": "Scope 2 — Transmitter", "Propagation": "Scope 3 — Propagation", "Targets": "Scope 4 — Targets",
               "RX": "Scope 5 — Receiver", "Mixer": "Scope 6 — Mixer", "ADC": "Scope 8 — ADC", "DSP": "Scope 9 — DSP"}
NOTEBOOK = {"Generator": "NB-A", "TX": "NB-B1", "Propagation": "NB-B2", "Targets": "NB-B2", "RX": "NB-B3", "Mixer": "NB-C1", "ADC": "NB-C3", "DSP": "NB-D"}
TITLE_OF = {pid: t for _s, (_b, plots, *_r) in SCOPES.items() for pid, t in plots}
THEORY_KINDS = ("ground_truth", "theory", "truth", "expected", "reference")


def engine_plot(pid, state, run):
    """The engine PlotData of one plot id (the facade that owns it)."""
    if pid.startswith("b"):
        return A.plot_data(pid, state, run)
    if pid.startswith("s4.") or pid.startswith("s5.") or pid.startswith("s6."):
        return B.plot_data(pid, state, run, {})
    return P.plot_data(pid, state, run, None, explicit=True)


def _reasons(pd):
    r = getattr(pd, "reasons", None) or ()
    if isinstance(r, str):
        return r
    return "; ".join(getattr(x, "text", str(x)) for x in r) or (getattr(pd, "reason", "") or "")


def _vals(t):
    v = t.values() if callable(getattr(t, "values", None)) else getattr(t, "y", None)
    return np.asarray(v)


def _lab(text, unit):
    text = text or ""
    return text if not unit or unit in text else f"{text} ({unit})"


MAX_POINTS = 8000                     # per trace sent to the browser (a 25 s record has 100 000 samples per trace: megabytes per figure)
TIME_WINDOW_S = 1.0                   # time traces without an engine default window: the first second at full resolution
SIG_FRAC, SIG_MAX = 0.01, 24000       # reduced axes: samples above 1 % of the range stay at full resolution (when they are at most SIG_MAX / 3)


def reduce_for_display(x, y, is_time, window):
    """(x, y, note) actually drawn. Time axis: the engine's default window (else the first TIME_WINDOW_S) at full resolution. Other axes with more than
    MAX_POINTS points: peak-preserving min / max per bin (no interpolation, no invented samples). Presentation only; the engine arrays are unchanged."""
    n = len(x)
    if n <= MAX_POINTS:
        return x, y, ""
    if is_time:
        lo, hi = window if window else (float(np.nanmin(x)), float(np.nanmin(x)) + TIME_WINDOW_S)
        m = (x >= lo) & (x <= hi)
        if 1 < m.sum() <= 4 * MAX_POINTS:
            return x[m], y[m], f"time window {lo:g}–{hi:g} s of the record shown at full resolution ({int(m.sum())} of {n} samples)"
    k = int(math.ceil(n / (MAX_POINTS // 2)))
    keep = []
    for s in range(0, n, k):                                                    # min / max of every bin, the last partial bin included
        seg = y[s:s + k]
        if np.all(np.isnan(seg)):
            keep.append(s)
            continue
        keep += [s + int(np.nanargmax(seg)), s + int(np.nanargmin(seg))]
    lo_, hi_ = np.nanmin(y), np.nanmax(y)
    sig = np.flatnonzero(np.nan_to_num(y - lo_, nan=0.0) >= SIG_FRAC * (hi_ - lo_)) if hi_ > lo_ else np.array([], int)
    dense = len(sig) * 3 > SIG_MAX
    if not dense:                                                               # every sample above 1 % of the range (and its neighbours) at full resolution
        keep += [int(i) for i in np.unique(np.clip(np.concatenate([sig - 1, sig, sig + 1]), 0, n - 1))]
    idx = np.unique(np.asarray(keep, dtype=int))
    how = ("minimum and maximum of each bin kept (content above 1 % is too dense to keep at full resolution: closely spaced peaks within one bin are "
           "drawn as their bin maximum)") if dense else \
        "every sample above 1 % of the range kept at full resolution, the rest as minimum and maximum of each bin; every peak is preserved"
    return x[idx], y[idx], f"display reduced from {n} to {len(idx)} points ({how})"


def generic_figure(pd, title="", notes=None):
    """Engine PlotData -> plotly figure: one row per engine panel, the engine's series / traces, units and labels; complex values drawn as their real part
    (named so); theory / ground-truth traces dashed, estimates as markers. Presentation only."""
    panels = list(getattr(pd, "panels", None) or [None])
    rows = len(panels)
    titles = [_wrap(getattr(p, "title", "") or "") for p in panels]
    wrapped = any("<br>" in t for t in titles)
    gap = ROW_GAP + (16 if wrapped else 0)
    plot_h = rows * ROW_H + (rows - 1) * gap
    fig = make_subplots(rows=rows, cols=1, vertical_spacing=gap / plot_h, subplot_titles=titles) if rows > 1 else go.Figure()
    axes = []
    k = 0
    for i, pan in enumerate(panels):
        traces = list(getattr(pan, "traces", None) or []) if pan is not None and hasattr(pan, "traces") else \
            [s for s in (getattr(pd, "series", None) or ()) if int(getattr(s, "panel", 0) or 0) == i]
        for t in traces:
            x, y = np.asarray(t.x, dtype=float) if t.x is not None else None, _vals(t)
            if x is None or y is None or y.size == 0:
                continue
            name = getattr(t, "name", "") or ""
            if np.iscomplexobj(y):
                y, name = np.real(y), name + " (real part)"
            y = y.astype(float)
            xu = str(getattr(t, "x_unit", "") or getattr(pan, "x_unit", "") or getattr(pd, "x_unit", "") or "")
            xl0 = str(getattr(pan, "xlabel", "") or getattr(pd, "x_label", "") or "").lower()
            win = (dict(getattr(pd, "default_window", None) or {}) or {}).get(i)
            x, y, rn = reduce_for_display(x, y, xu == "s" or "time" in xl0, win)
            if rn and notes is not None and rn not in [n for _k, n in notes]:
                notes.append(("tech", rn))
            kind = str(getattr(t, "kind", "") or "").lower()
            style = str(getattr(t, "style", "") or getattr(t, "linestyle", "") or "").lower()
            theory = any(w in kind for w in THEORY_KINDS) or name.lower().startswith(("theory", "expected", "true", "truth"))
            est = "estimate" in kind or "estimate" in name.lower()
            markers = style in ("markers", "marker", "o", "scatter") or bool(getattr(t, "marker", None) and style in ("", "none"))
            col = PF.FP.PAL[k % len(PF.FP.PAL)]
            tr = FP._sc(x, y, mode="markers" if markers else "lines", name=name,
                        line=dict(color=col, width=1.3 if theory else 1.8, dash="dash" if theory else "solid"),
                        marker=dict(size=4 if markers else 3, color=col), opacity=0.9 if est else 1.0,
                        visible=True if getattr(t, "visible", True) is not False else "legendonly",
                        hovertemplate="%{x:.4g}, %{y:.4g}<extra>" + html.escape(name[:40]) + "</extra>")
            fig.add_trace(tr, row=i + 1, col=1) if rows > 1 else fig.add_trace(tr)
            k += 1
        xl = _lab(getattr(pan, "xlabel", None) or getattr(pd, "x_label", None) or "", getattr(pan, "x_unit", None) or getattr(pd, "x_unit", None))
        yl = getattr(pan, "ylabel", None) or ""
        kw = dict(row=i + 1, col=1) if rows > 1 else {}
        axes.append((xl, yl, kw))
        fig.update_xaxes(title_text=xl, type="log" if getattr(pd, "x_log", False) else None, **kw)
        fig.update_yaxes(title_text=yl, type="log" if getattr(pan, "y_log", False) else None, **kw)
        if getattr(pan, "equal_axis", False):
            fig.update_yaxes(scaleanchor="x" if rows == 1 else f"x{i + 1 if i else ''}", scaleratio=1, **kw)
    for img in (getattr(pd, "images", None) or ())[:1]:
        z = np.asarray(img.z)
        if np.iscomplexobj(z) or (np.nanmin(z) >= 0 and np.nanmax(z) > 0):
            a = np.abs(z)
            z, cb = 20 * np.log10(np.maximum(a, np.nanmax(a) * 1e-12) / np.nanmax(a)), "dB re max"
            zr = dict(zmin=-60, zmax=0)
        else:
            cb, zr = getattr(img, "unit", "") or "", {}
        fig.add_trace(go.Heatmap(x=np.asarray(img.x, dtype=float), y=np.asarray(img.y, dtype=float), z=z, colorscale="Viridis", colorbar=dict(title=cb, thickness=12),
                                 hovertemplate="%{x:.4g}, %{y:.4g}: %{z:.3g}<extra></extra>", **zr))
    for v in (getattr(pd, "vlines", None) or ()):
        fig.add_vline(x=float(v.x), line=dict(color=FP.THEORY_C if getattr(v, "role", "") != "estimate" else FP.EST_C, dash="dash", width=1),
                      annotation_text=str(getattr(v, "name", ""))[:28], annotation_font_size=10)
    for m in (getattr(pd, "markers", None) or ()):
        fig.add_trace(go.Scatter(x=list(m.x), y=list(m.y), mode="markers", name=getattr(m, "name", "markers"), marker=dict(size=8, color=FP.OUT_C)))
    FP._layout(fig, fig.layout.xaxis.title.text or "", fig.layout.yaxis.title.text or "")
    _panel_geometry(fig, rows, plot_h, axes, wrapped and rows > 1)
    return fig


ROW_H, ROW_GAP, SINGLE_H = 190, 100, 250            # px: plot area of one panel, gap between panels (x title + next panel title), plot area of a one-panel figure


def _wrap(title, width=64):
    """A long engine panel title on two lines (never cut)."""
    if len(title) <= width:
        return title
    cut = title.rfind(" ", 0, width)
    cut = cut if cut > 0 else width
    return title[:cut] + "<br>" + title[cut:].lstrip()


def _panel_geometry(fig, rows, plot_h, axes, wrapped_first=False):
    """Space for the legend ABOVE the first panel title, every panel's own axis titles (FP._layout writes one title on every axis), and a height
    that grows with the number of panels and legend entries."""
    n_leg = sum(1 for t in fig.data if t.showlegend is not False and (t.name or ""))
    lines = math.ceil(n_leg / 2) if n_leg else 0
    title_h = (24 + (16 if wrapped_first else 0)) if rows > 1 else 0
    t = max(30, 10 + title_h + 20 * lines)
    b = 50
    if rows == 1:
        plot_h = SINGLE_H
    fig.update_layout(height=int(t + b + plot_h), margin=dict(t=int(t), b=b),
                      legend=dict(orientation="h", x=0, xanchor="left", yanchor="bottom", y=1.0 + (title_h + 4) / plot_h))
    for xl, yl, kw in axes:
        fig.update_xaxes(title_text=xl, **kw)
        fig.update_yaxes(title_text=yl, **kw)
    fig.update_annotations(font_size=12)
    return fig


def plot_equation(pid, state, target=None):
    """The accepted equation of an engine plot (the tables of if_workspace.py, unchanged), or None."""
    U = PF.UI
    k = state.generator.kind
    tg = next((t for t in state.targets.targets if t.id == target), state.targets.targets[0] if state.targets.targets else None)
    mx = "iq" if state.mixer.architecture == "iq" else ("conversion_gain" if state.mixer.model == "conversion_gain" else "real")
    m = {"b1.inst_frequency": U.GEN_EQ.get(("Instantaneous frequency", k)), "b1.signal": U.GEN_EQ[("Generated signal", None)], "b1.spectrum": U.GEN_EQ[("Spectrum", None)],
         "b2.signals": U.TX_EQ["Input / output signals"], "b2.spectra": U.TX_EQ["Input / output spectra"], "b2.pattern": U.TX_EQ["Antenna radiation pattern"],
         "b3.signals": U.PROP_EQ_DELAY, "b3.power_distance": U.PROP_EQ_POWER, "b3.frequencies": U.PROP_EQ_FREQ.get(k),
         "s4.geometry": U.TGT_EQ["Scene geometry"], "s4.signals": U.TGT_EQ["Incident / reflected signals"], "s4.inst_freq": U.TGT_EQ["Instantaneous frequencies"],
         "s4.spectra": U.TGT_EQ["Spectra"], "s4.position": U.TGT_EQ_POSITION.get(getattr(tg, "motion", "static")),
         "s4.velocity_doppler": U.TGT_EQ["Velocity vs time"] + U.TGT_EQ["Doppler vs time"],
         "s5.echoes_sum": U.RX_EQ["Individual echoes vs combined signal"], "s5.before_after": U.RX_EQ["Input / output signals"], "s5.spectra": U.RX_EQ["Input / output spectra"],
         "s6.mixer_out": U.MIX_EQ["Mixer output in time"][mx], "s6.rf_lo": U.MIX_EQ["RF and LO inputs"], "s6.spectra": U.MIX_EQ["Input / output spectra"],
         "s6.iq_traces": U.MIX_EQ["I/Q signals"], "s6.iq_overlay": U.MIX_EQ["I/Q signals"], "s6.iq_plane": U.MIX_EQ["I/Q trajectory"],
         "s8_sampling": U.ADC_EQ["Analog vs sampled"], "s8_quantized": U.ADC_EQ["Analog vs sampled"], "s8_spectra": U.ADC_EQ["Input vs digitized spectrum"],
         "s8_error": U.ADC_EQ["Quantization error"], "s8_transfer": U.ADC_EQ["Code utilization"],
         "s9_matrix": U.DSP_EQ["Radar data matrix"], "s9_range_profile": U.DSP_EQ["Range profile"], "s9_doppler": U.DSP_EQ["Doppler spectrum"],
         "s9_rd_map": U.DSP_EQ["Range-Doppler map"], "s9_range_time": U.DSP_EQ["Range-time map"], "s9_position": U.DSP_EQ["Estimated position"],
         "s9_displacement": U.DSP_EQ["Displacement"], "s9_spectrogram": U.DSP_EQ["Spectrogram"], "s9_motion_spectrum": U.DSP_EQ["Motion spectrum"],
         "s9_cfar": U.DSP_EQ["Range-Doppler map"], "s7_waveform": U.EQUATIONS["Time signal"], "s7_spectrum": U.EQUATIONS["Spectrum"]}
    return m.get(pid)


# Global comparator: engine plots of any block (IF included); traces with the same axes and units are overlaid, any other pair gets its own panel
COMPARE_CHOICES = [("—", "")] + [(f"{s} · {t}", pid) for s, (_b, plots, *_r) in SCOPES.items() for pid, t in plots if s in ("Generator", "TX", "Propagation",
                   "Targets", "RX", "Mixer")] + [("IF · Input / output waveform", "s7_waveform"), ("IF · Input / output spectrum", "s7_spectrum")] + \
                  [(f"{s} · {t}", pid) for s, (_b, plots, *_r) in SCOPES.items() for pid, t in plots if s in ("ADC", "DSP")]
COMPARE_DEFAULT = ("s6.mixer_out", "s7_waveform")
BLOCK_OF = {pid: b for _s, (b, plots, *_r) in SCOPES.items() for pid, _t in plots}
BLOCK_OF.update({"s7_waveform": "B7", "s7_spectrum": "B7"})


def compare_figure(items, notes):
    """items: [(label, PlotData)]. Overlay rule (physical quantities, not label wording): traces share one panel when their x axes are the same quantity
    in the same unit with the same reference (time in s from the record start; absolute frequency in Hz; an offset frequency only with the same offset
    axis) AND their y values carry the same unit. Otherwise separate panels. No normalization, no resampling: each trace keeps its own engine samples
    (display reduction as in the scopes)."""
    groups, ytitles = {}, {}
    for label, pd in items:
        for i, pan in enumerate(list(getattr(pd, "panels", None) or [None])):
            traces = list(getattr(pan, "traces", None) or []) if pan is not None and hasattr(pan, "traces") else \
                [s for s in (getattr(pd, "series", None) or ()) if int(getattr(s, "panel", 0) or 0) == i]
            xlab = getattr(pan, "xlabel", None) or getattr(pd, "x_label", None) or ""
            xu = getattr(pan, "x_unit", None) or getattr(pd, "x_unit", None) or ""
            xkey = _lab(xlab, xu) if "offset" in xlab.lower() else _lab({"s": "time", "Hz": "frequency"}.get(xu, xlab), xu)
            yl = getattr(pan, "ylabel", None) or ""
            win = dict(getattr(pd, "default_window", None) or {}).get(i)
            for t in traces:
                if t.x is None:
                    continue
                yu = getattr(t, "y_unit", None) or yl
                groups.setdefault((xkey, yu), []).append((label, t, win))
                ytitles.setdefault((xkey, yu), [])
                if yl and yl not in ytitles[(xkey, yu)]:
                    ytitles[(xkey, yu)].append(yl)
    keys = list(groups)[:6]
    plot_h = len(keys) * ROW_H + (len(keys) - 1) * (ROW_GAP - 30)
    fig = make_subplots(rows=len(keys), cols=1, vertical_spacing=(ROW_GAP - 30) / plot_h) if len(keys) > 1 else go.Figure()
    axes, k = [], 0
    for r, key in enumerate(keys, start=1):
        for label, t, win in groups[key]:
            x, y = np.asarray(t.x, dtype=float), _vals(t)
            name = f"{label}: {getattr(t, 'name', '')}"
            if np.iscomplexobj(y):
                y, name = np.real(y), name + " (real part)"
            x, y, rn = reduce_for_display(x, y.astype(float), "time" in key[0].lower() or "(s)" in key[0], win)
            if rn and ("tech", f"{label}: {rn}") not in notes:
                notes.append(("tech", f"{label}: {rn}"))
            tr = FP._sc(x, y, mode="lines", name=name[:70], line=dict(color=FP.PAL[k % len(FP.PAL)], width=1.6))
            fig.add_trace(tr, row=r, col=1) if len(keys) > 1 else fig.add_trace(tr)
            k += 1
        kw = dict(row=r, col=1) if len(keys) > 1 else {}
        fig.update_xaxes(title_text=key[0], **kw)
        yt = " / ".join(ytitles.get(key, [])[:2])
        axes.append((key[0], (f"{yt} ({key[1]})" if yt and key[1] not in yt else yt or key[1])[:60], kw))
    FP._layout(fig, "", "")
    _panel_geometry(fig, 1 if len(keys) < 2 else len(keys), plot_h, axes)
    if len(keys) > 1:                                                         # no panel titles here: the legend sits right above the first panel
        fig.update_layout(legend=dict(y=1.0 + 4 / plot_h), margin=dict(t=max(30, 10 + 20 * math.ceil(len(fig.data) / 2))))
        fig.update_layout(height=int(fig.layout.margin.t + 50 + plot_h))
    if len(keys) > 1:
        notes.insert(0, ("warn", f"{len(keys)} panels: the selected plots do not share axes and units, so they are not overlaid (no normalization, no resampling)."))
    return fig


def field_active(state, path):
    m = re.match(r"targets\[(\w+)\]\.(\w+)$", path)
    try:
        if m:
            t = next(t for t in state.targets.targets if t.id == m.group(1))
            return t.is_active(m.group(2))
        obj, name = path.split(".", 1)
        return getattr(state, obj).is_active(name)
    except Exception:
        return False


def field_value(state, path):
    m = re.match(r"targets\[(\w+)\]\.(\w+)$", path)
    if m:
        return getattr(next(t for t in state.targets.targets if t.id == m.group(1)), m.group(2))
    obj, name = path.split(".", 1)
    return getattr(getattr(state, obj), name)


MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"


def framed_math(body):
    """Colab (ipywidgets 7.7.1) does not typeset an HTMLMath widget: the equations go in an iframe that loads MathJax from its CDN (as the plots load
    plotly.js) and fits its height to the typeset text (again when the collapsed accordion is opened). Same text, same tables."""
    css = ("body{margin:0;font:14px/1.45 system-ui,'Segoe UI',sans-serif;color:#172b3d;background:#fff}"     # the accepted equation CSS of the IF prototype
           ".pf-eqb{margin:6px 0 10px 0}.pf-eqt{font-size:11.5px;color:#64748b;font-weight:600}.pf-eqm{font-size:12.5px}"
           ".pf-eql,.pf-eqr{font-size:11.5px;color:#64748b}.pf-hint{color:#64748b}")
    js = ("function fit(){try{window.frameElement.style.height=Math.max(40,Math.ceil(document.body.getBoundingClientRect().height)+8)+'px'}catch(e){}}"
          "window.MathJax={tex:{inlineMath:[['$','$'],['\\\\(','\\\\)']]},startup:{pageReady:()=>MathJax.startup.defaultPageReady().then(fit)}};"
          "window.addEventListener('resize',fit);window.addEventListener('load',fit);")
    page = (f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style><script>{js}</script><script src='{MATHJAX}'></script></head>"
            f"<body>{body}</body></html>")
    plain = re.sub(r"\$\$.*?\$\$|<[^>]+>", "", body, flags=re.S)                # Colab sandboxes the output: the frame may not resize itself,
    est = 40 + 90 * max(1, body.count("pf-eqb")) + 20 * math.ceil(len(plain) / 70)  # so the first height already fits the text
    return f'<iframe class="pf-eqframe" style="width:100%;height:{est}px;border:0;display:block" srcdoc="{html.escape(page, quote=True)}"></iframe>'


def _disp(x):
    """A field value as shown (12 significant digits: 3.0000000000000004 dB reads 3). Display only; the engine keeps its value until the user edits."""
    return float(f"{x:.12g}")


def display_unit(unit, value):
    """(factor, label) of the display unit of a field (the engine keeps SI); chosen once from the field's value."""
    v = abs(float(value or 0.0))
    if unit == "Hz":
        return next(((f, u) for f, u in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")) if v >= f), (1.0, "Hz"))
    if unit == "s":
        return (1e-6, "µs") if 0 < v < 1e-3 else (1e-3, "ms") if 0 < v < 1 else (1.0, "s")
    return 1.0, ("" if unit in ("1", None) else unit)


class FullLab(PF.IFPrototype):
    """The unified workspace: the accepted IF scope plus the eight other scopes declared from the engine."""

    def __init__(self, preset: str = PF.DEFAULT_PRESET):
        self.g_runs, self.g_sel, self.g_ctrl, self.g_target, self._gtitles = {}, {}, {}, None, dict(TITLE_OF)
        self.g_timings = {}
        super().__init__(preset)

    # ------------------------------------------------------------------ shell
    def _build(self):
        super()._build()
        ws = self.widget.children[2].children[4]                     # main -> ws (left, right)
        left, right = ws.children
        self._g_left, self._g_right = W.VBox(), W.VBox()
        left.children = tuple(left.children) + (self._g_left,)
        right.children = tuple(right.children) + (self._g_right,)
        for b in SCOPES:
            self._nav[b].remove_class("pf-off")
            self._nav[b].tooltip = SCOPE_TITLE[b]
        self._nav["Compare"].remove_class("pf-off")
        self._nav["Compare"].tooltip = "Global signal comparator"
        self.w_notice.value = self.w_notice.value.replace("only the <b>IF</b> block is functional · ", "")
        brand = self.widget.children[1].children[0]
        brand.value = brand.value.replace("IF-scope prototype", "interactive radar laboratory")
        css = self.widget.children[0]                                  # the accepted CSS, plus one height class per 20 px for the multi-panel engine figures
        css.value = css.value.replace("</style>", "".join(f".pf-plot .pf-hg{h} .js-plotly-plot,.pf-plot .pf-hg{h} .plotly-graph-div{{height:{h}px}}"
                                                          for h in range(300, 1501, 20)) + "</style>", 1)

    def _show(self, key, obj, notes):
        super()._show(key, obj, notes)
        if key in PF.PLOT or PF.FRAMED or isinstance(obj, str):                # the IF cards keep their accepted sizing; Colab frames carry their own height
            return
        out = self._cards[key][1]
        h = min(1500, max(300, int(math.ceil((obj.layout.height or 340) / 20.0)) * 20))
        for c in [c for c in out._dom_classes if c.startswith("pf-hg") or c == "pf-h420"]:
            out.remove_class(c)
        out.add_class(f"pf-hg{h}")

    def _card(self, key):
        if key in self._gtitles and key not in PF.PLOT:
            if key not in self._cards:
                out = _tag(W.Output(layout=W.Layout(width="100%")), f"pf-fig-{key}") if not PF.FRAMED else _tag(W.HTML(layout=W.Layout(width="100%")), f"pf-fig-{key}")
                msg, note = _tag(W.HTML(), f"pf-msg-{key}"), W.HTML()
                card = _tag(W.VBox([W.HTML(f"<h3>{html.escape(self._gtitles[key])}</h3>"), out, msg, note]), f"pf-plot-{key}")
                card.add_class("pf-plot")
                self._cards[key] = (card, out, msg, note)
            return self._cards[key]
        return super()._card(key)

    def auto(self) -> bool:
        return self.block == "IF" and super().auto()             # an edit made in another scope never runs the IF chain on its own

    def update(self):
        if self.block == "Compare":
            self._c_force = True
            self._render()
        elif self.block in SCOPES:
            self._g_run(force=True)
            self._render()
        else:
            super().update()

    # ------------------------------------------------------------------ global comparator
    def _c_render(self):
        if not hasattr(self, "c_sel"):
            self.c_sel = list(COMPARE_DEFAULT) + ["", ""]
            self._c_dd = []
            for i in range(4):
                d = _tag(W.Dropdown(options=COMPARE_CHOICES, value=self.c_sel[i], description=f"Channel {i + 1}", style={"description_width": "70px"},
                                    layout=W.Layout(width="100%")), f"pf-cmp-{i}")
                d.observe(lambda c, i=i: (self.c_sel.__setitem__(i, c["new"]), self._render()) if not self._muted else None, "value")
                self._c_dd.append(d)
            self._c_card = None
        self._g_left.children = (W.HTML('<div class="pf-h2">Channels</div><div class="pf-hint">Engine plots of any block. Traces with the same axes and units '
                                        'are overlaid; otherwise each gets its own panel.</div>'), *self._c_dd)
        pids = [p for p in self.c_sel if p]
        block = max((BLOCK_OF[p] for p in pids), default="B1", key=lambda b: int(b[1:]))
        run = self.g_runs.get(block)
        cur = run is not None and L.block_hash(run.state, block) == L.block_hash(self.state, block)
        if not cur and (block not in self.g_runs or L.cost_class(block, self.state) == "auto" or getattr(self, "_c_force", False)):
            run, cur = self.runner.run(self.state, block, explicit=True, with_truth=True), True
            self.g_runs[block] = run
        self._c_force = False
        st = '<span class="pf-dot"></span>CURRENT' if cur else '<span class="pf-dot stale"></span>STALE · press Update'
        self.w_status.value = f'<span class="pf-chip lab-tag-pf-currency">{st}</span>'
        self.w_run.disabled, self.w_run.description = cur, ("Up to date ✓" if cur else "Update ▸")
        key = ("cmp", tuple(self.c_sel), L.block_hash(self.state, block), id(run), cur)
        if self._shown.get("cmp") != key:
            notes = []
            if not cur:
                obj = "Settings changed — press Update to compute the compared blocks. (No result of the previous settings is shown as current.)"
            else:
                items, msgs = [], []
                for p in pids:
                    pd = engine_plot(p, self.state, run)
                    lab = next(l for l, v in COMPARE_CHOICES if v == p)
                    (items.append((lab, pd)) if pd.status == "EVALUATED" else msgs.append(f"{lab}: {pd.status} — {_reasons(pd)}"))
                obj = compare_figure(items, notes) if items else ("; ".join(msgs) or "Select at least one channel.")
                notes += [("warn", m) for m in msgs]
            self._gtitles["cmp"] = "Comparison"
            self._show("cmp", obj, notes)
            self._shown["cmp"] = key
        _pane, empty = self._g_pane("Compare", lambda: (W.HTML('<div class="pf-h2">Global signal comparator</div><div class="pf-intro">Signals of different '
                                                               'blocks on the same axes when their quantities and units agree; each keeps its own engine samples.</div>'),),
                                    [self._cards["cmp"][0]], None)
        empty.layout.display = "none"
        self.w_msg.value = ""

    def _render_equations(self):
        super()._render_equations()                                       # the accepted IF equation text, unchanged
        if PF.FRAMED:                                                    # Colab does not typeset HTMLMath: same text, typeset by MathJax in a frame
            self.w_eq.value = framed_math(self.w_eq.value)
            self.w_eq.layout.width = "100%"                              # ipywidgets 7 (Colab) gives an HTML widget a fixed 300 px width

    def _render(self):
        if self.block == "Compare":
            self.n_renders += 1
            self._sync_widgets()
            self._if_left.layout.display = self._if_right.layout.display = "none"
            self.w_left_other.layout.display = self.w_right_other.layout.display = "none"
            self._g_left.layout.display = self._g_right.layout.display = None
            for b, btn in self._nav.items():
                (btn.add_class if b == self.block else btn.remove_class)("pf-sel")
            self.w_title.value = ""
            return self._c_render()
        if self.block not in SCOPES:
            self._g_left.layout.display = self._g_right.layout.display = "none"
            return super()._render()
        self.n_renders += 1
        self._sync_widgets()
        self._if_left.layout.display = self._if_right.layout.display = "none"
        self.w_left_other.layout.display = self.w_right_other.layout.display = "none"
        self._g_left.layout.display = self._g_right.layout.display = None
        for b, btn in self._nav.items():
            (btn.add_class if b == self.block else btn.remove_class)("pf-sel")
        self._g_render()

    # ------------------------------------------------------------------ runs
    def _g_block(self):
        return SCOPES[self.block][0]

    def _g_current(self, block=None):
        block = block or self._g_block()
        run = self.g_runs.get(block)
        return run is not None and L.block_hash(run.state, block) == L.block_hash(self.state, block)

    def _g_run(self, force=False):
        import time
        block = self._g_block()
        if self._g_current(block) and not force:
            return
        # opening a scope whose block was never computed is an explicit request (one run); afterwards the engine cost class decides (auto, or Update)
        if force or block not in self.g_runs or L.cost_class(block, self.state) == "auto":
            t0 = time.perf_counter()
            self.g_runs[block] = self.runner.run(self.state, block, explicit=True, with_truth=True)
            self.g_timings[block] = time.perf_counter() - t0

    # ------------------------------------------------------------------ controls
    def _targets(self):
        return [t.id for t in self.state.targets.targets]

    def _paths(self):
        _b, _p, primary, prefixes, _i = SCOPES[self.block]
        t = self.g_target if self.g_target in self._targets() else (self._targets() or ["t1"])[0]
        self.g_target = t
        prim = [p.replace("{t}", t) for p in primary]
        reg = L.field_registry(self.state)
        adv = [p for p, f in reg.items() if any(p.startswith(x.replace("{t}", t)) for x in prefixes) and p not in prim and not f.display_only]
        return prim, adv, reg

    def _g_control(self, path, f):
        """One control bound to one engine field (created once, reused)."""
        if path in self.g_ctrl:
            return self.g_ctrl[path]
        v = field_value(self.state, path)
        label = f.doc.split(" (")[0] if f.doc else f.name
        lay = W.Layout(width="100%")
        if f.kind == "bool":
            w = W.Checkbox(value=bool(v), description=f.name.replace("_", " ").capitalize(), indent=False, layout=lay)
            PF.UI._set_tip(w, f.doc or None)
            conv = bool
            head = None
        elif f.choices:
            w = W.Dropdown(options=list(f.choices), value=v, layout=lay)
            conv, head = (lambda x: x), label
        elif v is None or getattr(f, "optional", False):
            fac, u = display_unit(f.unit, v or 0.0) if f.kind == "float" else (1.0, "")
            w = W.Text(value="" if v is None else f"{float(v) / fac:g}", placeholder="engine default", layout=lay)
            num = int if f.kind == "int" else float
            conv = (lambda x, fac=fac, num=num: None if str(x).strip() == "" else num(float(x) * fac))
            head = (f"{label} ({u})" if u else label) + " · optional"
            w._pf_opt = fac
        elif f.kind == "int":
            w = W.IntText(value=int(v), layout=lay)
            conv, head = int, label
        else:
            fac, u = display_unit(f.unit, v)
            w = W.FloatText(value=_disp(float(v) / fac), layout=lay)
            conv, head = (lambda x, fac=fac: float(x) * fac), (f"{label} ({u})" if u else label)
            w._pf_fac = fac
        _tag(w, "pf-g-" + re.sub(r"[^A-Za-z0-9]", "_", path))
        w.observe(lambda c, p=path, cv=conv: self._edit(p, cv(c["new"])), "value")
        row = W.VBox([W.HTML(f'<div class="pf-flabel" style="font-weight:500">{html.escape(head)}</div>'), w]) if head else W.VBox([w])
        self.g_ctrl[path] = (row, w)
        return row, w

    def _g_sync(self, paths):
        was, self._muted = self._muted, True
        try:
            for p in paths:
                row, w = self.g_ctrl[p]
                v = field_value(self.state, p)
                fac, opt = getattr(w, "_pf_fac", None), getattr(w, "_pf_opt", None)
                nv = ("" if v is None else f"{float(v) / opt:g}") if opt else (_disp(float(v) / fac) if fac else v)
                if w.value != nv:
                    w.value = nv
                row.layout.display = None if field_active(self.state, p) else "none"
        finally:
            self._muted = was

    # ------------------------------------------------------------------ rendering
    def _g_render(self):
        s = self.block
        block, plots, _prim, _pre, intro = SCOPES[s]
        prim, adv, reg = self._paths()
        left = [W.HTML('<div class="pf-h2">Parameters</div>')]
        if s in ("Targets", "Propagation") and len(self._targets()) > 1:
            if not hasattr(self, "w_gtarget"):
                self.w_gtarget = _tag(W.Dropdown(options=self._targets(), value=self.g_target, description="Target", layout=W.Layout(width="100%")), "pf-g-target")
                self.w_gtarget.observe(lambda c: (setattr(self, "g_target", c["new"]), self._render()), "value")
            left.append(self.w_gtarget)
        left += [self._g_control(p, reg[p])[0] for p in prim if p in reg]
        if not hasattr(self, "_g_adv"):
            self._g_adv = {}
        acc = self._g_adv.get((s, self.g_target))
        if acc is None:
            acc = _tag(W.Accordion(children=[W.VBox([self._g_control(p, reg[p])[0] for p in adv])], selected_index=None, layout=W.Layout(margin="12px 0 0 0")), f"pf-g-adv-{s}")
            acc.set_title(0, "Advanced settings")
            self._g_adv[(s, self.g_target)] = acc
        left.append(acc)
        self._g_sync([p for p in prim + adv if p in self.g_ctrl])
        self._g_left.children = tuple(left)
        self._g_run()
        cur = self._g_current()
        run = self.g_runs.get(block)
        st = '<span class="pf-dot"></span>CURRENT' if cur else '<span class="pf-dot stale"></span>STALE · press Update'
        self.w_status.value = f'<span class="pf-chip lab-tag-pf-currency">{st}</span>'
        self.w_run.disabled, self.w_run.description = cur, ("Up to date ✓" if cur else "Update ▸")
        sel = self.g_sel.setdefault(s, [p for p, _t in plots[:2]])
        if not hasattr(self, "_g_chk"):
            self._g_chk = {}
        chips = [W.HTML('<span class="pf-grp" style="margin:0 4px 0 0">Plots</span>')]
        for pid, title in plots:
            ok, why = True, ""
            if pid.startswith("s9_"):
                try:
                    ok, _st, _par, why = P.plot_availability(pid, self.state)
                except Exception as e:
                    ok, why = False, str(e)
            cb = self._g_chk.get(pid)
            if cb is None:
                cb = _tag(W.Checkbox(value=False, description=title, indent=False, layout=W.Layout(width="auto")), f"pf-chk-{pid}")
                cb.add_class("pf-choice")
                cb.observe(lambda c, pid=pid, s=s: self._g_choice(s, pid, c["new"]), "value")
                self._g_chk[pid] = cb
            was, self._muted = self._muted, True
            cb.value, cb.disabled = ok and pid in sel, not ok
            cb.description = title + ("" if ok else " · N/A")
            PF.UI._set_tip(cb, why or None)
            self._muted = was
            chips.append(cb)
        eq = "".join(f'<div class="pf-eqb"><div class="pf-eqt">{html.escape(t)}</div>{plot_equation(pid, self.state, self.g_target) or ""}'
                     f'<div class="pf-eqr">Reference: {NOTEBOOK[s]}</div></div>' for pid, t in plots if pid in sel and not self._g_chk[pid].disabled) \
            or '<span class="pf-hint">Select a plot.</span>'
        self._g_eq(eq)
        pane, empty = self._g_pane(s, lambda: (W.HTML(f'<div class="pf-h2">{SCOPE_TITLE[s]}</div><div class="pf-intro">{html.escape(intro)}</div>'),
                                                self.w_msg, _box_flex(chips)), [self._card(pid)[0] for pid, _t in plots], self._g_eqacc)
        n = 0
        for pid, _t in plots:
            card = self._cards[pid][0]
            if pid not in sel or self._g_chk[pid].disabled:
                card.layout.display = "none"
                continue
            ck = (pid, self.state.name, L.block_hash(self.state, block), id(run), cur, len(sel) == 1)
            if self._shown.get(pid) != ck:
                obj, notes = self._g_figure(pid, run, cur)
                self._show(pid, obj, notes)
                self._shown[pid] = ck
            card.layout.display = None
            n += 1
        empty.layout.display = "none" if n else None
        self.w_title.value = ""
        self._render_message_generic()

    def _g_pane(self, s, head, cards, tail):
        """The right panel of a scope, built once and only shown / hidden afterwards. Re-parenting a plot card makes JupyterLab re-create its output view,
        and the plotly renderer does not redraw a re-created view; so a card stays mounted for the whole session and only its display is toggled
        (the accepted IF scope works the same way)."""
        if not hasattr(self, "_g_panes"):
            self._g_panes = {}
        if s not in self._g_panes:
            empty = W.HTML('<div class="pf-empty">Select a plot.</div>')
            grid = W.GridBox(list(cards), layout=W.Layout(grid_template_columns="repeat(auto-fit, minmax(min(100%, 460px), 1fr))", grid_gap="12px", width="100%"))
            self._g_panes[s] = (W.VBox([*head(), grid, empty] + ([tail] if tail is not None else []), layout=W.Layout(width="100%")), empty)
            self._g_right.children = tuple(self._g_right.children) + (self._g_panes[s][0],)   # appended: the panes already mounted keep their views
        for k, (p, _e) in self._g_panes.items():
            p.layout.display = None if k == s else "none"
        return self._g_panes[s]

    def _g_eq(self, html_text):
        if not hasattr(self, "_g_eqacc"):
            self._g_eqw = W.HTMLMath()
            self._g_eqacc = _tag(W.Accordion(children=[self._g_eqw], selected_index=None, layout=W.Layout(margin="12px 0 0 0")), "pf-g-equations")
            self._g_eqacc.set_title(0, "Show relevant equations")
        self._g_eqw.value = framed_math(html_text) if PF.FRAMED else html_text
        if PF.FRAMED:
            self._g_eqw.layout.width = "100%"                            # ipywidgets 7 (Colab) gives an HTML widget a fixed 300 px width
        return self._g_eqacc

    def _render_message_generic(self):
        if self.message:
            short, kind = PF.friendly_refusal(self.message)
            self.w_msg.value = (f'<div class="pf-warn bad lab-tag-pf-refusal">⚠ {html.escape(short)}<details><summary>Details</summary>'
                                f'{html.escape(self.message)}</details></div>')
        elif not self._g_current():
            self.w_msg.value = '<div class="pf-warn">Settings changed: press <b>Update</b> to compute this block (no result of the previous settings is shown as current).</div>'
        else:
            self.w_msg.value = ""

    def _g_choice(self, s, pid, on):
        if self._muted:
            return
        plots = SCOPES[s][1]
        cur = self.g_sel.get(s, [])
        self.g_sel[s] = [p for p, _t in plots if (p in cur and p != pid) or (p == pid and on)]
        self._render()

    def g_figure(self, pid):
        """(figure or message, notes) of one plot of the active scope (public for tests)."""
        block = self._g_block()
        return self._g_figure(pid, self.g_runs.get(block), self._g_current(block))

    def _g_figure(self, pid, run, cur):
        if run is None or not cur:
            return "Settings changed — press Update to compute this block. (No result of the previous settings is shown as current.)", []
        try:
            pd = engine_plot(pid, self.state, run)
        except Exception as e:
            return f"The engine could not evaluate this view: {type(e).__name__}: {e}", []
        if getattr(pd, "status", "EVALUATED") != "EVALUATED":
            return f"{pd.status}: {_reasons(pd)}", []
        notes = [("tech", n) for n in (getattr(pd, "notes", None) or ())[:3] if isinstance(n, str)]
        vn = getattr(pd, "validity_note", None)
        if vn:
            notes.insert(0, ("warn", str(vn)))
        return generic_figure(pd, notes=notes), notes


def _box_flex(children):
    b = W.Box(children, layout=W.Layout(display="flex", flex_flow="row wrap", align_items="center"))
    b.add_class("pf-choices")
    return b


def launch(preset: str = PF.DEFAULT_PRESET, report=None):
    from fmcwsim import lab_ui as _LU
    if report is not None and not report.usable:
        _LU.show(None, report=report)
        return None
    ws = FullLab(preset)
    _LU.show(ws.widget, "FMCW EduSim laboratory: this frontend shows no interactive widgets (a widget manager is needed: JupyterLab / Notebook 7 / Colab).")
    return ws
