"""Interactive (plotly) drawing of the IF prototype plots. PRESENTATION ONLY: every array comes from fmcwsim (lab_compute_c.plot_data / the chain run held by the
workspace); nothing here computes a signal, a filter, a spectrum or an estimate. Semantics follow the accepted IF drawings of ui_workspace/if_workspace.py
(IFWorkspace): same series, same reference lines, same display-only clipping of the sweep-restart transients on the theory beat lines.

Each builder returns (figure, notes) or (message, notes); notes are (kind, text) with kind 'warn' (stays visible) or 'tech' (folded under 'Plot details')."""
from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import if_workspace as UI

IN_C, OUT_C, MODEL_C, THEORY_C = UI.IN_C, UI.OUT_C, UI.MODEL_C, UI.THEORY_C
EST_C, PAL = "#c2255c", UI.TGT_PAL
GL_MIN = 5000                                   # WebGL traces above this many points
# 'responsive' follows the window width; the plot height is fixed by the card CSS (pf-h340 / pf-h420), because a responsive plot fills 100 % of a parent that
# otherwise has no height. No cloud "share" button (it would send data out).
CONFIG = {"displaylogo": False, "responsive": True, "scrollZoom": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "sendDataToCloud"],
          "showSendToCloud": False, "toImageButtonOptions": {"format": "png", "scale": 2}}
BYPASS_LABEL = "Mixer output = ADC input (filter bypassed)"


def _log_x(fig, lo=None, hi=None):
    """Readable logarithmic frequency axis: one labelled tick per decade, unlabelled minor grid lines in between."""
    kw = dict(type="log", dtick=1, minor=dict(ticks="outside", showgrid=True, gridcolor="#f1f3f6"), exponentformat="none")
    if lo is not None and hi is not None:
        kw["range"] = [math.log10(lo), math.log10(hi)]
    fig.update_xaxes(**kw)


def _layout(fig, xt, yt, height=340, legend=True):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=62, r=14, t=40 if legend else 14, b=46), font=dict(size=12, color="#172b3d"),
                      showlegend=legend, legend=dict(orientation="h", x=0, y=1.0, xanchor="left", yanchor="bottom", font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
                      hovermode="closest", hoverlabel=dict(font_size=11), uirevision="keep")
    fig.update_xaxes(title_text=xt, showspikes=True, spikemode="across", spikethickness=1, spikedash="dot", spikecolor="#9aa4b1", zeroline=False)
    fig.update_yaxes(title_text=yt, zeroline=False)
    return fig


def _sc(x, y, **kw):
    return (go.Scattergl if len(x) > GL_MIN else go.Scatter)(x=x, y=y, **kw)


def _vline(fig, x, y0, y1, name, color, dash, width=1.4, row=None, col=None, legend=True, group=None):
    """A vertical reference line as a 2-point trace (so it has a legend entry that can be hidden and a hover value)."""
    tr = go.Scatter(x=[x, x], y=[y0, y1], mode="lines", name=name, line=dict(color=color, dash=dash, width=width), showlegend=legend, legendgroup=group,
                    hovertemplate=f"{name}<extra></extra>")
    fig.add_trace(tr, row=row, col=col) if row else fig.add_trace(tr)


def message(text):
    return text


def _fmt(f):
    return UI._fmt_hz(f)


# ------------------------------------------------------------------------------------------------ builders
def response(ws, pd):
    ic = ws.state.if_chain
    fig = go.Figure()
    for s in pd.series:
        x, y = np.asarray(s.x, dtype=float), np.real(np.asarray(s.y))
        if s.name == "chain total":
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="|H(f)| of the IF chain", line=dict(color=MODEL_C, width=2.6),
                                     hovertemplate="f = %{x:.4g} Hz<br>|H| = %{y:.2f} dB<extra></extra>"))
        elif s.name in ("low-pass section", "high-pass section"):
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"{s.name} alone", line=dict(color=THEORY_C if "low" in s.name else "#7a4fd6", dash="dash", width=1.4),
                                     visible="legendonly", hovertemplate="f = %{x:.4g} Hz<br>%{y:.2f} dB<extra></extra>"))
    for v in pd.vlines:
        if "corner" in v.name:
            _vline(fig, v.x, -60, 5, f"{'cutoff f_c' if v.name.startswith('low') else 'high-pass corner'} = {_fmt(v.x)}", MODEL_C, "dot", 1.8)
        elif "Nyquist" in v.name:
            _vline(fig, v.x, -60, 5, "ADC Nyquist f_s/2", THEORY_C, "dash")
    for k, (tid, fb) in enumerate(ws._if_beats()):
        if abs(fb) > 0:
            _vline(fig, abs(fb), -60, 5, f"beat {tid}: {abs(fb):.0f} Hz (theory)", PAL[k % len(PAL)], "dash", 1.1, group="beats")
    for m in pd.markers:
        fig.add_trace(go.Scatter(x=list(m.x), y=list(m.y), mode="markers", name="|H| at the beats", marker=dict(color=OUT_C, size=9, line=dict(color="#7a2e00", width=1)),
                                 hovertemplate="f = %{x:.4g} Hz<br>|H| = %{y:.2f} dB<extra></extra>"))
    _layout(fig, "Frequency f (Hz, log scale)", "Magnitude |H| (dB)")
    xs = [float(v) for s in pd.series for v in np.asarray(s.x, dtype=float)[-1:]]
    lo = min([ic.lpf_fc_hz / 20.0] + [abs(b) / 3.0 for _i, b in ws._if_beats() if abs(b) > 0])
    _log_x(fig, lo, max(xs + [ic.lpf_fc_hz * 2]))                     # initial view; Reset / double-click shows all
    fig.update_yaxes(range=[-60, 5])
    return fig, []


def phase(ws, pd, group: bool):
    fig, panel = go.Figure(), 1 if group else 0
    for s in pd.series:
        if s.panel != panel:
            continue
        tot = "total" in s.name
        y = np.real(np.asarray(s.y)) * (1e3 if group else 1.0)
        fig.add_trace(go.Scatter(x=np.asarray(s.x, dtype=float), y=y, mode="lines", visible=True if tot else "legendonly",
                                 name=s.name.replace("chain total", "whole IF chain").replace("low-pass", "low-pass section").replace("high-pass", "high-pass section"),
                                 line=dict(color=MODEL_C if tot else (THEORY_C if "low" in s.name else "#7a4fd6"), dash="solid" if tot else "dash", width=2.4 if tot else 1.3),
                                 hovertemplate="f = %{x:.4g} Hz<br>%{y:.4g}" + (" ms" if group else " rad") + "<extra></extra>"))
    ys = [v for tr in fig.data for v in np.asarray(tr.y, dtype=float) if np.isfinite(v)]
    lo, hi = (min(ys), max(ys)) if ys else (0, 1)
    for v in pd.vlines:
        _vline(fig, v.x, lo, hi, f"{v.name} = {_fmt(v.x)}", MODEL_C, "dot")
    for k, (tid, fb) in enumerate(ws._if_beats()):
        if abs(fb) > 0:
            _vline(fig, abs(fb), lo, hi, f"beat {tid}: {abs(fb):.0f} Hz (theory)", PAL[k % len(PAL)], "dash", 1.1, group="beats")
    _layout(fig, "Frequency f (Hz, log scale)", "Group delay τ_g (ms)" if group else "Phase arg H(f) (rad)")
    _log_x(fig)
    return fig, []


def impulse_step(ws, pd, step: bool):
    fig, panel = go.Figure(), 1 if step else 0
    for s in pd.series:
        if s.panel != panel:
            continue
        tot = "section" not in s.name
        name = ("impulse response h(t) (strictly proper part)" if panel == 0 else s.name.replace("step response of the chain", "step response, whole IF chain"))
        fig.add_trace(go.Scatter(x=np.asarray(s.x, dtype=float) * 1e3, y=np.real(np.asarray(s.y)), mode="lines", name=name, visible=True if tot else "legendonly",
                                 line=dict(color=MODEL_C if tot else THEORY_C, dash="solid" if tot else "dash", width=2.2 if tot else 1.3),
                                 hovertemplate="t = %{x:.4g} ms<br>%{y:.4g}<extra></extra>"))
    notes = []
    if step:
        ys = [v for tr in fig.data for v in np.asarray(tr.y, dtype=float) if np.isfinite(v)]
        for v in pd.vlines:
            _vline(fig, v.x * 1e3, min(ys + [0]), max(ys + [1]), f"{v.name} = {v.x * 1e3:.2f} ms", OUT_C, "dot")
    dw = pd.derived.get("dirac_weight")
    if not step and dw is not None and dw.value:
        notes.append(("tech", f"Dirac weight at t = 0: {dw.value:.4g}"))
    _layout(fig, "Time t (ms)", "Step response s(t) (1)" if step else "h(t) (1/s)")
    return fig, notes


def waveform(ws, pd, window, view):
    """Input and output of the IF chain on one time axis, in volts, never normalized independently (the attenuation stays visible)."""
    iq = any(s.name == "input I" for s in pd.series)
    pairs = (("input I", "output I"), ("input Q", "output Q")) if iq else (("input", "output"),)
    fig = make_subplots(rows=len(pairs), cols=1, shared_xaxes=True, vertical_spacing=0.06) if iq else go.Figure()
    for r, (ni, no) in enumerate(pairs, start=1):
        for s in pd.series:
            if s.name not in (ni, no):
                continue
            x, y = np.asarray(s.x, dtype=float), np.real(np.asarray(s.y))
            m = np.ones(x.shape, bool) if window is None else (x >= window[0]) & (x <= window[1])
            inp = s.name == ni
            show = ws.show_io == "Input and output" or (inp and ws.show_io == "Input only") or (not inp and ws.show_io == "Output only")
            tr = _sc(x[m] * 1e3, y[m], mode="lines", name=("IF input (mixer output)" if inp else "filter output") + (f" · {s.name[-1]}" if iq else ""),
                     line=dict(color=IN_C if inp else OUT_C, width=1.2 if inp else 2.0), opacity=0.8 if inp else 1.0, visible=True if show else "legendonly",
                     legendgroup="in" if inp else "out", showlegend=r == 1, hovertemplate="t = %{x:.4g} ms<br>%{y:.4g} V<extra></extra>")
            fig.add_trace(tr, row=r, col=1) if iq else fig.add_trace(tr)
    _layout(fig, "Time t (ms)", "Voltage (V)", height=420 if iq else 340)
    if iq:
        fig.update_yaxes(title_text="I branch (V)", row=1, col=1)
        fig.update_yaxes(title_text="Q branch (V)", row=2, col=1)
    if view is not None:
        fig.update_xaxes(range=[view[0] * 1e3, view[1] * 1e3])
    return fig, []


def bypass_waveform(ws, window, view):
    """Filter bypassed: the mixer output reaches the ADC unchanged (engine B6 arrays of the held run)."""
    a = ws.run.blocks["B6"].arrays
    t = np.asarray(a["t_dense_s"], dtype=float)
    m = np.ones(t.shape, bool) if window is None else (t >= window[0]) & (t <= window[1])
    fig = go.Figure()
    chans = [("if_v", BYPASS_LABEL, IN_C)] if "if_v" in a else [("i_v", "I ? " + BYPASS_LABEL, IN_C), ("q_v", "Q ? " + BYPASS_LABEL, OUT_C)]
    for k, lab, col in chans:
        fig.add_trace(_sc(t[m] * 1e3, np.real(np.asarray(a[k]))[m], mode="lines", name=lab, line=dict(color=col, width=1.3),
                          hovertemplate="t = %{x:.4g} ms<br>%{y:.4g} V<extra></extra>"))
    _layout(fig, "Time t (ms)", "Voltage (V)")
    if view is not None:
        fig.update_xaxes(range=[view[0] * 1e3, view[1] * 1e3])
    return fig, []


def bypass_spectrum(ws, pd6):
    """Filter bypassed: spectrum of the mixer output, which is the ADC input (engine plot s6.spectra of lab_compute_b: its own estimator, two-sided, whole record)."""
    fig, ymax = go.Figure(), 0.0
    for p in pd6.panels:
        for t in p.traces:
            if t.kind == "deterministic_value":
                x, y = np.asarray(t.x, dtype=float), np.abs(np.asarray(t.values()))
                ymax = max(ymax, float(np.nanmax(y)) if y.size else 0.0)
                fig.add_trace(_sc(x, y, mode="lines", name=BYPASS_LABEL, line=dict(color=IN_C, width=1.4), hovertemplate="f = %{x:.4g} Hz<br>%{y:.4g} V<extra></extra>"))
    for p in pd6.panels:
        for t in p.traces:
            if t.kind == "ground_truth" and float(np.asarray(t.x, dtype=float)[0]) >= 0:
                f0 = float(np.asarray(t.x, dtype=float)[0])
                _vline(fig, f0, 0, ymax or 1.0, f"expected beat {getattr(t, 'group', '')}: {f0:.0f} Hz (theory)", THEORY_C, "dash", 1.1, group="beats")
    _layout(fig, "Frequency f (Hz)", "Amplitude spectrum (V)")
    fs_half = max((float(np.nanmax(np.asarray(t.x, dtype=float))) for p in pd6.panels for t in p.traces if t.kind == "deterministic_value"), default=None)
    if fs_half:
        fig.update_xaxes(range=[0.0, fs_half])                          # opens on positive frequencies; the engine data are two-sided (zoom out shows them)
    res = pd6.derived.get("resolution_hz")
    note = ("tech", "engine plot s6.spectra (mixer scope): two-sided amplitude spectrum of the whole record (a real tone reads A/2 at ±f)"
            + (f", cell {float(getattr(res, 'value', res)):.3g} Hz" if res is not None else "") + "; a different estimator from the filtered-signal spectrum, so amplitudes are not comparable")
    return fig, [note]


def spectrum(ws, pd):
    ic = ws.state.if_chain
    psd = "PSD" in (pd.panels[0].ylabel or "")
    fig = go.Figure()
    ymax = 0.0
    for s in pd.series:
        if s.panel != 0:
            continue
        x, y = np.asarray(s.x, dtype=float), np.abs(np.asarray(s.y))
        ymax = max(ymax, float(np.nanmax(y)) if y.size else 0.0)
        inp = s.name == "input"
        show = ws.show_io == "Input and output" or (inp and ws.show_io == "Input only") or (not inp and ws.show_io == "Output only")
        fig.add_trace(_sc(x, y, mode="lines+markers", name="IF input" if inp else "filter output" if s.name == "output" else s.name,
                          line=dict(color=IN_C if inp else OUT_C, width=1.2 if inp else 2.0), marker=dict(size=4), visible=True if show else "legendonly",
                          hovertemplate="f = %{x:.4g} Hz<br>%{y:.4g}" + (" V²/Hz" if psd else " V") + "<extra></extra>"))
    ymax = ymax or 1.0
    for v in pd.vlines:
        if v.name.startswith("theory beat"):
            _vline(fig, v.x, 0, ymax, v.name.replace("theory beat ", "beat ") + f" (theory) {v.x:.0f} Hz" if ws.state.mixer.architecture == "iq" else
                   v.name.replace("theory beat ", "beat ") + f" (theory) {abs(v.x):.0f} Hz", THEORY_C, "dash", 1.1, group="beats")
        elif v.role == "estimate":
            _vline(fig, v.x, 0, ymax, f"estimated beat {v.x:+.0f} Hz" if ws.state.mixer.architecture == "iq" else f"estimated beat {abs(v.x):.0f} Hz", EST_C, "solid", 1.6)
    _vline(fig, ic.lpf_fc_hz, 0, ymax, f"cutoff f_c = {_fmt(ic.lpf_fc_hz)}", MODEL_C, "dot", 1.8)
    _layout(fig, "Frequency f (Hz)", "Power spectral density (V²/Hz)" if psd else "Amplitude spectrum (V)")
    return fig, []


def _beat_lim(ws, pd):
    """Initial |f| range of the beat / spectrogram axes: the theoretical beats, every finite estimate and at least 6 STFT frequency cells. An axis range only:
    no sample is removed (zoom out / double-click shows everything, e.g. the sweep-restart transients of the theory lines)."""
    est = [abs(float(v)) for s in pd.series if not s.name.startswith("theory beat") for v in np.real(np.asarray(s.y)) if np.isfinite(v)]
    res = pd.derived.get("stft_resolution_hz")
    res = float(res.value) if res is not None and res.value is not None else 0.0
    return max(1.8 * max([abs(b) for _i, b in ws._if_beats()] + [0.0]), 1.2 * max(est + [0.0]), 6.0 * res, 1.0)


def beat(ws, pd):
    lim, iq = _beat_lim(ws, pd), ws.state.mixer.architecture == "iq"
    fig, k, dt = go.Figure(), 0, None
    for s in pd.series:
        x, y = np.asarray(s.x, dtype=float), np.real(np.asarray(s.y))
        if s.name.startswith("theory beat"):
            fig.add_trace(_sc(x, y, mode="lines", name="theory " + s.name[len("theory beat "):], line=dict(color=PAL[k % len(PAL)], dash="dash", width=1.6),
                              hovertemplate="t = %{x:.4g} s<br>theory %{y:.1f} Hz<extra></extra>"))
            k += 1
            dt = float(np.median(np.diff(x))) if dt is None and x.size > 1 else dt
        elif s.style == "markers":
            fig.add_trace(_sc(x, y, mode="markers", name="estimate (strongest line per segment)", marker=dict(color=OUT_C, size=4, opacity=0.55),
                              hovertemplate="t = %{x:.4g} s<br>estimate %{y:.1f} Hz<extra></extra>"))
        else:
            fig.add_trace(_sc(x, y, mode="lines", name="single-tone fit (estimate)", line=dict(color=EST_C, width=1.8),
                              hovertemplate="t = %{x:.4g} s<br>%{y:.1f} Hz<extra></extra>"))
    fig.data = tuple(sorted(fig.data, key=lambda t: 0 if t.mode == "markers" else 1))      # estimate dots under the theory and fit lines (draw order only)
    _layout(fig, "Time t (s)", "Beat frequency (Hz)" if iq else "Beat frequency |f_b| (Hz)")
    fig.update_yaxes(range=[-lim if iq else 0.0, lim])
    notes = []
    if len(ws.state.targets.enabled) > 1:
        notes.append(("warn", "Several targets: only the strongest line per segment is estimated; the other targets have no estimate here."))
    notes.append(("tech", ws._stft_caption(pd, dt or 1.0 / 8000.0) + " · the axis opens on the beat range; zoom out to see the sweep-restart transients of the theory lines"))
    return fig, notes


def spectrogram(ws, pd):
    im = pd.images[0]
    z = np.abs(np.asarray(im.z, dtype=complex))
    zmax = float(np.nanmax(z)) if np.isfinite(z).any() else 1.0
    zdb = 20.0 * np.log10(np.maximum(z, zmax * 1e-12) / zmax)          # dB re the largest cell (accepted display normalization), 60 dB shown
    fig = go.Figure(go.Heatmap(x=np.asarray(im.x, dtype=float), y=np.asarray(im.y, dtype=float), z=zdb, zmin=-60.0, zmax=0.0, colorscale="Viridis",
                               colorbar=dict(title=dict(text="STFT amplitude<br>(dB re max)", side="right"), thickness=12),
                               hovertemplate="t = %{x:.4g} s<br>f = %{y:.4g} Hz<br>%{z:.1f} dB<extra></extra>", name="STFT"))
    dt = None
    for s in pd.series:
        x, y = np.asarray(s.x, dtype=float), np.real(np.asarray(s.y))
        if s.name.startswith("theory beat"):
            fig.add_trace(_sc(x, y, mode="lines", name="theoretical beat (dashed)", line=dict(color="white", dash="dash", width=1),
                                     legendgroup="th", showlegend=dt is None, hovertemplate="theory %{y:.1f} Hz<extra></extra>"))
            dt = float(np.median(np.diff(x))) if x.size > 1 else dt
        elif s.style == "markers":
            fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="estimate (strongest line per segment)", marker=dict(color="#ffb000", size=5, line=dict(color="black", width=0.5)),
                                     hovertemplate="t = %{x:.4g} s<br>ridge %{y:.1f} Hz<extra></extra>"))
    nyq = float(np.nanmax(np.abs(np.asarray(im.y, dtype=float))))
    lim = min(nyq, _beat_lim(ws, pd))
    _layout(fig, "Time t (s)", "Frequency f (Hz)")
    fig.update_yaxes(range=[-lim if ws.state.mixer.architecture == "iq" else 0.0, lim])
    fig.update_xaxes(range=[float(im.x[0]), float(im.x[-1])], showspikes=False)
    cap = ws._stft_caption(pd, dt or 1.0 / 8000.0) + f" · frequency axis initially shown to {lim:.0f} Hz of {nyq:.0f} Hz (zoom out with the axis reset)"
    return fig, [("tech", cap)]


def iq(ws, pd, window):
    fig = go.Figure()
    for s in pd.series:
        before = s.name.startswith("before")
        z, tt = np.asarray(s.y), np.asarray(s.x, dtype=float)
        ok = np.isfinite(z) & (np.ones(tt.shape, bool) if window is None else (tt >= window[0]) & (tt <= window[1]))
        fig.add_trace(_sc(z.real[ok], z.imag[ok], mode="lines", name="before the filter (I + jQ)" if before else "after the filter (I + jQ)",
                          line=dict(color=IN_C if before else OUT_C, width=1.1 if before else 1.8), hovertemplate="I = %{x:.4g} V<br>Q = %{y:.4g} V<extra></extra>"))
    _layout(fig, "I (V)", "Q (V)", height=420)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)                     # EQUAL physical scales: a circle stays a circle
    return fig, [("tech", "Equal axis scales (an imbalance would show as an ellipse) · counter-clockwise = positive beat")]
