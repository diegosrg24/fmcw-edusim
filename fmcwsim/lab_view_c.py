"""A1c_view - the VIEW LAYER of scopes 7-9 (IF filters, ADC, digital processing) of the nine-scope FMCW laboratory (fmcwsim/lab_view_c.py). SYNTHETIC.

Notes: build_lab/A1c_view/IMPLEMENTATION_NOTES.md. NO scientific computation lives here. A `ScopePanel` is a widget panel built on the shared `lab_core.LabStore` (through a
`lab_ui.LabController`) and a `lab_chain.ChainRunner`: callbacks only (1) read widget values into the shared LabState (controls bound to the LabState fields by
`lab_compute_c.controls`) or into the `ViewHolder` (the display-only options of `lab_compute_c.ViewOptions`), (2) call the compute layer (`lab_chain.ChainRunner.run`,
`lab_compute_c.plot_data / derived_quantities`, `lab_text_c.evaluate_conditions / equation_values`), (3) render (matplotlib Agg -> PNG -> ipywidgets.Image, through
`lab_ui.FigureView`'s zoom / pan / cursor / visibility machinery, subclassed as `PlotView` so that markers, spans, second axes and colour maps can be drawn).

PURE helpers (no widget, tested without a kernel): `format_value`, `derived_rows`, `derived_table_html`, `scope_extras`, `conditions_table_html`, `plot_labels`, `plot_extent`,
`image_display`, `build_plot_figure` / `render_plot_png`, `plot_readout_rows`, `image_readout_text`, `markers_text`, `status_message_html`.
WIDGETS: `ViewHolder`, `ViewControlRow`, `PlotView`, `PlotSlot`, `ScopePanel` (`ScopePanel7/8/9`), `ScopeLab` / `build_scope_lab` (a standalone laboratory of one scope for tests and demos).
C2c (campaign C; build_lab/C2c/IMPLEMENTATION_NOTES.md): scope 7 shows the C1 topology control `if_chain.post_sections`; scope 8 adds `SliderTwin` sliders (sampling rate, bits, reference: the SAME
fields as their numeric entries), one-click synthetic ADC examples and the I / Q channel option (`s8_channel`); scope 9 adds the acquisition editors (they WRITE record.fs_hz / record.n_samples)
and the five-group acquisition / resolution table.

SIGNED CONVENTIONS (project): R(t) radar-target range, v = dR/dt > 0 RECEDING; f_D = -2 v / lambda; f_b = -S tau + f_D; I/Q line at +f_b; echo phase = -4 pi R / lambda; the oscillation
frequency f_m is MECHANICAL, not Doppler. ESTIMATOR RULE: every estimate shown here comes from the digitalized record (compute layer); the simulated truth / theory is drawn AFTER and
next to it (roles 'truth' / 'theory', never an estimator input). Everything is SYNTHETIC; real Colab and ipywidgets 7.7.1 are NOT TESTED here (PENDING).
"""
from __future__ import annotations

import dataclasses
import html
import io
import math
import re
import textwrap
import warnings
from types import MappingProxyType

import numpy as np

from . import lab_chain as C
from . import lab_compute_c as K
from . import lab_core as L
from . import lab_text_c as T
from . import lab_ui as U
from .lab_core import LabRefusal, LabState

W = U.W
LABEL = "SYNTHETIC"
VIEW_VERSION = "lab-view-c/1"
SCOPES = K.SCOPES
SCOPE_BLOCK = K.SCOPE_BLOCK
IMAGE_MODES = ("dB", "linear", "real", "imag", "phase")
_IMAGE_MODE_TEXT = MappingProxyType({"dB": "dB relative to the maximum", "linear": "linear magnitude", "real": "real part", "imag": "imaginary part", "phase": "phase (rad)"})
HIDE_OVERLAYS = ("REFUSED", "NOT EVALUATED", "ERROR", "NOT COMPUTED")          # a block in one of these states has NO result: the figures are replaced by the reason
KEEP_OVERLAYS = ("STALE", "RUNNING")                                          # the previous figure stays, flagged
VALIDITY_NOTE = ("SYNTHETIC. This module draws and routes; every number comes from the compute layer (fmcwsim). The display arithmetic is limited to axis scaling, dB of a map "
                 "for display, block-maximum decimation of a map larger than the screen and nearest-sample readouts of the full-resolution data. Real Colab and the Colab-provided "
                 "ipywidgets 7.7.1 are NOT TESTED here (PENDING).")

TAB_TITLES = MappingProxyType({
    "s7_response": "Response", "s7_waveform": "Waveform", "s7_spectrum": "Spectrum", "s7_beat": "Beat frequency", "s7_spectrogram": "Spectrogram", "s7_iq": "I/Q plane",
    "s7_phase_delay": "Phase / delay", "s7_impulse_step": "Impulse / step",
    "s8_sampling": "Sampling", "s8_quantized": "Quantized", "s8_spectra": "Spectra", "s8_error": "Error", "s8_transfer": "Transfer curve",
    "s9_matrix": "Matrix", "s9_range_profile": "Range profile", "s9_doppler": "Doppler", "s9_rd_map": "Range-Doppler", "s9_range_time": "Range-time", "s9_position": "Position",
    "s9_displacement": "Displacement", "s9_spectrogram": "Spectrogram", "s9_motion_spectrum": "Motion spectrum", "s9_cfar": "CA-CFAR"})

INITIAL_S9_PLOTS = MappingProxyType({"cw": ("s9_displacement", "s9_doppler")})        # the tab scope 9 opens on, by waveform kind (default: the range profile); the first AVAILABLE one is selected

CONTROL_GROUPS = MappingProxyType({
    "S7": (("IF filter chain", ("if_chain.enabled", "if_chain.lpf_family", "if_chain.lpf_order", "if_chain.lpf_fc_hz", "if_chain.lpf_ripple_db", "if_chain.gain_v", "if_chain.post_sections")),
           ("AC coupling (high-pass section)", ("if_chain.hpf_enabled", "if_chain.hpf_family", "if_chain.hpf_order", "if_chain.hpf_fc_hz")),
           ("Initial state, noise and policies", ("if_chain.initial_state", "if_chain.period_s", "if_chain.noise", "if_chain.e_n_v_per_sqrt_hz", "if_chain.oscillating_swept",
                                                   "if_chain.settling_policy", "if_chain.settling_ratio", "if_chain.output_tolerance_v", "if_chain.input_error_bound_v")),
           ("Shared time base", ("record.fs_hz", "record.oversample"))),
    "S8": (("Converter", ("adc.enabled", "adc.n_bits", "adc.v_ref_v", "adc.input_range", "adc.clock")),
           ("Supported nonidealities", ("adc.analog_noise_sigma_v", "adc.jitter_sigma_s", "adc.aperture_t_a_s", "adc.gain_error", "adc.offset_v", "adc.dither_amplitude_lsb",
                                         "adc.dither_subtractive", "adc.impairment_seed")),
           ("Sampling and record", ("record.fs_hz", "record.n_samples", "record.oversample", "record.t0_s"))),
    "S9": (("Route and estimator", ("dsp.route", "dsp.window", "dsp.n_fft", "dsp.dc", "dsp.taper_correction", "dsp.beat_sign", "dsp.declared_range_m", "dsp.iq_imbalance_correction")),
           ("Record, kept window and observation", ("record.fs_hz", "record.n_samples", "dsp.keep_start_s", "dsp.keep_stop_s", "dsp.record_start_s", "dsp.record_stop_s")),
           ("Oscillation fit and spectrogram", ("dsp.f_bracket_lo_hz", "dsp.f_bracket_hi_hz", "dsp.stft_segment_length", "dsp.stft_hop")),
           ("SFCW plan", ("dsp.sfcw_settle_s", "dsp.sfcw_max_range_m"))),
})
ESSENTIAL_CONTROLS = MappingProxyType({                    # the controls a scope shows OPEN (at most lab_ui.ESSENTIAL_MAX, tested); every other control is under the collapsed 'Advanced parameters'
    "S7": ("if_chain.enabled", "if_chain.lpf_family", "if_chain.lpf_order", "if_chain.lpf_fc_hz", "if_chain.hpf_enabled", "if_chain.hpf_fc_hz", "if_chain.output_tolerance_v", "record.fs_hz"),
    "S8": ("adc.enabled", "adc.n_bits", "adc.v_ref_v", "adc.input_range", "record.fs_hz", "record.n_samples", "adc.analog_noise_sigma_v", "adc.jitter_sigma_s"),
    "S9": ("dsp.route", "dsp.window", "dsp.n_fft", "dsp.dc", "dsp.declared_range_m", "dsp.taper_correction", "record.fs_hz", "record.n_samples")})
CONTROL_LOOK = MappingProxyType({                          # readable label / display unit of fields whose automatic label or prefix is awkward (the state value is always SI: value = widget * scale)
    "if_chain.e_n_v_per_sqrt_hz": dict(label="amp. noise e_n [nV/sqrt(Hz)]", display_unit="nV/sqrt(Hz)", scale=1e-9, label_px=210,
                                       tooltip="One-sided input-referred white noise density of the amplifier (an EXAMPLE value). It sets the amplifier-noise BUDGET row of the scope (rms at the chain output, "
                                               "if_noise.output_variance); the noisy view filters the E4 mixer noise realization only and does not contain it."),
    "if_chain.input_error_bound_v": dict(label="input error bound [mV]", display_unit="mV", scale=1e-3, label_px=210),
    "if_chain.output_tolerance_v": dict(label="output tolerance [V]", display_unit="V", scale=1.0),
    "if_chain.gain_v": dict(label="voltage gain [V/V]"),
    "adc.n_bits": dict(label="resolution [bits]"),
    "if_chain.post_sections": dict(label="post low-pass sections", label_px=190,
                                   tooltip="C1 topology: N further low-pass sections IDENTICAL to the LPF after it (0 = mixer -> [HPF] -> amplifier -> LPF). Each one is the same if_filter.design in series "
                                           "(if_cascade.IFChain.post): the response, the propagation and the output bound include every section. Non-identical sections and an HPF-only chain are NOT exposed."),
    "adc.v_ref_v": dict(label="V_ref [V]", display_unit="V", scale=1.0),
    "adc.analog_noise_sigma_v": dict(label="analog noise rms [mV]", display_unit="mV", scale=1e-3, label_px=190),
    "adc.offset_v": dict(label="input offset [V]", display_unit="V", scale=1.0),
    "adc.jitter_sigma_s": dict(label="sampling jitter rms [µs]", display_unit="µs", scale=1e-6, label_px=190),
    "adc.aperture_t_a_s": dict(label="aperture time [µs]", display_unit="µs", scale=1e-6),
    "adc.gain_error": dict(label="gain error (relative)"),
    "adc.dither_amplitude_lsb": dict(label="dither amplitude [LSB]", label_px=190),
    "dsp.keep_start_s": dict(label="kept window start [ms]", display_unit="ms", scale=1e-3, label_px=190),         # a fixed unit: the prefix of an unset (None) optional field would be absurd
    "dsp.keep_stop_s": dict(label="kept window stop [ms]", display_unit="ms", scale=1e-3, label_px=190),
    "dsp.record_start_s": dict(label="record start [ms]", display_unit="ms", scale=1e-3),
    "dsp.record_stop_s": dict(label="record stop [ms]", display_unit="ms", scale=1e-3),
    "dsp.sfcw_settle_s": dict(label="SFCW settle time [ms]", display_unit="ms", scale=1e-3, label_px=190),
})
SLIDER_CONTROLS = MappingProxyType({"if_chain.lpf_fc_hz": "logslider", "if_chain.hpf_fc_hz": "logslider"})
VIEW_START = MappingProxyType({                           # the number an OPTIONAL view option shows when its 'auto (None)' box is unchecked (EMPIRICAL starting points of the view, no scientific meaning)
    "s7_spectrum_n_fft": 4096, "s7_stft_segment": 256, "s7_stft_hop": 128, "s7_stft_n_fft": 512, "s7_response_f_min_hz": 1.0, "s7_response_f_max_hz": 1000.0, "s7_time_end_s": 0.01,
    "s8_spectrum_n_fft": 4096, "s8_amplitude_v": 0.25, "s9_chirp_index": 0, "s9_range_bin": 0, "s9_range_m": 1.0, "s9_doppler_n_fft": 256, "s9_cfar_sum_rtol": 0.1, "s9_cfar_doppler_index": 0})
FLOAT_VIEW_OPTIONS = frozenset({"s9_cfar_sum_rtol"})        # the compute layer types this optional float as an integer control: corrected here (reported as an open issue)

KEY_DERIVED = MappingProxyType({
    "S7": ("chain_description", "topology", "gain_db", "lpf_fc_hz", "noise_bandwidth_lpf_hz", "settling_1pct_lpf_s", "overshoot_lpf", "nyquist_hz", "fb_theory_nominal_hz", "chain_mag_db_at_fb",
           "chain_group_delay_at_fb_s", "alias_of_fb_hz", "beat_estimate_hz", "beat_resolution_hz", "beat_difference_bins", "beat_difference_settled_bins", "amplifier_noise_density_v_per_sqrt_hz",
           "analog_if_role", "digital_filtering_role"),
    "S8": ("sampling_rate_hz", "sample_period_s", "nyquist_hz", "sample_count", "n_bits", "v_ref_v", "input_range", "full_scale_v", "lsb_v", "code_count", "no_overload_range_v",
           "i_range_utilization", "i_saturation_headroom_db", "i_no_overload", "q_range_utilization", "q_saturation_headroom_db", "quantization_noise_rms_v", "sqnr_full_scale_db",
           "i_error_rms_v", "i_total_deviation_rms_v", "i_sqnr_measured_db", "i_sqnr_conditional_db", "i_enob_conditional", "q_sqnr_conditional_db", "q_enob_conditional"),
    "S9": ("range_resolution_m", "range_bin_spacing_m", "range_max_m", "doppler_resolution_hz", "velocity_resolution_mps", "doppler_unambiguous_hz", "velocity_unambiguous_mps", "n_chirps",
           "samples_per_chirp", "observation_time_s", "zero_padding_factor", "window_enbw_bins", "oscillation_frequency_hz", "simulated_oscillation_frequency_hz",
           "oscillation_frequency_error_hz", "displacement_amplitude_m", "simulated_oscillation_amplitude_m", "displacement_amplitude_error_m", "periods_observed"),
})
KIND_LABEL = MappingProxyType({"ground_truth": "SIMULATED TRUTH", "estimate": "estimate", "model_prediction": "model", "deterministic_value": "exact / derived", "parameter": "parameter",
                               "indicator": "indicator", "bound": "bound", "realization": "realization", "representation": "representation", "coordinate": "axis"})
_PLOT_STATUS_STYLE = MappingProxyType({"EVALUATED": "SUPPORTED", "NOT_REQUESTED": "INFO", "NOT_APPLICABLE": "INFO", "NOT_EVALUATED": "NOT_EVALUATED", "REFUSED": "REFUSED",
                                       "NEEDS_RUN": "STALE", "STALE": "STALE"})
_DERIVED_STATUS_STYLE = MappingProxyType({"EVALUATED": "INFO", "MODEL": "MODEL", "DERIVED_CONDITIONAL": "DERIVED_CONDITIONAL", "NOT_EVALUATED": "NOT_EVALUATED", "REFUSED": "REFUSED"})
_COND_COLOUR = MappingProxyType({"SATISFIED": "#1b7f3b", "VIOLATED": "#b3261e", "NOT_APPLICABLE": "#6b6b6b", "NOT_EVALUATED": "#8a5a00"})


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _chip(label: str, style: str = "INFO", text: str = "", title: str = "") -> str:
    """A status chip with an explicit label (the label may differ from the style key, e.g. 'NEEDS RUN' in the 'STALE' colours)."""
    bg, fg = U.STATUS_STYLE.get(style, U.STATUS_STYLE["INFO"])
    body = _esc(label) + (f": {_esc(text)}" if text else "")
    return (f'<span class="lab-chip lab-chip-{_esc(style)}" title="{_esc(title)}" style="background:{bg};color:{fg};border-radius:4px;padding:1px 6px;font-size:90%;'
            f'font-family:sans-serif;white-space:normal">{body}</span>')


# ====================================================================================================== value formatting and tables (display only)
def format_value(value, unit: str = "") -> str:
    """The text of a derived value: engineering prefixes for reals, plain integers, tuples element by element, strings as they are. Display arithmetic only."""
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value)}" + (f" {unit}" if unit not in ("", "1") else "")
    if isinstance(value, (float, np.floating)):
        return U.eng_format(float(value), unit)
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(format_value(v, unit) for v in value) + ")"
    return str(value)


def _status_cell(status: str) -> str:
    """EVALUATED is the ordinary state: muted plain text; every other status (MODEL, DERIVED_CONDITIONAL, NOT_EVALUATED, REFUSED) is a coloured chip."""
    if status == "EVALUATED":
        return '<span style="color:#666;font-size:85%">EVALUATED</span>'
    return _chip(status, _DERIVED_STATUS_STYLE.get(status, "INFO"))


def out_of_domain_chip(plot) -> str:
    """H1 (G-01 display part): ' ' + a NOT_EVALUATED-style chip 'OUT OF DOMAIN (near field)' next to the EVALUATED chip of a scope-8 / 9 plot whose block carries the engine's
    out-of-domain flag (lab_compute_c.OUT_OF_DOMAIN_KEY in the plot's derived quantities); '' otherwise. The figure stays: the values are the engine's, flagged, never hidden."""
    d = getattr(plot, "derived", None) or {}
    q = d.get(K.OUT_OF_DOMAIN_KEY) if hasattr(d, "get") else None
    if q is None:
        return ""
    return " " + _chip("OUT OF DOMAIN (near field)", "NOT_EVALUATED", f"{q.value} flagged instants",
                       title=f"{q.value} dense analog instants outside the far-field domain of the declared apertures reach this result unmasked: computed from an out-of-domain model, "
                             "study only (see the WARNING under the figure)")


def derived_rows(derived, names=None) -> tuple:
    """The rows of a derived-quantity table: dicts (name, value, unit, status, kind, note, text); `names` selects and orders (absent names are skipped)."""
    out = []
    keys = [n for n in names if n in derived] if names is not None else list(derived)
    for k in keys:
        d = derived[k]
        out.append({"name": d.name, "value": d.value, "unit": d.unit, "status": d.status, "kind": d.kind, "note": d.note, "text": format_value(d.value, d.unit)})
    return tuple(out)


def derived_table_html(rows, *, caption: str = "", stale: bool = False, compact: bool = False) -> str:
    """The HTML table of `derived_rows`: quantity, value (engineering units), status chip, kind (the simulated truth is labelled as such), note. `stale`: a banner says the values belong
    to an obsolete configuration (never shown as current)."""
    banner = (_chip("STALE", "STALE", "these values belong to the PREVIOUS configuration and are not current") + "<br>") if stale else ""
    cap = f"<div><b>{_esc(caption)}</b></div>" if caption else ""
    if not rows:
        return f'<div class="lab-derived">{cap}{banner}<i>no quantity to show</i></div>'
    style_tr = "opacity:0.55;" if stale else ""
    head = "<tr><th align=left>quantity</th><th align=left>value</th><th align=left>status</th><th align=left>kind</th>" + ("" if compact else "<th align=left>note</th>") + "</tr>"
    body = []
    for r in rows:
        kind = KIND_LABEL.get(r["kind"], r["kind"])
        kcell = f'<b style="color:#8a2a00">{_esc(kind)}</b>' if r["kind"] == "ground_truth" else _esc(kind)
        note = "" if compact else f'<td style="font-size:85%;color:#444">{_esc(r["note"])}</td>'
        body.append(f'<tr data-name="{_esc(r["name"])}" data-status="{_esc(r["status"])}" style="{style_tr}"><td style="padding:0 8px">{_esc(r["name"])}</td>'
                    f'<td style="padding:0 8px"><b>{_esc(r["text"])}</b></td><td style="padding:0 8px">{_status_cell(r["status"])}</td>'
                    f'<td style="padding:0 8px;font-size:90%">{kcell}</td>{note}</tr>')
    return f'<div class="lab-derived">{cap}{banner}<table style="border-collapse:collapse;font-size:90%">{head}{"".join(body)}</table></div>'


def conditions_table_html(results) -> str:
    """The evaluated validity predicates: id, name, status (colour), severity, basis, value / limit with units, the sentence for the learner."""
    rows = []
    for r in results:
        val = ""
        if r.value is not None:
            val = format_value(r.value, r.unit if r.unit != "1" else "") + (f" (limit {format_value(r.limit, r.unit if r.unit != '1' else '')})" if r.limit is not None else "")
        rows.append(f'<tr data-cid="{_esc(r.cid)}" data-status="{_esc(r.status)}"><td style="padding:0 6px">{_esc(r.cid)}</td><td style="padding:0 6px">{_esc(r.name)}</td>'
                    f'<td style="padding:0 6px;color:{_COND_COLOUR[r.status]}"><b>{_esc(r.status)}</b></td><td style="padding:0 6px">{_esc(r.severity)} / {_esc(r.basis)}</td>'
                    f'<td style="padding:0 6px">{_esc(val)}</td><td style="padding:0 6px;font-size:90%">{_esc(r.message)}</td></tr>')
    return ('<table class="lab-conditions" style="border-collapse:collapse;font-size:90%"><tr><th align=left>id</th><th align=left>condition</th><th align=left>status</th>'
            '<th align=left>severity / basis</th><th align=left>value</th><th align=left>meaning for this configuration</th></tr>' + "".join(rows) + "</table>")


def validity_summary(results) -> tuple:
    """(status, text): 'REFUSED' chip style when a HARD condition is VIOLATED, 'DERIVED_CONDITIONAL' for an advisory violation, 'SUPPORTED' otherwise; the text lists the ids."""
    hard = [r.cid for r in results if r.status == "VIOLATED" and r.severity == "hard"]
    adv = [r.cid for r in results if r.status == "VIOLATED" and r.severity != "hard"]
    if hard:
        return "REFUSED", "hard validity condition(s) VIOLATED: " + ", ".join(hard) + (f"; advisory: {', '.join(adv)}" if adv else "")
    if adv:
        return "DERIVED_CONDITIONAL", "advisory validity condition(s) violated: " + ", ".join(adv)
    n_ne = sum(1 for r in results if r.status == "NOT_EVALUATED")
    return "SUPPORTED", "no validity condition violated" + (f" ({n_ne} not evaluated: see the table)" if n_ne else "")


def scope_extras(scope: str, state: LabState, results, options, plots=None, derived=None) -> dict:
    """The `extras` that `lab_text_c.evaluate_conditions` needs and the LabState does not hold: the view options (STFT segment, CFAR parameters, sine amplitude) and the extremes of
    the analog samples of B8 (from the compute layer's derived quantities of B8; display arithmetic: the sine amplitude default is half the peak-to-peak, its offset the mid value).
    A value that cannot be obtained is simply absent (the predicate is then NOT_EVALUATED with the reason, never guessed)."""
    sc = K.BLOCK_SCOPE.get(scope, scope)
    ex = {}
    o = options if isinstance(options, K.ViewOptions) else K.ViewOptions.from_mapping(options)
    if sc == "S7":
        if o.s7_stft_segment is not None:
            ex["segment_length"] = int(o.s7_stft_segment)
        elif results is not None:
            pd = (plots or {}).get("s7_spectrogram") or K.plot_data("s7_spectrogram", state, results, o)
            seg_s = pd.derived["stft_segment_s"].value if (pd.evaluated and "stft_segment_s" in pd.derived) else None
            if seg_s is not None:
                ex["segment_length"] = int(round(float(seg_s) * float(state.record.fs_hz)))
    elif sc == "S8":
        b8 = K._block(results, "B8") if results is not None else None
        if b8 is not None and b8.status == "EVALUATED" and b8.state_hash == L.block_hash(state, "B8"):
            dq = derived if derived is not None else K.derived_quantities("S8", state, results, o)
            # the extremes of the QUANTIZER INPUT (after gain error / DC offset): the converter clips what it receives, not the sample before the offset (fix pass, sci-A1c-F1)
            lo = [float(d.value) for k, d in dq.items() if k.endswith("quantizer_input_min_v") and isinstance(d.value, (int, float))]
            hi = [float(d.value) for k, d in dq.items() if k.endswith("quantizer_input_max_v") and isinstance(d.value, (int, float))]
            if lo and hi:
                v_lo, v_hi = min(lo), max(hi)
                ex["range_v"] = (v_lo, v_hi)
                ex["amplitude_v"] = float(o.s8_amplitude_v) if o.s8_amplitude_v is not None else 0.5 * (v_hi - v_lo)
                ex["offset_v"] = 0.5 * (v_hi + v_lo)
    else:
        ex["n_train"], ex["n_guard"], ex["pfa"] = o.s9_cfar_n_train, o.s9_cfar_n_guard, float(o.s9_cfar_pfa)
    return ex


def plot_labels(plot) -> tuple:
    """The names of everything a plot draws (series, images, markers, vertical / horizontal lines, spans), in drawing order, without duplicates: the visibility checkboxes."""
    out = []
    for coll in (plot.series, plot.images, plot.markers, plot.vlines, plot.hlines, plot.regions):
        for item in coll:
            if item.name not in out:
                out.append(item.name)
    return tuple(out)


def plot_extent(plot) -> tuple:
    """(lo, hi) of the shared x axis of a plot in SI units: the union of the series and the image columns (positive values only on a logarithmic axis)."""
    los, his = [], []
    for coll in (plot.series, plot.images):
        for item in coll:
            x = np.asarray(item.x, dtype=float)
            if plot.x_log:
                x = x[x > 0]
            if x.size:
                los.append(float(np.min(x)))
                his.append(float(np.max(x)))
    if not los:
        raise LabRefusal("plot", f"{plot.plot_id} has no drawable x extent")
    lo, hi = min(los), max(his)
    if not hi > lo:
        hi = lo + (abs(lo) * 1e-3 if lo else 1.0)
    return lo, hi


INITIAL_WINDOW_SAMPLES = MappingProxyType({"s7_waveform": 240, "s7_iq": 240})      # dense time-domain views open on the first samples (display only; zoom out / reset shows everything)


def initial_window(plot):
    """The suggested initial x window of a plot: the compute layer's `x_range_hint`, else the first N samples of the first series for the dense views of INITIAL_WINDOW_SAMPLES."""
    if plot.x_range_hint is not None:
        return tuple(plot.x_range_hint)
    n = INITIAL_WINDOW_SAMPLES.get(plot.plot_id)
    if n is None:
        return None
    for s in plot.series:
        if s.x.size > 4 * n:
            return float(s.x[0]), float(s.x[n])
    return None


def status_message_html(plot, *, extra: str = "") -> str:
    """The message that replaces a figure when a plot is not EVALUATED: status chip, the reason, the ENGINE's named parameter and the reasons of the compute layer."""
    st = plot.status
    chip = _chip(st.replace("_", " "), _PLOT_STATUS_STYLE.get(st, "INFO"))
    par = f' <span style="font-size:90%">(parameter <code>{_esc(plot.parameter)}</code>)</span>' if plot.parameter else ""
    rs = "".join(f"<li>{_esc(r.status)}{(' (' + _esc(r.parameter) + ')') if r.parameter else ''}: {_esc(L.clean_message(r.text, r.parameter))}</li>" for r in plot.reasons[1:])
    return f'<div class="lab-plot-status">{chip}{par} {_esc(L.clean_message(plot.reason, plot.parameter))}{extra}' + (f"<ul>{rs}</ul>" if rs else "") + "</div>"


# ====================================================================================================== rendering (matplotlib Agg, no pyplot)
_ROLE_LS = MappingProxyType({"signal": "-", "estimate": "-", "model": "-", "theory": ":", "truth": "--", "reference": "-."})
_ROLE_TAG = MappingProxyType({"truth": " [simulated truth]", "theory": " [theory]"})
_MARKER = MappingProxyType({"estimate": "o", "signal": "o", "model": "D", "theory": "^", "truth": "*", "reference": "s"})
_ROLE_COLOR_ON_IMAGE = MappingProxyType({"estimate": "#ffffff", "signal": "#ffffff", "model": "#ffffff", "theory": "#ff4040", "truth": "#ff4040", "reference": "#dddddd"})
_UNIT_PAREN = re.compile(r"\s*\(\s*([^()]{1,14}?)\s*\)\s*$")


def _scale_for(unit: str, vals) -> tuple:
    """(factor, display unit): the engineering prefix for the largest |value| (display arithmetic); units that never take a prefix are returned unchanged."""
    if not unit or unit == "1" or unit.startswith("1/") or not U.unit_takes_prefix(unit):
        return 1.0, ("" if unit == "1" else unit)
    arr = np.asarray(vals, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    return U.scaled_unit(unit, float(np.max(np.abs(arr))) if arr.size else 1.0)


def _axis_label(base: str, unit_shown: str, unit_raw: str) -> str:
    """'name (unit)' of the compute layer -> 'name [display unit]' (the unit parenthesis is replaced only when it names the unit of the axis)."""
    b = base or ""
    m = _UNIT_PAREN.search(b)
    if m and m.group(1) in (unit_raw, unit_shown):
        b = b[:m.start()]
    b = b.strip()
    if unit_shown:
        return f"{b} [{unit_shown}]" if b else f"[{unit_shown}]"
    return b


def _panel_unit(plot, i: int) -> str:
    if i < len(plot.panels) and plot.panels[i].y_unit:
        return plot.panels[i].y_unit
    return next((s.y_unit for s in plot.series if s.panel == i), "")


def _uniform(a: np.ndarray) -> bool:
    if a.size < 3:
        return True
    d = np.diff(a)
    return bool(np.all(np.abs(d - d.mean()) <= 1e-6 * abs(d.mean()) + 1e-300))


def image_display(im, mode: str, dyn_db: float) -> tuple:
    """(values, vmin, vmax, cmap name, colour-bar text) of an Image2D for display: dB relative to the global maximum with a floor `dyn_db` below it, linear magnitude, real or
    imaginary part, phase; masked cells (no physical meaning) are NaN. Display arithmetic on the array of the compute layer (`Image2D.db`)."""
    if mode not in IMAGE_MODES:
        raise LabRefusal("image_mode", f"must be one of {IMAGE_MODES}, got {mode!r}")
    z = np.asarray(im.z)
    mag = np.abs(z)
    valid = mag if im.mask is None else np.where(im.mask, np.nan, mag)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = float(np.nanmax(valid)) if np.any(np.isfinite(valid)) else 1.0
    if not ref > 0.0:
        ref = 1.0
    if mode == "dB":
        vals, vmin, vmax, cmap = im.db(ref, floor_db=-float(dyn_db)), -float(dyn_db), 0.0, "viridis"
    elif mode == "linear":
        vals, vmin, vmax, cmap = mag, 0.0, ref, "viridis"
    elif mode in ("real", "imag"):
        vals = np.real(z) if mode == "real" else np.imag(z)
        m = float(np.nanmax(np.abs(vals[np.isfinite(vals)]))) if np.any(np.isfinite(vals)) else 1.0
        vmin, vmax, cmap = -(m if m > 0 else 1.0), (m if m > 0 else 1.0), "RdBu_r"
    else:
        vals, vmin, vmax, cmap = np.angle(z), -math.pi, math.pi, "twilight"
    vals = np.array(vals, dtype=float, copy=True)
    if im.mask is not None:
        vals[im.mask] = np.nan
    vals[~np.isfinite(vals)] = np.nan
    return vals, vmin, vmax, cmap, f"{im.z_label} - {_IMAGE_MODE_TEXT[mode]}" + (f" (floor -{float(dyn_db):g} dB)" if mode == "dB" else "")


def default_image_mode(im) -> str:
    return "real" if np.iscomplexobj(im.z) else "dB"


def _block_max(z: np.ndarray, max_rows: int, max_cols: int) -> tuple:
    """Reduce a 2-D array to at most (max_rows, max_cols) by the MAXIMUM of equal blocks (a narrow peak survives): display decimation only. Returns (array, row factor, column factor)."""
    r, c = z.shape
    fy, fx = max(1, math.ceil(r / max_rows)), max(1, math.ceil(c / max_cols))
    if fy == 1 and fx == 1:
        return z, 1, 1
    pr, pc = (-r) % fy, (-c) % fx
    zz = np.where(np.isnan(z), -np.inf, z)
    zz = np.pad(zz, ((0, pr), (0, pc)), constant_values=-np.inf)
    out = zz.reshape(zz.shape[0] // fy, fy, zz.shape[1] // fx, fx).max(axis=(1, 3))
    out[np.isneginf(out)] = np.nan
    return out, fy, fx


def _draw_image(ax, im, x0, x1, y0, y1, xf, yf, mode, dyn_db, px):
    x = np.asarray(im.x, dtype=float)
    y = np.asarray(im.y, dtype=float)
    vals, vmin, vmax, cmap, label = image_display(im, mode, dyn_db)
    if y.size > 1 and y[0] > y[-1]:                                    # rows are drawn with y increasing upwards
        y, vals = y[::-1], vals[::-1]
    jx = np.flatnonzero((x >= x0) & (x <= x1))
    iy = np.flatnonzero((y >= y0) & (y <= y1))
    if jx.size == 0 or iy.size == 0:
        return None, label
    sub = vals[np.ix_(iy, jx)]
    xs, ys = x[jx], y[iy]
    if _uniform(xs) and _uniform(ys):
        sub, fy, fx = _block_max(sub, max(40, int(px[1])), max(40, int(px[0])))
        dx = (x[-1] - x[0]) / (x.size - 1) if x.size > 1 else 1.0
        dy = (y[-1] - y[0]) / (y.size - 1) if y.size > 1 else 1.0
        ext = ((xs[0] - dx / 2) * xf, (xs[-1] + dx / 2) * xf, (ys[0] - dy / 2) * yf, (ys[-1] + dy / 2) * yf)
        arr = np.ma.masked_invalid(sub)
        cm = _cmap(cmap)
        h = ax.imshow(arr, origin="lower", aspect="auto", extent=ext, vmin=vmin, vmax=vmax, cmap=cm, interpolation="nearest")
    else:
        cm = _cmap(cmap)
        h = ax.pcolormesh(xs * xf, ys * yf, np.ma.masked_invalid(sub), vmin=vmin, vmax=vmax, cmap=cm, shading="nearest")
    return h, label


def _cmap(name: str):
    import matplotlib
    return matplotlib.colormaps[name].with_extremes(bad="#9a9a9a")


def build_plot_figure(plot, *, xlim=None, ylim=None, cursor=None, cursor_y=None, overlay=None, hidden=frozenset(), image_mode=None, image_index: int = 0, dyn_db: float = 60.0,
                      max_points: int = 6000, size_px=(900, 0), dpi: int = 100):
    """The matplotlib Figure (Agg canvas, no pyplot, constrained layout) of an EVALUATED `lab_compute_c.PlotData`: panels with a shared x axis; series by style (line / steps / stem /
    markers; the I/Q plane as Q versus I with EQUAL scales); roles are drawn differently (the simulated truth dashed, the theory dotted: both labelled, never an estimator input);
    markers, vertical / horizontal references, shaded spans, a second x axis (the speed under the Doppler axis), colour maps with a colour bar; `xlim` / `ylim` in SI; `cursor`
    (x) and `cursor_y` mark the nearest samples; `overlay` is the STALE / REFUSED ... watermark; `hidden` the names not drawn."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    if not plot.evaluated:
        raise LabRefusal("plot", f"{plot.plot_id} is {plot.status}: nothing to draw ({plot.reason})")
    plane = any(s.style == "plane" for s in plot.series)
    has_img = bool(plot.images) and not plane
    n = 1 if plane else max(1, len(plot.panels))
    w_px = int(size_px[0] or 900)
    h_px = int(size_px[1] or (540 if plane else 250 * n + (150 if has_img else 50)))
    fig = Figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, layout="constrained")
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("white")
    ext = plot_extent(plot)
    x0, x1 = (float(xlim[0]), float(xlim[1])) if xlim is not None else ext
    if not x1 > x0:
        raise LabRefusal("xlim", f"x0 < x1 required, got {xlim!r}")
    alpha = 0.35 if overlay else 1.0
    axes = [fig.subplots(1, 1)] if (n == 1) else list(np.atleast_1d(fig.subplots(n, 1, sharex=True)))
    if plane:
        _draw_plane(axes[0], plot, x0, x1, alpha, cursor, hidden, max_points)
    else:
        if plot.x_log:
            xf, xu = 1.0, ("" if plot.x_unit == "1" else plot.x_unit)
        else:
            xf, xu = _scale_for(plot.x_unit, [x0, x1])
        legend_items = [dict() for _ in range(n)]
        for pi, ax in enumerate(axes):
            _draw_panel(fig, ax, plot, pi, x0, x1, xf, ylim, cursor, cursor_y, alpha, hidden, image_mode, image_index, dyn_db, max_points, (w_px, h_px), legend_items[pi])
        if plot.x_log:
            for ax in axes:
                ax.set_xscale("log")
        axes[0].set_xlim(x0 * xf, x1 * xf)
        axes[-1].set_xlabel(_axis_label(plot.x_label or "x", xu, plot.x_unit))
        merged = {}
        for d in legend_items:
            for k, h in d.items():
                merged.setdefault(k, h)
        if merged:
            fig.legend(list(merged.values()), list(merged.keys()), loc="outside lower center", fontsize=7, framealpha=0.85, ncol=min(3, max(1, len(merged))))
    title = plot.title + (f"   [{overlay}]" if overlay else "")
    fig.suptitle(title, fontsize=10, color="#b3261e" if overlay else "black")
    if overlay:
        fig.text(0.5, 0.5, overlay, rotation=25, fontsize=44, color="#b3261e", alpha=0.22, ha="center", va="center", fontweight="bold")
        for ax in axes:
            for s in ax.spines.values():
                s.set_edgecolor("#b3261e")
    return fig


def _windowed(s, x0, x1, max_points):
    m = (s.x >= x0) & (s.x <= x1)
    xs, ys = s.x[m], s.y[m]
    if np.iscomplexobj(ys):
        ys = np.abs(ys)
    ys = np.asarray(ys, dtype=float)
    if s.style in ("line", "steps") and xs.size > max_points:
        xs, ys, _ = K.decimate_extrema(xs, ys, max_points)
    return xs, ys


def _draw_panel(fig, ax, plot, pi, x0, x1, xf, ylim, cursor, cursor_y, alpha, hidden, image_mode, image_index, dyn_db, max_points, px, legend):
    pn = plot.panels[pi] if pi < len(plot.panels) else K.Panel()
    unit = _panel_unit(plot, pi)
    ser = [s for s in plot.series if s.panel == pi and s.name not in hidden and s.x.size]
    mks = [m for m in plot.markers if min(m.panel, len(plot.panels) - 1) == pi and m.name not in hidden]
    hls = [h for h in plot.hlines if min(h.panel, len(plot.panels) - 1) == pi and h.name not in hidden]
    imgs = [im for im in plot.images if im.name not in hidden] if pi == 0 else []
    win = [(s,) + _windowed(s, x0, x1, max_points) for s in ser]
    # ---- the y scale of the panel (engineering prefix of the largest visible value)
    if imgs:
        im0 = imgs[min(max(int(image_index), 0), len(imgs) - 1)]
        y_lo, y_hi = (float(ylim[0]), float(ylim[1])) if ylim is not None else (float(np.min(im0.y)), float(np.max(im0.y)))
        if not y_hi > y_lo:
            y_hi = y_lo + 1.0
        yf, yu = _scale_for(im0.y_unit, [y_lo, y_hi])
    else:
        cat = [w[2][np.isfinite(w[2])] for w in win] + [m.y[(m.x >= x0) & (m.x <= x1)] for m in mks] + [np.array([h.y]) for h in hls]
        cat = np.concatenate([c for c in cat if c.size]) if any(c.size for c in cat) else np.array([])
        yf, yu = _scale_for(unit, cat)
    # ---- images first (the series are drawn on top)
    cbar_label, mappable = None, None
    if imgs:
        mappable, cbar_label = _draw_image(ax, im0, x0, x1, y_lo, y_hi, xf, yf, image_mode or default_image_mode(im0), dyn_db, (px[0] * 0.8, px[1] * 0.4))
        ax.set_ylim(y_lo * yf, y_hi * yf)
    on_img = bool(imgs)
    for s, xs, ys in win:
        col = _ROLE_COLOR_ON_IMAGE[s.role] if on_img else U.color_for(s.name)
        lab = s.name + _ROLE_TAG.get(s.role, "")
        ls = _ROLE_LS.get(s.role, "-")
        lw = 1.6 if s.role in ("truth", "theory") else 1.0
        if s.role == "theory" and xs.size > 2000:                          # a dense theory curve (a sawtooth with its retrace): a thin solid line reads better than dots
            ls, lw = "-", 0.7
        if s.style == "markers":
            h = ax.plot(xs * xf, ys * yf, linestyle="", marker=_MARKER.get(s.role, "o"), markersize=3.5, markeredgewidth=0.4, markeredgecolor="k" if not on_img else "#202020",
                        color=col, alpha=alpha, label=lab)[0]
        elif s.style == "steps":
            h = ax.plot(xs * xf, ys * yf, drawstyle="steps-post", linestyle=ls, linewidth=lw, color=col, alpha=alpha, label=lab)[0]
        elif s.style == "stem" and xs.size <= 600:
            ax.vlines(xs * xf, 0.0, ys * yf, color=col, alpha=alpha, linewidth=0.8)
            h = ax.plot(xs * xf, ys * yf, linestyle="", marker="o", markersize=3.0, color=col, alpha=alpha, label=lab)[0]
        else:
            h = ax.plot(xs * xf, ys * yf, linestyle=ls, linewidth=lw, color=col, alpha=alpha, label=lab)[0]
        legend[lab] = h
    for mi, m in enumerate(mks):
        sel = (m.x >= x0) & (m.x <= x1)
        if not np.any(sel):
            continue
        col = U.color_for(m.name)
        shape = _MARKER.get(m.role, "o") if m.role != "estimate" else ("o", "D", "s", "v", "P", "X")[mi % 6]
        if on_img:                                              # visible on the dark colour map AND in the legend: a filled marker with a black edge
            face, edge = ("#ffffff" if m.role in ("estimate", "signal", "model", "reference") else "#ff4040"), "#000000"
        else:
            face, edge = (col if m.role != "estimate" else "none"), col
        h = ax.plot(m.x[sel] * xf, m.y[sel] * yf, linestyle="", marker=shape, markersize=8 if m.role == "truth" else 6, markerfacecolor=face, markeredgecolor=edge, markeredgewidth=1.2,
                    alpha=alpha, label=m.name + _ROLE_TAG.get(m.role, ""))[0]
        legend[m.name + _ROLE_TAG.get(m.role, "")] = h
    for h in hls:
        col = "#d0d0d0" if on_img else "0.35"
        ln = ax.plot([x0 * xf, x1 * xf], [h.y * yf, h.y * yf], linestyle=_ROLE_LS.get(h.role, "-."), color=col, linewidth=1.0, alpha=alpha, label=h.name)[0]
        legend[h.name] = ln
    for v in plot.vlines:
        if v.name in hidden or (v.panel is not None and min(v.panel, len(plot.panels) - 1) != pi):
            continue
        if not (x0 <= v.x <= x1):
            continue
        ln = ax.axvline(v.x * xf, linestyle=_ROLE_LS.get(v.role, "-."), color="#ff4040" if (on_img and v.role in ("truth", "theory")) else ("#8a2a00" if v.role in ("truth", "theory") else "0.35"),
                        linewidth=1.3 if v.role in ("truth", "theory", "estimate") else 1.0, alpha=alpha, label=v.name + _ROLE_TAG.get(v.role, ""))
        legend.setdefault(v.name + _ROLE_TAG.get(v.role, ""), ln)
    seen_regions = set()
    for r in plot.regions:
        if r.name in hidden or (r.panel is not None and min(r.panel, len(plot.panels) - 1) != pi):
            continue
        if r.x1 < x0 or r.x0 > x1:
            continue
        sp = ax.axvspan(max(r.x0, x0) * xf, min(r.x1, x1) * xf, color="#7a7a7a" if r.kind == "indicator" else "#c08a00", alpha=0.14, linewidth=0, label=None if r.name in seen_regions else r.name)
        if r.name not in seen_regions:
            legend[r.name] = sp
            seen_regions.add(r.name)
    # ---- cursor
    if cursor is not None and x0 <= cursor <= x1:
        ax.axvline(cursor * xf, color="0.25" if not on_img else "#ffffff", linewidth=0.8, linestyle=":")
        for s, xs, ys in win:
            if s.style != "plane":
                j = s.nearest(cursor)
                v = s.y[j]
                v = abs(v) if np.iscomplexobj(s.y) else v
                if np.isfinite(v) and x0 <= s.x[j] <= x1:
                    ax.plot([s.x[j] * xf], [float(v) * yf], marker="o", markersize=5, color=U.color_for(s.name), markeredgecolor="k", alpha=alpha)
    if on_img and cursor_y is not None and y_lo <= cursor_y <= y_hi:
        ax.axhline(cursor_y * yf, color="#ffffff", linewidth=0.8, linestyle=":")
    # ---- axes
    if not on_img:
        if ylim is not None and pi == 0 and not imgs:
            ax.set_ylim(ylim[0] * yf, ylim[1] * yf)
        else:
            ax.margins(y=0.06)
        if pn.y_log:
            ax.set_yscale("log")
    ax.set_xlim(x0 * xf, x1 * xf)
    ax.set_ylabel(_axis_label(pn.ylabel or (im0.y_label if imgs and im0.y_label else ""), yu, unit if not imgs else im0.y_unit))
    if pn.title and len(plot.panels) > 1:
        ax.set_title(pn.title, fontsize=9, loc="left")
    ax.grid(True, alpha=0.3)
    if mappable is not None:
        cb = fig.colorbar(mappable, ax=ax, pad=0.01, fraction=0.045)
        cb.set_label(textwrap.fill(cbar_label, 44), fontsize=7)
        cb.ax.tick_params(labelsize=7)
    if pi == 0:
        _second_axis(ax, plot, win, x0, x1, xf)


def _second_axis(ax, plot, win, x0, x1, xf):
    """The second x axis of a series (the speed under the Doppler axis), when it is an exact linear map of x (display arithmetic on the arrays of the compute layer)."""
    for s, _, _ in win:
        if s.x2 is None or s.x.size < 2 or plot.x_log:
            continue
        a = (s.x2[-1] - s.x2[0]) / (s.x[-1] - s.x[0])
        b = s.x2[0] - a * s.x[0]
        if not np.allclose(s.x2, a * s.x + b, rtol=1e-6, atol=1e-9 * float(np.max(np.abs(s.x2)) or 1.0)):
            continue
        f2, u2 = _scale_for(s.x2_unit, s.x2)
        k, c = a * f2 / xf, b * f2
        if k == 0:
            continue
        sec = ax.secondary_xaxis("top", functions=(lambda v, k=k, c=c: k * v + c, lambda w, k=k, c=c: (w - c) / k))
        sec.set_xlabel(f"speed v = -lambda f_D / 2 [{u2}]" if s.x2_unit == "m/s" else f"[{u2}]", fontsize=8)
        sec.tick_params(labelsize=7)
        return


def _draw_plane(ax, plot, x0, x1, alpha, cursor, hidden, max_points):
    """I/Q plane: Q versus I with EQUAL scales; the time of each series selects the visible samples and the cursor sample."""
    ser = [s for s in plot.series if s.style == "plane" and s.name not in hidden and s.x.size]
    cat = []
    for s in ser:
        m = (s.x >= x0) & (s.x <= x1)
        y = np.asarray(s.y)[m]
        if y.size > 20000:
            y = y[:: int(math.ceil(y.size / 20000))]
        cat.append(y[np.isfinite(y)])
    allc = np.concatenate(cat) if cat else np.array([], dtype=complex)
    unit = ser[0].y_unit if ser else "V"
    f, pre = _scale_for(unit, np.abs(allc) if allc.size else [1.0])
    handles = []
    for s, y in zip(ser, cat):
        handles.append(ax.plot(y.real * f, y.imag * f, color=U.color_for(s.name), linewidth=0.6, alpha=0.75 * alpha, label=s.name)[0])
        if cursor is not None:
            j = s.nearest(cursor)
            if np.isfinite(s.y[j]):
                ax.plot([s.y[j].real * f], [s.y[j].imag * f], marker="o", markersize=7, color=U.color_for(s.name), markeredgecolor="k", alpha=alpha)
    ax.axhline(0, color="0.6", linewidth=0.6)
    ax.axvline(0, color="0.6", linewidth=0.6)
    if allc.size:
        cx, cy = 0.5 * (allc.real.min() + allc.real.max()) * f, 0.5 * (allc.imag.min() + allc.imag.max()) * f
        half = 0.55 * max((allc.real.max() - allc.real.min()) * f, (allc.imag.max() - allc.imag.min()) * f, 1e-300)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"I [{pre}]" if pre else "I")
    ax.set_ylabel(f"Q [{pre}]" if pre else "Q")
    ax.grid(True, alpha=0.3)
    if handles:
        ax.figure.legend(handles, [h.get_label() for h in handles], loc="outside lower center", fontsize=8, framealpha=0.85, ncol=2)


def render_plot_png(plot, *, dpi: int = 100, **kw) -> bytes:
    """PNG bytes of `build_plot_figure` (deterministic for equal inputs)."""
    fig = build_plot_figure(plot, dpi=dpi, **kw)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()


# ====================================================================================================== cursor readouts (nearest sample, copies of the data)
def _series_text(s, y) -> str:
    if s.style == "plane":
        v = complex(y)
        return f"I = {U.eng_format(v.real, s.y_unit)}, Q = {U.eng_format(v.imag, s.y_unit)}"
    if np.iscomplexobj(s.y):
        return f"|y| = {U.eng_format(abs(complex(y)), s.y_unit)}"
    v = float(y)
    return U.eng_format(v, s.y_unit) if math.isfinite(v) else "NaN (masked / undefined)"


def plot_readout_rows(plot, cursor_x: float, hidden=frozenset()) -> list:
    """`lab_ui.ReadoutRow` of every visible series at the cursor: the NEAREST sample of the full-resolution array (`lab_compute_c.readout`), with units, role and the second axis."""
    rows = []
    for r in K.readout(plot, cursor_x, hidden):
        s = plot.get(r.name)
        txt = _series_text(s, r.y) + _ROLE_TAG.get(r.role, "")
        if s.x2 is not None:
            txt += f"   [{U.eng_format(float(s.x2[r.index]), s.x2_unit)}]"
        val = complex(r.y) if s.style == "plane" else (abs(complex(r.y)) if np.iscomplexobj(s.y) else float(r.y))
        rows.append(U.ReadoutRow(r.name, r.panel, r.index, r.x, r.x_unit, val, r.y_unit, r.y, txt))
    return rows


def image_readout_text(im, x0: float, y0: float, mode: str) -> str:
    """The nearest-cell readout of an image: cell indices, its own coordinates and the value in the displayed transform and as stored."""
    i, j, xj, yi, z = im.at(x0, y0)
    zz = complex(z) if np.iscomplexobj(im.z) else float(z)
    masked = im.mask is not None and bool(im.mask[i, j])
    if masked:
        val = "masked (no physical meaning)"
    else:
        mag = abs(zz)
        if mode == "dB":
            ref = float(np.nanmax(np.abs(im.z) if im.mask is None else np.where(im.mask, np.nan, np.abs(im.z)))) or 1.0
            with np.errstate(divide="ignore"):
                val = f"{20.0 * math.log10(mag / ref) if mag > 0 else -math.inf:.1f} dB re max, |z| = {U.eng_format(mag, im.z_unit)}"
        elif mode == "phase":
            val = f"{math.atan2(zz.imag, zz.real) if isinstance(zz, complex) else (0.0 if zz >= 0 else math.pi):.4g} rad"
        elif mode == "imag":
            val = U.eng_format(zz.imag if isinstance(zz, complex) else 0.0, im.z_unit)
        elif mode == "real":
            val = U.eng_format(zz.real if isinstance(zz, complex) else zz, im.z_unit)
        else:
            val = U.eng_format(mag, im.z_unit)
    return (f"{im.name}: cell (row {i}, column {j}) at x = {U.eng_format(xj, im.x_unit)}, y = {U.eng_format(yi, im.y_unit)}: {val}")


def markers_text(plot, hidden=frozenset(), limit: int = 3) -> list:
    out = []
    for m in plot.markers:
        if m.name in hidden or m.x.size == 0:
            continue
        pts = ", ".join(f"({U.eng_format(float(a), m.x_unit)}, {U.eng_format(float(b), m.y_unit)})" for a, b in zip(m.x[:limit], m.y[:limit]))
        out.append(f"{m.name}{_ROLE_TAG.get(m.role, '')}: {m.x.size} point(s) {pts}" + (" ..." if m.x.size > limit else ""))
    return out


# ====================================================================================================== the view options holder and the view-control rows
class ViewHolder:
    """The holder of the display-only options (`lab_compute_c.ViewOptions`): `set(name, value)` validates through `ViewOptions.replace` (a bad value is a LabRefusal naming
    'options.<field>'; the options stay unchanged) and notifies the subscribers `fn(name, options)`. View options never reach a block and never invalidate a result."""

    def __init__(self, options=None):
        self._o = K.ViewOptions.from_mapping(options)
        self._subs = []

    @property
    def options(self) -> "K.ViewOptions":
        return self._o

    def get(self, name: str):
        if name not in {f.name for f in dataclasses.fields(K.ViewOptions)}:
            raise LabRefusal(f"options.{name}", "unknown view option")
        return getattr(self._o, name)

    def set(self, name: str, value) -> bool:
        """True when the option changed."""
        new = self._o.replace(**{name: value}) if name in {f.name for f in dataclasses.fields(K.ViewOptions)} else None
        if new is None:
            raise LabRefusal(f"options.{name}", "unknown view option")
        if new == self._o:
            return False
        self._o = new
        for fn in list(self._subs):
            fn(name, new)
        return True

    def reset(self):
        self._o = K.ViewOptions()
        for fn in list(self._subs):
            fn("*", self._o)

    def subscribe(self, fn):
        self._subs.append(fn)


class ViewControlRow:
    """One display-only control bound to a `ViewOptions` field of the `ViewHolder` (path 'view.<option>'). Built from the compute layer's `view_controls` ControlSpec through the lab_ui
    widget factory; an optional field has the 'auto (None)' checkbox; a value the options refuse is flagged on the control (red border + the message) and NOT applied."""

    def __init__(self, spec, holder: ViewHolder):
        U._need_widgets()
        if not spec.path.startswith("view."):
            raise LabRefusal(spec.path, "a view control has the path 'view.<option>'")
        self.name = spec.path.split(".", 1)[1]
        if self.name in FLOAT_VIEW_OPTIONS:
            spec = dataclasses.replace(spec, kind="float")
        self.spec, self.holder = spec, holder
        cur = holder.get(self.name)
        if isinstance(cur, (tuple, list)):
            cur = cur[0]
        self.widget, self.to_state, self.to_widget, self.kind_widget = U._make_widget(spec, cur if cur is not None else VIEW_START.get(self.name))
        U._tip(self.widget, spec.tooltip + (f"  [fmcw: {spec.fmcw}]" if spec.fmcw else "") + "  (display only: never invalidates a result)")
        self.auto = None
        parts = [self.widget]
        if spec.optional and spec.kind in ("float", "int"):
            self.auto = W.Checkbox(value=cur is None, description="auto (None)", indent=False, layout=W.Layout(width="110px"))
            parts.append(self.auto)
        self.error = W.HTML(value="")
        tip = W.HTML(value=f'<span title="{_esc(spec.tooltip)}" style="color:#888;cursor:help">&#9432;</span>')
        parts += [tip, self.error]
        self.box = W.HBox(parts, layout=W.Layout(flex_flow="row wrap", align_items="center"))
        U.tag(self.widget, f"view:{self.name}")
        U.tag(self.error, f"view:{self.name}:error")
        U.tag(self.box, f"view-row:{self.name}")
        if self.auto is not None:
            U.tag(self.auto, f"view:{self.name}:auto")
            self.auto.observe(lambda ch: self._changed(), names="value")
        self.widget.observe(lambda ch: self._changed(), names="value")
        self._quiet = 0
        holder.subscribe(self._sync)
        self._sync("*", holder.options)

    def _changed(self):
        if self._quiet:
            return
        try:
            value = None if (self.auto is not None and self.auto.value) else self.to_state(self.widget.value)
            self.holder.set(self.name, value)
        except (LabRefusal, ValueError, TypeError) as exc:
            self.error.value = U.chip_html("REFUSED", str(exc))
            self.widget.layout.border = "2px solid #b3261e"
            return
        self.error.value = ""
        self.widget.layout.border = ""
        if self.auto is not None:
            self.widget.disabled = bool(self.auto.value)

    def _sync(self, name, options):
        if name not in (self.name, "*"):
            return
        cur = getattr(options, self.name)
        if isinstance(cur, (tuple, list)):
            cur = cur[0]
        self._quiet += 1
        try:
            if self.auto is not None:
                self.auto.value = cur is None
                self.widget.disabled = cur is None
            if cur is None and self.name in VIEW_START and self.auto is not None:
                want = self.to_widget(VIEW_START[self.name])                  # the number shown while 'auto' is checked: the view's starting point for the field
                if self.widget.value != want and self.widget.value == self.to_widget(None):
                    self.widget.value = want
            if cur is not None:
                want = self.to_widget(cur)
                if self.widget.value != want:
                    self.widget.value = want
        finally:
            self._quiet -= 1


def install_refusal_clearing(ctrl) -> bool:
    """Make a REFUSED chip and the lab message line disappear once the user enters a value the lab ACCEPTS (finding ui-A1c-F06). Cause: `LabController._reject` writes the chip of the
    row and the message line, but `_clear_error` (called after every accepted value and on the unchanged-value early return) only resets the row's error flag and border, so the old
    refusal text stayed next to a CURRENT result. lab_ui is not owned by this module, so the controller INSTANCE is wrapped (idempotent): `_reject` remembers what it wrote (the chip
    HTML of the row, the message HTML); `_clear_error` then clears exactly those, only if they are still on screen (a later, different message is never erased), re-derives the row's
    own chip (flags, notes) with `_refresh_control` and re-syncs the mirrors of the row. The wrapper becomes a no-op as soon as lab_ui itself clears them. Returns True when installed now."""
    if ctrl.__dict__.get("_a1c_refusal_clear"):
        return False
    orig_reject, orig_clear = ctrl._reject, ctrl._clear_error

    def _reject(row, msg, revert=False):
        orig_reject(row, msg, revert=revert)
        row.__dict__["_a1c_refusal"] = (row.chip.value, ctrl.message.value)

    def _clear_error(row):
        orig_clear(row)
        mark = row.__dict__.pop("_a1c_refusal", None)
        if mark is None:
            return
        chip_html, msg_html = mark
        if row.chip.value == chip_html:
            ctrl._refresh_control(row)                                       # the chip of the control as the validation sees it now ('' when nothing is flagged)
            if row.chip.value == chip_html:                                   # (a refresh that kept it: nothing else to show)
                row.set_chip("")
        if msg_html and ctrl.message.value == msg_html:
            ctrl.notify("")
        for m in ctrl.__dict__.get("_a1c_mirrors", ()):
            if m.owner is row:
                m._follow(None)

    ctrl._reject, ctrl._clear_error = _reject, _clear_error
    ctrl.__dict__["_a1c_refusal_clear"] = True
    return True


class MirrorRow:
    """A second widget for a LabState field that another panel's lab_ui row already owns (shared fields such as `record.fs_hz`): the user's edit goes through the OWNER row's
    `LabController._widget_changed` (so validation, refusals, the store and every other widget see it once), and the mirror follows the owner after every state change (value,
    enabled state, chip)."""

    def __init__(self, ctrl, owner, scope: str):
        U._need_widgets()
        if owner.auto is not None:
            raise LabRefusal(owner.spec.path, "a field with an 'auto (None)' box cannot be mirrored: build it in one panel only")
        self.ctrl, self.owner, self.spec = ctrl, owner, owner.spec
        self.widget, self.to_state, self.to_widget, self.kind_widget = U._make_widget(self.spec, L.get_field(ctrl.state, self.spec.path))
        U._tip(self.widget, self.spec.tooltip + (f"  [fmcw: {self.spec.fmcw}]" if self.spec.fmcw else "") + "  (shared field: the same value in every scope)")
        unit = W.HTML(value=f'<span title="{_esc(self.spec.tooltip)}" style="color:#555;font-size:90%">{_esc(self.spec.display_unit)}</span>' if self.spec.display_unit else "")
        tip = W.HTML(value=f'<span title="{_esc(self.spec.tooltip)}" style="color:#888;cursor:help">&#9432;</span>')
        self.chip = W.HTML(value="")
        self.box = W.HBox([self.widget, unit, tip, self.chip], layout=W.Layout(flex_flow="row wrap", align_items="center"))
        self.scope = scope
        self.hidden_by = {}
        self._visibility_listeners = []
        U.tag(self.widget, f"mirror:{self.spec.path}:{scope}")
        U.tag(self.box, f"mirror-row:{self.spec.path}:{scope}")
        self._quiet = 0
        self.widget.observe(self._changed, names="value")
        ctrl.store.subscribe(self._follow)
        ctrl.__dict__.setdefault("_a1c_mirrors", []).append(self)
        self._follow(None)

    @property
    def path(self) -> str:
        return self.spec.path

    @property
    def hidden(self) -> bool:
        return bool(self.hidden_by)

    def set_hidden(self, key: str, reason=None) -> bool:
        """Same contract as `lab_ui.ControlRow.set_hidden` (this panel hides the mirror under its own keys: 'gate', 'context')."""
        return U._set_hidden(self, key, reason)

    def on_visibility(self, fn, owner=None):
        U._add_visibility_listener(self, fn, owner)

    def drop_visibility_listeners(self, owner):
        U._drop_visibility_listeners(self, owner)

    def _changed(self, ch):
        if self._quiet:
            return
        self.ctrl._widget_changed(self.owner, ch["new"])

    def _follow(self, _change):
        self._quiet += 1
        try:
            if self.widget.value != self.owner.widget.value:
                self.widget.value = self.owner.widget.value
            self.widget.disabled = bool(self.owner.widget.disabled)
            self.chip.value = self.owner.chip.value
        finally:
            self._quiet -= 1


# C2c: the scope-8 SLIDERS. Each is a SECOND widget of a field whose numeric entry (FloatText / IntText: precise values) stays the authoritative lab_ui row: path -> (kind, rail in the DISPLAY
# units of the numeric entry, or None = two decades on each side of the value at construction). The rail is a VIEW choice (EMPIRICAL, no physical meaning): it widens, never clamps, when
# the state holds a value outside it; the legal domain is the field's (lab_core), enforced on every write. lab_ui has no integer slider: `SliderTwin` builds ipywidgets.IntSlider itself
# (request recorded in build_lab/C2c/DECISIONS_PENDING.md).
# B1b (AUD-02): the V_ref rail is PRESET-SAFE: 10 mV ... 10 V (log, three decades) holds every V_ref of every preset of both scales (12.5 mV and 25 mV of the eight CW lab-class reference
# presets, 0.25 / 0.5 V lab class, 0.5 / 1 / 2 V scaled) and the synthetic one-click examples 1.1 V and 5 V (lab_compute_c.ADC_EXAMPLES): the decade below the smallest preset value and the
# decade above the largest example. Before: 0.1 ... 10 V, which the 12.5 / 25 mV presets reached only through the widening fallback. tests/test_lab_b1b_rails.py checks every preset.
S8_SLIDERS = MappingProxyType({
    "record.fs_hz": ("log", None),
    "adc.n_bits": ("int", (1, 16)),
    "adc.v_ref_v": ("log", (0.01, 10.0)),
})


class SliderTwin:
    """A SLIDER bound to ONE LabState field whose authoritative widget is the controller's numeric row (`ctrl.rows[path]`): one value, one unit (the display unit of that row), one legal
    range (the field's: every edit goes through the OWNER row's `LabController._widget_changed`, so validation, refusals and the store see it exactly as a typed number), synchronised both
    ways (the slider follows the state after every change; the numeric entry follows the state the slider wrote). `local` is the row of THIS panel (a lab_ui row or a MirrorRow): the slider
    is hidden while that row is hidden. `kind`: 'log' (FloatLogSlider) or 'int' (IntSlider). Never holds a value of its own."""

    def __init__(self, ctrl, path: str, local, kind: str, rail, scope: str, owner_tag=None):
        U._need_widgets()
        owner = ctrl.rows.get(path)
        if owner is None:
            raise LabRefusal(path, "a slider twin needs the numeric row of the field (build the control first)")
        if owner.auto is not None or owner.kind_widget not in ("float", "int"):
            raise LabRefusal(path, "a slider twin needs a plain numeric entry (no 'auto (None)' box)")
        if kind not in ("log", "int") or (kind == "int") != (owner.kind_widget == "int"):
            raise LabRefusal(path, f"slider kind {kind!r} does not match the {owner.kind_widget} entry of the field")
        self.ctrl, self.owner, self.local, self.path, self.kind, self.scope = ctrl, owner, local, path, kind, scope
        self._quiet = 0
        v = owner.to_widget(L.get_field(ctrl.state, path))
        label = U._widget_label(owner.spec)
        lay = W.Layout(width="560px")
        sty = {"description_width": "190px"}
        if kind == "int":
            lo, hi = rail
            self.widget = W.IntSlider(value=int(v), min=min(int(lo), int(v)), max=max(int(hi), int(v)), step=1, description=f"{label} (slider)", continuous_update=False,
                                      layout=lay, style=sty)
        else:
            lo, hi = rail if rail is not None else (float(v) / 100.0, float(v) * 100.0)
            lo, hi = min(float(lo), float(v)), max(float(hi), float(v))
            if not lo > 0.0:
                raise LabRefusal(path, "a logarithmic slider needs a positive rail")
            self.widget = W.FloatLogSlider(value=float(v), base=10, min=math.log10(lo), max=math.log10(hi), step=0.01, description=f"{label} (slider)",
                                           continuous_update=False, readout_format=".4g", layout=lay, style=sty)
        unit = owner.spec.display_unit
        tip = (f"the SAME field as the numeric entry {path} ({unit or 'no unit'}): drag for exploration, type in the entry for a precise value. Legal range: the field's; the rail widens with the value "
               f"(display choice)")
        U._tip(self.widget, tip)
        self.unit_html = W.HTML(value=f'<span style="color:#555;font-size:90%">{_esc(unit)}</span>' if unit else "")
        self.box = W.HBox([self.widget, self.unit_html], layout=W.Layout(flex_flow="row wrap", align_items="center", margin="0 0 0 24px"))
        U.tag(self.widget, f"slider:{path}:{scope}")
        U.tag(self.box, f"slider-row:{path}:{scope}")
        self.widget.observe(self._changed, names="value")
        ctrl.store.subscribe(self._follow)
        local.on_visibility(lambda _r: self._visibility(), owner_tag)
        self._follow(None)
        self._visibility()

    def _visibility(self):
        self.box.layout.display = "none" if self.local.hidden else ""

    def _changed(self, ch):
        if self._quiet:
            return
        self.ctrl._widget_changed(self.owner, ch["new"])          # the owner's path: validation, refusal (named, on the owner row and the message line), the store
        self._follow(None)                                         # a refused value is not kept: the slider shows what the state holds

    def _follow(self, _change):
        try:
            cur = L.get_field(self.ctrl.state, self.path)
        except LabRefusal:
            return
        want = self.owner.to_widget(cur)
        w = self.widget
        self._quiet += 1
        try:
            if self.kind == "int":
                want = int(want)
                w.min, w.max = min(w.min, want), max(w.max, want)
            elif want > 0:
                w.min, w.max = min(w.min, math.log10(want)), max(w.max, math.log10(want))
            if w.value != want:
                w.value = want
            w.disabled = bool(self.owner.widget.disabled)
        finally:
            self._quiet -= 1


# ====================================================================================================== the plot view (a FigureView that draws a PlotData)
class _PlotSpec:
    """Duck-typed figure spec of a PlotData for `lab_ui.FigureView`'s window logic (extent, log axis, labels, unit)."""

    def __init__(self, plot):
        self.plot, self.plot_id, self.title, self.x_log, self.x_unit, self.block, self.xlabel = plot, plot.plot_id, plot.title, bool(plot.x_log), plot.x_unit, plot.block, plot.x_label
        self._ext = plot_extent(plot)
        self._labels = plot_labels(plot)

    def x_extent(self) -> tuple:
        return self._ext

    def labels(self) -> tuple:
        return self._labels


class PlotView(U.FigureView):
    """`lab_ui.FigureView` that draws a `PlotData` (series, markers, references, spans, second axis, colour maps): the x window (range slider, zoom +/-, pan, reset), the cursor slider
    with the nearest-sample readout of every visible series (full resolution), the per-trace visibility boxes, the STALE / REFUSED watermark and the trace registry (the global
    oscilloscope's feed, series only) are those of lab_ui. For plots with a colour map: a display transform dropdown (dB / linear / real / imag / phase: display only), a y window
    slider and a second cursor (y) with the nearest-CELL readout. `active=False` defers the drawing (a hidden tab is drawn when it is shown)."""

    def __init__(self, *, name: str, block: str = "", registry=None, size_px=(900, 0), publish: bool = True):
        super().__init__(None, name=name, block=block, controller=None, registry=registry, size_px=size_px, publish=publish)
        self.plot = None
        self.active = True
        self._dirty = False
        self._hint = None
        self.image_mode = None
        self.dyn_db = 60.0
        self.max_points = 6000
        self._yf0, self._yf1, self._cursor_y = 0.0, 1.0, 0.5
        sm = self.SLIDER_MAX
        self.mode_dd = W.Dropdown(options=list(IMAGE_MODES), value="dB", description="map shows", layout=W.Layout(width="190px"), style={"description_width": "70px"})
        self.yrange = W.IntRangeSlider(value=(0, sm), min=0, max=sm, step=1, description="y range", continuous_update=False, layout=W.Layout(width="520px"), readout=False,
                                       style={"description_width": "70px"})
        self.cursor_y = W.IntSlider(value=sm // 2, min=0, max=sm, step=1, description="cursor y", continuous_update=False, layout=W.Layout(width="520px"), readout=False,
                                    style={"description_width": "70px"})
        self.extra_html = W.HTML(value="")
        self.image_index = 0
        self.image_dd = W.Dropdown(options=[("-", 0)], value=0, description="map", layout=W.Layout(width="320px"), style={"description_width": "50px"})
        for w, t in ((self.mode_dd, "image-mode"), (self.image_dd, "image-select"), (self.yrange, "yrange"), (self.cursor_y, "cursor-y"), (self.extra_html, "readout-extra")):
            U.tag(w, f"fig:{name}:{t}")
        self.img_box = W.VBox([W.HBox([self.mode_dd, self.image_dd], layout=W.Layout(flex_flow="row wrap")), self.yrange, self.cursor_y])
        self.image_dd.observe(lambda c: self._image_selected(c["new"]), names="value")
        self.img_box.layout.display = "none"
        ch = list(self.widget.children)
        ch.insert(ch.index(self.checks_box), self.img_box)
        ch.append(self.extra_html)
        self.widget.children = tuple(ch)
        self.mode_dd.observe(lambda c: self._mode_changed(c["new"]), names="value")
        self.yrange.observe(self._yrange_changed, names="value")
        self.cursor_y.observe(self._cursor_y_changed, names="value")

    # ---------------------------------------------------------------- data
    def set_plot(self, plot, overlay="__keep__"):
        """Display an EVALUATED plot. The x window and the cursors are kept when the extent is unchanged (the suggested window `x_range_hint` is applied to a new extent)."""
        if not plot.evaluated:
            raise LabRefusal("plot", f"{plot.plot_id} is {plot.status}: there is no figure ({plot.reason})")
        spec = _PlotSpec(plot)
        old_ext = self.spec.x_extent() if self.spec is not None else None
        ext = spec.x_extent()
        new_extent = old_ext is None or old_ext != ext
        self.spec, self.plot = spec, plot
        if new_extent:
            self._f0, self._f1 = 0.0, 1.0
            self._yf0, self._yf1 = 0.0, 1.0
        hint = initial_window(plot)
        if (new_extent or self._hint != hint) and hint is not None and not plot.x_log:
            h0, h1 = hint
            lo, hi = ext
            if lo <= h0 < h1 <= hi and (h1 - h0) < (hi - lo):
                self._f0, self._f1 = (h0 - lo) / (hi - lo), (h1 - lo) / (hi - lo)
        self._hint = hint
        self._sync_slider()
        if overlay != "__keep__":
            self.overlay = overlay
            self.flag.value = U.overlay_chip(overlay)
        labels = spec.labels()
        self.hidden &= set(labels)
        self._build_checks(labels)
        if plot.images:
            self.img_box.layout.display = ""
            names = [im.name for im in plot.images]
            if [o[0] for o in self.image_dd.options] != names:
                self.image_index = min(self.image_index, len(names) - 1)
                self._mode_quiet(lambda: setattr(self.image_dd, "options", [(n, i) for i, n in enumerate(names)]))
            self.image_index = min(self.image_index, len(names) - 1)
            if self.image_dd.value != self.image_index:
                self._mode_quiet(lambda: setattr(self.image_dd, "value", self.image_index))
            self.image_dd.layout.display = "" if len(names) > 1 else "none"
            sel = plot.images[self.image_index]
            modes = IMAGE_MODES if np.iscomplexobj(sel.z) else ("dB", "linear", "real", "phase")
            if tuple(self.mode_dd.options) != tuple(modes):
                self._mode_quiet(lambda: setattr(self.mode_dd, "options", list(modes)))
            want = self.image_mode if self.image_mode in modes else default_image_mode(sel)
            self.image_mode = want
            if self.mode_dd.value != want:
                self._mode_quiet(lambda: setattr(self.mode_dd, "value", want))
        else:
            self.img_box.layout.display = "none"
        self._publish_traces()
        self._render()

    def _publish_traces(self):
        """The series of the plot go to the trace registry (the global oscilloscope); a plot without series (an image only) withdraws its entries."""
        if not self.publish:
            return
        try:
            fs = K.to_figure_spec(self.plot)
        except LabRefusal:
            self.registry.withdraw(self.name)
            return
        self.registry.publish(self.name, fs, stale=self.stale)

    def withdraw(self):
        if self.publish:
            self.registry.withdraw(self.name)

    def _mode_quiet(self, fn):
        self._quiet += 1
        try:
            fn()
        finally:
            self._quiet -= 1

    def _mode_changed(self, mode):
        if self._quiet:
            return
        self.image_mode = mode
        self._render()

    def _image_selected(self, index):
        if self._quiet or self.plot is None or not self.plot.images:
            return
        self.image_index = int(index)
        sel = self.plot.images[min(self.image_index, len(self.plot.images) - 1)]
        modes = IMAGE_MODES if np.iscomplexobj(sel.z) else ("dB", "linear", "real", "phase")
        if self.image_mode not in modes:
            self.image_mode = default_image_mode(sel)
        self._mode_quiet(lambda: setattr(self.mode_dd, "options", list(modes)))
        self._mode_quiet(lambda: setattr(self.mode_dd, "value", self.image_mode))
        self._render()

    def set_image(self, name_or_index):
        """Choose which colour map of the plot is drawn (a plot with several maps: CA-CFAR power and threshold)."""
        if self.plot is None or not self.plot.images:
            raise LabRefusal("image", "this plot has no colour map")
        names = [im.name for im in self.plot.images]
        i = names.index(name_or_index) if name_or_index in names else (int(name_or_index) if isinstance(name_or_index, int) and 0 <= name_or_index < len(names) else None)
        if i is None:
            raise LabRefusal("image", f"no map {name_or_index!r} (known: {names})")
        self.image_dd.value = i

    # ---------------------------------------------------------------- window of the y axis (colour maps)
    def y_extent(self) -> tuple:
        im = self.plot.images[min(self.image_index, len(self.plot.images) - 1)]
        lo, hi = float(np.min(im.y)), float(np.max(im.y))
        return lo, (hi if hi > lo else lo + 1.0)

    def ylim(self):
        if self.plot is None or not self.plot.images:
            return None
        lo, hi = self.y_extent()
        return lo + self._yf0 * (hi - lo), lo + self._yf1 * (hi - lo)

    @property
    def cursor_y_value(self):
        yl = self.ylim()
        return None if yl is None else yl[0] + self._cursor_y * (yl[1] - yl[0])

    def _yrange_changed(self, ch):
        if self._quiet:
            return
        a, b = ch["new"]
        self._yf0, self._yf1 = a / self.SLIDER_MAX, max(b, a + 1) / self.SLIDER_MAX
        self._render()

    def _cursor_y_changed(self, ch):
        if self._quiet:
            return
        self._cursor_y = ch["new"] / self.SLIDER_MAX
        self._render()

    def set_yrange(self, y0: float, y1: float):
        """Zoom the y axis of a colour map to the SI window (y0, y1) (outside the extent is a LabRefusal, never clamped)."""
        if self.plot is None or not self.plot.images:
            raise LabRefusal("yrange", "this plot has no colour map")
        lo, hi = self.y_extent()
        if not (lo <= y0 < y1 <= hi):
            raise LabRefusal("yrange", f"must satisfy {lo} <= y0 < y1 <= {hi}, got ({y0}, {y1})")
        self._yf0, self._yf1 = (y0 - lo) / (hi - lo), (y1 - lo) / (hi - lo)
        self._quiet += 1
        try:
            self.yrange.value = (int(round(self._yf0 * self.SLIDER_MAX)), max(int(round(self._yf1 * self.SLIDER_MAX)), int(round(self._yf0 * self.SLIDER_MAX)) + 1))
        finally:
            self._quiet -= 1
        self._render()

    def set_cursor_y(self, frac: float):
        if not 0.0 <= frac <= 1.0:
            raise LabRefusal("cursor_y", f"must be in [0, 1], got {frac}")
        self._cursor_y = float(frac)
        self._quiet += 1
        try:
            self.cursor_y.value = int(round(frac * self.SLIDER_MAX))
        finally:
            self._quiet -= 1
        self._render()

    def set_image_mode(self, mode: str):
        if self.plot is None or not self.plot.images:
            raise LabRefusal("image_mode", "this plot has no colour map")
        self.mode_dd.value = mode

    def reset(self):
        self._yf0, self._yf1 = 0.0, 1.0
        self._quiet += 1
        try:
            self.yrange.value = (0, self.SLIDER_MAX)
        finally:
            self._quiet -= 1
        super().reset()

    # ---------------------------------------------------------------- output
    def readout_rows(self) -> list:
        return plot_readout_rows(self.plot, self.cursor_x, self.hidden) if self.plot is not None else []

    def activate(self, on: bool = True):
        self.active = bool(on)
        if self.active and self._dirty:
            self._render()

    def _render(self):
        if self.plot is None or self.spec is None:
            return
        if not self.active:
            self._dirty = True
            self._update_flag()                      # VAL2 fix ui-VALF-03: a hidden tab keeps the PNG of the previous configuration; the chip 'render pending' (as FigureView) says so
            return
        self._dirty = False
        x0, x1 = self.xlim()
        cx = self.cursor_x
        cy = self.cursor_y_value
        self._png = render_plot_png(self.plot, xlim=(x0, x1), ylim=self.ylim(), cursor=cx, cursor_y=cy, overlay=self.overlay, hidden=self.hidden, image_mode=self.image_mode,
                                    image_index=self.image_index, dyn_db=self.dyn_db, max_points=self.max_points, size_px=self.size_px)
        self.renders += 1
        self.image.value = self._png
        self.window_label.value = f'<span style="font-size:90%">window: {_esc(U.eng_format(x0, self.spec.x_unit))} &hellip; {_esc(U.eng_format(x1, self.spec.x_unit))}</span>'
        self.readout_html.value = U.readout_html(self.readout_rows(), cx, self.spec.x_unit, self.overlay)
        extra = []
        for im in self.plot.images:
            if im.name not in self.hidden:
                extra.append(_esc(image_readout_text(im, cx, cy, self.image_mode or default_image_mode(im))))
        extra += [_esc(t) for t in markers_text(self.plot, self.hidden)]
        self.extra_html.value = ('<div style="font-size:85%;font-family:monospace">' + "<br>".join(extra) + "</div>") if extra else ""
        self._update_flag()                          # clears 'render pending' once the PNG is the current one


# ====================================================================================================== one plot of a scope
class PlotSlot:
    """One plot of a scope panel: the PlotView, the status / reason area (a plot that is not EVALUATED has NO figure), the notes, the per-plot derived quantities, the seven-item
    explanation, and, for a plot of declared cost class 'run' (CA-CFAR), its own Run button."""

    def __init__(self, panel: "ScopePanel", pid: str):
        self.panel, self.pid = panel, pid
        self.cost = K.plot_cost(pid)
        self.text = T.plot_text(pid)
        self.view = PlotView(name=pid, block=panel.block, registry=panel.ctrl.registry, size_px=panel.size_px)
        self.view.active = False
        self.status_html = U._html("", f"plot-status:{pid}")
        self.notes_html = U._html("", f"plot-notes:{pid}")
        self.derived_html = U._html("", f"plot-derived:{pid}")
        self.engine_html = U._html("", f"plot-engine:{pid}")
        self.engine_acc = W.Accordion(children=[self.engine_html])
        self.engine_acc.set_title(0, "Engine calls, formulation and validity of this plot")
        self.engine_acc.selected_index = None
        U.tag(self.engine_acc, f"plot-engine-acc:{pid}")
        self.explain = U.plot_explanation(self.text)
        self.run_button = None
        self.run_box = None
        self.conditional_run = pid in K.CONDITIONAL_RUN_PLOTS         # 'auto' at the defaults; a Run button appears when a view option makes it expensive (NEEDS_RUN)
        self.run_capable = self.cost == "run" or self.conditional_run
        parts = [self.status_html]
        if self.run_capable:
            tip = ("this view is expensive (declared cost class 'run'): compute it now" if self.cost == "run" else
                   "the current view options make this plot expensive (STFT frames x segment above the automatic budget): compute it now")
            self.run_button = U.tag(W.Button(description="Run", button_style="primary", layout=W.Layout(width="140px"), tooltip=tip), f"plot-run:{pid}")
            self.run_button.on_click(lambda _b: panel.run_plot(pid))
            self.run_button.disabled = True
            label = (f'cost class: <b>{_esc(self.cost)}</b> (EMPIRICAL)' if self.cost == "run" else
                     'cost class: <b>auto</b> at the default view; <b>run</b> when the STFT is large (EMPIRICAL)')
            self.run_box = W.HBox([self.run_button, U._html(f'<span style="font-size:90%">{label}</span>', f"plot-cost:{pid}")], layout=W.Layout(align_items="center"))
            if self.conditional_run:
                self.run_box.layout.display = "none"
            parts.insert(0, self.run_box)
        self.children_box = U.tag(W.VBox([]), f"plot-children:{pid}")
        self.child_views = {}
        parts += [self.view.widget, self.children_box, self.notes_html, self.derived_html, self.engine_acc, self.explain]
        self.container = U.tag(W.VBox(parts), f"plot:{pid}")
        self.plot = None            # the latest PlotData (any status)
        self.shown = None           # the EVALUATED PlotData drawn in the view
        self.run_key = None         # (block hash, view options) of the last explicit run (cost class 'run')
        self.drawn_key = None
        self.view.widget.layout.display = "none"

    # ---------------------------------------------------------------- update
    def set_plot(self, plot, key=None):
        self.plot = plot
        if self.conditional_run and self.run_box is not None:
            show = plot is not None and (plot.status == "NEEDS_RUN" or (key is not None and self.run_key == key))
            self.run_box.layout.display = "" if show else "none"
        self._apply(key)

    def _apply(self, key=None):
        pl = self.plot
        p = self.panel
        ov = p.block_overlay
        preview = pl is not None and pl.evaluated and getattr(pl, "theory_preview", False)
        if preview:
            ov = None                                       # a theory preview is a function of the displayed controls: current by construction, never watermarked or hidden by the block state
        if pl is None or ov in HIDE_OVERLAYS:
            self._hide(p.block_message() if ov in HIDE_OVERLAYS else self._none_message())
            return
        if pl.evaluated:
            self.shown, self.drawn_key = pl, key
            self.view.dyn_db = p.dyn_db_for(self.pid)
            self.view.max_points = p.holder.options.max_points
            self.view.widget.layout.display = ""
            self.view.set_plot(pl, overlay=ov)
            self._set_children(pl, ov)
            self.status_html.value = (_chip("EVALUATED", "SUPPORTED") + " " + _chip(pl.label, "INFO")) + (f' {_chip(ov, "STALE")}' if ov else "") + (
                " " + _chip("THEORY PREVIEW", "MODEL", "analytic response of the designed filters; the IF chain has no current result") if preview else "") + out_of_domain_chip(pl)
            self._fill_notes(pl)
            return
        if self.shown is not None and pl.status in ("STALE", "NEEDS_RUN"):         # an obsolete figure stays, flagged (never shown as current)
            self.view.widget.layout.display = ""
            self.view.set_overlay("STALE")
            self.status_html.value = status_message_html(pl, extra=" The figure below belongs to the PREVIOUS configuration.")
            return
        self._hide(status_message_html(pl))
        self._fill_notes(pl)

    def _none_message(self) -> str:
        return _chip("NOT COMPUTED", "NOT_COMPUTED", "no result yet") + " press Run / Update in the block bar of this scope"

    def _set_children(self, pl, ov):
        """The child plots of a plot (the CA-CFAR range cut with its threshold): one PlotView each, below the figure."""
        kids = [c for c in pl.children if c.evaluated]
        boxes = []
        for c in kids:
            v = self.child_views.get(c.plot_id)
            if v is None:
                v = self.child_views[c.plot_id] = PlotView(name=c.plot_id, block=self.panel.block, registry=self.panel.ctrl.registry, size_px=(self.panel.size_px[0], 0))
            v.active = self.view.active
            v.max_points = self.panel.holder.options.max_points
            v.set_plot(c, overlay=ov)
            boxes.append(v.widget)
        names = {c.plot_id for c in kids}
        for n, v in self.child_views.items():
            if n not in names:
                v.withdraw()
        self.children_box.children = tuple(boxes)

    def _hide(self, message: str):
        self.shown = None
        self.view.widget.layout.display = "none"
        self.view.withdraw()
        for v in self.child_views.values():
            v.withdraw()
        self.children_box.children = ()
        self.status_html.value = message
        self.notes_html.value = ""
        self.derived_html.value = ""

    def _fill_notes(self, pl):
        items = [f"<li>{_esc(n)}</li>" for n in pl.notes] + [f"<li><b>WARNING</b> {_esc(w)}</li>" for w in pl.warnings]
        self.notes_html.value = f'<div style="font-size:88%"><ul>{"".join(items)}</ul></div>' if items else ""
        rows = derived_rows(pl.derived)
        self.derived_html.value = derived_table_html(rows, caption="Quantities of this plot", compact=True) if rows else ""
        self.engine_html.value = ('<div style="font-size:88%"><b>fmcwsim calls:</b> ' + _esc(", ".join(pl.engine_calls) or "none") + f"<br><b>formulation:</b> {_esc(pl.formulation)}"
                                  f"<br><b>units:</b> {_esc(pl.units_note)}<br><b>validity:</b> {_esc(pl.validity_note)}<br><b>conventions:</b> {_esc(pl.conventions['signs'])}</div>")

    def set_overlay(self, ov):
        """The block-level watermark changed (STALE / RUNNING keep the figure, a state without a result hides it)."""
        if self.plot is not None and self.plot.evaluated and getattr(self.plot, "theory_preview", False):
            return                                           # a theory preview does not depend on the block result (see `_apply`)
        if ov in HIDE_OVERLAYS:
            self._hide(self.panel.block_message())
            return
        if self.shown is not None:
            self.view.widget.layout.display = ""
            self.view.set_overlay(ov, render=self.view.active)
            for v in self.child_views.values():
                if v.spec is not None and v.widget in self.children_box.children:
                    v.set_overlay(ov, render=v.active)
            self.status_html.value = (_chip("EVALUATED", "SUPPORTED") + (f" {_chip(ov, 'STALE')}" if ov else "")) + out_of_domain_chip(self.shown)
        elif self.plot is not None and not self.plot.evaluated and ov is None:
            self.status_html.value = status_message_html(self.plot)
        elif self.plot is not None and not self.plot.evaluated and ov is not None:     # VAL fix ped-VAL-01: a message of the PREVIOUS configuration is flagged, never left looking current
            self.status_html.value = (_chip(ov, "RUNNING" if ov == "RUNNING" else "STALE") + " this message belongs to the PREVIOUS configuration (the block result is obsolete): "
                                      + status_message_html(self.plot))
        elif self.shown is None and self.plot is None:
            self.status_html.value = self._none_message()

    @property
    def active(self) -> bool:
        return self.view.active

    def activate(self, on: bool):
        self.view.activate(on)
        for v in self.child_views.values():
            v.activate(on)


class _PanelProxy:
    """What `lab_ui.LabController.attach_view` calls: the block-level watermark of the controller (STALE / NOT COMPUTED / RUNNING / REFUSED / NOT EVALUATED / ERROR / None)."""

    def __init__(self, panel):
        self.panel = panel
        self.name = f"panel-{panel.scope}"

    def set_overlay(self, text, render=True):
        self.panel._block_overlay_changed(text)


# ====================================================================================================== the scope panel
class ScopePanel:
    """The widget panel of ONE scope (7, 8 or 9), built on a `lab_ui.LabController` (the shared LabStore / ResultCache, the debounce, the Run button) and a
    `lab_chain.ChainRunner`.

    * controls: every `lab_compute_c.controls(scope)` spec as a lab_ui control row (an 'Essential' group of at most 8 controls open and the rest under one collapsed 'Advanced parameters' accordion; inactive fields HIDDEN with the reason listed, refused combinations flagged and kept visible), the display-only
      `view_controls(scope)` as `ViewControlRow`s on the `ViewHolder`; both lists are complete (a test compares them with the compute layer's).
    * computation: `register_block(B, compute, render)`: the compute function runs the chain up to B through the ChainRunner and returns the BlockOut of B (what the shared cache stores);
      'auto' recomputation is debounced by the controller, 'run' blocks wait for Run (block bar button); the plots, the derived quantities and the validity predicates are
      recomputed from the cached result when a view option changes (debounced, no engine recomputation); the CA-CFAR view has its own Run button.
    * display: tabs of PlotViews (the selected tab is drawn), the derived-quantity table with statuses, the evaluated validity predicates, the evaluated equation quantities, the scope
      header and the seven-item explanation of each plot (collapsed), a STALE / REFUSED / NOT COMPUTED treatment of every figure (nothing obsolete is shown as current).
    The `runner` has a PRIVATE cache by default; pass `runner=ChainRunner(cache=store.cache)` to share it (every panel must then store lab_chain.BlockOut results)."""

    def __init__(self, scope: str, controller, *, runner=None, holder=None, options=None, size_px=(900, 0), plots=None, include_mode: bool = False):
        U._need_widgets()
        sc = K.BLOCK_SCOPE.get(scope, scope)
        if sc not in SCOPES:
            raise LabRefusal("scope", f"unknown scope {scope!r} (known: {SCOPES})")
        if not isinstance(controller, U.LabController):
            raise LabRefusal("controller", "must be a lab_ui.LabController")
        self.scope, self.block = sc, SCOPE_BLOCK[sc]
        self.ctrl = controller
        install_refusal_clearing(controller)
        self.store = controller.store
        self.runner = runner if runner is not None else C.ChainRunner(cache=L.ResultCache(max_per_block=4))
        self.holder = holder if holder is not None else ViewHolder(options)
        self.size_px = size_px
        self.text = T.scope_text(sc)
        self.plot_ids = tuple(plots) if plots is not None else K.plot_ids(sc)
        for p in self.plot_ids:
            if p not in K.PLOT_IDS[sc]:
                raise LabRefusal("plots", f"{p!r} is not a plot of scope {sc} (known: {K.PLOT_IDS[sc]})")
        self.block_overlay = None          # the controller's first watermark (NOT COMPUTED / STALE / ...) reaches `_block_overlay_changed` when the panel is attached
        self._results = None
        self._results_hash = None
        self._runs = {}
        self._derived = None
        self.derived = {}
        self.conditions = ()
        self.quantities = ()
        self.errors = []
        self.events = []
        self._pending_view = set()           # the view options changed since the last (debounced) refresh
        self.computed_plots = 0
        self._root_cause_text = ""           # the engine's named refusal of an upstream block found by the last compute (block message of a downstream scope)
        self.disabled_html = U._html("", f"scope:{sc}:disabled")      # the list of the hidden (inactive) and flagged controls, with the reasons: the last section INSIDE the collapsed 'Advanced parameters' accordion
        self._build_controls(include_mode)
        self._build_view_controls()
        self.bar = controller.block_bar(self.block)
        self.slots = {p: PlotSlot(self, p) for p in self.plot_ids}
        # only the plots the configuration can PRODUCE get a tab (an empty tab that says 'not requested' is not created); the others are listed, with the reason, under the tabs
        self._tabs_quiet = 0
        self._offer = K.offered_plots(sc, self.effective_state())
        self.tab_ids = tuple(p for p in self.plot_ids if self._offer[p][0]) or (self.plot_ids[0],)
        self.tabs = W.Tab(children=[self.slots[p].container for p in self.tab_ids])
        for i, p in enumerate(self.tab_ids):
            self.tabs.set_title(i, TAB_TITLES[p])
        U.tag(self.tabs, f"scope:{sc}:tabs")
        self.not_offered_html = U._html("", f"scope:{sc}:not-offered")        # a short note under the validity chip (not an accordion: no extra header before the figure)
        self._show_not_offered()
        first = self.initial_plot()
        self.tabs.selected_index = self.tab_ids.index(first)
        self.tabs.observe(self._tab_changed, names="selected_index")
        self.slots[first].activate(True)
        self._build_analysis()
        self.extra_box = self._build_extras()
        self.header = U.scope_header(self.text)           # objective and question stay visible; the 15-19 collapsed sections go into ONE collapsed accordion (a shorter first view)
        self.theory = W.Accordion(children=[self.header.children[1]])
        self.theory.set_title(0, "Theory of this scope: equations, derivations, units, assumptions, validity, correspondence, limitations, references")
        self.theory.selected_index = None
        U.tag(self.theory, f"scope:{sc}:theory")
        self.header.children = (self.header.children[0], self.theory)
        self.mode_html = U._html("", f"scope:{sc}:mode")
        self.validity_chip = U._html("", f"scope:{sc}:validity")
        self.widget = U.tag(W.VBox([self.header, self.mode_html, controller.message, self.bar.widget, self.controls_box, self.extra_box, self.view_acc,
                                    self.validity_chip, self.not_offered_html, self.tabs, self.analysis_box]), f"scope-panel:{sc}")
        controller.register_block(self.block, self._compute, self._render)
        controller.attach_view(self.block, _PanelProxy(self))
        self.holder.subscribe(self._view_changed)
        self.store.subscribe(self._store_changed)
        for slot in self.slots.values():
            if slot.plot is None and slot.shown is None and not slot.status_html.value:
                slot.status_html.value = slot._none_message() if self.block_overlay is None else self.block_message()
        self._refresh_static()
        controller._refresh_block(self.block)         # the Run / Update button learns that a compute is registered; a result of the current configuration already in the shared cache is drawn at once

    # ---------------------------------------------------------------- construction
    def initial_plot(self) -> str:
        """The plot whose tab is selected when the panel opens (the first OFFERED plot of the scope; scope 9 overrides it)."""
        return self.tab_ids[0]

    def _show_not_offered(self):
        """The list of the plots without a tab, with the reason of each (hidden while every plot has one)."""
        rows = [(p, self._offer[p][1]) for p in self.plot_ids if not self._offer[p][0]]
        by_reason = {}
        for p, why in rows:                                       # plots that share a reason share ONE line (the IF-chain note is said once, not five times)
            by_reason.setdefault(why, []).append(p)
        self.not_offered_html.value = (f"<div style='font-size:88%;color:#333'><b>Plots without a tab for this configuration ({len(rows)}):</b>"
                                       + "".join(f"<div><b>{_esc(', '.join(TAB_TITLES[p] for p in ps))}</b>: {_esc(why)}</div>" for why, ps in by_reason.items()) + "</div>") if rows else ""
        self.not_offered_html.layout.display = "" if rows else "none"

    def _sync_tabs(self):
        """Offer exactly the tabs of the plots the CURRENT configuration can produce (a function of the state only, `lab_compute_c.offered_plots`): a tab appears or disappears with the
        choice that makes its plot producible (IF chain, ADC, waveform, route). The selected plot stays selected while it is still offered, else the panel's opening plot is."""
        self._offer = K.offered_plots(self.scope, self.effective_state())
        self._show_not_offered()
        ids = tuple(p for p in self.plot_ids if self._offer[p][0]) or (self.plot_ids[0],)
        if ids == self.tab_ids:
            return
        i = self.tabs.selected_index
        keep = self.tab_ids[i] if (i is not None and 0 <= i < len(self.tab_ids)) else None
        self._tabs_quiet += 1
        try:
            self.tab_ids = ids
            self.tabs.children = [self.slots[p].container for p in ids]
            for k, p in enumerate(ids):
                self.tabs.set_title(k, TAB_TITLES[p])
            self.tabs.selected_index = ids.index(keep if keep in ids else self.initial_plot())
        finally:
            self._tabs_quiet -= 1
        self._tab_changed({"new": self.tabs.selected_index})

    def _control_specs(self) -> tuple:
        out = []
        for spec in K.controls(self.scope, self.store.state):
            look = CONTROL_LOOK.get(spec.path)
            if look:
                spec = U.control_spec(spec.path, self.store.state, **look)
            if spec.kind == "choice":
                spec = dataclasses.replace(spec, width_px=430)
            w = SLIDER_CONTROLS.get(spec.path)
            if w == "logslider":
                v = L.get_field(self.store.state, spec.path)
                disp = float(v) / spec.scale if v else 1.0
                spec = dataclasses.replace(spec, widget="logslider", slider=(disp / 100.0, disp * 100.0, None))
            out.append(spec)
        return tuple(out)

    def _make_row(self, spec):
        """The control row of a field: a lab_ui row of the controller, or - when ANOTHER panel of the same controller already owns the field (the shared time base `record.*`) - a
        mirror widget bound to the same field, so that every panel shows the field and none stops being synchronised."""
        src = self.ctrl.rows.get(spec.path)
        if src is not None:
            return MirrorRow(self.ctrl, src, self.scope)
        row = self.ctrl.make_control(spec)
        row.hide_inactive = True                              # scopes 7-9: an inactive control is HIDDEN (listed with the reason), not greyed
        self.ctrl._refresh_control(row)
        return row

    def _build_controls(self, include_mode: bool):
        specs = self._control_specs()
        by_path = {s.path: s for s in specs}
        essential = tuple(p for p in ESSENTIAL_CONTROLS.get(self.scope, ()) if p in by_path)
        if len(essential) > U.ESSENTIAL_MAX:
            raise LabRefusal("essential", f"the essential group of scope {self.scope} holds {len(essential)} controls (at most {U.ESSENTIAL_MAX})")
        made = {}

        def row(p):
            if p not in made:
                made[p] = self._make_row(by_path[p])
            return made[p]

        def group(title, paths):
            """(group box, rows) of the controls `paths` under a title; the box hides itself while every one of its rows is hidden (an inactive control is hidden, not greyed)."""
            rows = [row(p) for p in paths if p in by_path]
            if not rows:
                return None, ()
            gb = W.VBox([W.HTML(value=f"<b>{_esc(title)}</b>")] + [r.box for r in rows], layout=W.Layout(margin="4px 0"))
            U.bind_group_visibility(gb, rows, owner=self)
            return gb, rows
        boxes, adv_boxes, adv_rows = [], [], []
        if include_mode:
            mode = self.ctrl.make_control("mode")
            boxes.append(mode.box)
        self._group_boxes = []
        if essential:
            gb, rows = group("Essential parameters (the others are under 'Advanced parameters')", essential)
            self._group_boxes.append((gb, rows))
            boxes.append(gb)
        used = set(essential)
        for title, paths in CONTROL_GROUPS[self.scope]:
            gb, rows = group(title, tuple(p for p in paths if p not in used))
            used.update(paths)
            if gb is not None:
                self._group_boxes.append((gb, rows))
                (adv_boxes if essential else boxes).append(gb)
                adv_rows += rows
        gb, rows = group("Other controls", tuple(s.path for s in specs if s.path not in used))
        if gb is not None:
            self._group_boxes.append((gb, rows))
            (adv_boxes if essential else boxes).append(gb)
            adv_rows += rows
        self.control_rows = {p: made[p] for p in by_path if p in made}
        self.control_paths = tuple(self.control_rows)
        self.advanced_acc = None
        if essential and adv_boxes:
            self.advanced_acc = U.advanced_accordion(adv_boxes + [self.disabled_html], adv_rows, tag_name=f"scope:{self.scope}:advanced", owner=self)
            boxes.append(self.advanced_acc)
        self.controls_box = U.tag(W.VBox(boxes), f"scope:{self.scope}:controls")
    def _build_view_controls(self):
        self.view_rows = {}
        groups = {}
        for spec in K.view_controls(self.scope):
            row = ViewControlRow(spec, self.holder)
            self.view_rows[row.name] = row
            groups.setdefault(_view_group(row.name), []).append(row)
        parts = []                                          # ONE 'Display options' bar (three bars of view settings per scope overloaded the first view): the groups are sub-headed inside it
        self.view_group_headers = {}
        for title, rows in groups.items():
            head = W.HTML(value=f"<b>{_esc(title)}</b>")
            self.view_group_headers[title] = head
            parts.append(head)
            parts.extend(r.box for r in rows)
        self.view_acc = W.Accordion(children=[W.VBox(parts)])
        self.view_acc.set_title(0, "Display options (display only, never invalidates a result)")
        self.view_acc.selected_index = None
        U.tag(self.view_acc, f"scope:{self.scope}:view-settings")

    def _build_analysis(self):
        self.derived_box = U._html("", f"scope:{self.scope}:derived")
        self.derived_all = U._html("", f"scope:{self.scope}:derived-all")
        self.derived_acc = W.Accordion(children=[self.derived_all])
        self.derived_acc.set_title(0, "All derived quantities of this scope")
        self.derived_acc.selected_index = None
        self.conditions_html = U._html("", f"scope:{self.scope}:conditions")
        self.quantities_html = U._html("", f"scope:{self.scope}:quantities")
        self.quantities_acc = W.Accordion(children=[self.quantities_html])
        self.quantities_acc.set_title(0, "Equation quantities evaluated for this configuration")
        self.quantities_acc.selected_index = None
        self.analysis_box = U.tag(W.VBox([W.HTML(value="<h4>Derived quantities</h4>"), self.derived_box, self.derived_acc, W.HTML(value="<h4>Validity conditions of this configuration</h4>"),
                                          self.conditions_html, self.quantities_acc]), f"scope:{self.scope}:analysis")

    def _build_extras(self):
        return W.VBox([])

    # ---------------------------------------------------------------- state helpers
    def effective_state(self) -> LabState:
        """The configuration the block is actually studied on (isolated mode: the canonical upstream blocks and the user's own block)."""
        return L.canonical_state(self.store.state, self.block)

    def block_hash(self) -> str:
        return L.block_hash(self.store.state, self.block)

    def fresh(self) -> bool:
        """True when the held results belong to the CURRENT configuration of the block."""
        return self._results is not None and self._results_hash == self.block_hash()

    def status(self) -> str:
        return self.ctrl.block_status(self.block)

    def _status_reason(self, st: str) -> str:
        """The status text of the block (controller) with the upstream root cause appended when the block is blocked by an upstream refusal (the text of `block_message`)."""
        txt = self.ctrl._status_text(self.block, st)
        if "upstream" in txt:
            cause = self._upstream_cause() or self._root_cause_text            # the validation names a refusal it knows; a refusal that only the RUN found (a bound against a tolerance) is remembered from the compute
            if cause and cause not in txt:
                txt = f"{txt} (root cause: {cause})"
        return txt

    def block_message(self) -> str:
        st = self.status()
        txt = self._status_reason(st)
        style = {"NOT_COMPUTED": "NOT_COMPUTED"}.get(st, st)
        short = txt if len(txt) <= 420 else txt[:420] + " ..."
        return _chip(st.replace("_", " "), style if style in U.STATUS_STYLE else "INFO", short, title=txt) + " no figure is shown for this block until it is computed for the current configuration"

    def _upstream_cause(self) -> str:
        """The first REFUSED finding (block, engine's named parameter, summary) of a block UPSTREAM of this one: the cause a 'B7 is REFUSED' message of a downstream scope hides."""
        try:
            rep = L.validate(self.store.state)
        except (ValueError, TypeError):
            return ""
        for b in L.BLOCKS:
            if b == self.block:
                break
            bs = rep.blocks.get(b)
            if bs is None or bs.status != "REFUSED":
                continue
            f = next((f for f in bs.findings if f.status == "REFUSED" and not f.informational), None)
            if f is not None:
                return f"{b}" + (f" [{f.parameter}]" if f.parameter else "") + f": {f.summary}"
        return ""

    def results(self):
        """The held {block: BlockOut} results of the CURRENT configuration (None when absent or obsolete: an obsolete result is never returned as current)."""
        return self._results if self.fresh() else None

    # ---------------------------------------------------------------- controller callbacks
    def _compute(self, state):
        """compute(state) of the block (called by the controller with `lab_core.canonical_state(state, B)`): the chain up to B through the ChainRunner; returns the BlockOut of B."""
        blocks = ("B8", "B9") if (self.block == "B9" and state.mode == "integrated") else (self.block,)
        run = self.runner.run(state, self.block, explicit=True, blocks=blocks, with_truth=False)
        b = run.blocks[self.block]
        if b.status in ("REFUSED", "NOT_EVALUATED"):
            r = next((r for r in b.reasons if r.status == "REFUSED"), b.reasons[0] if b.reasons else None)
            text = r.text if r is not None else f"{self.block} {b.status}"
            root = ""
            if b.status == "NOT_EVALUATED":                  # 'upstream block B7 is REFUSED' hides the engine's parameter: name it (ui-A1c-F09); the upstream results are cache hits
                up = tuple(k for k in L.BLOCKS[: L.BLOCKS.index(self.block)])
                try:
                    root = K._root_cause(self.runner.run(state, self.block, explicit=True, blocks=up, with_truth=False).blocks, self.block)
                except (ValueError, TypeError):
                    root = ""
            self._root_cause_text = root
            if root and root not in text:
                text = f"{text} (root cause: {root})"
            raise LabRefusal(str(r.parameter) if r is not None and r.parameter else self.block, L.clean_message(text, r.parameter if r is not None else None))
        self._runs[b.state_hash] = run
        for k in list(self._runs)[:-4]:
            del self._runs[k]
        return b

    def _render(self, result, state):
        """render(result, state): hold the results of the block just computed (or recovered from the cache) and redraw."""
        h = result.state_hash if isinstance(result, C.BlockOut) else self.block_hash()
        run = self._runs.get(h)
        if run is None:
            blocks = ("B8", "B9") if (self.block == "B9" and state.mode == "integrated") else (self.block,)
            run = self.runner.run(L.canonical_state(self.store.state, self.block), self.block, explicit=True, blocks=blocks, with_truth=False)
            self._runs[h] = run
        self._results, self._results_hash = run.blocks, h
        self.events.append(("render", h))
        self.refresh()

    def _overlay_from_status(self):
        st = self.status()
        return None if st == "CURRENT" else st.replace("_", " ")

    def _block_overlay_changed(self, text):
        """The controller's block status changed (its watermark: None / STALE / RUNNING keep the figures, anything else replaces them by the reason)."""
        if text == self.block_overlay:
            return
        self.block_overlay = text
        if text is None and not self.fresh():
            return                                       # the held results are of another configuration: the render callback follows (cache hit) and draws the current ones
        for slot in self.slots.values():
            slot.set_overlay(text)
        self._refresh_static()

    S7_PREVIEW_PATHS = ("if_chain.", "record.fs_hz", "record.oversample")

    def _store_changed(self, ch):
        self._refresh_static()
        # VAL fix ped-VAL-01: a theory preview is a function of the IF controls and the sampling rate alone (no scene-dependent marker): it is redrawn AT ONCE when one of those changes,
        # never left showing the previous design while the block waits for its debounced update; an edit of any other scope does not touch it
        if self.scope == "S7" and any(p.startswith(self.S7_PREVIEW_PATHS) for p in getattr(ch, "paths", ())):
            if any(s.plot is not None and s.plot.theory_preview for s in self.slots.values()):
                self._refresh_theory_previews()

    def _view_changed(self, name, options):
        self._pending_view.add(name)
        self.ctrl.debouncer.call(f"view:{self.scope}", self._refresh_after_view)

    def _refresh_after_view(self):
        names, self._pending_view = self._pending_view, set()
        if self.fresh() and self.status() == "CURRENT":
            self.refresh(changed=names or None)
        else:
            self._refresh_static()

    # ---------------------------------------------------------------- the refresh
    def _key(self):
        return (self.block_hash(), self.holder.options)

    def refresh(self, changed=None):
        """Recompute (from the held results of the current configuration, NO engine recomputation of the chain) the plots of the scope, the derived quantities and the validity
        predicates, and redraw what is visible. `changed` = the names of the VIEW options that changed (a view change): only the plots that depend on them
        (`lab_compute_c.VIEW_OPTION_PLOTS`) are recomputed, a display-only option only re-renders; None = a result / state change, every plot. A plot of cost class 'run' (and an STFT
        plot made expensive by its options) is computed only for the key (configuration, options) at which its Run button was pressed."""
        if not self.fresh():
            self._refresh_theory_previews()
            self._refresh_static()
            return
        self.block_overlay = self._overlay_from_status()
        st = self.effective_state()
        opts = self.holder.options
        res = self._results
        key = self._key()
        todo, redraw = (None, True) if changed is None else K.view_option_effect(changed)
        n_computed = 0
        for pid, slot in self.slots.items():
            slot.view.dyn_db = self.dyn_db_for(pid)
            if todo is None or pid in todo or slot.plot is None:
                pl = K.plot_data(pid, st, res, opts, explicit=(slot.run_capable and slot.run_key == key))
                slot.set_plot(pl, key)
                n_computed += 1
            else:
                if slot.run_capable and slot.run_key is not None and slot.plot is not None and slot.plot.evaluated:
                    slot.run_key = key                      # the figure computed at the Run button does not depend on the option that changed: it stays valid for the new key
                if redraw:
                    slot.set_plot(slot.plot, key)
        self.computed_plots = n_computed                    # how many plots the last refresh recomputed (a view change recomputes only those that depend on it)
        if todo is None or todo:
            self.derived = K.derived_quantities(self.scope, st, res, opts)
            self._derived = self.derived
        self._refresh_static()
        for pid, slot in self.slots.items():
            if slot.run_button is not None:
                slot.run_button.disabled = not (slot.plot is not None and slot.plot.status in ("NEEDS_RUN", "EVALUATED") and K.plot_availability(pid, st)[0])
        self.events.append(("refresh", key))

    ENABLE_GATE = MappingProxyType({"S7": ("if_chain.enabled", "if_chain", ("record.fs_hz", "record.oversample"))})      # scope -> (the enabling field, the block its gated controls belong to, always visible)

    def _apply_enabled_gate(self, st) -> frozenset:
        """VAL fix ped-VAL-01: while the IF chain is disabled its 18 dependent controls are HIDDEN behind the one 'enabled' box (they were 18 inactive rows plus the same 18 in a list); ticking
        'enabled' reveals them. The widgets stay real fields (hidden only by layout). Returns the paths currently hidden."""
        gate = self.ENABLE_GATE.get(self.scope)
        if gate is None or not hasattr(self, "control_rows"):
            return frozenset()
        field, prefix, keep = gate
        on = bool(L.get_field(st, field))
        hidden = set()
        for p, r in self.control_rows.items():
            show = on or p == field or p in keep or not p.startswith(prefix + ".")
            r.set_hidden("gate", None if show else f"the IF chain is disabled: tick '{field}' to reveal it")      # the group boxes follow their rows (lab_ui.bind_group_visibility)
            if not show:
                hidden.add(p)
        return frozenset(hidden)

    def _refresh_theory_previews(self):
        """VAL fix ped-VAL-01: the plots that are functions of the block's CONTROLS alone (`lab_compute_c.S7_THEORY_PLOTS`: the analytic response of the designed IF filters) are redrawn
        from the current state while the block has no current result (chain not computed yet, obsolete, refused); each carries the THEORY PREVIEW warning and no STALE watermark (the
        curve belongs to the displayed configuration). A filter-design refusal gives the usual REFUSED message."""
        if self.scope != "S7":
            return
        st = self.effective_state()
        for pid, slot in self.slots.items():
            if pid in K.S7_THEORY_PLOTS:
                slot.set_plot(K.plot_data(pid, st, None, self.holder.options), self._key())

    def dyn_db_for(self, pid: str) -> float:
        o = self.holder.options
        return float(o.s9_stft_dynamic_range_db if "spectrogram" in pid else o.s9_map_dynamic_range_db)

    def _refresh_static(self):
        """What depends on the CONFIGURATION (and, where available, the current results): the mode line, the disabled / flagged controls, the validity predicates, the equation
        quantities, the derived-quantity tables (flagged STALE when they belong to an obsolete configuration)."""
        st = self.effective_state()
        mode = self.store.state.mode
        if hasattr(self, "tabs"):
            self._sync_tabs()
        self.mode_html.value = (_chip("INTEGRATED", "MODEL", "every upstream block is yours: a change in an upstream block reaches this scope") if mode == "integrated" else
                                _chip("ISOLATED", "DERIVED_CONDITIONAL", "this block is studied with the canonical standard upstream blocks; only this block and what follows change"))
        inactive, flagged = K.control_states(self.scope, st)
        dis = dict(inactive)
        dis.update(flagged)
        with U.visibility_batch():
            for p, r in self.control_rows.items():                    # an inactive control is HIDDEN (never greyed); a control a refusal implicates stays visible and flagged
                r.set_hidden("context", inactive.get(p))
            hidden = self._apply_enabled_gate(st)
        dis = {p: w for p, w in dis.items() if p not in hidden}       # a control hidden behind the 'enabled' box is not listed a second time
        self.disabled_html.value = ('<div style="font-size:88%"><b>Hidden (inactive) or flagged controls:</b><ul>' + "".join(f"<li><code>{_esc(p)}</code>: {_esc(w)}</li>" for p, w in dis.items()) + "</ul></div>") if dis else ""
        self.disabled_html.layout.display = "" if dis else "none"
        extras = scope_extras(self.scope, st, self._results if self.fresh() else None, self.holder.options,
                              {p: s.plot for p, s in self.slots.items() if s.plot is not None} if self.fresh() else None, self._derived if self.fresh() else None)
        self.conditions = T.evaluate_conditions(self.scope, st, extras)
        self.conditions_html.value = conditions_table_html(self.conditions)
        vs, vt = validity_summary(self.conditions)
        self.validity_chip.value = _chip("VALIDITY", vs, vt)
        self.quantities = T.equation_values(self.scope, st, extras)
        self.quantities_html.value = T.quantities_html(self.quantities)
        stale = not self.fresh() and self._derived is not None
        names = None if (self._derived is not None and "scope_status" in self._derived) else KEY_DERIVED[self.scope]
        if names is not None and self._derived is not None and K.OUT_OF_DOMAIN_KEY in self._derived:
            names = (K.OUT_OF_DOMAIN_KEY,) + tuple(names)             # H1 (G-01): the engine's out-of-domain count heads the key table when the block carries it
        if self.fresh() and self._derived is not None:
            self.derived_box.value = derived_table_html(derived_rows(self.derived, names), caption="Key quantities (kind 'SIMULATED TRUTH' is drawn next to the estimates, never an estimator input)")
            self.derived_all.value = derived_table_html(derived_rows(self.derived), caption=f"{len(self.derived)} quantities")
        elif stale:
            self.derived_box.value = derived_table_html(derived_rows(self._derived, names), caption="Key quantities of the PREVIOUS configuration", stale=True)
            self.derived_all.value = derived_table_html(derived_rows(self._derived), stale=True)
        else:
            st_blk = self.status()
            self.derived_box.value = (self.block_message() if st_blk not in ("NOT_COMPUTED", "CURRENT", "STALE", "RUNNING") else
                                      _chip("NOT COMPUTED", "NOT_COMPUTED", "no result yet") + " the derived quantities appear after the first computation")
            self.derived_all.value = ""

    # ---------------------------------------------------------------- public actions
    def derived_table_rows(self, names=None) -> tuple:
        return derived_rows(self.derived, names)

    def _tab_changed(self, ch):
        if self._tabs_quiet:
            return
        idx = ch["new"]
        cur = self.tab_ids[idx] if (idx is not None and 0 <= idx < len(self.tab_ids)) else None
        for p in self.plot_ids:
            self.slots[p].activate(p == cur)

    def show(self, plot_id: str):
        """Select the tab of a plot (it is drawn now). A plot the configuration cannot produce has no tab: LabRefusal 'plot_id' with the reason (never a silent fallback)."""
        if plot_id not in self.slots:
            raise LabRefusal("plot_id", f"{plot_id!r} is not shown by this panel (known: {self.plot_ids})")
        if plot_id not in self.tab_ids:
            raise LabRefusal("plot_id", f"{plot_id!r} is not offered for this configuration: {self._offer[plot_id][1]}")
        self.tabs.selected_index = self.tab_ids.index(plot_id)
        return self.slots[plot_id]

    def run_plot(self, plot_id: str):
        """The Run button of a plot of declared cost class 'run': compute it now for the current configuration and options."""
        slot = self.slots.get(plot_id)
        if slot is None or not slot.run_capable:
            raise LabRefusal("plot_id", f"{plot_id!r} has no Run button (declared cost class: {K.plot_cost(plot_id) if plot_id in K.PLOT_SCOPE else 'unknown'})")
        if not self.fresh():
            raise LabRefusal("plot_id", f"the {self.block} result is not current: run the block first")
        slot.run_key = self._key()
        pl = K.plot_data(plot_id, self.effective_state(), self._results, self.holder.options, explicit=True)
        slot.set_plot(pl, slot.run_key)
        slot.run_button.disabled = not K.plot_availability(plot_id, self.effective_state())[0]
        self.events.append(("run_plot", plot_id))
        return pl

    def plot(self, plot_id: str):
        return self.slots[plot_id].plot

    def evaluated_plots(self) -> dict:
        """{plot id: PlotData} of the plots EVALUATED for the current configuration (empty while the results are obsolete)."""
        if not self.fresh():
            return {}
        return {p: s.plot for p, s in self.slots.items() if s.plot is not None and s.plot.evaluated}

    def traces(self) -> tuple:
        """The `lab_core.Trace` objects of every evaluated plot (snapshot / export of an experiment)."""
        return tuple(t for pl in self.evaluated_plots().values() for t in pl.traces())

    def scalars(self) -> tuple:
        """The `lab_core.Scalar` objects of the finite derived quantities of the scope and of its plots."""
        out = []
        for pl in self.evaluated_plots().values():
            out.extend(pl.scalars())
        for d in (self.derived or {}).values():
            if isinstance(d.value, (int, float, np.integer, np.floating)) and not isinstance(d.value, bool) and math.isfinite(float(d.value)):
                out.append(L.Scalar(K._safe_name(f"{self.scope}.{d.name}"), float(d.value), d.unit, self.block, d.kind))
        return tuple(out)

    def views(self) -> dict:
        """{plot id (or child plot id): PlotView} of every view of the panel."""
        out = {p: s.view for p, s in self.slots.items()}
        for s in self.slots.values():
            out.update(s.child_views)
        return out


def _view_group(name: str) -> str:
    if name.startswith(("s7_response", "s7_time")):
        return "frequency response and impulse / step grid"
    if name.startswith(("s7_stft", "s7_spectrogram")):
        return "spectrogram (STFT)"
    if name.startswith("s7_spectrum") or name.startswith("s8_spectrum"):
        return "spectrum (window, FFT length, scaling)"
    if name == "s7_noise":
        return "noise"
    if name == "s8_channel":
        return "converter channel (I / Q inspection)"
    if name.startswith(("s8_view", "s8_transfer", "s8_amplitude")):
        return "sampling view, SQNR and transfer curve"
    if name.startswith("s9_cfar"):
        return "CA-CFAR"
    if name.startswith(("s9_chirp", "s9_range", "s9_doppler")):
        return "selected chirp / range bin, Doppler FFT"
    return "display"


class ScopePanel7(ScopePanel):
    """Scope 7 - IF filters (block B7)."""

    def __init__(self, controller, **kw):
        super().__init__("S7", controller, **kw)


class ScopePanel8(ScopePanel):
    """Scope 8 - ADC (block B8), with the synthetic educational converter examples (10 bits; 5 V and 1.1 V references)."""

    def __init__(self, controller, **kw):
        super().__init__("S8", controller, **kw)

    def _build_controls(self, include_mode: bool):
        """The lab_ui rows of the scope, then (C2c) a SLIDER twin under the numeric entry of the sampling rate, the resolution in bits and the reference voltage (`S8_SLIDERS`): the slider
        and the entry are the same field (one authoritative value); the slider is not a control row (the essential count is unchanged) and hides with its row."""
        super()._build_controls(include_mode)
        self.sliders = {}
        for path, (kind, rail) in S8_SLIDERS.items():
            row = self.control_rows.get(path)
            if row is None:
                continue
            tw = SliderTwin(self.ctrl, path, row, kind, rail, self.scope, owner_tag=self)
            self.sliders[path] = tw
            for gb, rows in self._group_boxes:
                if any(r is row for r in rows):
                    kids = list(gb.children)
                    kids.insert(kids.index(row.box) + 1, tw.box)
                    gb.children = tuple(kids)
                    break

    def _refresh_static(self):
        super()._refresh_static()
        # C2c: the channel option of the scope-8 plots exists for an I/Q receiver; on a real receiver it is hidden while it holds 'both' (the plots then draw the one real channel) and stays
        # visible, with the plots' named NOT_APPLICABLE, while it holds 'I' / 'Q' (so the learner can set it back)
        row = getattr(self, "view_rows", {}).get("s8_channel")
        if row is not None:
            real = self.effective_state().mixer.architecture != "iq"
            disp = "none" if (real and self.holder.options.s8_channel == "both") else ""
            parts = [row.box, self.view_group_headers.get(_view_group("s8_channel"))] + ([self.channel_hint] if hasattr(self, "channel_hint") else [])
            for wdg in parts:
                if wdg is not None and wdg.layout.display != disp:
                    wdg.layout.display = disp

    def _build_extras(self):
        ex = K.adc_examples()
        rows = "".join(f"<tr><td style='padding:0 8px'>{_esc(e.name)}</td><td style='padding:0 8px'>{_esc(U.eng_format(e.full_scale_v, 'V'))}</td><td style='padding:0 8px'>{_esc(U.eng_format(e.lsb_v, 'V'))}</td>"
                       f"<td style='padding:0 8px'>{e.code_count}</td><td style='padding:0 8px'>{_esc(U.eng_format(e.bias_v, 'V'))}</td></tr>" for e in ex)
        self.example_dd = U.tag(W.Dropdown(options=[e.name for e in ex], value=ex[0].name, description="example", layout=W.Layout(width="420px")), "adc-example")
        self.example_bias = U.tag(W.Checkbox(value=True, description="add the DC bias V_ref / 2 (unipolar)", indent=False, layout=W.Layout(width="300px")), "adc-example-bias")
        self.example_button = U.tag(W.Button(description="Apply example", button_style="info", layout=W.Layout(width="150px"),
                                             tooltip="set n_bits, v_ref_v, input_range and the DC offset (V_ref / 2 with the box checked, 0 V unchecked) of the ADC block to the synthetic educational example"), "adc-example-apply")
        self.example_button.on_click(lambda _b: self.apply_example())
        self.example_msg = U._html("", "adc-example-message")
        # C2c: ONE CLICK per example (the dropdown + 'Apply example' stay): each button WRITES the authoritative adc fields (n_bits, v_ref_v, input_range, offset_v) through apply_example
        self.example_buttons = {}
        for k, e in enumerate(ex):
            short = f"{e.n_bits} bit, {e.v_ref_v:g} V ({e.input_range})"
            b = U.tag(W.Button(description=short, layout=W.Layout(width="210px"),
                               tooltip=f"one click: set the ADC block to the SYNTHETIC educational example '{e.name}' (n_bits, v_ref_v, input_range, and the DC offset as the bias box says); "
                                       "not a laboratory measurement"), f"adc-example-one-click:{k}")
            b.on_click(lambda _b, nm=e.name: self.apply_example(nm))
            self.example_buttons[e.name] = b
        table = ("<div style='font-size:90%'><b>Synthetic educational ADC examples</b> (10 bits, unipolar; NOT laboratory measurements, no calibration claim): "
                 "<table><tr><th align=left>example</th><th align=left>full scale</th><th align=left>1 LSB</th><th align=left>codes</th><th align=left>DC bias</th></tr>" + rows + "</table></div>")
        one_click = W.HBox([W.HTML(value="<b>apply in one click:</b>")] + list(self.example_buttons.values()), layout=W.Layout(flex_flow="row wrap", align_items="center"))
        parts = [W.HTML(value=table), one_click, W.HBox([self.example_dd, self.example_bias, self.example_button, self.example_msg], layout=W.Layout(flex_flow="row wrap", align_items="center"))]
        # C2c: the I / Q channel inspection is the view option 's8_channel' (inside the single 'Display options' bar, like every view option); this line says where it is
        self.channel_hint = U._html("<div style='font-size:88%;color:#333'><b>I / Q channel inspection</b>: 'Display options' -> <i>Converter channel</i> draws both converter channels, "
                                    "or the I or the Q converter alone (the same B8 result; I/Q receiver only).</div>", "scope:S8:channel-hint")
        parts.append(self.channel_hint)
        return U.tag(W.VBox(parts), "scope:S8:examples")

    def apply_example(self, name=None, bias=None):
        """Apply a synthetic educational ADC example to the state (`lab_compute_c.apply_adc_example`) through the shared store. H1 (F3 / R02c residual): the read -> compute -> commit
        is ONE atomic `LabStore.update` (the example is recomputed on the current state when another commit came in between), so a concurrent edit is never reverted, inside or
        outside LabApp. `apply_adc_example` is pure (it may run more than once); the returned state is the one committed."""
        nm = name if name is not None else self.example_dd.value
        b = self.example_bias.value if bias is None else bool(bias)
        try:
            ch = self.store.update(lambda st: K.apply_adc_example(st, nm, bias=b))
            new = ch.new
        except LabRefusal as exc:
            self.example_msg.value = U.chip_html("REFUSED", str(exc))
            self.ctrl.notify(str(exc), "refused")
            return None
        off = float(new.adc.offset_v)          # the message is derived from the RESULTING state, never from the checkbox
        if new.adc.input_range == "unipolar" and off <= 0.0:
            tail = " (offset 0 V: a zero-mean beat is clipped at code 0)"
        elif off != 0.0:
            tail = f" with the DC offset {U.eng_format(off, 'V')}"
        else:
            tail = f" (offset unchanged: {U.eng_format(off, 'V')})"
        self.example_msg.value = U.chip_html("INFO", f"applied: {nm}" + tail + " - a SYNTHETIC educational example, not a laboratory measurement")
        return new


class ScopePanel9(ScopePanel):
    """Scope 9 - digital processing (block B9): nine primary plots, CA-CFAR with its own Run button."""

    def __init__(self, controller, **kw):
        super().__init__("S9", controller, **kw)

    def initial_plot(self) -> str:
        """Scope 9 opens on the result the waveform is about, not on the raw fast-time / slow-time matrix: the range profile (chirp and SFCW) or the displacement estimated from the
        digitalized record (CW); the first AVAILABLE plot of the list, the first plot of the scope when none is available (the tab then says why)."""
        st = self.effective_state()
        wanted = INITIAL_S9_PLOTS.get(st.generator.kind, ("s9_range_profile",)) + self.plot_ids
        for pid in wanted:
            if pid in self.tab_ids and K.plot_availability(pid, st)[0]:
                return pid
        return self.tab_ids[0]

    def _build_extras(self):
        self.available_html = U._html("", "scope:S9:available")
        # the list of what this waveform and route can produce (every plot, with its chip) is the last section of the collapsed 'Display options' bar (no extra header)
        self.view_acc.children = (W.VBox(list(self.view_acc.children[0].children) + [self.available_html]),)
        self.resolution_html = U._html("", "scope:S9:resolution")
        # C2c: the acquisition editors (samples per chirp, number of chirps, acquisition duration): MIRRORS of the authoritative record.fs_hz / record.n_samples. Each shows the value derived
        # from those fields and, when edited, WRITES them (lab_compute_c.apply_acquisition -> lab_core.set_acquisition: exact or refused by name, never rounded)
        self.acq_rows = {}
        rows = []
        for name, (label, unit, tip) in K.ACQUISITION_EDITORS.items():
            w = U.tag(W.FloatText(value=0.0, description=label + (f" [{unit}]" if unit != "1" else ""), layout=W.Layout(width="360px"), style={"description_width": "190px"}),
                      f"acq:{name}")
            U._tip(w, tip + "  (an EDITOR of the record fields, not a field of its own)")
            chip = U._html("", f"acq:{name}:chip")
            box = U.tag(W.HBox([w, W.HTML(value=f'<span title="{_esc(tip)}" style="color:#888;cursor:help">&#9432;</span>'), chip],
                               layout=W.Layout(flex_flow="row wrap", align_items="center")), f"acq-row:{name}")
            w.observe(lambda ch, n=name: self._acq_changed(n, ch["new"]), names="value")
            self.acq_rows[name] = (w, chip, box)
            rows.append(box)
        self._acq_quiet = 0
        self.acq_note = U._html("", "scope:S9:acquisition-note")
        # C2c fix C2c-REV-01: an f_s that is not commensurate with the chirp period (typically after a drag of the logarithmic f_s slider) makes the exact editors refuse; this line says
        # why and names the way back ('samples per chirp' with a whole N_c, or a round f_s). Hidden when f_s is commensurate.
        self.acq_comm_html = U._html("", "scope:S9:acquisition-commensurate")
        self.acq_hidden_html = U._html("", "scope:S9:acquisition-hidden")
        self.acq_table_html = U._html("", "scope:S9:acquisition")
        self.acq_acc = W.Accordion(children=[self.acq_table_html])
        self.acq_acc.set_title(0, "Acquisition, observation time, FFT grid, physical resolution, zero padding (five separate things)")
        self.acq_acc.selected_index = None
        U.tag(self.acq_acc, "scope:S9:acquisition-table")
        editors = U.tag(W.VBox([W.HTML(value="<b>Acquisition editors</b> (they WRITE the record fields <code>record.fs_hz</code> / <code>record.n_samples</code>, the one authoritative "
                                             "time base of every scope; a request that is not met exactly is refused by name, never rounded). The table that separates acquisition, "
                                             "observation time, FFT grid, physical resolution and zero padding is under <i>Derived quantities</i>, below the figure.")] + rows +
                               [self.acq_comm_html, self.acq_note, self.acq_hidden_html]),
                        "scope:S9:acquisition-editors")
        # B1b (round-3 header contract): the acquisition TABLE is a derived-quantity table of the B9 result (it needs a current B9 result), so its collapsed accordion sits in the
        # 'Derived quantities' section after the figure, next to 'All derived quantities of this scope', not before the figure: a learner meets the same few accordion headers before the
        # first figure in every scope (theory, Advanced parameters, display options). The sentence that zero padding never improves the resolution stays visible above (resolution_html).
        kids = list(self.analysis_box.children)
        kids.insert(kids.index(self.derived_acc) + 1, self.acq_acc)
        self.analysis_box.children = tuple(kids)
        return U.tag(W.VBox([self.resolution_html, editors]), "scope:S9:extras")

    def _acq_changed(self, name: str, value):
        """An acquisition editor was edited: apply it to the configuration B9 is studied on (its generator gives T_ramp / T_rep) and WRITE the record fields it determines to the shared
        store (one atomic `set_many`); a refusal (lab_core / lab_compute_c, named) is shown on the editor and the editor returns to the value the fields imply."""
        if self._acq_quiet:
            return
        w, chip, _ = self.acq_rows[name]
        try:
            new = K.apply_acquisition(self.effective_state(), name, value)
            items = {p: L.get_field(new, p) for p in ("record.fs_hz", "record.n_samples") if L.get_field(new, p) != L.get_field(self.store.state, p)}
            if items:
                self.store.set_many(items)
        except LabRefusal as exc:
            chip.value = U.chip_html("REFUSED", str(exc))
            w.layout.border = "2px solid #b3261e"
            self.ctrl.notify(str(exc), "refused")
            self._sync_acquisition(keep_error=name)
            return
        chip.value = ""
        w.layout.border = ""
        self.acq_note.value = (U.chip_html("INFO", "wrote " + ", ".join(f"{p} = {format_value(v, 'Hz' if p.endswith('_hz') else '')}" for p, v in items.items()))
                               if items else "")
        self._sync_acquisition()

    def _sync_acquisition(self, keep_error=None):
        """Every editor shows the value DERIVED from the current record fields (lab_compute_c.acquisition_editor_values); an editor the waveform has no use for (CW: no chirp) is hidden with
        the reason. `keep_error` = the editor whose refusal chip stays (the one just refused)."""
        if not hasattr(self, "acq_rows"):
            return
        st = self.effective_state()
        vals = K.acquisition_editor_values(st)
        comm = K.acquisition_commensurability(st)["note"]
        self.acq_comm_html.value = U.chip_html("INFO", comm) if comm else ""
        self.acq_comm_html.layout.display = "" if comm else "none"
        hidden = []
        self._acq_quiet += 1
        try:
            for name, (w, chip, box) in self.acq_rows.items():
                v, ok, why = vals[name]
                box.layout.display = "" if ok else "none"
                if not ok:
                    hidden.append(f"{K.ACQUISITION_EDITORS[name][0]}: {why}")
                if ok and v is not None and w.value != float(v):
                    w.value = float(v)
                if name != keep_error:
                    chip.value = ""
                    w.layout.border = ""
        finally:
            self._acq_quiet -= 1
        self.acq_hidden_html.value = ("<div style='font-size:88%;color:#444'>Hidden editors: " + "; ".join(_esc(h) for h in hidden) + "</div>") if hidden else ""
        self.acq_hidden_html.layout.display = "" if hidden else "none"

    def acquisition_table_html(self) -> str:
        """The five-group acquisition / resolution table (lab_compute_c.acquisition_table) of the configuration B9 is studied on; the rows of the analysed record come from the CURRENT B9
        derived quantities only (absent / obsolete result: NOT_EVALUATED with the reason, never a previous configuration's number). C2c fix C2c-REV-03: when the block itself is REFUSED /
        NOT_EVALUATED / ERROR for the CURRENT configuration (pressing Run cannot help), the rows name that cause (the block status text, as in the block message) instead of 'press Run'."""
        d = self.derived if (self.fresh() and self.derived) else None
        if d is None:
            st = self.status()
            if st in ("REFUSED", "NOT_EVALUATED", "ERROR"):
                d = {"scope_status": C.Derived("scope_status", f"{st}: {self._status_reason(st) or 'no reason recorded'}", "1", "NOT_EVALUATED", "indicator", "block status")}
        tab = K.acquisition_table(self.effective_state(), options=self.holder.options, derived=d)
        return "".join(derived_table_html(derived_rows(rows), caption=grp) for grp, rows in tab.items())

    def _refresh_static(self):
        super()._refresh_static()
        st = self.effective_state()
        rows = []
        for p in self.plot_ids:
            ok, status, par, why = K.plot_availability(p, st)
            rows.append(f"<li data-plot='{_esc(p)}' data-available='{int(ok)}'>{_esc(TAB_TITLES[p])}: " + (_chip("AVAILABLE", "SUPPORTED") if ok else _chip(status.replace('_', ' '), _PLOT_STATUS_STYLE.get(status, 'INFO'))) +
                        (f" <span style='font-size:85%'>{_esc(why)}</span>" if not ok else "") + "</li>")
        self.available_html.value = (f"<div style='font-size:90%'><b>Plots this waveform ({_esc(st.generator.kind)}) and route ({_esc(st.dsp.route)}) can produce</b> "
                                     "(nothing is drawn that the selected waveform and method do not support):<ul>" + "".join(rows) + "</ul></div>")
        d = self.derived if self.fresh() else {}
        if d and all(k in d for k in ("range_resolution_m", "range_bin_spacing_m", "doppler_resolution_hz")):
            self.resolution_html.value = (f"<div style='font-size:90%'><b>Zero padding does not improve the physical resolution.</b> Range cell {_esc(format_value(d['range_resolution_m'].value, 'm'))} "
                                          f"(set by the bandwidth) versus the plotted grid spacing {_esc(format_value(d['range_bin_spacing_m'].value, 'm'))}; Doppler cell "
                                          f"{_esc(format_value(d['doppler_resolution_hz'].value, 'Hz'))} = 1 / T_obs. Change the FFT length: the grid moves, the cell does not.</div>")
        else:
            self.resolution_html.value = ("<div style='font-size:90%'><b>Zero padding does not improve the physical resolution</b>: the FFT length sets the grid of the plot, the cell is set by the "
                                          "bandwidth (range), 1 / T_obs (Doppler, frequency) and the window.</div>")
        if hasattr(self, "acq_rows"):                      # C2c: the editors follow the record fields; the five-group table follows the configuration and the current B9 result
            self._sync_acquisition()
            self.acq_table_html.value = self.acquisition_table_html()


PANEL_CLASSES = MappingProxyType({"S7": ScopePanel7, "S8": ScopePanel8, "S9": ScopePanel9})


def make_panel(scope: str, controller, **kw) -> ScopePanel:
    """The panel class of a scope ('S7' | 'S8' | 'S9', or its block) built on `controller`."""
    sc = K.BLOCK_SCOPE.get(scope, scope)
    if sc not in PANEL_CLASSES:
        raise LabRefusal("scope", f"unknown scope {scope!r} (known: {SCOPES})")
    return PANEL_CLASSES[sc](controller, **kw)


# ====================================================================================================== a standalone laboratory of one scope (tests, demos)
DEFAULT_PRESET = "ref_sawtooth_iq_single_scaled_if"


class ScopeLab:
    """A self-contained laboratory of ONE scope: a LabStore on a preset, a LabController, the ScopePanel, the mode / reset / preset controls. `root` is the widget to display;
    `start()` computes the 'auto' block once. Used by the tests and by demos; the nine-scope shell composes panels itself."""

    def __init__(self, scope: str, *, preset=DEFAULT_PRESET, state=None, mode: str = "integrated", debounce_s: float = 0.15, backend: str = "auto", runner=None, registry=None,
                 options=None, size_px=(900, 0), cost_class_fn=None):
        U._need_widgets()
        st = state if state is not None else L.preset_state(preset)
        st = dataclasses.replace(st, mode=mode)
        self.store = L.LabStore(st)
        kw = {"cost_class_fn": cost_class_fn} if cost_class_fn is not None else {}
        self.ctrl = U.LabController(self.store, debounce_s=debounce_s, backend=backend, registry=registry, **kw)
        self.panel = make_panel(scope, self.ctrl, runner=runner, options=options, size_px=size_px, include_mode=True)
        self.root = U.tag(W.VBox([self.ctrl.reset_button(), self.panel.widget]), f"scope-lab:{self.panel.scope}")

    def start(self, run: bool = True):
        """Compute the 'auto' blocks once; with `run` also press the Run button of this scope's block when its cost class is 'run' (the presets of the scaled scene with an IF chain are)."""
        self.ctrl.start()
        if run and self.ctrl.block_status(self.panel.block) in ("NOT_COMPUTED", "STALE"):
            self.ctrl.run(self.panel.block)
        return self

    def settle(self):
        """Run the pending debounced calls now (tests without an event loop)."""
        self.ctrl.debouncer.flush()
        return self


def build_scope_lab(scope: str, **kw) -> ScopeLab:
    return ScopeLab(scope, **kw)


__all__ = ["install_refusal_clearing", "INITIAL_S9_PLOTS", "ViewHolder", "ViewControlRow", "MirrorRow", "SliderTwin", "S8_SLIDERS", "PlotView", "CONTROL_LOOK", "PlotSlot", "ScopePanel", "ScopePanel7", "ScopePanel8", "ScopePanel9", "ScopeLab", "build_scope_lab", "make_panel",
           "format_value", "derived_rows", "derived_table_html", "conditions_table_html", "validity_summary", "scope_extras", "plot_labels", "plot_extent", "status_message_html",
           "image_display", "default_image_mode", "initial_window", "INITIAL_WINDOW_SAMPLES", "build_plot_figure", "render_plot_png", "plot_readout_rows", "image_readout_text", "markers_text", "TAB_TITLES", "CONTROL_GROUPS",
           "KEY_DERIVED", "IMAGE_MODES", "VIEW_VERSION"]
