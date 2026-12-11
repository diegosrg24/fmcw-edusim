"""Stage 8 - integrated DSP interface (increments 8.1-8.11): the sampled IF record of Stage 7 -> repeated-chirp layout -> per-chirp
range FFT -> slow-time Doppler -> range-Doppler map -> multiple-target / CA-CFAR layer. SYNTHETIC.

Plan: docs/ROADMAP.md, Stage 8. Like stage5 / stage6 / stage7 this module only COMPOSES blocks that already exist and contains no
scientific algorithm of its own:

    record  = dsp_record.from_stage7 / SampledRecord           (8.1; only when the Stage 7 record has no masked instant)
    matrix  = dsp_slowtime.build_slow_time_matrix              (8.7 layout, exclusions counted, masked samples never filled)
    profile = dsp_slowtime.range_profiles                      (8.3-8.6 per-chirp windowed range FFT)
    rdmap   = dsp_rdmap.range_doppler_map                      (8.8 / 8.10 slow-time FFT, axes in m and m/s, dynamic range)
    peaks   = dsp_rdmap.find_peaks                             (grid peaks; NOT detection)
    sep     = dsp_detect.separability                          (8.11 multiple-target separability thresholds)
    det     = dsp_detect.ca_cfar_map                           (8.11 CA-CFAR with the independence assumption CHECKED)

ONE entry point: `process(source, *, ...) -> Stage8Result`; `Stage8Result.report()` states every status, the Stage 7 flags carried
forward and the scope.

SCOPE (every report(), result status field and docstring):
    8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)
    SCOPE_8_11_STATUS = {'multiple_targets': 'IMPLEMENTED', 'ca_cfar': 'IMPLEMENTED', 'clutter': 'DEFERRED'}
No clutter modelling exists in Stages 1-7: a clutter request is REFUSED naming the parameter 'clutter'.

INPUT STATUS (carried, never promoted). Nyquist status, analog_error_bound_max_v, bound_over_half_lsb, n_saturated, n_masked, n_warm_up
and the 7.3 validity travel with the matrix into the map and every result; `input_certified` is False whenever Nyquist != SATISFIED
(or only AT THE BOUNDARY), bound_over_half_lsb > 1 or UNKNOWN, a saturated sample is in the matrix or a warm-up sample is included, and
plain arrays are never certified. VAL678-F1: a f_b,max DECLARED by the caller (every I/Q record) keeps a certified Nyquist status only when
`dsp_record.declared_fb_max_check` VERIFIES it against the Stage 5 stationary targets (a lower or not derivable declaration is a listed reason;
`input_status.fb_max_source` / `fb_max_check` are carried). VAL678-F2: for a Stage7Result a declared |slope| or c that differs from the Stage 5
configuration is REFUSED ('slope_hz_per_s' / 'c_mps'), a T_rep that is not a multiple of the waveform period is a warning. Stage 8 produces NO certified accuracy bound: its uncertainty statements are the exact resolution /
bin spacing and, labelled MODEL, Cramer-Rao-type values of the modules that provide them (dsp_slowtime.doppler_crb, dsp_tone).
Stage 6 refuses an I/Q scene with moving targets, so the Stage 7 route here is stationary scenes (zero Doppler line); a moving-target
record enters as a plain array (never certified), exactly as in the dsp_slowtime tests.

NOT DONE (REFUSED or NOT_EVALUATED, never a silent fallback): I/Q imbalance correction ('iq_imbalance_correction'), clutter
('clutter'), range-migration compensation, interpolation of masked samples, silent unwrapping of the Doppler ambiguity, a real-channel
signed Doppler without a declared `beat_sign`, P_d theory, OS / GO / SO CFAR, any hardware claim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import dsp_detect as _dd
from . import dsp_radar as _dr
from . import dsp_rdmap as _rm
from . import dsp_record as _rec
from . import dsp_slowtime as _st
from . import stage7 as _s7
from . import waveform as _wf

LABEL = "SYNTHETIC"
SCOPE_8_11_STATUS = _dd.SCOPE_8_11_STATUS
SCOPE_8_11_TEXT = _dd.SCOPE_8_11_TEXT
SCOPE = ("Stage 8 DSP of the sampled IF record: repeated-chirp layout, per-chirp range FFT, Doppler, range-Doppler map (8.10), multiple "
         "targets and CA-CFAR (8.11 PARTIAL, clutter DEFERRED); composition only; " + SCOPE_8_11_TEXT)
VALIDITY_NOTE = ("SYNTHETIC. The map is a statement about the sampled record under the stated hypotheses; V_ref, N, f_s, the scene and every "
                 "lab-like number are EXAMPLES; no hardware claim. Stage 8 produces no certified accuracy bound. " + SCOPE_8_11_TEXT)


class Stage8Refusal(ValueError):
    """A case the integrated Stage 8 interface does not support or an invalid parameter. `parameter` names it ('clutter' for a
    clutter request: DEFERRED, no validated clutter model)."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


_LOWER = (_dd.Stage8Refusal, _rm.Stage8Refusal, _st.Stage8SlowTimeRefusal, _rec.Stage8Refusal, _dr.Stage8Refusal)


def _lift(exc):
    """Re-raise a lower-module refusal with the SAME parameter and its message WITHOUT the 'parameter: ' prefix it already carries (the
    prefix is added once, by Stage8Refusal; MR-03: it used to appear three times)."""
    p = getattr(exc, "parameter", "input")
    s = str(exc)
    return Stage8Refusal(p, s[len(p) + 2:] if s.startswith(p + ": ") else s)


@dataclass(frozen=True, eq=False)
class DetectSpec:
    """CA-CFAR request (see dsp_detect.ca_cfar_map): n_train / n_guard per-axis half-widths (Doppler, range), design pfa, edge policy,
    optional min_train, and the OPTIONAL declared noise-only region `noise_mask` (bool array of the map shape): without it the measured
    check is not made and the design P_fa is NOT_EVALUATED. sum_rtol (MR-03): the largest accepted worst-case relative error of a CFAR
    training sum (dsp_cfar.ca_cfar; default dsp_cfar.SUM_RTOL_DEFAULT); a noise-free Stage 7 record (dynamic range far above ~100 dB between
    the strongest cell and the quietest training sums) is REFUSED with parameter 'sum_rtol' unless it is raised explicitly here. The bound
    is a worst case, pessimistic, but raising it accepts thresholds whose rounding error can reach it in the quietest cells: do it
    knowingly (typically by adding analog noise instead)."""
    n_train: object
    n_guard: object
    pfa: float
    edge: str = "not_evaluated"
    min_train: object = None
    noise_mask: object = None
    sum_rtol: float = _dd._cf.SUM_RTOL_DEFAULT


@dataclass(frozen=True, eq=False)
class Stage8Result:
    """Integrated Stage 8 result. record (dsp_record.SampledRecord or None when the Stage 7 record holds masked boundary instants: the
    matrix then excludes them explicitly), matrix (8.7 layout + exclusions), profiles (per-chirp range spectra), rdmap, peaks (greedy grid
    peaks, NOT detection), separability (8.11 multiple-target thresholds of the map's windows), detection (None unless requested),
    input_status / input_certified (Stage 7 flags carried), warnings, provenance, scope_8_11_status / scope_8_11 (PARTIAL: clutter
    DEFERRED), validity_note. SYNTHETIC."""
    record: object
    matrix: object
    profiles: object
    rdmap: object
    peaks: tuple
    separability: object
    detection: object
    input_status: object
    warnings: tuple
    provenance: MappingProxyType
    scope_8_11_status: MappingProxyType = MappingProxyType(dict(SCOPE_8_11_STATUS))
    scope_8_11: str = SCOPE_8_11_TEXT
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE

    @property
    def input_certified(self) -> bool:
        return self.input_status.input_certified

    def report(self) -> str:
        """Plain-text report: scope, record, layout / exclusions, map, peaks, separability, detection, Stage 7 flags, warnings,
        limits. Nothing is omitted when a status is NOT_EVALUATED."""
        m, r = self.matrix, self.rdmap
        e = m.exclusions
        out = [f"Stage 8 DSP [{self.label}]", f"SCOPE: {self.scope_8_11}", f"scope status: {dict(self.scope_8_11_status)}"]
        if self.record is not None:
            out.append(self.record.summary())
        else:
            out.append("record: not formed as one contiguous record (masked Stage 7 boundary instants are excluded by the layout, never filled)")
        out.append(f"layout (8.7): {e.n_chirps} chirp(s) x {m.n_fast} fast samples (f_s T_rep = {e.samples_per_rep}, kept local samples "
                   f"[{e.keep_start_index}, {e.keep_stop_index})); dropped: edge {e.n_chirps_dropped_edge_before + e.n_chirps_dropped_edge_after}, "
                   f"warm-up {e.n_chirps_dropped_warm_up}; samples kept {e.n_samples_kept}, excluded {e.n_samples_excluded}, outside "
                   f"{e.n_samples_outside}; masked (Stage 7) {e.n_masked_stage7}; warm-up flags known {e.warm_up_known}")
        out.append(r.summary())
        if self.peaks:
            out.append("strongest map peaks (grid cells, greedy; NOT detection):")
            for p in self.peaks:
                out.append(f"  R = {p.range_m:.6g} m (apparent; coupling bias {p.coupling_bias_m:.3g} m), v = {p.velocity_mps:.6g} m/s "
                           f"(f_D = {p.doppler_hz:.6g} Hz), |X| = {p.amplitude_v:.6g} V; Doppler {p.doppler_ambiguity}; migration "
                           f"{p.migration} (ratio {p.migration_ratio:.3g}); aliases {tuple(round(a, 6) for a in p.aliases_mps)}")
        sp = self.separability
        for ax in (sp.range_axis, sp.velocity_axis):
            out.append(f"8.11 separability along {ax.axis} ({ax.window_name}, ENBW {ax.enbw_bins:.4g} bins, cell {ax.rayleigh_cell:.6g} {ax.unit}): "
                       + "; ".join(f"{k}: " + ("NO_THRESHOLD" if v is None else f"{v:.4g} cells = {ax.threshold_units[k]:.4g} {ax.unit}")
                                   for k, v in ax.threshold_bins.items()) + " (two maxima, NOT a resolution guarantee)")
        if self.detection is None:
            out.append("8.11 CA-CFAR: not requested")
        else:
            out.append(self.detection.report())
        out.append(f"f_b,max source: {self.input_status.fb_max_source} (check: {self.input_status.fb_max_check})")
        out.append(_s7.WARM_UP_COUPLING_NOTE)
        out.append(f"input_certified = {self.input_certified}")
        out.extend("  not certified: " + x for x in self.input_status.reasons_not_certified)
        out.extend("WARNING: " + w for w in self.warnings)
        out.append("provenance:")
        out.extend(f"  - {k}: {v}" for k, v in self.provenance.items())
        out.append(self.validity_note)
        return "\n".join(out)


CONSISTENCY_RTOL = 1.0e-6   # POLICY (VAL678-F2): a declared slope / c that differs from the Stage 5 configuration by more than 1e-6 (relative) is
                            # refused. Every range of the map scales with c / |S| (exact relation R = c f_b / (2 S)), so the relative range error
                            # equals the relative mismatch; 1e-6 is far below any grid effect (range cell >= 1/N relative) and above the rounding
                            # of a value typed from the same configuration.


def _is_real(x):
    return (not isinstance(x, bool)) and isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


def _consistency_with_stage7(source, slope_hz_per_s, c_mps, t_rep_s):
    """VAL678-F2: compare the DECLARED slope, c and T_rep with the Stage 5 configuration carried by a Stage 7 result (exact relations: R = c f_b /
    (2 S); the repetition period of the waveform). |slope| versus the LinearFM slope B / T_c (a triangle down-ramp has -S; a negative slope on a rising
    sawtooth is refused too) and c versus the Stage 3 propagation speed are REFUSED when they differ by more than CONSISTENCY_RTOL (parameters
    'slope_hz_per_s' / 'c_mps': a silent scale of every range); t_rep_s that is not a positive integer multiple of the waveform repetition period
    (a sub-sampled chirp train is legitimate) is returned as a warning. The wavelength is a declared NOMINAL value with no unique configuration
    counterpart (carrier choice) and is not compared. Returns warnings (tuple of str); a source without a Stage 5 scene is not checked (says so)."""
    if not isinstance(source, _s7.Stage7Result):
        return ()
    s5 = source.cfg6.stage5
    if s5 is None:
        return ("declared slope / c / T_rep not compared with a configuration: the Stage 7 source has no Stage 5 scene",)
    c3 = s5.stage4.stage3
    w = c3.waveform
    out = []
    if _is_real(c_mps) and abs(float(c_mps) - float(c3.c)) > CONSISTENCY_RTOL * abs(float(c3.c)):
        raise Stage8Refusal("c_mps", f"declared c = {float(c_mps)!r} m/s differs from the Stage 3 propagation speed {float(c3.c)!r} m/s of the "
                                     "Stage 7 source: every range would be scaled silently (R = c f_b / (2 S))")
    if isinstance(w, _wf.LinearFMWaveform):
        if (_is_real(slope_hz_per_s) and w.cfg.waveform == "sawtooth" and float(w.cfg.slope) > 0.0
                and float(slope_hz_per_s) < 0.0):
            raise Stage8Refusal("slope_hz_per_s", f"declared S = {float(slope_hz_per_s)!r} Hz/s is negative but the sawtooth ramp of the Stage 7 "
                                                  "source rises (up-chirp): the sign of every range would be flipped (a triangle down-ramp is "
                                                  "the only negative slope)")
        if _is_real(slope_hz_per_s) and abs(abs(float(slope_hz_per_s)) - float(w.cfg.slope)) > CONSISTENCY_RTOL * float(w.cfg.slope):
            raise Stage8Refusal("slope_hz_per_s", f"declared |S| = {abs(float(slope_hz_per_s))!r} Hz/s differs from the waveform slope B / T_c = "
                                                  f"{float(w.cfg.slope)!r} Hz/s of the Stage 7 source: every range would be scaled silently")
    else:
        out.append(f"declared slope not compared: waveform {type(w).__name__} has no linear-FM slope")
    if _is_real(t_rep_s):
        ratio = float(t_rep_s) / float(w.T_rep)
        k = round(ratio)
        if k < 1 or abs(ratio - k) > CONSISTENCY_RTOL * k:
            out.append(f"declared T_rep = {float(t_rep_s)!r} s is not a positive integer multiple of the waveform repetition period "
                       f"{float(w.T_rep)!r} s of the Stage 7 source (ratio {ratio!r}): the slow-time axis, velocities and Doppler ambiguity "
                       "would be scaled")
    return tuple(out)


def _record_of(source):
    if isinstance(source, _rec.SampledRecord):
        return source, ""
    if isinstance(source, _s7.Stage7Result):
        try:
            return _rec.from_stage7(source), ""
        except _rec.Stage8Refusal as exc:
            return None, f"no single contiguous record ({exc})"
    return None, ""


def process(source, *, slope_hz_per_s, wavelength_m, t_rep_s=None, t_keep_start_s=None, t_keep_stop_s=None, t_anchor_s=0.0,
            exclude_warm_up: bool = True, window_range="hann", window_doppler="hann", n_fft_range=None, n_fft_doppler=None,
            beat_sign=None, c_mps=_dr.C0, v_declared_max_mps=None, quantization_step_v=None, n_peaks: int = 3, detect=None,
            clutter=None, iq_imbalance_correction=None) -> Stage8Result:
    """Process a Stage 7 result (or a dsp_record.SampledRecord / dsp_slowtime.SlowTimeMatrix) into a range-Doppler map and, when `detect`
    (a DetectSpec) is given, a CA-CFAR detection layer. Arguments as dsp_rdmap.range_doppler_map. `n_peaks` greedy grid peaks (0 =
    none). clutter / iq_imbalance_correction: any value other than None is REFUSED (parameters 'clutter' / 'iq_imbalance_correction').
    Every refusal of the lower modules is re-raised as Stage8Refusal with the same `.parameter`."""
    try:
        _dd.refuse_clutter(clutter)
    except _dd.Stage8Refusal as exc:
        raise _lift(exc) from exc
    if isinstance(n_peaks, bool) or not isinstance(n_peaks, (int, np.integer)) or n_peaks < 0:
        raise Stage8Refusal("n_peaks", f"must be an integer >= 0, got {n_peaks!r}")
    if detect is not None and not isinstance(detect, DetectSpec):
        raise Stage8Refusal("detect", "must be a stage8.DetectSpec or None")
    consistency = _consistency_with_stage7(source, slope_hz_per_s, c_mps, t_rep_s)
    try:
        rdmap = _rm.range_doppler_map(
            source, slope_hz_per_s=slope_hz_per_s, wavelength_m=wavelength_m, t_rep_s=t_rep_s, t_keep_start_s=t_keep_start_s,
            t_keep_stop_s=t_keep_stop_s, t_anchor_s=t_anchor_s, exclude_warm_up=exclude_warm_up, window_range=window_range,
            window_doppler=window_doppler, n_fft_range=n_fft_range, n_fft_doppler=n_fft_doppler, beat_sign=beat_sign, c_mps=c_mps,
            v_declared_max_mps=v_declared_max_mps, quantization_step_v=quantization_step_v, iq_imbalance_correction=iq_imbalance_correction)
        matrix = rdmap.matrix
        window_r, _ = _rm._resolve_window(window_range, matrix.n_fast, "window_range")
        profiles = _st.range_profiles(matrix, window_r, n_fft=n_fft_range, slope_hz_per_s=slope_hz_per_s, c_mps=c_mps)
        peaks = _rm.find_peaks(rdmap, int(n_peaks)) if n_peaks else ()
        sep = _dd.separability(rdmap)
        det = None if detect is None else _dd.ca_cfar_map(rdmap, n_train=detect.n_train, n_guard=detect.n_guard, pfa=detect.pfa,
                                                          edge=detect.edge, min_train=detect.min_train, noise_mask=detect.noise_mask,
                                                          sum_rtol=detect.sum_rtol)
    except _LOWER as exc:
        raise _lift(exc) from exc
    record, note = _record_of(source)
    warns = list(rdmap.warnings)
    warns.extend(consistency)
    if note:
        warns.append(note)
    if det is not None:
        warns.extend(w for w in det.warnings if w not in warns)
    if not rdmap.input_certified:
        warns.append("input_certified = False: every result below describes the SYNTHETIC record only; Stage 8 produces no certified bound")
    prov = dict(rdmap.provenance)
    prov.update({"stage": "8 (8.1-8.11 composition)", "scope_8_11": SCOPE_8_11_TEXT, "source_type": type(source).__name__,
                 "stage7_flags": "carried in input_status, never promoted"})
    return Stage8Result(record, matrix, profiles, rdmap, peaks, sep, det, rdmap.input_status, tuple(warns), MappingProxyType(prov))
