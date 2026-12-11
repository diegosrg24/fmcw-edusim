"""E1 - scientific SPECTRUM INTERFACE of the signal generators (CW, sawtooth / triangle FMCW, stepped-frequency SFCW). SYNTHETIC.

WHAT THIS MODULE IS. A thin, reusable spectral view of the EXISTING generators (fmcwsim.waveform: CWWaveform, SawtoothFMCW,
TriangleFMCW / LinearFMWaveform / make_waveform, SteppedFrequencyWaveform, all phase models). It builds NO generator and NO FFT: it
samples `Waveform.signal` / `Waveform.phase` and hands the record to fmcwsim.dsp_spectrum (amplitude_spectrum, periodogram, frequency
axes, FFT) with the fmcwsim.dsp_window windows. Everything in this file that is not a call to those blocks is bookkeeping (axes,
normalisation statements, record composition, band power) or a MODEL statement labelled as such.

THREE REPRESENTATIONS (the same sampled generator, three different questions).
  'rf'        real signal x[k] = A cos(phi(t_k)) at the RF rate: needs fs > 2 f_max. The Stage 1 `sampling_guard` REFUSES a slower
              rate (strict=True); strict=False is only a labelled aliasing DEMONSTRATION (the axis is then the alias axis 0 .. fs/2).
              One-sided; amplitude normalised so a bin-centred tone of peak amplitude A reads A (dsp_spectrum.amplitude_spectrum).
  'envelope'  complex envelope relative to a USER-CHOSEN reference carrier f_c: s_hat[k] = A exp(j (phi(t_k) - 2 pi f_c t_k)), the
              phase phi from `Waveform.phase` (the existing phase arithmetic). Needs fs > 2 max(|f_min - f_c|, |f_max - f_c|) (the
              complex sampling condition); a slower rate is refused (strict=False: demonstration). Two-sided; a bin-centred complex tone
              of amplitude A reads A. The axis is the offset f - f_c (default) or the RF-equivalent f_c + f (axis='rf_equivalent').
  'baseband'  the envelope with f_c fixed by a stated convention: 'band_centre' f_c = (f_min + f_max)/2 (default) or 'f_min'.
              (SFCW: f_max - f_min = (N-1) df is the span of f(t), not Richards' synthetic bandwidth N df.)

ENVELOPE <-> RF EQUIVALENCE (EXACT relation, DERIVED in-project). x = Re{s_hat exp(j 2 pi f_c t)} with s_hat = A exp(j (phi - 2 pi f_c t)),
so  X(f) = (1/2) [ S(f - f_c) + conj(S(-f - f_c)) ]  (DTFT of the same time grid; S = DTFT of s_hat). Where the mirrored term
conj(S(-f - f_c)) is negligible (no overlap of the positive-frequency image and the mirrored negative-frequency image:
f_c - max|f - f_c| well above 0 and the skirts small) the ONE-SIDED RF amplitude at f_c + f equals |S_env(f)| (factor 1, because the
one-sided real spectrum doubles the 1/2) and the one-sided RF PSD equals PSD_env(f) / 2 (factor 1/2: mean power A^2/2 of the real
signal against A^2 of the envelope). The band power ratio P_rf / P_env = 1/2 is the same statement.

WHAT A SPECTRUM OF A RECORD IS. Resolution cell = 1 / T_obs, T_obs = N / fs (EXACT; independent of zero padding). Zero padding to n_fft
samples (window applied BEFORE padding) samples the same DTFT on a finer grid fs / n_fft: it NEVER changes the -3 dB width in Hz. The
window sets the -3 dB mainlobe width (bins of fs/N, dsp_window.mainlobe_width_3db_bins), the coherent gain and the ENBW.

SWEPT SIGNALS ARE NOT BAND-LIMITED to [f_min, f_max]. The spectrum of a finite chirp record has Fresnel ripple, edge skirts decaying
as 1/(distance to the band edge) per edge, and (sawtooth with idle time, phase-model 'reset', SFCW 'coherent' / 'reset') broadband
content from frequency / phase jumps. An accepted fs lowers aliasing, it does not exclude it. SFCW is NOT a continuous band: N
constant-frequency dwells give a LINE structure at f0 + k df, each line broadened to the dwell-limited kernel T_step sinc((f - f_k)
T_step); the phase conventions ('continuous' / 'coherent' / 'reset') change the relative phases of the dwells (phase jumps at the dwell
boundaries), hence the cross terms between neighbouring kernels, and nothing else (the kernel of each dwell is identical).

SIGNALS OF A WHOLE NUMBER OF REPETITIONS. A record of K whole repetitions (fs T_rep an integer M, N = K M) has its DFT bins at
m / (K T_rep). If the signal is T_rep-periodic (phase advance per repetition a whole number of cycles in the representation used) its
lines at m / T_rep fall exactly on every K-th bin: a rectangular window then shows NO leakage for the line positions; if the phase
advance is a non-integer number of cycles, the signal is only QUASI-periodic, s_hat(t + T_rep) = exp(j 2 pi nu) s_hat(t), the lines sit
at (m + nu) / T_rep and are NOT bin-centred. A record that is NOT a whole number of repetitions truncates a repetition: the lines are
smeared by the Dirichlet / window kernel of the truncated record (leakage), the line positions m / T_rep fall between bins.

KINDS (project vocabulary): deterministic_value, bound, estimate, indicator, parameter, coordinate, representation, realization,
model_prediction. EXACT relation / MODEL approximation / NUMERICAL discretization / EDUCATIONAL simplification are stated per item below.
  EXACT: Parseval of the periodogram, bin normalisation, envelope <-> RF identity on the same time grid, zero-padding invariance.
  NUMERICAL: FFT rounding ~ eps log2 N, phase rounding ~ eps |phi| (reported as a SCALE, not a bound), aliasing of the sampled line series.
  MODEL: the stationary-phase band density A^2 / (2 B) of a long linear chirp (valid for B T_c >> 1 only).
  EDUCATIONAL: no phase noise, no amplitude modulation, ideal VCO and ideal instantaneous resets (as in waveform.py).

LITERATURE STATUS (nothing copied; build_ext/E1/IMPLEMENTATION_NOTES.md). Richards 2nd ed. PDF pp. 266-267 (text layer read): the
magnitude spectrum of an LFM waveform becomes rectangular as the time-bandwidth product grows (qualitative; Figure 4.24 not visually
verified). Jankiraman PDF p. 46 (printed p. 27, section 2.4) gives the Fresnel-integral form of the LFM spectrum; its equation glyphs are mangled in the text layer
= NEEDS_VISUAL_VERIFICATION and are NOT used: the closed form used by the tests is DERIVED in-project and checked against scipy.special.fresnel.
Everything quantitative here is DERIVED with an independent oracle in tests/test_ext_e1_*.py.

Public API (stable once tested; also listed in __all__): WaveSpectrumRefusal, SignalSpectrum, LineSpectrum, BandPower, OccupiedBandwidth,
StationaryPhasePrediction, signal_spectrum, spectrum_of_chirp_repetition, line_spectrum, power_in_band, occupied_bandwidth,
stationary_phase_prediction, baseband_carrier.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import dsp_spectrum as _sp
from . import dsp_window as _win
from . import waveform as _wf

__all__ = ["WaveSpectrumRefusal", "SignalSpectrum", "LineSpectrum", "BandPower", "OccupiedBandwidth", "StationaryPhasePrediction",
           "signal_spectrum", "spectrum_of_chirp_repetition", "line_spectrum", "power_in_band", "occupied_bandwidth",
           "stationary_phase_prediction", "baseband_carrier"]

LABEL = "SYNTHETIC"
SCOPE = ("E1 spectrum interface of the CW / sawtooth / triangle / SFCW generators: sampled record -> amplitude spectrum, PSD, "
         "band power, occupied bandwidth, line spectra; representations rf / envelope / baseband; no new generator, no new FFT; "
         "no phase noise, no hardware claim")
REPRESENTATIONS = ("rf", "envelope", "baseband")
BASEBAND_CONVENTIONS = ("band_centre", "f_min")
AXES = ("auto", "rf_equivalent")
MIN_SAMPLES = _win.MIN_WINDOW_LENGTH          # numerical-domain bound of the windows (8)
MAX_SAMPLES = 1 << 22                          # modelling / memory bound, not a physical statement
MAX_PAD_FACTOR = 1 << 12
WHOLE_REP_RTOL = 64.0 * float(np.finfo(float).eps)   # decimal-intent tolerance of fs T_rep == integer (same spirit as waveform 1.3)
MODEL_MIN_TIME_BANDWIDTH = 100.0               # B Tc below which the stationary-phase density is reported NOT_EVALUATED (policy, see below)
_N_REF_MAINLOBE = 8192                        # window length used to evaluate the -3 dB width of very long records
_EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi

UNITS = MappingProxyType({
    "freq_hz": "Hz", "freq_rel_hz": "Hz", "amplitude_spectrum_v": "V (peak amplitude of a bin-centred tone)",
    "complex_amplitude_v": "V", "psd_v2_per_hz": "V^2/Hz", "total_power_v2": "V^2", "enbw_hz": "Hz",
    "mainlobe_3db_hz": "Hz", "bin_spacing_hz": "Hz (1 / T_obs)", "grid_spacing_hz": "Hz (fs / n_fft)", "t_obs_s": "s",
    "fs_hz": "Hz", "f_c_hz": "Hz", "phase_rounding_scale_rad": "rad", "repetition_phase_cycles": "cycles",
    "power_v2": "V^2", "bandwidth_hz": "Hz", "coefficient_v": "V", "amplitude_v": "V", "line_power_v2": "V^2",
    "density_v2_per_hz": "V^2/Hz", "aliasing_estimate_v": "V",
    # fields added so that EVERY numeric field of every result object has a unit and a kind (project pattern)
    "phi0_rad": "rad", "n_samples": "samples", "n_fft": "samples", "zero_pad_factor": "dimensionless", "t0_s": "s", "t_rep_s": "s",
    "coherent_gain": "dimensionless", "enbw_bins": "bins (1 / T_obs)", "n_reps_in_record": "repetitions",
    "n_whole_repetitions": "repetitions", "samples_per_repetition": "samples", "line_spacing_hz": "Hz (1 / T_rep)",
    "bins_per_line_spacing": "bins (1 / T_obs)", "f_min_hz": "Hz", "f_max_hz": "Hz", "nyquist_ratio": "dimensionless (fs / (2 f_ref))",
    "f_lo_hz": "Hz", "f_hi_hz": "Hz", "fraction_of_total": "dimensionless", "n_bins": "bins", "resolution_hz": "Hz (1 / T_obs)",
    "fraction": "dimensionless", "f_low_hz": "Hz", "f_high_hz": "Hz", "centre_hz": "Hz", "grid_uncertainty_hz": "Hz (fs / n_fft)",
    "line_index": "dimensionless (line number m)", "nu": "cycles per repetition", "period_s": "s", "samples_per_period": "samples",
    "time_bandwidth_product": "dimensionless", "ramp_power_fraction": "dimensionless", "idle_line_power_fraction": "dimensionless",
    "idle_kernel_width_hz": "Hz (1 / T_idle)", "min_time_bandwidth_product": "dimensionless"})
KINDS = MappingProxyType({
    "freq_hz": "coordinate", "freq_rel_hz": "coordinate", "amplitude_spectrum_v": "representation",
    "complex_amplitude_v": "representation", "psd_v2_per_hz": "representation", "total_power_v2": "deterministic_value",
    "enbw_hz": "deterministic_value", "mainlobe_3db_hz": "deterministic_value", "bin_spacing_hz": "parameter",
    "grid_spacing_hz": "parameter", "t_obs_s": "parameter", "fs_hz": "parameter", "f_c_hz": "parameter",
    "n_fft": "parameter", "zero_pad_factor": "parameter", "repetition_phase_cycles": "deterministic_value",
    "phase_rounding_scale_rad": "indicator", "power_v2": "deterministic_value", "fraction_of_total": "deterministic_value",
    "bandwidth_hz": "indicator", "coefficient_v": "deterministic_value", "amplitude_v": "deterministic_value",
    "line_power_v2": "deterministic_value", "aliasing_estimate_v": "estimate", "density_v2_per_hz": "model_prediction",
    "phi0_rad": "parameter", "n_samples": "parameter", "t0_s": "parameter", "t_rep_s": "parameter", "coherent_gain": "deterministic_value",
    "enbw_bins": "deterministic_value", "n_reps_in_record": "deterministic_value", "n_whole_repetitions": "deterministic_value",
    "samples_per_repetition": "deterministic_value", "line_spacing_hz": "deterministic_value",
    "bins_per_line_spacing": "deterministic_value", "f_min_hz": "parameter", "f_max_hz": "parameter", "nyquist_ratio": "indicator",
    "f_lo_hz": "parameter", "f_hi_hz": "parameter", "n_bins": "indicator", "resolution_hz": "parameter", "fraction": "parameter",
    "f_low_hz": "indicator", "f_high_hz": "indicator", "centre_hz": "indicator", "grid_uncertainty_hz": "indicator",
    "line_index": "coordinate", "nu": "deterministic_value", "period_s": "deterministic_value", "samples_per_period": "parameter",
    "time_bandwidth_product": "parameter", "ramp_power_fraction": "model_prediction", "idle_line_power_fraction": "model_prediction",
    "idle_kernel_width_hz": "model_prediction", "min_time_bandwidth_product": "parameter"})
# StationaryPhasePrediction: bandwidth_hz is the generator's sweep B (a parameter), not a measured occupied bandwidth (indicator)
KINDS_PREDICTION = MappingProxyType({**KINDS, "bandwidth_hz": "parameter"})
CONVENTIONS = MappingProxyType({
    "time_grid": "t_k = t0 + k / fs (the same float expression as Stage 7), k = 0 .. N-1",
    "dft": "X[k] = sum x[n] w[n] exp(-j 2 pi k n / n_fft) (dsp_spectrum); window applied BEFORE zero padding",
    "amplitude": "|X| / sum(w); one-sided (rf) doubles all bins except DC and Nyquist: a bin-centred tone of peak amplitude A reads A",
    "psd": "|X|^2 / (fs sum(w^2)) V^2/Hz; sum(psd) fs / n_fft = sum|x w|^2 / sum(w^2) EXACTLY (Parseval)",
    "envelope": "s_hat = A exp(j (phi - 2 pi f_c t)); line of z at +(f - f_c); positive offset = higher RF frequency",
    "rf_vs_envelope": "one-sided |S_rf(f_c + f)| = |S_env(f)|; PSD_rf(f_c + f) = PSD_env(f) / 2 (negligible mirror overlap)",
    "band_power": "sum of PSD bins whose CENTRE lies in the closed band [f_lo, f_hi] times fs / n_fft",
    "occupied_bandwidth": "edges at the (1-p)/2 and (1+p)/2 quantiles of the cumulative PSD power (piecewise-linear within a bin)",
    "line_series": "s_hat(t) = sum_m c_m exp(j 2 pi (m + nu) t / T_rep), nu in (-1/2, 1/2]; lines at (m + nu) / T_rep (t = 0 at a repetition start)",
})


class WaveSpectrumRefusal(ValueError):
    """A spectrum request E1 does not support, or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


# --------------------------------------------------------------------------------------------------------- validation
def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _real(v, name, *, positive=False, nonneg=False):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise WaveSpectrumRefusal(name, f"must be a finite real number, got {v!r}")
    v = float(v)
    if not math.isfinite(v):
        raise WaveSpectrumRefusal(name, f"must be finite, got {v!r}")
    if positive and not v > 0.0:
        raise WaveSpectrumRefusal(name, f"must be > 0, got {v!r}")
    if nonneg and v < 0.0:
        raise WaveSpectrumRefusal(name, f"must be >= 0, got {v!r}")
    return v


def _count(v, name, minimum):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise WaveSpectrumRefusal(name, f"must be an integer, got {v!r}")
    if int(v) < minimum:
        raise WaveSpectrumRefusal(name, f"must be >= {minimum}, got {int(v)}")
    return int(v)


def _dsp(call, *args, **kwargs):
    """Call a dsp_spectrum / dsp_window function and re-raise its refusals as WaveSpectrumRefusal (same parameter name)."""
    try:
        return call(*args, **kwargs)
    except (_sp.Stage8SpectrumRefusal, _win.Stage8WindowRefusal) as e:
        msg = str(e)
        pre = f"{e.parameter}: "
        raise WaveSpectrumRefusal(e.parameter, msg[len(pre):] if msg.startswith(pre) else msg) from e


def _kind_of(w) -> str:
    if isinstance(w, _wf.CWWaveform):
        return "cw"
    if isinstance(w, _wf.SteppedFrequencyWaveform):
        return "sfcw"
    if isinstance(w, _wf.LinearFMWaveform):
        return w.cfg.waveform
    raise WaveSpectrumRefusal("waveform", f"unsupported waveform object {type(w).__name__}: expected CWWaveform, SawtoothFMCW, "
                              "TriangleFMCW / LinearFMWaveform or SteppedFrequencyWaveform")


def _resolve_model(w, model, phi0):
    if model is None:
        model = "vco"
    if not isinstance(model, str):
        raise WaveSpectrumRefusal("model", f"must be a string, got {model!r}")
    phi0 = _real(phi0, "phi0_rad")
    try:
        w.phase(np.array([0.0]), model=model, phi0=phi0)
    except (ValueError, TypeError) as e:
        raise WaveSpectrumRefusal("model", f"phase model {model!r} refused by the generator: {e}") from e
    return model, phi0


def _resolve_fc(w, representation, f_c_hz, convention):
    if representation not in REPRESENTATIONS:
        raise WaveSpectrumRefusal("representation", f"must be one of {REPRESENTATIONS}, got {representation!r}")
    if representation == "rf":
        if f_c_hz is not None:
            raise WaveSpectrumRefusal("f_c_hz", "the 'rf' representation has no reference carrier (axis is absolute RF)")
        return None, "none (absolute RF)"
    if representation == "envelope":
        if f_c_hz is None:
            raise WaveSpectrumRefusal("f_c_hz", "the 'envelope' representation needs a user-chosen reference carrier f_c [Hz]")
        return _real(f_c_hz, "f_c_hz", nonneg=True), "user-chosen"
    if f_c_hz is not None:
        raise WaveSpectrumRefusal("f_c_hz", "the 'baseband' representation takes f_c from baseband_convention; use 'envelope' "
                                  "for a user-chosen carrier")
    if convention not in BASEBAND_CONVENTIONS:
        raise WaveSpectrumRefusal("baseband_convention", f"must be one of {BASEBAND_CONVENTIONS}, got {convention!r}")
    if convention == "band_centre":
        return 0.5 * (float(w.f_min) + float(w.f_max)), "band_centre = (f_min + f_max) / 2"
    return float(w.f_min), "f_min"


def baseband_carrier(waveform, convention: str = "band_centre") -> float:
    """f_c [Hz] of the 'baseband' representation: 'band_centre' (f_min + f_max)/2 or 'f_min'. (DEFINITION, not a result.)"""
    _kind_of(waveform)
    f_c, _ = _resolve_fc(waveform, "baseband", None, convention)
    return f_c


def _guard(w, representation, fs, f_c, strict):
    """(status, nyquist_ratio, f_ref_hz). Refuses (strict) when the sampling condition fails."""
    f_min, f_max = float(w.f_min), float(w.f_max)
    if representation == "rf":
        half, name = f_max, "f_max"
    else:
        half, name = max(abs(f_min - f_c), abs(f_max - f_c)), "max|f - f_c|"
    violated = not (fs > 2.0 * half)
    if violated and strict:
        if representation == "rf":
            try:                                   # the authoritative Stage 1 rule and message
                _wf.sampling_guard(np.array([0.0, 1.0 / fs]), fs, f_max, True)
            except ValueError as e:
                raise WaveSpectrumRefusal("fs_hz", f"RF-rate sampling refused by the Stage 1 sampling_guard ({e}); use the "
                                          "'envelope' / 'baseband' representation, or strict=False for an aliasing demonstration") from e
        raise WaveSpectrumRefusal("fs_hz", f"fs = {fs:.6g} Hz <= 2 {name} = {2.0 * half:.6g} Hz: the complex envelope would alias "
                                  "(strict=False only for a deliberate aliasing demonstration)")
    ratio = math.inf if half == 0.0 else fs / (2.0 * half)
    status = ("SATISFIED" if not violated else
              f"VIOLATED - ALIASING DEMONSTRATION (strict=False): fs / (2 {name}) = {ratio:.4g} <= 1")
    return status, ratio, half


def _resolve_window(window, n):
    if window is None:
        window = "rectangular"
    if isinstance(window, str):
        if window not in _win.WINDOW_NAMES:
            raise WaveSpectrumRefusal("window", f"unknown window {window!r}; supported: {_win.WINDOW_NAMES} or an ndarray of length N")
        return window, _dsp(_win.make_window, window, n)
    # A user-supplied array is checked BEFORE any cast to float (same rules as dsp_spectrum, which would refuse it later): a masked
    # array, a complex / bool / string / object array and non-finite values are refused, never coerced (no silent fallback).
    if np.ma.isMaskedArray(window):
        raise WaveSpectrumRefusal("window", "a masked array is refused (masked samples are never filled, ignored or interpolated)")
    try:
        w = np.asarray(window)
    except (ValueError, TypeError) as e:
        raise WaveSpectrumRefusal("window", f"cannot be read as a numeric array ({e})") from e
    if np.iscomplexobj(w) or w.dtype == bool or not np.issubdtype(w.dtype, np.number):
        raise WaveSpectrumRefusal("window", f"must be a real numeric ndarray, got dtype {w.dtype} (complex, bool, string and object "
                                  "arrays are refused, never cast)")
    if w.ndim != 1 or w.size != n:
        raise WaveSpectrumRefusal("window", f"a window array must be 1-D of the record length N = {n}")
    w = np.asarray(w, dtype=float)
    if not np.all(np.isfinite(w)):
        raise WaveSpectrumRefusal("window", "must be finite (NaN / inf refused, never replaced)")
    return "custom", w


def _record_length(w, fs, n_samples, n_reps):
    T = float(w.T_rep)
    if n_samples is not None and n_reps is not None:
        raise WaveSpectrumRefusal("n_reps", "give n_samples OR n_reps, not both")
    if n_samples is None and n_reps is None:
        if math.isfinite(T):
            n_reps = 1
        else:
            raise WaveSpectrumRefusal("n_samples", "a CW record has no repetition: give n_samples")
    if n_reps is not None:
        k = _count(n_reps, "n_reps", 1)
        if not math.isfinite(T):
            raise WaveSpectrumRefusal("n_reps", "CW has no repetition (T_rep = inf): give n_samples")
        M = fs * T
        Mr = round(M)
        if Mr < 1 or abs(M - Mr) > WHOLE_REP_RTOL * M:
            raise WaveSpectrumRefusal("fs_hz", f"fs T_rep = {M:.12g} is not an integer: a record of whole repetitions on the "
                                      "uniform grid is impossible (the grid would slide against the repetitions); change fs or "
                                      "give n_samples to accept a record that is not a whole number of repetitions")
        n = k * int(Mr)
    else:
        n = _count(n_samples, "n_samples", MIN_SAMPLES)
    if n < MIN_SAMPLES:
        raise WaveSpectrumRefusal("n_samples", f"record of {n} samples is shorter than the minimum {MIN_SAMPLES}")
    if n > MAX_SAMPLES:
        raise WaveSpectrumRefusal("n_samples", f"record of {n} samples exceeds the modelling bound {MAX_SAMPLES}")
    return n


def _samples(w, representation, t, A, model, phi0, f_c, fs, strict):
    """The sampled record. rf: Waveform.signal (guarded); envelope: A exp(j (phase - 2 pi f_c t)) with Waveform.phase."""
    try:
        if representation == "rf":
            return np.asarray(w.signal(t, A=A, model=model, fs=fs, strict=strict, phi0=phi0), dtype=float)
        phi = w.phase(t, model=model, phi0=phi0)
        return A * np.exp(1j * (phi - TWO_PI * (f_c * t)))
    except (ValueError, TypeError) as e:
        if isinstance(e, WaveSpectrumRefusal):
            raise
        raise WaveSpectrumRefusal("waveform", f"the generator refused this record: {e}") from e


def _repetition_phase(w, model, phi0, f_c_eff, t0, kind):
    """(nu, constant, periodic): phase advance per repetition in cycles, relative to the carrier f_c_eff (0 for 'rf').

    Delta(t) = [phase(t + T_rep) - phase(t)] / (2 pi) - f_c_eff T_rep is evaluated with the generator's own phase at instants spread
    over one repetition (mid-cell instants, so no instant sits on a segment boundary). `constant` is True iff exp(j 2 pi Delta(t))
    is the same for all of them within 64 times the rounding SCALE eps max|phase| (so s_hat(t + T_rep) = exp(j 2 pi nu) s_hat(t));
    `periodic` additionally needs nu = 0 (mod 1): the signal itself repeats. For a signal that is not constant, nu is None."""
    T = float(w.T_rep)
    if not math.isfinite(T):
        return None, None, None
    J = 2048 if kind != "sfcw" else int(min(65536, max(2048, 4 * w.N)))
    te = t0 + (np.arange(J) + 0.5) / J * T
    p1 = w.phase(te + T, model=model, phi0=phi0)
    p0 = w.phase(te, model=model, phi0=phi0)
    delta = (p1 - p0) / TWO_PI - f_c_eff * T
    z = np.exp(1j * TWO_PI * delta)
    zm = np.mean(z)
    scale = _EPS * max(float(np.max(np.abs(p1))), TWO_PI * abs(f_c_eff) * float(np.max(te + T)), 1.0)
    tol = 64.0 * scale
    if abs(zm) < 0.5:
        return None, False, False
    zu = zm / abs(zm)
    spread = float(np.max(np.abs(np.angle(z * np.conj(zu)))))
    constant = spread <= tol
    if not constant:
        return None, False, False
    nu = float(np.angle(zu) / TWO_PI)                      # (-1/2, 1/2]; nu = -1/2 within rounding is snapped to +1/2 (one convention)
    if nu < -0.5 + tol / TWO_PI:
        nu += 1.0
    nu = min(nu, 0.5)
    periodic = abs(nu) * TWO_PI <= tol
    return nu, True, periodic


# --------------------------------------------------------------------------------------------------------- result objects
@dataclass(frozen=True)
class SignalSpectrum:
    """Spectrum of a sampled record of a generator (E1). SYNTHETIC. See the module docstring for every convention.

    freq_hz is the reported axis (axis_kind says which: absolute RF, offset from f_c, or RF-equivalent f_c + f); freq_rel_hz is the
    offset from f_c (the absolute RF axis for 'rf'). amplitude_spectrum_v: |DFT| / sum(w) (one-sided for 'rf': a bin-centred tone of
    peak amplitude A reads A); psd_v2_per_hz: modified periodogram; total_power_v2 = sum(psd) fs / n_fft = sum|x w|^2 / sum(w^2)
    EXACTLY (window-weighted mean power of the record). bin_spacing_hz = 1 / T_obs is the RESOLUTION CELL; grid_spacing_hz = fs / n_fft
    is NOT a resolution. mainlobe_3db_hz is the window's -3 dB width in Hz for this T_obs (zero padding never changes it).
    Repetition fields are None for CW. repetition_phase_cycles = nu with s_hat(t + T_rep) = exp(j 2 pi nu) s_hat(t) (None when the phase
    advance is not constant, e.g. SFCW 'coherent' with non-integer f_k T_rep)."""
    waveform_name: str
    waveform_kind: str
    model: str
    phi0_rad: float
    amplitude_v: float
    representation: str
    f_c_hz: object
    f_c_convention: str
    axis_kind: str
    freq_hz: np.ndarray
    freq_rel_hz: np.ndarray
    amplitude_spectrum_v: np.ndarray
    complex_amplitude_v: np.ndarray
    psd_v2_per_hz: np.ndarray
    onesided: bool
    total_power_v2: float
    window_name: str
    coherent_gain: float
    enbw_bins: float
    enbw_hz: float
    mainlobe_3db_hz: float
    fs_hz: float
    n_samples: int
    n_fft: int
    zero_pad_factor: float
    t0_s: float
    t_obs_s: float
    bin_spacing_hz: float
    grid_spacing_hz: float
    resolution_statement: str
    t_rep_s: float
    n_reps_in_record: object
    n_whole_repetitions: object
    integer_repetitions: object
    samples_per_repetition: object
    line_spacing_hz: object
    bins_per_line_spacing: object
    repetition_phase_cycles: object
    repetition_constant_phase: object
    repetition_periodic: object
    record_note: str
    f_min_hz: float
    f_max_hz: float
    nyquist_ratio: float
    aliasing_guard_status: str
    strict: bool
    phase_rounding_scale_rad: float
    validity_notes: tuple
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = ("SYNTHETIC spectrum of a sampled record of an ideal generator (no phase noise). A spectrum of a finite record "
                          "is not the spectrum of the infinite signal; swept signals are not band-limited to [f_min, f_max]. "
                          "Not a measurement, no hardware claim.")


@dataclass(frozen=True)
class BandPower:
    """Power of a record inside a closed band of the reported axis (sum of PSD bins whose centre lies in it). indicator of THIS record:
    spectral leakage from outside the band and bin granularity (fs / n_fft) are included, not corrected."""
    f_lo_hz: float
    f_hi_hz: float
    power_v2: float
    fraction_of_total: float
    total_power_v2: float
    n_bins: int
    grid_spacing_hz: float
    resolution_hz: float
    onesided: bool
    note: str
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    label: str = LABEL
    scope: str = SCOPE


@dataclass(frozen=True)
class OccupiedBandwidth:
    """Width containing a fraction p of the total power of the RECORD (the (1-p)/2 tails excluded on each side). It is a measurement of
    this record under the stated convention, NOT a regulatory definition. Edges are accurate to the bin grid (grid_uncertainty_hz) and
    are limited physically by the resolution cell 1 / T_obs and the window skirts."""
    fraction: float
    f_low_hz: float
    f_high_hz: float
    bandwidth_hz: float
    centre_hz: float
    grid_uncertainty_hz: float
    resolution_hz: float
    total_power_v2: float
    note: str
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    label: str = LABEL
    scope: str = SCOPE


@dataclass(frozen=True)
class LineSpectrum:
    """Fourier-series lines of an exactly periodic (or quasi-periodic, envelope only) repetition, or the single analytic line of a CW.

    coefficient_v: complex c_m of s_hat(t) = sum_m c_m exp(j 2 pi (m + nu) t / T_rep) ('envelope' / 'baseband'), or the complex Fourier
    coefficient of the real signal for 'rf' (c_{-m} = conj(c_m); the one-sided list holds m >= 0). amplitude_v: |c_m| ('envelope'),
    or the one-sided PEAK amplitude of the sinusoid at that line ('rf': 2 |c_m|, DC and Nyquist undoubled). line_power_v2: mean power
    carried by the line (envelope |c|^2; rf amplitude^2 / 2, DC amplitude^2). exact_analytic is True for the CW line (closed form);
    otherwise the coefficients are the DFT of exactly one repetition divided by M (EXACT for a record that is the aliased series,
    NUMERICAL: they equal the true c_m plus the aliased lines c_{m + l M}; aliasing_estimate_v is the largest difference between this
    series and the SAME series computed at 2 fs (self-convergence ESTIMATE, None = not evaluated because 2 fs exceeds MAX_SAMPLES; it
    is an estimate of the error of the fs series, not a bound: it assumes the error falls with fs, true here because the
    spectral tails of the ideal generators decay as a power of the line index)."""
    waveform_name: str
    waveform_kind: str
    model: str
    representation: str
    f_c_hz: object
    axis_kind: str
    freq_hz: np.ndarray
    freq_rel_hz: np.ndarray
    line_index: np.ndarray
    coefficient_v: np.ndarray
    amplitude_v: np.ndarray
    line_power_v2: np.ndarray
    total_power_v2: float
    nu: float
    period_s: object
    exactly_periodic: bool
    exact_analytic: bool
    fs_hz: object
    samples_per_period: object
    aliasing_estimate_v: object
    structure_note: str
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = ("SYNTHETIC ideal generator, no phase noise. Lines of an infinite repetition; a finite record smears them with "
                          "the window / Dirichlet kernel. Not a measurement.")


@dataclass(frozen=True)
class StationaryPhasePrediction:
    """MODEL (stationary phase, long linear chirp): the repeated sweep spreads its power uniformly over [f_lo, f_hi] with the one-sided RF
    density A^2 / (2 B) ('rf') or the two-sided envelope density A^2 / B, times the sweep duty Tc / T_rep. Valid for B T_c >> 1 and a
    time-averaged (many-bin) density: it does NOT describe the Fresnel ripple, the band-edge skirts, the idle segment of a sawtooth with
    idle time or any line structure.

    idle_line_power_fraction = T_idle / T_rep is the share of the power carried by the IDLE segment, a gated tone at f_min (= f0): its
    power is spread over a kernel of width about 1 / T_idle = idle_kernel_width_hz (None without idle time), so it is a narrow LINE only
    when 1 / T_idle is much smaller than the other widths of the scene (the field name is kept for API stability). The sweep ramp's
    band-edge content mixes into the same neighbourhood.

    model_validity_status is machine-readable: 'MODEL_APPLICABLE' when B Tc >= min_time_bandwidth_product (= MODEL_MIN_TIME_BANDWIDTH,
    a stated POLICY threshold, EMPIRICAL: the relative Fresnel ripple scale 2.5 / sqrt(B Tc) is then <= 25 %, scaling DERIVED from the
    Fresnel asymptotics, constant measured in the tests), else 'NOT_EVALUATED: ...' (the density_v2_per_hz value is still the
    formula's number but is NOT claimed to describe the spectrum)."""
    f_lo_hz: float
    f_hi_hz: float
    bandwidth_hz: float
    time_bandwidth_product: float
    density_v2_per_hz: float
    ramp_power_fraction: float
    idle_line_power_fraction: float
    idle_kernel_width_hz: object
    min_time_bandwidth_product: float
    model_validity_status: str
    representation: str
    note: str
    kinds: MappingProxyType = KINDS_PREDICTION
    units: MappingProxyType = UNITS
    label: str = LABEL
    scope: str = SCOPE


# --------------------------------------------------------------------------------------------------------- main entry point
def signal_spectrum(waveform, fs_hz, *, representation: str = "rf", n_samples=None, n_reps=None, t0_s: float = 0.0,
                    amplitude_v: float = 1.0, model=None, phi0_rad: float = 0.0, f_c_hz=None,
                    baseband_convention: str = "band_centre", window=None, n_fft=None, pad_factor=None,
                    axis: str = "auto", strict: bool = True) -> SignalSpectrum:
    """Spectrum of a sampled record of `waveform` (see the module docstring). Record: n_samples OR n_reps whole repetitions (default one
    repetition for a repeating waveform; CW needs n_samples). Everything unsupported is REFUSED with WaveSpectrumRefusal(.parameter).

    The record has the DURATION of whole repetitions when n_reps is used; it starts at t0_s, which need not be a multiple of T_rep (a
    periodic signal is unaffected; the composition fields count duration, not alignment to the first repetition boundary).
    representation 'rf' | 'envelope' (needs f_c_hz) | 'baseband' (baseband_convention). window: None / 'rectangular' / 'hann' / 'hamming' /
    'blackman' or an ndarray of length N. n_fft XOR pad_factor (n_fft = pad_factor N); padding never changes the resolution. axis 'auto'
    (absolute RF for 'rf', offset from f_c otherwise) or 'rf_equivalent' (f_c + f, envelope / baseband only)."""
    kind = _kind_of(waveform)
    fs = _real(fs_hz, "fs_hz", positive=True)
    t0 = _real(t0_s, "t0_s")
    A = _real(amplitude_v, "amplitude_v", positive=True)
    if not isinstance(strict, (bool, np.bool_)):
        raise WaveSpectrumRefusal("strict", "must be a bool")
    if axis not in AXES:
        raise WaveSpectrumRefusal("axis", f"must be one of {AXES}, got {axis!r}")
    model, phi0 = _resolve_model(waveform, model, phi0_rad)
    f_c, fc_conv = _resolve_fc(waveform, representation, f_c_hz, baseband_convention)
    if axis == "rf_equivalent" and representation == "rf":
        raise WaveSpectrumRefusal("axis", "'rf_equivalent' applies to the envelope / baseband representations ('rf' is already absolute)")
    f_c_eff = 0.0 if f_c is None else f_c
    status, ratio, _ = _guard(waveform, representation, fs, f_c_eff, strict)
    n = _record_length(waveform, fs, n_samples, n_reps)
    if n_fft is not None and pad_factor is not None:
        raise WaveSpectrumRefusal("pad_factor", "give n_fft OR pad_factor, not both")
    if pad_factor is not None:
        pf = _count(pad_factor, "pad_factor", 1)
        if pf > MAX_PAD_FACTOR:
            raise WaveSpectrumRefusal("pad_factor", f"must be <= {MAX_PAD_FACTOR}")
        n_fft = pf * n
    t = t0 + np.arange(n) / fs
    if float(np.max(np.abs(t))) >= float(waveform.t_lim):
        raise WaveSpectrumRefusal("t0_s", f"|t| reaches {float(np.max(np.abs(t))):.4g} s >= the supported domain t_lim = "
                                  f"{float(waveform.t_lim):.4g} s of this generator")
    wname, w = _resolve_window(window, n)
    x = _samples(waveform, representation, t, A, model, phi0, f_c, fs, strict)
    onesided = representation == "rf"
    amp = _dsp(_sp.amplitude_spectrum, x, fs, w, n_fft=n_fft, onesided=onesided, shifted=True)
    psd = _dsp(_sp.periodogram, x, fs, w, n_fft=n_fft, onesided=onesided, shifted=True)
    m = amp.n_fft
    rel = np.asarray(amp.freq_hz)
    if representation == "rf":
        freq, axis_kind = rel, "absolute RF frequency [Hz] (one-sided; alias axis 0 .. fs/2 if strict=False)"
    elif axis == "rf_equivalent":
        freq, axis_kind = f_c + rel, "RF-equivalent frequency f_c + f [Hz]"
    else:
        freq, axis_kind = rel, "offset f - f_c from the reference carrier [Hz]"
    total_power = float(np.sum(psd.values) * psd.grid_spacing_hz)
    n_ref = min(n, _N_REF_MAINLOBE) if wname != "custom" else n
    if wname == "custom" and n > _N_REF_MAINLOBE * 8:
        ml_bins = math.nan
    elif wname == "custom":
        ml_bins = _dsp(_win.mainlobe_width_3db_bins, w, refine=True)
    else:
        ml_bins = _dsp(_win.mainlobe_width_3db_bins, _win.make_window(wname, n_ref), refine=True)
    ml_hz = ml_bins * fs / n if math.isfinite(ml_bins) else math.nan
    ml_text = f"{ml_hz:.6g} Hz" if math.isfinite(ml_hz) else "NOT_EVALUATED (custom window longer than 65 536 samples; nan)"
    enbw_b = amp.enbw_bins
    resolution_statement = (
        f"Resolution cell 1/T_obs = {1.0 / amp.t_obs_s:.6g} Hz (T_obs = N/fs = {amp.t_obs_s:.6g} s, N = {n}); window {wname!r}: "
        f"-3 dB mainlobe width {ml_text}, ENBW {enbw_b * fs / n:.6g} Hz, coherent gain {float(np.sum(w)) / n:.6g}. "
        f"n_fft = {m} (zero-padding factor {m / n:.6g}) gives the grid spacing fs/n_fft = {fs / m:.6g} Hz, which is NOT a resolution: "
        "zero padding only samples the same DTFT more densely and never changes the -3 dB width in Hz.")
    # record composition
    T = float(waveform.T_rep)
    if math.isfinite(T):
        reps = n / (fs * T)
        rr = round(reps)
        integer = abs(reps - rr) <= WHOLE_REP_RTOL * max(reps, 1.0)
        n_whole = int(rr) if integer else int(math.floor(reps))
        spr = fs * T
        lines_hz = 1.0 / T
        bins_per_line = lines_hz / amp.resolution_hz
    else:
        reps = n_whole = integer = spr = lines_hz = bins_per_line = None
    nu, constant, periodic = _repetition_phase(waveform, model, phi0, f_c_eff, t0, kind)
    record_note = _record_note(kind, representation, fs, n, amp.t_obs_s, T, reps, integer, nu, constant, periodic, waveform, f_c_eff,
                               wname)
    notes = _validity_notes(kind, representation, model, status, strict, waveform, f_c, wname)
    scale = _EPS * TWO_PI * max(float(waveform.f_max), f_c_eff) * float(np.max(np.abs(t)))
    return SignalSpectrum(
        waveform_name=type(waveform).__name__, waveform_kind=kind, model=model, phi0_rad=phi0, amplitude_v=A,
        representation=representation, f_c_hz=f_c, f_c_convention=fc_conv, axis_kind=axis_kind, freq_hz=_ro(freq),
        freq_rel_hz=_ro(rel), amplitude_spectrum_v=_ro(amp.values), complex_amplitude_v=_ro(amp.complex_values),
        psd_v2_per_hz=_ro(psd.values), onesided=onesided, total_power_v2=total_power, window_name=wname,
        coherent_gain=float(np.sum(w)) / n, enbw_bins=enbw_b, enbw_hz=enbw_b * fs / n, mainlobe_3db_hz=ml_hz, fs_hz=fs,
        n_samples=n, n_fft=m, zero_pad_factor=m / n, t0_s=t0, t_obs_s=amp.t_obs_s, bin_spacing_hz=amp.resolution_hz,
        grid_spacing_hz=amp.grid_spacing_hz, resolution_statement=resolution_statement, t_rep_s=T, n_reps_in_record=reps,
        n_whole_repetitions=n_whole, integer_repetitions=integer, samples_per_repetition=spr, line_spacing_hz=lines_hz,
        bins_per_line_spacing=bins_per_line, repetition_phase_cycles=nu, repetition_constant_phase=constant,
        repetition_periodic=periodic, record_note=record_note, f_min_hz=float(waveform.f_min), f_max_hz=float(waveform.f_max),
        nyquist_ratio=ratio, aliasing_guard_status=status, strict=bool(strict), phase_rounding_scale_rad=scale,
        validity_notes=notes)


def spectrum_of_chirp_repetition(waveform, fs_hz, n_reps: int = 1, **kwargs) -> SignalSpectrum:
    """Spectrum of EXACTLY n_reps whole repetitions of a repeating waveform (sawtooth / triangle / SFCW). Refuses (parameter 'fs_hz') a
    sampling rate with fs T_rep not an integer (a whole-repetition record is then impossible) and refuses CW (parameter 'n_reps').
    Accepts the keyword arguments of signal_spectrum except n_samples. See signal_spectrum for the rest."""
    if "n_samples" in kwargs:
        raise WaveSpectrumRefusal("n_samples", "spectrum_of_chirp_repetition takes whole repetitions (n_reps), not a sample count")
    return signal_spectrum(waveform, fs_hz, n_reps=n_reps, **kwargs)


def _record_note(kind, representation, fs, n, t_obs, T, reps, integer, nu, constant, periodic, w, f_c_eff, wname):
    if kind == "cw":
        f0 = float(w.f0)
        x = (f0 - f_c_eff) * t_obs
        frac = x - round(x)
        if abs(frac) <= 1e-9 * max(1.0, abs(x)):
            return ("CW record: the tone completes a whole number of cycles in T_obs (bin-centred): no leakage for a rectangular "
                    "window, the tone reads A at its bin.")
        return (f"CW record: the tone is {frac:+.6g} bins off the nearest bin centre (x = (f0 - f_c) T_obs = {x:.9g}): leakage and "
                f"scalloping (rectangular window: up to 20 log10(2/pi) = -3.92 dB at 0.5 bin) in the peak reading; window {wname!r}.")
    if integer:
        s = (f"Record = {int(round(reps))} whole repetition(s) ({n} samples, fs T_rep = {fs * T:.12g}). ")
        if periodic:
            return s + ("The signal is T_rep-periodic in this representation: its lines at m / T_rep sit exactly on every "
                        f"{int(round(reps))}-th DFT bin, so a rectangular window shows no leakage at the line positions.")
        if constant:
            return s + (f"The signal is only QUASI-periodic (phase advance nu = {nu:+.9g} cycles per repetition, s_hat(t + T_rep) = "
                        "exp(j 2 pi nu) s_hat(t)): its lines sit at (m + nu) / T_rep, NOT on DFT bins, so even a whole number of "
                        "repetitions leaks (rectangular window).")
        return s + ("The phase advance per repetition is NOT constant (e.g. SFCW 'coherent' with non-integer f_k T_rep): the signal is "
                    "not periodic, the repetitions differ, lines do not repeat exactly.")
    return (f"Record = {reps:.6g} repetitions: NOT a whole number (fractional part {reps - math.floor(reps):.6g}). The record truncates a "
            "repetition: the line positions m / T_rep fall between DFT bins and the lines are smeared by the window / Dirichlet kernel of "
            "the truncated record (leakage); the amplitude reading of a line depends on its offset from the nearest bin.")


def _validity_notes(kind, representation, model, status, strict, w, f_c, wname):
    notes = [
        "Resolution is 1/T_obs; zero padding never improves it.",
        f"Aliasing guard: {status}.",
    ]
    if representation == "rf":
        notes.append("'rf': real signal at RF rate, one-sided; the Stage 1 sampling_guard (fs > 2 f_max) applies (strict=True).")
    else:
        notes.append("Envelope / baseband: computed with Waveform.phase minus 2 pi f_c t; the phase carries rounding ~ eps |phi| "
                     "(phase_rounding_scale_rad); one-sided RF amplitude equals |S_env| and RF PSD equals PSD_env / 2 only where the "
                     "mirrored negative-frequency image is negligible.")
    if kind in ("sawtooth", "triangle"):
        notes.append("A swept signal is NOT band-limited to [f_min, f_max]: Fresnel ripple, edge skirts ~ 1/(distance to the band edge); "
                     "an accepted fs lowers aliasing, it does not exclude it.")
        if kind == "sawtooth" and float(w.cfg.T_idle) > 0.0:
            notes.append("Sawtooth with idle time: the idle segment holds f0 (a gated tone at f_min) and carries the fraction T_idle / "
                         "T_rep of the power, spread over a kernel about 1 / T_idle wide (a narrow line only when 1 / T_idle is much "
                         "smaller than the other widths of the scene; the ramp's band-edge content mixes into the same neighbourhood).")
        if model == "reset":
            notes.append("Phase model 'reset': phase jumps at every repetition (broadband content, not a physical oscillator).")
    if kind == "sfcw":
        notes.append("SFCW is a LINE structure at f0 + k df with dwell-limited kernel width ~ 1/T_step (a record of N dwells has "
                     "resolution cell 1/(N T_step)); it is not a continuous band. Phase model changes the relative dwell phases only.")
    if kind == "cw":
        notes.append("CW: a single line; every other bin is leakage of the finite record (window skirts).")
    if not strict:
        notes.append("strict=False: the sampling condition was not enforced; if the status above says VIOLATED the displayed spectrum is "
                     "an ALIASED view (aliasing demonstration), not the spectrum of the signal.")
    return tuple(notes)


# --------------------------------------------------------------------------------------------------------- helpers on spectra
def power_in_band(spec: SignalSpectrum, f_lo_hz: float, f_hi_hz: float) -> BandPower:
    """Power of the record inside the closed band [f_lo, f_hi] of the REPORTED axis (spec.freq_hz): sum of the PSD bins whose centre lies
    in the band times fs / n_fft. Sum over all bins = total_power_v2 EXACTLY (Parseval). Refuses f_lo > f_hi and a band that contains no
    bin centre (parameter 'f_lo_hz': the band is narrower than the grid; widen it or use zero padding)."""
    if not isinstance(spec, SignalSpectrum):
        raise WaveSpectrumRefusal("spec", "must be a SignalSpectrum")
    lo, hi = _real(f_lo_hz, "f_lo_hz"), _real(f_hi_hz, "f_hi_hz")
    if lo > hi:
        raise WaveSpectrumRefusal("f_lo_hz", f"f_lo = {lo!r} > f_hi = {hi!r}")
    f = spec.freq_hz
    sel = (f >= lo) & (f <= hi)
    nb = int(np.count_nonzero(sel))
    if nb == 0:
        raise WaveSpectrumRefusal("f_lo_hz", f"no bin centre inside [{lo!r}, {hi!r}] (grid spacing {spec.grid_spacing_hz:.6g} Hz)")
    p = float(np.sum(spec.psd_v2_per_hz[sel]) * spec.grid_spacing_hz)
    tot = spec.total_power_v2
    return BandPower(f_lo_hz=lo, f_hi_hz=hi, power_v2=p, fraction_of_total=p / tot if tot > 0 else math.nan, total_power_v2=tot,
                     n_bins=nb, grid_spacing_hz=spec.grid_spacing_hz, resolution_hz=spec.bin_spacing_hz, onesided=spec.onesided,
                     note="bins whose centre lies in the closed band; leakage from outside the band (window skirts) and the grid "
                          "granularity are included, not corrected; indicator of THIS record")


def occupied_bandwidth(spec: SignalSpectrum, fraction: float = 0.99) -> OccupiedBandwidth:
    """Occupied bandwidth of the record: the width between the (1-p)/2 and (1+p)/2 quantiles of the cumulative PSD power (p = fraction),
    i.e. (1-p)/2 of the total power excluded below and above, edges interpolated linearly within a bin (bin edges at f +- fs / (2 n_fft)).
    It is a MEASUREMENT of this record under this convention, not a regulatory definition (no standard is asserted). Resolution of the
    result: the grid spacing (numerical) and the physical resolution 1 / T_obs plus window skirts."""
    if not isinstance(spec, SignalSpectrum):
        raise WaveSpectrumRefusal("spec", "must be a SignalSpectrum")
    p = _real(fraction, "fraction")
    if not (0.0 < p < 1.0):
        raise WaveSpectrumRefusal("fraction", f"must satisfy 0 < p < 1, got {p!r}")
    d = spec.grid_spacing_hz
    P = spec.psd_v2_per_hz * d
    tot = float(np.sum(P))
    if not tot > 0.0:
        raise WaveSpectrumRefusal("spec", "the record has no power")
    C = np.cumsum(P)

    def edge(target):
        j = int(min(np.searchsorted(C, target, side="left"), C.size - 1))
        prev = float(C[j - 1]) if j > 0 else 0.0
        fr = (target - prev) / float(P[j]) if P[j] > 0 else 0.0
        return float(spec.freq_hz[j]) - 0.5 * d + min(max(fr, 0.0), 1.0) * d

    f_lo, f_hi = edge(0.5 * (1.0 - p) * tot), edge(0.5 * (1.0 + p) * tot)
    return OccupiedBandwidth(fraction=p, f_low_hz=f_lo, f_high_hz=f_hi, bandwidth_hz=f_hi - f_lo, centre_hz=0.5 * (f_lo + f_hi),
                             grid_uncertainty_hz=d, resolution_hz=spec.bin_spacing_hz, total_power_v2=tot,
                             note="measurement of this record (cumulative-power quantiles), not a regulatory definition")


def stationary_phase_prediction(waveform, amplitude_v: float = 1.0, representation: str = "rf") -> StationaryPhasePrediction:
    """MODEL (stationary phase): density A^2 / (2 B) one-sided RF (A^2 / B envelope) over [f0, f0 + B] for a repeated linear sweep,
    scaled by the sweep duty (Tc / T_rep for a sawtooth with idle time, 1 for a triangle / no idle). DERIVATION: for x = A cos(phi) with
    f(t) sweeping B in Tc, the energy A^2 Tc / 2 spreads over B (the stationary point t_s = (f - f0) / S maps time to frequency, S = B / Tc),
    giving A^2 Tc / (2 B) per hertz of energy density, i.e. A^2 / (2 B) as a power density per repetition. Valid for B Tc >> 1 and a
    many-bin average; refuses CW / SFCW (no continuous sweep: parameter 'waveform')."""
    kind = _kind_of(waveform)
    if kind not in ("sawtooth", "triangle"):
        raise WaveSpectrumRefusal("waveform", "the stationary-phase band density is a model of the continuous linear sweeps only")
    if representation not in ("rf", "envelope", "baseband"):
        raise WaveSpectrumRefusal("representation", f"must be one of {REPRESENTATIONS}")
    A = _real(amplitude_v, "amplitude_v", positive=True)
    B, Tc, Tr = float(waveform.bandwidth), float(waveform.cfg.Tc), float(waveform.T_rep)
    duty = (Tc / Tr) if kind == "sawtooth" else 1.0
    dens = (A * A / (2.0 * B) if representation == "rf" else A * A / B) * duty
    tb = B * Tc
    t_idle = float(waveform.cfg.T_idle) if kind == "sawtooth" else 0.0
    if tb >= MODEL_MIN_TIME_BANDWIDTH:
        status = "MODEL_APPLICABLE"
    else:
        status = (f"NOT_EVALUATED: B Tc = {tb:.6g} < {MODEL_MIN_TIME_BANDWIDTH:g}; the stationary-phase density needs B Tc >> 1 "
                  "(the Fresnel ripple scale 2.5 / sqrt(B Tc) is no longer small); density_v2_per_hz is NOT claimed to describe the spectrum")
    return StationaryPhasePrediction(
        f_lo_hz=float(waveform.f_min), f_hi_hz=float(waveform.f_max), bandwidth_hz=B, time_bandwidth_product=tb,
        density_v2_per_hz=dens, ramp_power_fraction=duty, idle_line_power_fraction=1.0 - duty,
        idle_kernel_width_hz=(1.0 / t_idle if t_idle > 0.0 else None), min_time_bandwidth_product=MODEL_MIN_TIME_BANDWIDTH,
        model_validity_status=status, representation=representation,
        note="MODEL, valid for B Tc >> 1 (many-bin average); no ripple, no skirts, no idle-segment kernel, no line structure; "
             "validity status: " + status)


# --------------------------------------------------------------------------------------------------------- line spectra
def line_spectrum(waveform, fs_hz=None, *, representation: str = "envelope", f_c_hz=None,
                  baseband_convention: str = "band_centre", amplitude_v: float = 1.0, model=None, phi0_rad: float = 0.0,
                  axis: str = "auto", strict: bool = True) -> LineSpectrum:
    """Lines of a CW (analytic, one line) or of an exactly periodic / quasi-periodic repetition (Fourier series of ONE repetition).

    CW: the single line A at f0 (exact; fs_hz not used). Repeating waveform (sawtooth, triangle, SFCW): needs fs T_rep = M an integer
    (else refused, parameter 'fs_hz'); the coefficients are the DFT of exactly one repetition (dsp_spectrum) divided by M after removing
    the quasi-periodic factor exp(-j 2 pi nu t / T_rep): c_m ('envelope' / 'baseband'; lines at (m + nu) / T_rep). The 'rf' representation
    needs the REAL signal to be exactly T_rep-periodic (nu = 0, else refused, parameter 'representation'). A signal whose phase advance
    per repetition is not constant (SFCW 'coherent' with non-integer f_k T_rep) has no Fourier-series line structure at T_rep: refused
    (parameter 'model'). Numerical aliasing: see LineSpectrum.aliasing_estimate_v."""
    kind = _kind_of(waveform)
    A = _real(amplitude_v, "amplitude_v", positive=True)
    if axis not in AXES:
        raise WaveSpectrumRefusal("axis", f"must be one of {AXES}, got {axis!r}")
    model, phi0 = _resolve_model(waveform, model, phi0_rad)
    f_c, _ = _resolve_fc(waveform, representation, f_c_hz, baseband_convention)
    if axis == "rf_equivalent" and representation == "rf":
        raise WaveSpectrumRefusal("axis", "'rf_equivalent' applies to the envelope / baseband representations")
    f_c_eff = 0.0 if f_c is None else f_c
    wname = type(waveform).__name__
    if kind == "cw":
        f0 = float(waveform.f0)
        if representation == "rf":
            freq = np.array([f0]); rel = freq.copy()
            c = np.array([0.5 * A * np.exp(1j * phi0)])          # coefficient of exp(+j 2 pi f0 t); the mirror line -f0 is conj
            amp_l, pw, tot = np.array([A]), np.array([0.5 * A * A]), 0.5 * A * A
            axk, period = "absolute RF frequency [Hz] (one-sided)", 1.0 / f0
        else:
            rel = np.array([f0 - f_c]); freq = f_c + rel if axis == "rf_equivalent" else rel
            c = np.array([A * np.exp(1j * phi0)])
            amp_l, pw, tot = np.array([A]), np.array([A * A]), A * A
            axk = "RF-equivalent frequency f_c + f [Hz]" if axis == "rf_equivalent" else "offset f - f_c [Hz]"
            period = 1.0 / abs(f0 - f_c) if f0 != f_c else None
        return LineSpectrum(waveform_name=wname, waveform_kind=kind, model=model, representation=representation, f_c_hz=f_c,
                            axis_kind=axk, freq_hz=_ro(freq), freq_rel_hz=_ro(rel), line_index=_ro(np.array([0])),
                            coefficient_v=_ro(c), amplitude_v=_ro(amp_l), line_power_v2=_ro(pw), total_power_v2=tot, nu=0.0,
                            period_s=period, exactly_periodic=True, exact_analytic=True, fs_hz=None, samples_per_period=None,
                            aliasing_estimate_v=None, structure_note="CW: one line (EXACT closed form); no repetition structure")
    fs = _real(fs_hz, "fs_hz", positive=True)
    status, ratio, _ = _guard(waveform, representation, fs, f_c_eff, strict)
    T = float(waveform.T_rep)
    M = fs * T
    Mr = round(M)
    if Mr < MIN_SAMPLES or abs(M - Mr) > WHOLE_REP_RTOL * M:
        raise WaveSpectrumRefusal("fs_hz", f"fs T_rep = {M:.12g} must be an integer >= {MIN_SAMPLES} (one whole repetition on the grid)")
    if Mr > MAX_SAMPLES:
        raise WaveSpectrumRefusal("fs_hz", f"fs T_rep = {Mr} exceeds the modelling bound {MAX_SAMPLES}")
    Mr = int(Mr)
    nu, constant, periodic = _repetition_phase(waveform, model, phi0, f_c_eff, 0.0, kind)
    if not constant:
        raise WaveSpectrumRefusal("model", f"phase model {model!r} of this {kind} waveform gives a phase advance per repetition that is "
                                  "not constant: the signal is not periodic or quasi-periodic with T_rep, no line structure at m / T_rep")
    if representation == "rf" and not periodic:
        raise WaveSpectrumRefusal("representation", f"the real signal is not T_rep-periodic (phase advance nu = {nu:+.9g} cycles per "
                                  "repetition): use the 'envelope' representation (quasi-periodic lines at (m + nu) / T_rep)")
    nu_used = 0.0 if representation == "rf" else float(nu)
    idx, c, amp_l = _line_series(waveform, representation, fs, Mr, f_c, A, model, phi0, nu_used, strict)
    if representation == "rf":
        freq = idx / T
        rel = freq.copy()
        pw = np.where(idx == 0, amp_l ** 2, 0.5 * amp_l ** 2)
        if Mr % 2 == 0:
            pw[-1] = amp_l[-1] ** 2
        axk = "absolute RF frequency [Hz] (one-sided)"
    else:
        rel = (idx + nu_used) / T
        freq = f_c + rel if axis == "rf_equivalent" else rel
        pw = amp_l ** 2
        axk = "RF-equivalent frequency f_c + f [Hz]" if axis == "rf_equivalent" else "offset f - f_c [Hz]"
    tot = float(np.sum(pw))
    # self-convergence ESTIMATE of the numerical (aliasing) error: the same series computed at 2 fs; lines shared by both grids
    if 2 * Mr <= MAX_SAMPLES:
        idx2, c2, amp2 = _line_series(waveform, representation, 2.0 * fs, 2 * Mr, f_c, A, model, phi0, nu_used, strict)
        if representation == "rf":
            m_hi = (Mr - 1) // 2                                   # exclude the (ill-defined, undoubled) Nyquist line
            est = float(np.max(np.abs(amp_l[: m_hi + 1] - amp2[: m_hi + 1])))
        else:
            sel = idx2 >= -(Mr // 2)
            sel &= idx2 < (Mr + 1) // 2
            est = float(np.max(np.abs(c - c2[sel])))
    else:
        est = None
    note = _line_structure_note(kind, model, waveform, nu_used, periodic)
    return LineSpectrum(waveform_name=wname, waveform_kind=kind, model=model, representation=representation, f_c_hz=f_c, axis_kind=axk,
                        freq_hz=_ro(freq), freq_rel_hz=_ro(rel), line_index=_ro(idx), coefficient_v=_ro(c), amplitude_v=_ro(amp_l),
                        line_power_v2=_ro(pw), total_power_v2=tot, nu=nu_used, period_s=T, exactly_periodic=bool(periodic),
                        exact_analytic=False, fs_hz=fs, samples_per_period=Mr, aliasing_estimate_v=est, structure_note=note)


def _line_series(w, representation, fs, Mr, f_c, A, model, phi0, nu, strict):
    """(line index m, coefficient c_m, amplitude) of ONE repetition sampled at fs (Mr samples) through dsp_spectrum.amplitude_spectrum.
    'rf': one-sided, m = 0 .. Mr // 2, c = coefficient of the real signal (undoubled), amplitude = one-sided peak amplitude.
    'envelope' / 'baseband': two-sided, m = -(Mr // 2) .. (Mr + 1) // 2 - 1, quasi-periodic factor exp(-j 2 pi nu n / Mr) removed."""
    t = np.arange(Mr) / fs
    x = _samples(w, representation, t, A, model, phi0, f_c, fs, strict)
    if representation == "rf":
        amp = _dsp(_sp.amplitude_spectrum, x, fs, None, onesided=True)
        idx = np.arange(np.asarray(amp.freq_hz).size)
        c = np.asarray(amp.complex_values).copy()
        c[1:(Mr - 1) // 2 + 1] /= 2.0                  # undo the one-sided doubling: coefficient of the real signal
        return idx, c, np.asarray(amp.values)
    xs = x * np.exp(-1j * TWO_PI * nu * np.arange(Mr) / Mr)
    amp = _dsp(_sp.amplitude_spectrum, xs, fs, None, onesided=False, shifted=True)
    c = np.asarray(amp.complex_values)
    return np.arange(-(Mr // 2), (Mr + 1) // 2), c, np.abs(c)


def _line_structure_note(kind, model, w, nu, periodic):
    base = (f"Lines at (m + nu) / T_rep, nu = {nu:+.9g}, T_rep = {float(w.T_rep):.9g} s; "
            + ("signal exactly T_rep-periodic. " if periodic else "signal only QUASI-periodic (envelope). "))
    if kind == "sfcw":
        return base + ("SFCW: line envelope = the dwell-limited kernel T_step sinc((f - f_k) T_step) of each step f_k = f0 + k df; "
                       "the phase model sets the relative dwell phases (phase jumps) only; for df T_step an integer the kernels of "
                       "other dwells vanish at f_k and |c(f_k)| = A / N exactly.")
    return base + "Chirp: line amplitudes follow the Fresnel-integral envelope of one repetition (sampled by 1 / T_rep)."
