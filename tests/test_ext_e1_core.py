"""E1 core tests: normalisation, Parseval, windows, zero padding, axes, representations, record composition, refusals.

Oracles are independent of fmcwsim.wave_spectrum: closed forms (Dirichlet kernel, cosine-series windows rebuilt with numpy), the sampled
generator output itself (fmcwsim.waveform, the accepted Stage 1 reference), scipy.optimize.brentq for the -3 dB point and exact
identities of the DFT. Every tolerance is DERIVED (justification in the test) or labelled EMPIRICAL.
"""
import dataclasses
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from fmcwsim import wave_spectrum as ws
from fmcwsim import waveform as wf

EPS = np.finfo(float).eps


def dirichlet(x, n):
    """|sin(pi x) / (N sin(pi x / N))|, the rectangular-window amplitude response at an offset of x bins (closed form)."""
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-14
    out[nz] = np.abs(np.sin(np.pi * x[nz]) / (n * np.sin(np.pi * x[nz] / n)))
    return out


def scaled_saw(t_idle=0.0):
    return wf.SawtoothFMCW(1.0e3, 4.0e3, 10e-3, t_idle)


# ------------------------------------------------------------------------------------------------ CW, normalisation, Parseval
@pytest.mark.parametrize("A", [0.7, 1.0, 2.5])
def test_cw_rf_bin_centred_tone_reads_A_at_exact_frequency(A):
    # 100 whole cycles in T_obs = 0.1 s: bin-centred; the mean of cos^2 over whole cycles is exactly A^2/2 (rounding only).
    cw = wf.CWWaveform(1000.0)
    s = ws.signal_spectrum(cw, 20000.0, n_samples=2000, amplitude_v=A)
    k = int(np.argmax(s.amplitude_spectrum_v))
    assert s.freq_hz[k] == 1000.0
    assert s.amplitude_spectrum_v[k] == pytest.approx(A, rel=1e-12)
    # all other bins are zero to rounding (whole cycles: no leakage, no image in the one-sided real spectrum)
    other = np.delete(s.amplitude_spectrum_v, k)
    assert other.max() < 1e-12 * A
    assert s.total_power_v2 == pytest.approx(A * A / 2.0, rel=1e-12)


@pytest.mark.parametrize("window", [None, "hann", "hamming", "blackman"])
def test_parseval_total_power_equals_time_domain_sum_for_any_window(window):
    # EXACT identity: sum(psd) fs/n_fft = sum|x w|^2 / sum(w^2). The record is taken from the Stage 1 generator itself;
    # w is rebuilt here from the cosine series with numpy (independent of dsp_window). Rounding ~ eps log2 N -> rel 1e-11.
    saw = scaled_saw(2.25e-3)
    fs, n = 80000.0, 1500                      # 1.53 repetitions: a non-trivial record
    x = saw.signal(np.arange(n) / fs, fs=fs)
    k = np.arange(n)
    ser = {None: (1.0,), "hann": (0.5, 0.5), "hamming": (0.54, 0.46), "blackman": (0.42, 0.5, 0.08)}[window]
    w = sum(((-1) ** m) * a * np.cos(2 * np.pi * m * k / n) for m, a in enumerate(ser))
    ref = np.sum((x * w) ** 2) / np.sum(w ** 2)
    for pad in (1, 3):
        s = ws.signal_spectrum(saw, fs, n_samples=n, window=window, pad_factor=pad)
        assert s.total_power_v2 == pytest.approx(ref, rel=1e-11)
        assert s.window_name == (window or "rectangular")


@pytest.mark.parametrize("window,cg,enbw", [("rectangular", 1.0, 1.0), ("hann", 0.5, 1.5),
                                            ("hamming", 0.54, (0.54 ** 2 + 0.46 ** 2 / 2) / 0.54 ** 2),
                                            ("blackman", 0.42, (0.42 ** 2 + 0.5 ** 2 / 2 + 0.08 ** 2 / 2) / 0.42 ** 2)])
def test_window_gain_enbw_and_bin_centred_reading(window, cg, enbw):
    # Coherent gain a0 and ENBW (a0^2 + sum a_m^2 / 2) / a0^2 are exact cosine-series identities for the periodic window
    # (N > 2M); the tone amplitude reads A for ANY window (coherent-gain normalisation). rel 1e-10: sums of N terms.
    cw = wf.CWWaveform(1000.0)
    A, fs, n = 1.3, 20000.0, 2000
    s = ws.signal_spectrum(cw, fs, n_samples=n, amplitude_v=A, window=window, representation="baseband")
    assert s.coherent_gain == pytest.approx(cg, rel=1e-12)
    assert s.enbw_bins == pytest.approx(enbw, rel=1e-12)
    assert s.enbw_hz == pytest.approx(enbw * fs / n, rel=1e-12)
    assert s.amplitude_spectrum_v.max() == pytest.approx(A, rel=1e-10)      # complex baseband tone at 0 Hz (bin-centred)


def test_off_bin_tone_reading_is_the_dirichlet_closed_form():
    # Complex envelope tone 100.5 bins above f_c: one bin pair straddles it; reading = A |D(0.5)| exactly (no image in a
    # two-sided complex spectrum). 20 log10(2/pi) = -3.92 dB is the N -> inf limit; the finite-N closed form is used.
    n, fs = 2000, 20000.0
    cw = wf.CWWaveform(1000.0 + 100.5 * fs / n)
    s = ws.signal_spectrum(cw, fs, representation="envelope", f_c_hz=1000.0, n_samples=n)
    assert s.amplitude_spectrum_v.max() == pytest.approx(float(dirichlet(0.5, n)), rel=1e-10)
    assert "off the nearest bin" in s.record_note and "-3.92" in s.record_note
    # ... and a bin-centred tone is flagged as such
    cw2 = wf.CWWaveform(1000.0 + 100.0 * fs / n)
    s2 = ws.signal_spectrum(cw2, fs, representation="envelope", f_c_hz=1000.0, n_samples=n)
    assert "bin-centred" in s2.record_note


# ------------------------------------------------------------------------------------------------ zero padding, resolution
def test_zero_padding_never_changes_the_minus_3db_width():
    # Rectangular window, off-bin complex tone of amplitude A = 1: the main lobe is A |D(x)|; its -3 dB full width in bins is 2 x_h
    # with D(x_h) = 1/sqrt2 (brentq on the closed form: independent of dsp_window). Measured on the padded spectrum against the
    # threshold A / sqrt2 (the TRUE peak, not the sampled maximum) by linear interpolation: the crossing error per side is
    # <= (h^2 / 8) max|D''| / |D'(x_h)| with h = 1/pad bins and max|D''| <= pi^2/3 (sinc); D' from the closed form.
    n, fs = 1024, 10000.0
    xh = brentq(lambda x: float(dirichlet(x, n)) - 1 / math.sqrt(2), 0.2, 0.9, xtol=1e-14)
    dprime = abs((float(dirichlet(xh + 1e-6, n)) - float(dirichlet(xh - 1e-6, n))) / 2e-6)
    for pad in (8, 16, 64):
        cw = wf.CWWaveform(1000.0 + 77.3 * fs / n)
        s = ws.signal_spectrum(cw, fs, representation="envelope", f_c_hz=1000.0, n_samples=n, pad_factor=pad)
        a = s.amplitude_spectrum_v
        thr = 1.0 / math.sqrt(2)
        k0 = int(np.argmax(a))

        def cross(sign):
            k = k0
            while a[k + sign] >= thr:
                k += sign
            f1, f2, a1, a2 = s.freq_hz[k], s.freq_hz[k + sign], a[k], a[k + sign]
            return f1 + (a1 - thr) / (a1 - a2) * (f2 - f1)

        w_bins = (cross(+1) - cross(-1)) / (fs / n)
        h = 1.0 / pad
        tol_bins = 2 * (h * h / 8.0) * (math.pi ** 2 / 3.0) / dprime
        assert abs(w_bins - 2 * xh) < tol_bins, (pad, w_bins, 2 * xh, tol_bins)
        assert s.bin_spacing_hz == pytest.approx(fs / n, rel=1e-14)             # resolution cell unchanged by padding
        assert s.grid_spacing_hz == pytest.approx(fs / (n * pad), rel=1e-14)
        assert s.zero_pad_factor == pad
        assert s.mainlobe_3db_hz == pytest.approx(2 * xh * fs / n, rel=1e-9)    # the window field is the same closed form


def test_padded_grid_is_finer_but_resolution_cell_is_1_over_tobs():
    cw = wf.CWWaveform(1000.0)
    s1 = ws.signal_spectrum(cw, 20000.0, n_samples=2000)
    s4 = ws.signal_spectrum(cw, 20000.0, n_samples=2000, pad_factor=4)
    s_n = ws.signal_spectrum(cw, 20000.0, n_samples=2000, n_fft=6000)
    assert s1.bin_spacing_hz == s4.bin_spacing_hz == s_n.bin_spacing_hz == pytest.approx(1.0 / 0.1)
    assert s4.n_fft == 8000 and s4.zero_pad_factor == 4.0 and s_n.zero_pad_factor == 3.0
    assert s4.grid_spacing_hz == pytest.approx(2.5) and "NOT a resolution" in s4.resolution_statement
    assert s4.amplitude_spectrum_v.max() == pytest.approx(1.0, rel=1e-12)       # bin-centred: still reads A
    assert s4.total_power_v2 == pytest.approx(s1.total_power_v2, rel=1e-12)


@pytest.mark.parametrize("window", ["hann", "hamming", "blackman"])
def test_mainlobe_width_of_a_very_long_record_matches_a_shorter_one(window):
    # The -3 dB width (bins of fs/N) is a property of the window: evaluated on min(N, 8192) samples; N = 1024 vs 8192 differ by
    # O(1/N^2) relative (rectangular DERIVED: sin(pi x)/(N sin(pi x/N)) = sinc(x)(1 + (pi x)^2 / (6 N^2) + ...)); EMPIRICAL margin 1e-5.
    cw = wf.CWWaveform(1000.0)
    a = ws.signal_spectrum(cw, 20000.0, n_samples=1024, window=window)
    b = ws.signal_spectrum(cw, 20000.0, n_samples=8192, window=window)
    wa = a.mainlobe_3db_hz / a.bin_spacing_hz
    wb = b.mainlobe_3db_hz / b.bin_spacing_hz
    assert wa == pytest.approx(wb, rel=1e-5)
    assert 0.88 < wb < 2.2


# ------------------------------------------------------------------------------------------------ axes, conventions
def test_axes_envelope_baseband_and_rf_equivalent():
    saw = scaled_saw()
    assert ws.baseband_carrier(saw) == pytest.approx(3000.0)                       # (1000 + 5000) / 2
    assert ws.baseband_carrier(saw, "f_min") == 1000.0
    e = ws.signal_spectrum(saw, 20000.0, representation="envelope", f_c_hz=3000.0, n_reps=1)
    b = ws.signal_spectrum(saw, 20000.0, representation="baseband", n_reps=1)
    rf = ws.signal_spectrum(saw, 20000.0, representation="baseband", n_reps=1, axis="rf_equivalent")
    fm = ws.signal_spectrum(saw, 20000.0, representation="baseband", baseband_convention="f_min", n_reps=1)
    assert b.f_c_hz == 3000.0 and fm.f_c_hz == 1000.0
    np.testing.assert_array_equal(e.complex_amplitude_v, b.complex_amplitude_v)       # same carrier -> same spectrum
    np.testing.assert_array_equal(rf.freq_hz, 3000.0 + b.freq_hz)
    np.testing.assert_array_equal(rf.freq_rel_hz, b.freq_rel_hz)
    assert "RF-equivalent" in rf.axis_kind and "offset" in b.axis_kind
    # CW at the band centre sits at 0 Hz of its own baseband
    cwb = ws.signal_spectrum(wf.CWWaveform(1000.0), 4000.0, representation="baseband", n_samples=400)
    assert cwb.f_c_hz == 1000.0 and cwb.freq_hz[int(np.argmax(cwb.amplitude_spectrum_v))] == 0.0


def test_envelope_equals_rf_on_the_same_time_grid_exact_identity_and_factors():
    # x = Re{s_hat e^{j 2 pi f_c t}}  =>  X[k] = (S[k - kc] + conj(S[-k - kc]))/2 EXACTLY (DFT identity, N samples, f_c = kc / T_obs).
    # With the one-sided doubling the complex RF amplitude is a_k = e_{k-kc} + conj(e_{-k-kc}) (e = envelope complex amplitude).
    saw = scaled_saw()
    fs, K, fc = 80000.0, 4, 3000.0                       # T_obs = 40 ms -> f_c T_obs = 120 (integer)
    rf = ws.spectrum_of_chirp_repetition(saw, fs, K, representation="rf")
    en = ws.spectrum_of_chirp_repetition(saw, fs, K, representation="envelope", f_c_hz=fc)
    n = rf.n_samples
    assert n == en.n_samples == 3200
    kc = 120
    a = rf.complex_amplitude_v                         # k = 0 .. n/2
    e = en.complex_amplitude_v                         # j = -n/2 .. n/2 - 1  -> index j + n/2
    ks = np.arange(1, n // 2 - kc)                     # keeps -k - kc >= -n/2
    lhs = a[ks]
    img = np.conj(e[-ks - kc + n // 2])
    rhs = e[ks - kc + n // 2] + img
    assert np.max(np.abs(lhs - rhs)) < 1e-11
    # factor 1 in amplitude / 1/2 in PSD where the mirror image is negligible: Cauchy-Schwarz bound on the band power difference
    band = (rf.freq_hz >= 1000.0) & (rf.freq_hz <= 5000.0)
    sel = np.nonzero(band)[0]
    Pe = np.sum(np.abs(e[sel - kc + n // 2]) ** 2)
    Pi = np.sum(np.abs(e[-sel - kc + n // 2]) ** 2)
    Pa = np.sum(np.abs(a[sel]) ** 2)
    assert abs(Pa - Pe) <= Pi + 2.0 * math.sqrt(Pe * Pi) + 1e-12 * Pe
    # PSD bookkeeping of the module: psd_rf = (N / 2 fs) |a|^2 and psd_env = (N / fs) |e|^2 -> band power ratio = 1/2 (+ image)
    p_rf = ws.power_in_band(rf, 1000.0, 5000.0).power_v2
    p_en = ws.power_in_band(en, -2000.0, 2000.0).power_v2
    rel_bound = (Pi + 2.0 * math.sqrt(Pe * Pi)) / Pe
    assert abs(p_rf / (0.5 * p_en) - 1.0) <= rel_bound + 1e-9
    assert rel_bound < 0.05                              # EMPIRICAL statement about THIS scene (skirts at 2 kHz from the band edge)


# ------------------------------------------------------------------------------------------------ record composition, leakage
def test_whole_repetitions_put_lines_on_bins_and_odd_bins_vanish():
    # sawtooth 1 kHz + 4 kHz in 10 ms, f_c = band centre: phase advance 30 cycles - f_c T = 0 -> T_rep-periodic. K = 2 whole
    # repetitions: s[n + M] = s[n] to rounding, so the DFT is EXACTLY zero at every odd bin (lines at m / T_rep = every 2nd bin).
    saw = scaled_saw()
    s = ws.spectrum_of_chirp_repetition(saw, 80000.0, 2, representation="baseband")
    assert s.integer_repetitions and s.n_whole_repetitions == 2 and s.n_reps_in_record == pytest.approx(2.0)
    assert s.repetition_periodic is True and abs(s.repetition_phase_cycles) < 1e-9
    assert s.bins_per_line_spacing == pytest.approx(2.0) and s.line_spacing_hz == pytest.approx(100.0)
    n = s.n_samples
    odd = np.arange(n) % 2 == 1                        # index j + n/2 parity == parity of j (n even)
    assert np.max(s.amplitude_spectrum_v[odd]) < 1e-11 * np.max(s.amplitude_spectrum_v)
    assert "no leakage" in s.record_note


def test_record_that_is_not_a_whole_number_of_repetitions_is_flagged():
    saw = scaled_saw()
    s = ws.signal_spectrum(saw, 80000.0, n_samples=2000, representation="baseband")      # 2.5 repetitions
    assert s.integer_repetitions is False and s.n_whole_repetitions == 2
    assert s.n_reps_in_record == pytest.approx(2.5) and "NOT a whole number" in s.record_note
    assert "leakage" in s.record_note and s.samples_per_repetition == pytest.approx(800.0)
    # lines m / T_rep = 100 m Hz against bins j * 40 Hz: the line at 100 Hz lies 2.5 bins from the origin (between two bins)
    assert s.bin_spacing_hz == pytest.approx(40.0) and s.bins_per_line_spacing == pytest.approx(2.5)


def test_quasi_periodic_signal_leaks_even_with_whole_repetitions():
    # f_c = 3025 Hz: f_c T_rep = 30.25, phase advance 30 -> nu = -1/4 cycle per repetition: lines at (m - 1/4)/T_rep are NOT on bins.
    saw = scaled_saw()
    s = ws.spectrum_of_chirp_repetition(saw, 80000.0, 2, representation="envelope", f_c_hz=3025.0)
    assert s.repetition_constant_phase is True and s.repetition_periodic is False
    assert s.repetition_phase_cycles == pytest.approx(-0.25, abs=1e-9)
    assert "QUASI-periodic" in s.record_note
    odd = np.arange(s.n_samples) % 2 == 1
    assert np.max(s.amplitude_spectrum_v[odd]) > 0.1 * np.max(s.amplitude_spectrum_v)   # EMPIRICAL (half-bin line offset reads ~0.64)


def test_real_rf_signal_periodicity_uses_the_signal_not_the_envelope():
    # f0 = 1 kHz, Tc = 10 ms, S Tc^2/2 = 20: 30 cycles per repetition (integer): the REAL signal repeats; with idle 2.25 ms it does not.
    a = ws.signal_spectrum(scaled_saw(), 80000.0, n_reps=2)
    b = ws.signal_spectrum(scaled_saw(2.25e-3), 80000.0, n_samples=1960)
    assert a.repetition_periodic is True and b.repetition_periodic is False
    assert b.repetition_phase_cycles == pytest.approx(0.25, abs=1e-9)     # 32.25 cycles


def test_whole_repetition_record_needs_integer_samples_per_repetition():
    saw = scaled_saw(2.25e-3)                            # T_rep = 12.25 ms
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.spectrum_of_chirp_repetition(saw, 50000.0, 1)                 # fs T_rep = 612.5
    assert e.value.parameter == "fs_hz"
    s = ws.signal_spectrum(saw, 50000.0, n_samples=1000)                 # allowed: record is not whole repetitions
    assert s.integer_repetitions is False


# ------------------------------------------------------------------------------------------------ aliasing and guards
def test_aliasing_guard_refuses_and_strict_false_is_a_labelled_demonstration():
    cw = wf.CWWaveform(1000.0)
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.signal_spectrum(cw, 1500.0, n_samples=300)
    assert e.value.parameter == "fs_hz" and "sampling_guard" in str(e.value)
    s = ws.signal_spectrum(cw, 1500.0, n_samples=300, strict=False)
    assert "ALIASING DEMONSTRATION" in s.aliasing_guard_status and s.nyquist_ratio < 1.0
    # alias of 1000 Hz sampled at 1500 Hz: |f0 - fs round(f0 / fs)| = 500 Hz (closed form)
    assert s.freq_hz[int(np.argmax(s.amplitude_spectrum_v))] == pytest.approx(abs(1000.0 - 1500.0 * round(1000.0 / 1500.0)))
    assert any("ALIASED" in n for n in s.validity_notes)
    ok = ws.signal_spectrum(cw, 20000.0, n_samples=2000)
    assert ok.aliasing_guard_status == "SATISFIED" and ok.nyquist_ratio == pytest.approx(10.0)
    # envelope: the condition is on max|f - f_c|, not on f_max
    saw = scaled_saw()
    with pytest.raises(ws.WaveSpectrumRefusal) as e2:
        ws.signal_spectrum(saw, 4000.0, representation="baseband", n_samples=400)
    assert e2.value.parameter == "fs_hz"
    s2 = ws.signal_spectrum(saw, 4000.0, representation="baseband", n_samples=400, strict=False)
    assert "ALIASING DEMONSTRATION" in s2.aliasing_guard_status
    ok2 = ws.signal_spectrum(saw, 5000.0, representation="baseband", n_samples=500)       # 5 kHz > 2 * 2 kHz
    assert ok2.nyquist_ratio == pytest.approx(1.25)


@pytest.mark.parametrize("f_c,fs", [(0.0, 8000.0), (9000.0, 12000.0)])
def test_envelope_sampling_condition_uses_the_farther_band_edge(f_c, fs):
    # band 1 .. 5 kHz: f_c = 0 -> max|f - f_c| = 5 kHz (needs fs > 10 kHz; 8 kHz would pass a test on f_min only);
    # f_c = 9 kHz -> max = 8 kHz (needs fs > 16 kHz; 12 kHz would pass a test on f_max only)
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.signal_spectrum(scaled_saw(), fs, representation="envelope", f_c_hz=f_c, n_samples=800)
    assert e.value.parameter == "fs_hz"
    half = max(abs(1000.0 - f_c), abs(5000.0 - f_c))
    ok = ws.signal_spectrum(scaled_saw(), 2.05 * half, representation="envelope", f_c_hz=f_c, n_samples=800)
    assert ok.nyquist_ratio == pytest.approx(1.025)


def test_refusals_name_the_parameter():
    saw, cw = scaled_saw(), wf.CWWaveform(1000.0)
    sfcw = wf.example_sfcw_scaled()
    cases = [
        (lambda: ws.signal_spectrum(saw, 80000.0, representation="mixed"), "representation"),
        (lambda: ws.signal_spectrum(saw, 80000.0, representation="envelope", n_reps=1), "f_c_hz"),
        (lambda: ws.signal_spectrum(saw, 80000.0, representation="rf", f_c_hz=1000.0, n_reps=1), "f_c_hz"),
        (lambda: ws.signal_spectrum(saw, 80000.0, representation="baseband", f_c_hz=1000.0, n_reps=1), "f_c_hz"),
        (lambda: ws.signal_spectrum(saw, 80000.0, representation="baseband", baseband_convention="mid", n_reps=1),
         "baseband_convention"),
        (lambda: ws.signal_spectrum(saw, 80000.0, n_reps=1, n_samples=800), "n_reps"),
        (lambda: ws.signal_spectrum(cw, 20000.0), "n_samples"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_reps=1), "n_reps"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=4), "n_samples"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=ws.MAX_SAMPLES + 1), "n_samples"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000.5), "n_samples"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=True), "n_samples"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, n_fft=900), "n_fft"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, n_fft=2000, pad_factor=2), "pad_factor"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, pad_factor=0), "pad_factor"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, window="kaiser"), "window"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, window=np.ones(999)), "window"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, model="reset"), "model"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, amplitude_v=0.0), "amplitude_v"),
        (lambda: ws.signal_spectrum(cw, float("nan"), n_samples=1000), "fs_hz"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, phi0_rad=float("inf")), "phi0_rad"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, axis="rf_equivalent"), "axis"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, axis="bad"), "axis"),
        (lambda: ws.signal_spectrum(cw, 20000.0, n_samples=1000, strict=1), "strict"),
        (lambda: ws.signal_spectrum(saw, 80000.0, t0_s=1e13, n_reps=1), "t0_s"),
        (lambda: ws.signal_spectrum(object(), 20000.0, n_samples=1000), "waveform"),
        (lambda: ws.signal_spectrum(sfcw, 40000.0, n_reps=1, model="nonsense"), "model"),
        (lambda: ws.spectrum_of_chirp_repetition(saw, 80000.0, 1, n_samples=800), "n_samples"),
        (lambda: ws.spectrum_of_chirp_repetition(cw, 20000.0, 1), "n_reps"),
    ]
    for call, parameter in cases:
        with pytest.raises(ws.WaveSpectrumRefusal) as e:
            call()
        assert e.value.parameter == parameter, (parameter, str(e.value))
        assert isinstance(e.value, ValueError) and str(e.value).startswith(parameter + ":")


def test_window_array_is_refused_not_coerced():
    # E1-F1 fix: a user-supplied window array that is masked, complex, bool, non-numeric or non-finite is refused with parameter
    # 'window' BEFORE any cast to float (previously: complex -> imaginary part dropped, masked -> mask ignored, bool -> cast, list of
    # strings -> raw ValueError). A valid real array of the right length is accepted and is reported as 'custom'.
    cw = wf.CWWaveform(1000.0)
    n = 1000
    good = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)
    masked = np.ma.masked_array(good.copy(), mask=np.arange(n) < 40)
    nan_w = good.copy()
    nan_w[3] = np.nan
    inf_w = good.copy()
    inf_w[3] = np.inf
    bad = {"masked": masked, "masked_nomask": np.ma.masked_array(good.copy()), "complex": good.astype(complex),
           "complex_real_valued": good + 0j, "bool": np.ones(n, dtype=bool), "strings": ["a"] * n, "object": np.array([None] * n),
           "ragged": [[1.0], [1.0, 2.0]], "nan": nan_w, "inf": inf_w, "2d": good.reshape(10, 100), "scalar": 3.0,
           "short": good[:-1], "long": np.concatenate([good, [0.0]])}
    for label, w in bad.items():
        with pytest.raises(ws.WaveSpectrumRefusal) as e:
            ws.signal_spectrum(cw, 20000.0, n_samples=n, window=w)
        assert e.value.parameter == "window", (label, str(e.value))
        assert str(e.value).startswith("window:")
    # a plain list of floats and an integer-valued array are real numeric arrays: accepted, identical to the ndarray
    a = ws.signal_spectrum(cw, 20000.0, n_samples=n, window=good)
    b = ws.signal_spectrum(cw, 20000.0, n_samples=n, window=list(good))
    assert a.window_name == b.window_name == "custom"
    np.testing.assert_array_equal(a.amplitude_spectrum_v, b.amplitude_spectrum_v)
    ones = ws.signal_spectrum(cw, 20000.0, n_samples=n, window=np.ones(n, dtype=np.int64))
    assert ones.coherent_gain == 1.0 and ones.window_name == "custom"
    # the custom Hann equals the named one (the module did not alter the array)
    h = ws.signal_spectrum(cw, 20000.0, n_samples=n, window="hann")
    assert a.coherent_gain == pytest.approx(h.coherent_gain, rel=1e-12)
    assert a.mainlobe_3db_hz == pytest.approx(h.mainlobe_3db_hz, rel=1e-9)


def _hann_mainlobe_3db_bins(n):
    """Full -3 dB width [bins of fs/N] of the PERIODIC Hann window of length n, from the closed form of its DTFT (independent of
    dsp_window / scipy): w[k] = 1/2 - 1/2 cos(2 pi k / n), S(x) = sum_k exp(-j 2 pi x k / n) = exp(-j pi x (n-1)/n) sin(pi x) / sin(pi x / n),
    W(x) = S(x)/2 - [S(x - 1) + S(x + 1)]/4 (sign: sin(pi (x +- 1)) = -sin(pi x)); |W(x)| / |W(0)| = 1/sqrt2 solved by brentq."""
    d = math.pi * (n - 1) / n

    def mag(x):
        t = 0.5 / np.sin(np.pi * x / n) + 0.25 * (np.exp(-1j * d) / np.sin(np.pi * (x + 1) / n) +
                                                   np.exp(1j * d) / np.sin(np.pi * (x - 1) / n))
        return abs(np.sin(np.pi * x) * t) / (n / 2.0)

    assert mag(1e-9) == pytest.approx(1.0, rel=1e-9)                       # |W(0)| = sum(w) -> normalised 1
    return 2.0 * brentq(lambda x: mag(x) - 1.0 / math.sqrt(2.0), 0.3, 1.2, xtol=1e-14)


@pytest.mark.parametrize("n", [1024, 8192, 20000, 70000])
def test_mainlobe_width_in_hz_is_exact_for_records_longer_than_the_reference_length(n):
    # E1-F5 fix (reviewer mutant R2): the -3 dB width is evaluated on min(N, 8192) samples (bins) and then scaled by fs / N for the REAL
    # record length. The independent closed form above at the true N (Hann; 1.4406 bins, N-independent to O(1/N^2)) must agree to 1e-8:
    # the difference between the 8192-sample evaluation and the true N is O(1/N^2) (DERIVED, rectangular series in the test above),
    # < 2e-8 relative for N >= 8192 hann. If the width were scaled by 8192 instead of N the result would be wrong by N / 8192.
    cw = wf.CWWaveform(1000.0)
    fs = 20000.0
    s = ws.signal_spectrum(cw, fs, n_samples=n, window="hann")
    bins = _hann_mainlobe_3db_bins(n)
    assert s.mainlobe_3db_hz == pytest.approx(bins * fs / n, rel=1e-8)
    assert s.mainlobe_3db_hz / s.bin_spacing_hz == pytest.approx(bins, rel=1e-8)
    assert str(f"{s.mainlobe_3db_hz:.6g}") in s.resolution_statement


def test_custom_window_longer_than_65536_samples_is_not_evaluated_not_zero():
    # E1-F5 fix (reviewer mutant R4): the -3 dB width of a custom window longer than 8 x 8192 = 65 536 samples is NOT_EVALUATED (nan), stated
    # in the resolution statement; at exactly 65 536 it IS evaluated (boundary), equal to the closed form of the Hann window.
    cw = wf.CWWaveform(1000.0)
    fs = 20000.0
    n_long = 65536 + 8
    h_long = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_long) / n_long)
    s = ws.signal_spectrum(cw, fs, n_samples=n_long, window=h_long)
    assert math.isnan(s.mainlobe_3db_hz) and "NOT_EVALUATED" in s.resolution_statement and s.window_name == "custom"
    assert s.coherent_gain == pytest.approx(0.5, rel=1e-12)                 # the rest of the result is unaffected
    assert s.enbw_bins == pytest.approx(1.5, rel=1e-10) and np.all(np.isfinite(s.amplitude_spectrum_v))
    n_b = 65536
    h_b = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_b) / n_b)
    sb = ws.signal_spectrum(cw, fs, n_samples=n_b, window=h_b)
    assert sb.mainlobe_3db_hz == pytest.approx(_hann_mainlobe_3db_bins(n_b) * fs / n_b, rel=1e-8)
    assert "NOT_EVALUATED" not in sb.resolution_statement


def test_cw_tone_off_the_bin_centre_is_never_called_bin_centred():
    # E1-F5 fix (reviewer mutant R5): the bin-centred statement needs (f0 - f_c) T_obs to be a whole number to 1e-9 relative. A tone
    # 0.01 bin or 1e-5 bin off-centre is reported as off the nearest bin, with the signed offset.
    n, fs = 2000, 20000.0
    for off in (0.01, -0.01, 1e-5):
        cw = wf.CWWaveform(1000.0 + (100.0 + off) * fs / n)
        s = ws.signal_spectrum(cw, fs, representation="envelope", f_c_hz=1000.0, n_samples=n)
        assert "bin-centred" not in s.record_note and "off the nearest bin" in s.record_note, (off, s.record_note)
        assert f"{off:+.6g} bins" in s.record_note
    s0 = ws.signal_spectrum(wf.CWWaveform(1000.0 + 100.0 * fs / n), fs, representation="envelope", f_c_hz=1000.0, n_samples=n)
    assert "bin-centred" in s0.record_note and "off the nearest bin" not in s0.record_note


def _numeric_fields(obj):
    """(name, value) of every dataclass field whose value is a number or a numeric ndarray (bool and str excluded)."""
    out = []
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float, np.integer, np.floating)) or (isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number)):
            out.append((f.name, v))
    return out


def test_every_numeric_field_of_every_result_has_a_unit_and_a_kind():
    # E1-F4 fix: project pattern (every reported quantity has a unit and a kind), checked over instances of ALL result classes for every
    # waveform family (CW, sawtooth with idle, triangle, SFCW, rf / envelope), plus the declared types (a field that is None in some
    # instance, e.g. repetition fields of CW, is covered by the repeating-waveform instances).
    allowed = {"deterministic_value", "bound", "estimate", "indicator", "parameter", "coordinate", "representation", "realization",
               "model_prediction"}
    saw, tri, cw = wf.SawtoothFMCW(1.0e3, 4.0e3, 10e-3, 2.25e-3), wf.TriangleFMCW(1.0e3, 4.0e3, 10e-3), wf.CWWaveform(1000.0)
    sf = wf.example_sfcw_scaled()
    spectra = [ws.signal_spectrum(cw, 20000.0, n_samples=2000), ws.signal_spectrum(saw, 80000.0, n_reps=2),
               ws.signal_spectrum(saw, 80000.0, representation="baseband", n_reps=1, axis="rf_equivalent"),
               ws.signal_spectrum(tri, 80000.0, n_reps=1), ws.signal_spectrum(sf, 40000.0, representation="baseband", n_reps=1)]
    lines = [ws.line_spectrum(cw, representation="rf"), ws.line_spectrum(cw, representation="envelope", f_c_hz=900.0),
             ws.line_spectrum(wf.SawtoothFMCW(1.0e3, 4.0e3, 10e-3), 80000.0, representation="rf"),
             ws.line_spectrum(saw, 80000.0, representation="envelope", f_c_hz=3000.0), ws.line_spectrum(tri, 80000.0, f_c_hz=3000.0)]
    results = (spectra + lines + [ws.power_in_band(spectra[1], 1000.0, 5000.0), ws.occupied_bandwidth(spectra[1], 0.9),
                                  ws.stationary_phase_prediction(saw), ws.stationary_phase_prediction(wf.SawtoothFMCW(1e3, 4e3, 1e-3))])
    seen = set()
    for r in results:
        for name, _ in _numeric_fields(r):
            seen.add((type(r).__name__, name))
            assert name in r.units, f"{type(r).__name__}.{name} has no unit"
            assert name in r.kinds, f"{type(r).__name__}.{name} has no kind"
            assert isinstance(r.units[name], str) and r.units[name]
            assert r.kinds[name] in allowed
    # the check is not vacuous: every class was covered with many numeric fields, incl. the ones the reviewer found missing
    for cls, names in {"SignalSpectrum": {"t0_s", "t_rep_s", "nyquist_ratio", "line_spacing_hz", "samples_per_repetition", "coherent_gain",
                                          "enbw_bins", "n_samples", "phi0_rad", "repetition_phase_cycles"},
                       "OccupiedBandwidth": {"f_low_hz", "f_high_hz", "centre_hz", "grid_uncertainty_hz"},
                       "BandPower": {"f_lo_hz", "f_hi_hz"}, "LineSpectrum": {"nu", "period_s", "line_index"},
                       "StationaryPhasePrediction": {"time_bandwidth_product", "ramp_power_fraction", "idle_kernel_width_hz",
                                                     "min_time_bandwidth_product"}}.items():
        assert names <= {n for c, n in seen if c == cls}, (cls, names - {n for c, n in seen if c == cls})
    # the prediction's bandwidth is the generator's sweep (parameter), the occupied bandwidth a measured indicator
    assert ws.stationary_phase_prediction(saw).kinds["bandwidth_hz"] == "parameter"
    assert ws.occupied_bandwidth(spectra[1], 0.9).kinds["bandwidth_hz"] == "indicator"
    # declared-type coverage: every dataclass field annotated float / int has an entry (no instance needed)
    for cls in (ws.SignalSpectrum, ws.BandPower, ws.OccupiedBandwidth, ws.LineSpectrum, ws.StationaryPhasePrediction):
        kinds = ws.KINDS_PREDICTION if cls is ws.StationaryPhasePrediction else ws.KINDS
        for f in dataclasses.fields(cls):
            if f.type in ("float", "int", "np.ndarray"):
                assert f.name in ws.UNITS and f.name in kinds, f"{cls.__name__}.{f.name}"


def test_results_are_frozen_readonly_and_labelled():
    s = ws.signal_spectrum(wf.CWWaveform(1000.0), 20000.0, n_samples=2000)
    for name in ("freq_hz", "freq_rel_hz", "amplitude_spectrum_v", "complex_amplitude_v", "psd_v2_per_hz"):
        arr = getattr(s, name)
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.fs_hz = 1.0
    assert s.label == "SYNTHETIC" and "SYNTHETIC" in s.validity_note
    for key in ("freq_hz", "amplitude_spectrum_v", "psd_v2_per_hz", "total_power_v2", "bin_spacing_hz"):
        assert key in s.units and key in s.kinds
    assert s.kinds["psd_v2_per_hz"] == "representation" and s.kinds["freq_hz"] == "coordinate"
    assert set(s.kinds.values()) <= {"deterministic_value", "bound", "estimate", "indicator", "parameter", "coordinate",
                                     "representation", "realization", "model_prediction"}
    assert s.conventions["rf_vs_envelope"].startswith("one-sided |S_rf(f_c + f)|")
    assert isinstance(s.validity_notes, tuple) and any("1/T_obs" in n for n in s.validity_notes)


# ------------------------------------------------------------------------------------------------ band power, occupied bandwidth
def test_power_in_band_sums_to_total_and_refuses_bad_bands():
    cw = wf.CWWaveform(1000.0)
    s = ws.signal_spectrum(cw, 20000.0, n_samples=2000, amplitude_v=1.5)
    allp = ws.power_in_band(s, -1e9, 1e9)
    assert allp.power_v2 == pytest.approx(s.total_power_v2, rel=1e-13) and allp.fraction_of_total == pytest.approx(1.0)
    inb = ws.power_in_band(s, 995.0, 1005.0)
    assert inb.power_v2 == pytest.approx(1.5 ** 2 / 2, rel=1e-12) and inb.n_bins == 1
    edge = ws.power_in_band(s, 1000.0, 1000.0)                 # closed band: a single bin whose centre is exactly the edge
    assert edge.n_bins == 1 and edge.power_v2 == pytest.approx(1.5 ** 2 / 2, rel=1e-12)
    out = ws.power_in_band(s, 2000.0, 3000.0)
    assert out.power_v2 < 1e-24 * 1.5 ** 2
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.power_in_band(s, 3000.0, 2000.0)
    assert e.value.parameter == "f_lo_hz"
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.power_in_band(s, 1001.0, 1002.0)               # between bins (grid 10 Hz)
    assert e.value.parameter == "f_lo_hz"
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.power_in_band("not a spectrum", 0.0, 1.0)
    assert e.value.parameter == "spec"


def test_occupied_bandwidth_of_a_single_bin_tone_is_p_times_the_grid():
    # all power in ONE bin: the cumulative distribution rises linearly across that bin, so the (1-p)/2 and (1+p)/2 quantiles are
    # p * grid apart (exact for the piecewise-linear convention; rounding 1e-9 from the numerically zero leakage).
    cw = wf.CWWaveform(1000.0)
    s = ws.signal_spectrum(cw, 20000.0, n_samples=2000)
    for p in (0.5, 0.9, 0.99):
        ob = ws.occupied_bandwidth(s, p)
        assert ob.bandwidth_hz == pytest.approx(p * s.grid_spacing_hz, rel=1e-9)
        assert ob.centre_hz == pytest.approx(1000.0, abs=1e-6)
        assert ob.grid_uncertainty_hz == s.grid_spacing_hz and "not a regulatory" in ob.note
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ws.WaveSpectrumRefusal) as e:
            ws.occupied_bandwidth(s, bad)
        assert e.value.parameter == "fraction"
