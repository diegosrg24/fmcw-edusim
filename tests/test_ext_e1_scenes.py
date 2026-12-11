"""E1 scene tests: the educationally SCALED scene (audio-range carrier, RF-rate sampling possible) and the LAB-LIKE scene
(2.1475 - 2.6525 GHz EXAMPLE values from waveform.example_lab_like; NOT verified hardware specifications): there the 'envelope' /
'baseband' representation is the only possible one - RF-rate sampling is a refusal case, shown here.

Record lengths: the lab-like cases need fs / B >= 1.2 (envelope) and, for clean oracle comparisons, fs / B ~ 4.75 with Tc = 20 us
(n = 48 000) or the stated slice; the SFCW case needs 3 dwells of 120 000 samples (n = 360 000 > 2^16: a dwell of T_step = 0.2 ms at
fs = 600 MHz is 120 000 samples by itself).
"""
import math

import numpy as np
import pytest

import test_ext_e1_oracles as O
from fmcwsim import wave_spectrum as ws
from fmcwsim import waveform as wf

LAB = wf.example_lab_like()                       # f0 = 2.1475 GHz, B = 505 MHz, Tc = 20 ms, sawtooth, no idle  (EXAMPLE values)
F0L, BL = LAB.f0, LAB.B
F_MAX_L = F0L + BL


def lab_chirp(tc):
    return wf.make_waveform(wf.ChirpConfig(f0=F0L, B=BL, Tc=tc, T_idle=0.0, waveform="sawtooth", K_v=101e6, V0=0.0))


# ------------------------------------------------------------------------------------------------ scaled scene
@pytest.mark.parametrize("name", ["cw", "sawtooth", "triangle", "sfcw"])
def test_scaled_scene_rf_spectra_obey_parseval_and_report_their_composition(name):
    gen = {"cw": wf.example_cw_scaled(), "sawtooth": wf.make_waveform(wf.example_scaled("sawtooth")),
           "triangle": wf.make_waveform(wf.example_scaled("triangle")), "sfcw": wf.example_sfcw_scaled()}[name]
    fs = 40e3                                                           # > 2 f_max = 10 kHz (the chirps) / 9 kHz (SFCW)
    if name == "cw":
        s = ws.signal_spectrum(gen, fs, n_samples=4000)
    else:
        s = ws.spectrum_of_chirp_repetition(gen, fs, 2)
    x = gen.signal(np.arange(s.n_samples) / fs, fs=fs)
    assert s.total_power_v2 == pytest.approx(np.sum(x * x) / s.n_samples, rel=1e-11)         # EXACT Parseval against the generator itself
    assert s.aliasing_guard_status == "SATISFIED" and s.label == "SYNTHETIC" and s.representation == "rf"
    assert s.f_min_hz == gen.f_min and s.f_max_hz == gen.f_max
    if name == "cw":
        assert s.n_whole_repetitions is None and s.integer_repetitions is None and "bin-centred" in s.record_note
        assert s.freq_hz[int(np.argmax(s.amplitude_spectrum_v))] == 1000.0
    else:
        assert s.integer_repetitions is True and s.n_whole_repetitions == 2
        assert s.t_obs_s == pytest.approx(2 * gen.T_rep) and s.bin_spacing_hz == pytest.approx(1 / (2 * gen.T_rep))


def test_scaled_scene_envelope_and_rf_agree_on_the_band_power():
    # the scaled sawtooth (with 2.25 ms idle: phase advance 32.25 cycles, quasi-periodic) in both representations over 2 repetitions
    gen = wf.make_waveform(wf.example_scaled("sawtooth"))
    rf = ws.spectrum_of_chirp_repetition(gen, 40e3, 2)
    en = ws.spectrum_of_chirp_repetition(gen, 40e3, 2, representation="baseband")
    assert rf.repetition_periodic is False and rf.repetition_phase_cycles == pytest.approx(0.25, abs=1e-9)
    assert en.f_c_hz == 3000.0
    p_rf = ws.power_in_band(rf, 800.0, 5200.0).power_v2
    p_en = ws.power_in_band(en, -2200.0, 2200.0).power_v2
    # PSD_rf = PSD_env / 2 where the mirror image is negligible: band power ratio 1/2; EMPIRICAL 5 % (skirts of the idle line at 1 kHz and the
    # 2 kHz-from-DC image of the lower band edge: the low band edge is 1 kHz from DC, the mirror image is NOT negligible there)
    assert p_rf / (0.5 * p_en) == pytest.approx(1.0, abs=0.05)


def test_joint_scaling_of_the_scene_leaves_the_sampled_spectrum_unchanged():
    # (f0, B, fs) x a and (Tc, T_idle) / a give the SAME sampled sequence (waveform.py, increment 1.3b): the baseband amplitude spectrum is
    # identical and the axis scales by a. rounding of the phase ~ eps |phi| ~ 1e-13 -> rtol 1e-9.
    a = 1000.0
    small = wf.SawtoothFMCW(1.0e3, 4.0e3, 10e-3, 2.25e-3)
    big = wf.SawtoothFMCW(1.0e3 * a, 4.0e3 * a, 10e-3 / a, 2.25e-3 / a)
    s1 = ws.spectrum_of_chirp_repetition(small, 80e3, 2, representation="baseband")
    s2 = ws.spectrum_of_chirp_repetition(big, 80e3 * a, 2, representation="baseband")
    np.testing.assert_allclose(s2.amplitude_spectrum_v, s1.amplitude_spectrum_v, rtol=0, atol=1e-9)
    np.testing.assert_allclose(s2.freq_hz, a * s1.freq_hz, rtol=1e-12, atol=0)
    assert s2.n_samples == s1.n_samples and s2.f_c_hz == pytest.approx(a * s1.f_c_hz)


# ------------------------------------------------------------------------------------------------ lab-like scene
def test_lab_like_rf_rate_sampling_is_refused_and_aliasing_is_a_labelled_demonstration():
    gen = wf.make_waveform(LAB)
    for fs in (1.0e9, 5.0e9, 2 * F_MAX_L):                              # 2 f_max = 5.305 GHz: fs <= 2 f_max refused (strict)
        with pytest.raises(ws.WaveSpectrumRefusal) as e:
            ws.signal_spectrum(gen, fs, n_samples=4096)
        assert e.value.parameter == "fs_hz" and "sampling_guard" in str(e.value) and "envelope" in str(e.value)
    # a whole repetition of 20 ms at RF rate (fs > 5.3 GHz) is 1.2e8 samples: refused by the modelling bound, naming n_samples
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.spectrum_of_chirp_repetition(gen, 6.0e9, 1)
    assert e.value.parameter == "n_samples"
    # an accepted RF-rate record (0.68 us slice): the chirp moves S T_obs = 17 kHz, far below the 1.46 MHz resolution cell -> one line at f0
    s = ws.signal_spectrum(gen, 6.0e9, n_samples=4096)
    assert s.aliasing_guard_status == "SATISFIED" and s.nyquist_ratio == pytest.approx(6.0e9 / (2 * F_MAX_L))
    k = int(np.argmax(s.amplitude_spectrum_v))
    assert abs(s.freq_hz[k] - F0L) <= 0.5 * s.bin_spacing_hz + 1.0
    assert s.amplitude_spectrum_v[k] >= 0.63        # >= A |D(0.5)| = 0.636 for a line within half a bin (rectangular window, A = 1)
    assert s.n_reps_in_record == pytest.approx(4096 / 6.0e9 / 20e-3) and s.integer_repetitions is False
    # strict=False: the SAME record at 1 GHz is an aliasing demonstration; the line shows at |f0 - fs round(f0 / fs)| = 147.5 MHz
    d = ws.signal_spectrum(gen, 1.0e9, n_samples=4096, strict=False)
    assert "ALIASING DEMONSTRATION" in d.aliasing_guard_status
    kd = int(np.argmax(d.amplitude_spectrum_v))
    assert abs(d.freq_hz[kd] - abs(F0L - 1.0e9 * round(F0L / 1.0e9))) <= 0.5 * d.bin_spacing_hz + 1.0


def test_lab_like_envelope_spectrum_of_a_20_us_sweep_against_the_fresnel_oracle():
    # Same band, Tc = 20 us (B Tc = 10 100), baseband at the band centre f_c = 2.4 GHz, fs = 2.4 GHz (n = 48 000). Fresnel oracle on the DFT
    # bins with the DERIVED Euler-Maclaurin leading error (pi / 6) B / fs^2 x (1 + (pi B / fs)^2 / 12) (next-order factor, measured 2.7 % at
    # fs / B = 5 against the formula's 3.3 %); phase rounding ~ 1e-10 rad is negligible against the 2e-4 relative size of this term.
    Tc, fs = 20e-6, 2.4e9
    gen = lab_chirp(Tc)
    s = ws.spectrum_of_chirp_repetition(gen, fs, 1, representation="baseband")
    assert s.f_c_hz == pytest.approx(2.4e9, abs=1e-3) and s.n_samples == 48000 and s.integer_repetitions
    assert s.nyquist_ratio == pytest.approx(fs / (2 * BL / 2))
    S = BL / Tc
    xd = s.complex_amplitude_v * s.n_samples / fs
    xc = O.chirp_piece_integral(-BL / 2 - s.freq_rel_hz, S, Tc)
    band = np.abs(s.freq_rel_hz) <= BL / 2
    err = np.max(np.abs(xd - xc)[band])
    lead = (math.pi / 6.0) * BL / fs ** 2 * (1.0 + (math.pi * BL / fs) ** 2 / 12.0)
    assert err <= lead
    assert err >= 0.9 * lead / (1.0 + (math.pi * BL / fs) ** 2 / 12.0)
    # flat density A^2 / B (envelope) and the occupied bandwidth ~ p B on the RF-equivalent axis
    mid = np.abs(s.freq_rel_hz) < 0.3 * BL
    pred = ws.stationary_phase_prediction(gen, 1.0, "envelope")
    assert s.psd_v2_per_hz[mid].mean() / pred.density_v2_per_hz == pytest.approx(1.0, abs=1.5 / (BL * Tc) + 1e-2)
    r = ws.spectrum_of_chirp_repetition(gen, fs, 1, representation="baseband", axis="rf_equivalent")
    ob = ws.occupied_bandwidth(r, 0.9)
    sqrt_s = BL / math.sqrt(BL * Tc)                                   # edge-structure scale (see the chirp tests)
    assert abs(ob.bandwidth_hz - 0.9 * BL) <= 0.5 * sqrt_s + 2 * ob.grid_uncertainty_hz
    assert abs(ob.centre_hz - 2.4e9) <= 0.5 * sqrt_s
    assert ob.f_low_hz > F0L and ob.f_high_hz < F_MAX_L
    assert "RF-equivalent" in r.axis_kind


def test_lab_like_slice_of_the_20_ms_sweep_sits_where_the_sweep_is():
    # 2^16 samples at 1.2 GHz = 54.6 us of the 20 ms sweep: instantaneous frequency f0 + S t, S = B / Tc = 2.525e10 Hz/s: the record covers
    # f0 ... f0 + S T_obs = f0 + 1.379 MHz (B_p) with B_p T_obs = 75. Occupied bandwidth (p = 0.9) ~ 0.9 B_p within 0.5 B_p / sqrt(75)
    # (EMPIRICAL constant of the chirp tests; the cases there start at B Tc = 100) and centred at f0 + B_p / 2 (rel. f_c) (DERIVED).
    fs, n = 1.2e9, 1 << 16
    gen = wf.make_waveform(LAB)
    s = ws.signal_spectrum(gen, fs, representation="baseband", n_samples=n, axis="rf_equivalent")
    T_obs = n / fs
    Bp = (BL / 20e-3) * T_obs
    assert s.integer_repetitions is False and s.n_reps_in_record == pytest.approx(T_obs / 20e-3) and "NOT a whole number" in s.record_note
    ob = ws.occupied_bandwidth(s, 0.9)
    sqrt_s = Bp / math.sqrt(Bp * T_obs)
    assert abs(ob.bandwidth_hz - 0.9 * Bp) <= 0.5 * sqrt_s + 2 * ob.grid_uncertainty_hz
    assert abs(ob.centre_hz - (F0L + Bp / 2)) <= 0.5 * sqrt_s + 2 * ob.grid_uncertainty_hz
    assert s.bin_spacing_hz == pytest.approx(1.0 / T_obs)
    assert s.phase_rounding_scale_rad < 1e-8


def test_lab_like_envelope_phase_rounding_against_a_50_digit_reference():
    # t0 = 1 s (50 repetitions of the 20 ms sweep: absolute phase ~ 1.4e10 rad). Reference envelope samples evaluated in mpmath (50 digits)
    # from the DEFINITION phi = 2 pi (n C_rep + f0 tau + S tau^2 / 2), tau = t - n Tc (n C_rep with C_rep = f0 Tc + S Tc^2 / 2 cycles) at
    # the same float instants. The module's complex amplitudes agree with the DFT of the reference to the rounding SCALE
    # eps * 2 pi f_max |t| = 3.7e-6 rad (a few eps |phi| of the generator's phase and of 2 pi f_c t): measured 0.07 x scale; EMPIRICAL tolerance 1 x scale.
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    fs, n, t0, f_c = 1.2e9, 64, 1.0, 2.4e9
    gen = wf.make_waveform(LAB)
    s = ws.signal_spectrum(gen, fs, representation="envelope", f_c_hz=f_c, n_samples=n, t0_s=t0)
    t = t0 + np.arange(n) / fs
    Tc = mp.mpf(LAB.Tc)
    f0 = mp.mpf(LAB.f0)
    S = mp.mpf(LAB.B) / Tc
    ref = []
    for tk in t:
        tm = mp.mpf(float(tk))
        nrep = mp.floor(tm / Tc)
        tau = tm - nrep * Tc
        phi = 2 * mp.pi * (nrep * (f0 * Tc + S * Tc ** 2 / 2) + f0 * tau + S * tau ** 2 / 2) - 2 * mp.pi * mp.mpf(f_c) * tm
        ref.append(complex(mp.cos(phi), mp.sin(phi)))
    ref_amp = np.fft.fftshift(np.fft.fft(np.array(ref))) / n
    err = np.max(np.abs(s.complex_amplitude_v - ref_amp))
    assert s.phase_rounding_scale_rad == pytest.approx(2.220446049250313e-16 * 2 * math.pi * max(F_MAX_L, f_c) * float(t[-1]), rel=1e-12)
    assert err <= 1.0 * s.phase_rounding_scale_rad
    assert s.phase_rounding_scale_rad > 1e-7


def test_lab_like_sfcw_envelope_shows_the_step_lines_at_exactly_A_over_3():
    # example_sfcw_band_matched: f0 = 2.1475 GHz, df = 5.05 MHz, N = 100, T_step = 0.2 ms (EXAMPLE, not hardware). RF-rate sampling is refused.
    # Baseband (f_c = band centre 2.397475 GHz), fs = 600 MHz (> 2 x 249.975 MHz), 3 dwells = 360 000 samples (a dwell alone is 120 000).
    # df T_step = 1010 (integer): the kernels of the other dwells vanish at f_k, so line k reads A / 3 EXACTLY and bin-centred
    # ((f_k - f_c) T_obs = -149 985 + 3030 k). Tolerance 10 x the phase rounding scale (EMPIRICAL margin).
    gen = wf.example_sfcw_band_matched()
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.signal_spectrum(gen, 1.0e9, n_samples=4096)
    assert e.value.parameter == "fs_hz"
    n = 3 * 120000
    s = ws.signal_spectrum(gen, 600e6, representation="baseband", n_samples=n)
    assert s.f_c_hz == pytest.approx(2.397475e9, abs=1e-3) and s.integer_repetitions is False
    assert s.line_spacing_hz == pytest.approx(1.0 / gen.T_rep) and s.nyquist_ratio == pytest.approx(600e6 / (2 * 249.975e6))
    assert any("LINE structure" in m for m in s.validity_notes)
    for k in range(3):
        target = 2.1475e9 + k * 5.05e6 - s.f_c_hz
        i = int(np.argmin(np.abs(s.freq_hz - target)))
        assert abs(s.freq_hz[i] - target) < 1e-3
        assert abs(s.amplitude_spectrum_v[i] - 1.0 / 3.0) <= 10 * s.phase_rounding_scale_rad
    # outside the first 3 dwells there are no lines: at the position of step 50 the spectrum is only sinc tails (< 1e-3 A)
    j = int(np.argmin(np.abs(s.freq_hz - (2.1475e9 + 50 * 5.05e6 - s.f_c_hz))))
    assert s.amplitude_spectrum_v[j] < 1e-3
