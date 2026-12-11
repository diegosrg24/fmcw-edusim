"""E1 SFCW tests: line structure f0 + k df, dwell-limited kernel, the three phase conventions (continuous / coherent / reset).

Oracles (tests/test_ext_e1_oracles.py): the EXACT DTFT of the sampled record as a sum of N geometric series (Dirichlet kernels), one per
dwell, with the dwell-start phases re-derived from the DEFINITIONS of the conventions; the Fourier-series coefficients as sums of
exponential integrals; closed forms (Dirichlet kernel, A / N).
"""
import math

import numpy as np
import pytest
from scipy.optimize import brentq

import test_ext_e1_oracles as O
from fmcwsim import wave_spectrum as ws
from fmcwsim import waveform as wf

MODELS = ("continuous", "coherent", "reset")


def sf(T=2.5e-3):
    return wf.SteppedFrequencyWaveform(1.0e3, 500.0, 8, T)


@pytest.mark.parametrize("T", [2.5e-3, 2.0e-3])
@pytest.mark.parametrize("model", MODELS)
def test_sfcw_spectrum_is_the_exact_sum_of_dwell_kernels(model, T):
    # EXACT identity: DFT of the sampled record = sum_k exp(j Theta_k) exp(-j 2 pi f start_k / fs) sum_{i<M} exp(j 2 pi (f_k - f_c - f) i / fs),
    # one Dirichlet (geometric) sum per dwell; Theta_k from the definition of the convention. Rounding: arguments <= 2 pi f_max T_rep ~ 600 rad
    # -> ~1e-13 relative; tolerance 1e-10 of the maximum.
    fs, f_c = 40e3, 2750.0          # T = 2.5 ms: M = 100 samples per dwell, df T = 1.25, f0 T = 2.5 (non-integer); T = 2 ms: df T = 1, f0 T = 2
    w = sf(T)
    s = ws.signal_spectrum(w, fs, representation="baseband", model=model, n_reps=1, pad_factor=4)
    M = round(fs * T)
    assert s.f_c_hz == f_c and s.model == model and s.n_samples == 8 * M and s.n_fft == 32 * M
    ref = O.sfcw_dtft_oracle(1e3, 500.0, 8, T, fs, f_c, model, s.freq_rel_hz)
    got = s.complex_amplitude_v * s.n_samples                           # rectangular window: sum(w) = N
    assert np.max(np.abs(got - ref)) <= 1e-10 * np.max(np.abs(ref))


def test_conventions_differ_only_through_the_dwell_phases_when_df_T_is_not_an_integer():
    T, fs = 2.5e-3, 40e3
    sp = {m: ws.signal_spectrum(sf(T), fs, representation="baseband", model=m, n_reps=1) for m in MODELS}
    # df T = 1.25 and f0 T = 2.5: the three signals differ, the spectra differ ...
    for a, b in (("continuous", "coherent"), ("continuous", "reset"), ("coherent", "reset")):
        d = np.max(np.abs(sp[a].complex_amplitude_v - sp[b].complex_amplitude_v))
        assert d > 1e-3 * np.max(sp[a].amplitude_spectrum_v)
    # ... but |s| = A for every convention: the total power is identical (Parseval, EXACT) and the 'vco' alias equals 'continuous'
    p0 = sp["continuous"].total_power_v2
    assert p0 == pytest.approx(1.0, rel=1e-12)
    for m in MODELS:
        assert sp[m].total_power_v2 == pytest.approx(p0, rel=1e-12)
    v = ws.signal_spectrum(sf(T), fs, representation="baseband", model="vco", n_reps=1)
    np.testing.assert_array_equal(v.complex_amplitude_v, sp["continuous"].complex_amplitude_v)


def test_integer_df_T_and_f0_T_make_the_three_conventions_identical_and_every_line_A_over_N():
    # T = 2 ms: f0 T = 2, df T = 1 (the waveform.py property: all conventions give the same signal). Dwell j's kernel at the step
    # frequency f_k is T sinc((k - j) df T) = 0 for j != k (df T integer): line k = (1/N) A exactly, for bin-centred lines
    # (f_k T_obs integer: T_obs = 16 ms, (f_k - f_c) T_obs = -28 + 8 k). DERIVED; rounding 1e-12.
    T, fs = 2.0e-3, 40e3
    sp = {m: ws.signal_spectrum(sf(T), fs, representation="baseband", model=m, n_reps=1, amplitude_v=1.0) for m in MODELS}
    for m in ("coherent", "reset"):
        np.testing.assert_allclose(sp[m].complex_amplitude_v, sp["continuous"].complex_amplitude_v, rtol=0, atol=1e-10)
    s = sp["continuous"]
    fk = 1000.0 + 500.0 * np.arange(8)
    for f in fk:
        k = int(np.argmin(np.abs(s.freq_hz - (f - s.f_c_hz))))
        assert abs(s.freq_hz[k] - (f - s.f_c_hz)) < 1e-9 * s.fs_hz
        assert s.amplitude_spectrum_v[k] == pytest.approx(1.0 / 8.0, rel=1e-10)
    # NOTE (measured): the line bins are NOT local maxima of the magnitude: the sinc tails of the 8 dwell kernels add coherently between the
    # lines (a neighbouring bin reads 0.132 > 0.125). The line structure is "A / N exactly AT f_k", not "peaks at f_k"; the whole spectrum
    # is checked against the exact kernel sum in test_sfcw_spectrum_is_the_exact_sum_of_dwell_kernels.


def test_a_single_dwell_has_the_dwell_limited_width():
    # Record = ONE dwell (M = 100 samples = T_step): a gated tone, main lobe |D_M(x)| (closed form), -3 dB full width 2 x_h bins of
    # fs / M = 1 / T_step. brentq on the closed form is the oracle; measured by linear interpolation against the true peak A = 1
    # (error per side <= (h^2 / 8) (pi^2 / 3) / |D'|, h = 1 / pad).
    fs, M, pad = 40e3, 100, 32
    w = sf(2.5e-3)
    s = ws.signal_spectrum(w, fs, representation="baseband", n_samples=M, pad_factor=pad)
    assert s.integer_repetitions is False and "NOT a whole number" in s.record_note and s.bin_spacing_hz == pytest.approx(400.0)
    xh = brentq(lambda x: abs(math.sin(math.pi * x) / (M * math.sin(math.pi * x / M))) - 1 / math.sqrt(2), 0.2, 0.9, xtol=1e-14)
    dprime = abs((abs(math.sin(math.pi * (xh + 1e-6)) / (M * math.sin(math.pi * (xh + 1e-6) / M))) -
                  abs(math.sin(math.pi * (xh - 1e-6)) / (M * math.sin(math.pi * (xh - 1e-6) / M)))) / 2e-6)
    a = s.amplitude_spectrum_v
    thr, k0 = 1 / math.sqrt(2), int(np.argmax(a))

    def cross(sign):
        k = k0
        while a[k + sign] >= thr:
            k += sign
        return s.freq_hz[k] + (a[k] - thr) / (a[k] - a[k + sign]) * (s.freq_hz[k + sign] - s.freq_hz[k])

    width_bins = (cross(+1) - cross(-1)) / s.bin_spacing_hz
    assert abs(width_bins - 2 * xh) <= 2 * (1 / pad) ** 2 / 8 * (math.pi ** 2 / 3) / dprime
    assert 2 * xh * s.bin_spacing_hz == pytest.approx(0.8859 / 2.5e-3, rel=5e-3)        # ~ 0.886 / T_step (N -> inf sinc limit, M = 100)
    assert s.mainlobe_3db_hz == pytest.approx(2 * xh * s.bin_spacing_hz, rel=1e-9)


@pytest.mark.parametrize("fc,nu_expected", [(2.5e3, 0.0), (2503.0, -0.06)])
@pytest.mark.parametrize("model", MODELS)
def test_sfcw_lines_match_the_exponential_integral_oracle_and_converge(model, fc, nu_expected):
    # Frequency-only jumps (phase continuous: 'continuous') -> c_m ~ 1/m^2 -> error ~ fs^-2 (ratio 4); phase jumps ('coherent', 'reset')
    # -> c_m ~ 1/m -> error ~ fs^-1 (ratio 2). Ratio tolerance 10 % (EMPIRICAL). Error <= 2 x self-convergence estimate (DERIVED for p >= 1).
    w = sf(2.5e-3)
    errs = []
    for fs in (80e3, 160e3, 320e3):
        L = ws.line_spectrum(w, fs, representation="envelope", f_c_hz=fc, model=model)
        # advance per repetition: f_k T_rep - f_c T_rep (coherent) = 20 + 10 k - f_c T_rep; continuous: C_rep = 55 cycles; reset: 0:
        # nu = -0.06 for f_c = 2503 in all three (the integer parts drop out)
        c = O.sfcw_lines(1e3, 500.0, 8, 2.5e-3, fc, L.line_index, model, nu_expected)    # nu from the independent derivation (parameter)
        err = np.max(np.abs(L.coefficient_v - c))
        errs.append(err)
        assert err <= 2.0 * L.aliasing_estimate_v * (1 + 1e-9)
        assert L.total_power_v2 == pytest.approx(1.0, rel=1e-12)
        assert abs(L.nu - nu_expected) < 1e-9
    p = 2.0 if model == "continuous" else 1.0
    assert errs[0] / errs[1] == pytest.approx(2 ** p, rel=0.10) and errs[1] / errs[2] == pytest.approx(2 ** p, rel=0.10)


def test_sfcw_line_amplitude_is_A_over_N_when_the_kernels_are_orthogonal():
    # df T = 1: |c(f_k)| = A / N for every convention (DERIVED above); the series is the Fourier series of ONE repetition.
    w = sf(2.0e-3)
    A = 1.3
    for model in MODELS:
        L = ws.line_spectrum(w, 80e3, representation="envelope", f_c_hz=2.75e3, model=model, amplitude_v=A)
        assert L.exactly_periodic is True and abs(L.nu) < 1e-9
        for m_k in (((1000.0 + 500.0 * np.arange(8)) - 2750.0) * w.T_rep):
            i = int(np.argmin(np.abs(L.line_index - round(m_k))))
            assert abs(L.line_index[i] - m_k) < 1e-9
            assert abs(L.amplitude_v[i] - A / 8.0) <= 2.0 * L.aliasing_estimate_v + 1e-12
    assert "A / N" in L.structure_note and "SFCW" in L.structure_note


def test_sfcw_record_composition_and_notes():
    w = sf(2.5e-3)
    s2 = ws.spectrum_of_chirp_repetition(w, 40e3, 2, representation="baseband")
    assert s2.n_samples == 1600 and s2.integer_repetitions and s2.line_spacing_hz == pytest.approx(50.0)
    assert s2.f_min_hz == 1000.0 and s2.f_max_hz == 4500.0 and s2.t_rep_s == pytest.approx(0.02)
    assert any("LINE structure" in n for n in s2.validity_notes)
    assert s2.repetition_periodic is True                                # f_k T_rep integer for every k: all conventions periodic
    s_half = ws.signal_spectrum(w, 40e3, representation="baseband", n_samples=1200)           # 1.5 repetitions
    assert s_half.integer_repetitions is False and s_half.n_whole_repetitions == 1
    # rf record at the scaled carrier (fs > 2 f_max = 9 kHz)
    r = ws.spectrum_of_chirp_repetition(w, 40e3, 1)
    assert r.representation == "rf" and r.nyquist_ratio == pytest.approx(40e3 / 9e3)
    assert r.total_power_v2 == pytest.approx(0.5, rel=1e-2)
    # an invalid SFCW phase model is a refusal naming 'model'
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.signal_spectrum(w, 40e3, n_reps=1, model="vco2")
    assert e.value.parameter == "model"


def test_phase_conventions_only_multiply_a_dwell_by_a_constant_phase():
    # A record of the single dwell k = 3 (t0 = 3 T): the three conventions give the SAME magnitude spectrum, and the complex spectra differ
    # by the constant exp(j (Theta_3^a - Theta_3^b)) with Theta_k from the DEFINITIONS (oracle sfcw_dwell_phases): the line structure of a
    # dwell is the same kernel; the conventions only decide its starting phase (the phase jumps at the dwell boundaries).
    T, fs, f_c = 2.5e-3, 40e3, 2750.0
    sp = {m: ws.signal_spectrum(sf(T), fs, representation="baseband", model=m, n_samples=100, t0_s=3 * T) for m in MODELS}
    th = {m: O.sfcw_dwell_phases(1e3, 500.0, 8, T, f_c, m)[3] for m in MODELS}
    big = sp["continuous"].amplitude_spectrum_v > 1e-3
    for a, b in (("coherent", "continuous"), ("reset", "continuous"), ("reset", "coherent")):
        np.testing.assert_allclose(sp[a].amplitude_spectrum_v, sp[b].amplitude_spectrum_v, rtol=0, atol=1e-10)
        ratio = sp[a].complex_amplitude_v[big] / sp[b].complex_amplitude_v[big]
        np.testing.assert_allclose(ratio, np.exp(1j * (th[a] - th[b])), rtol=0, atol=1e-9)
        assert abs(np.exp(1j * (th[a] - th[b])) - 1.0) > 0.1            # the phases really differ for these (non-integer) parameters
