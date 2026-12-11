"""Stage 8.3 / 8.4 tests: DFT / FFT, spectra, resolution and leakage (fmcwsim/dsp_spectrum.py). SYNTHETIC.

Oracles independent of the code under test: scipy.fft, scipy.signal.windows, the exact roots of unity for N = 4, an
O(N^2) DFT written here with np.exp, closed forms (Dirichlet / sinc) coded in this file, time-domain synthesis of the
two-tone records, scipy.optimize root finding. Tolerances are DERIVED (justification beside each) or labelled EMPIRICAL / MODEL.

FFT error model used for tolerances: a radix-2 FFT has relative 2-norm error <= c eps log2(m) (c ~ 5 in the usual
bounds); the reference direct DFT adds the error of its twiddle table (<= ~2 eps per entry) and of a pairwise sum
(eps log2 N). We use  tol = 10 eps (log2 m + 7) ||X||_2  (derived, observed ratios are ~30x below).
"""
import math

import numpy as np
import pytest
import scipy.fft as sfft
import scipy.signal.windows as sw
from scipy.optimize import brentq, minimize_scalar

from fmcwsim import adc
from fmcwsim import dsp_spectrum as S

EPS = np.finfo(float).eps


def fft_tol(m, norm):
    return 10 * EPS * (math.log2(m) + 7) * norm


def rng(seed):
    return np.random.default_rng(seed)


def cplx(n, seed):
    r = rng(seed)
    return r.standard_normal(n) + 1j * r.standard_normal(n)


def naive_dft(x, m):
    """Independent O(N m) DFT: full matrix with np.exp (accuracy ~ eps * 2 pi k n, fine for the sizes used)."""
    n = np.arange(x.size)
    k = np.arange(m)
    return np.exp(-2j * np.pi * np.outer(k, n) / m) @ x


# ------------------------------------------------------------------------------------------- 8.3 DFT definition
@pytest.mark.parametrize("n,m", [(8, 8), (100, 100), (127, 127), (64, 256), (250, 500), (100, 333), (1, 1), (1, 5)])
def test_fft_equals_direct_dft(n, m):
    x = cplx(n, n + m)
    d = S.dft_direct(x, m)
    f = S.fft(x, m)
    assert d.shape == f.shape == (m,)
    assert np.linalg.norm(d - f) <= fft_tol(max(m, 2), np.linalg.norm(d))
    # and both agree with the independent matrix DFT
    ref = naive_dft(x, m)
    assert np.linalg.norm(d - ref) <= 10 * EPS * (math.log2(max(m, 2)) + 7) * np.linalg.norm(ref) + 2e-13 * n
    assert np.linalg.norm(f - sfft.fft(x, m)) <= fft_tol(max(m, 2), np.linalg.norm(d))


def test_dft_direct_exact_for_n4_roots_of_unity():
    # N = 4: twiddles are 1, -j, -1, j; X is a Gaussian-integer combination. derived tol: twiddle table entries carry
    # cos(pi/2) = 6e-17 residue -> 4 eps ||x||_1
    x = np.array([1 + 2j, -3 + 0.5j, 2 - 1j, 0.25 + 4j])
    want = np.array([sum(x),
                     x[0] - 1j * x[1] - x[2] + 1j * x[3],
                     x[0] - x[1] + x[2] - x[3],
                     x[0] + 1j * x[1] - x[2] - 1j * x[3]])
    assert np.max(np.abs(S.dft_direct(x) - want)) <= 4 * EPS * np.sum(np.abs(x))


def test_zero_padding_is_appending_zeros():
    x = cplx(37, 3)
    assert np.max(np.abs(S.fft(x, 100) - sfft.fft(np.concatenate([x, np.zeros(63)])))) <= fft_tol(100, 10)
    assert np.max(np.abs(S.dft_direct(x, 100) - S.dft_direct(np.concatenate([x, np.zeros(63)])))) <= fft_tol(100, 10)


@pytest.mark.parametrize("m", [64, 100, 1000])
def test_parseval_exact(m):
    # sum |X|^2 = m sum |x|^2 (zero-padded to m). derived: both sides sums of m non-negative terms, relative error
    # <= 2 * (c eps log2 m) from the FFT plus summation rounding
    x = cplx(m - 7, m)
    X = S.fft(x, m)
    lhs, rhs = np.sum(np.abs(X) ** 2), m * np.sum(np.abs(x) ** 2)
    assert abs(lhs - rhs) <= 40 * EPS * (math.log2(m) + 7) * rhs


@pytest.mark.parametrize("n", [64, 127])
def test_hermitian_symmetry_of_real_input(n):
    x = rng(n).standard_normal(n)
    X = S.fft(x)
    k = np.arange(1, n)
    assert np.max(np.abs(X[n - k] - np.conj(X[k]))) <= fft_tol(n, np.linalg.norm(X))
    assert abs(X[0].imag) <= fft_tol(n, np.linalg.norm(X))
    d = S.dft_direct(x)
    assert np.max(np.abs(d[n - k] - np.conj(d[k]))) <= fft_tol(n, np.linalg.norm(X))


def test_linearity():
    x, y = cplx(200, 1), cplx(200, 2)
    a, b = 0.3 - 1.2j, -2.5 + 0.1j
    lhs = S.fft(a * x + b * y, 256)
    rhs = a * S.fft(x, 256) + b * S.fft(y, 256)
    assert np.linalg.norm(lhs - rhs) <= fft_tol(256, np.linalg.norm(rhs)) * 3
    lhs = S.dft_direct(a * x + b * y)
    rhs = a * S.dft_direct(x) + b * S.dft_direct(y)
    assert np.linalg.norm(lhs - rhs) <= fft_tol(200, np.linalg.norm(rhs)) * 3


@pytest.mark.parametrize("n,s", [(64, 5), (100, -17), (127, 1)])
def test_circular_shift_theorem(n, s):
    x = cplx(n, n)
    k = np.arange(n)
    # np.roll(x, s)[i] = x[i - s]  ->  X_shift[k] = X[k] exp(-j 2 pi k s / n)
    lhs = S.fft(np.roll(x, s))
    rhs = S.fft(x) * np.exp(-2j * np.pi * k * s / n)
    # derived: exp argument up to 2 pi n s / n contributes eps * 2 pi s per entry
    assert np.linalg.norm(lhs - rhs) <= fft_tol(n, np.linalg.norm(rhs)) + EPS * 2 * math.pi * abs(s) * np.linalg.norm(rhs)
    lhs = S.dft_direct(np.roll(x, s))
    rhs = S.dft_direct(x) * np.exp(-2j * np.pi * k * s / n)
    assert np.linalg.norm(lhs - rhs) <= fft_tol(n, np.linalg.norm(rhs)) + EPS * 2 * math.pi * abs(s) * np.linalg.norm(rhs)


# --------------------------------------------------------------------------------------------- frequency axes
@pytest.mark.parametrize("m", [8, 9, 64, 100, 127, 1])
def test_frequency_axes_against_scipy(m):
    fs = 1234.5
    assert np.max(np.abs(S.frequency_axis_twosided(m, fs) - sfft.fftfreq(m, d=1 / fs))) <= 4 * EPS * fs
    assert np.max(np.abs(S.frequency_axis_twosided(m, fs, shifted=True)
                         - sfft.fftshift(sfft.fftfreq(m, d=1 / fs)))) <= 4 * EPS * fs
    assert np.max(np.abs(S.frequency_axis_onesided(m, fs) - sfft.rfftfreq(m, d=1 / fs))) <= 4 * EPS * fs
    sh = S.frequency_axis_twosided(m, fs, shifted=True)
    assert np.all(np.diff(sh) > 0)


def test_axes_nyquist_labelling_and_resolution_cell():
    fs, m = 1000.0, 8
    assert S.frequency_axis_twosided(m, fs)[4] == -500.0           # even n: the Nyquist bin is -fs/2 in fft order
    assert S.frequency_axis_onesided(m, fs)[-1] == 500.0
    assert S.frequency_axis_onesided(9, fs)[-1] == 4 * fs / 9      # odd n: no Nyquist bin
    assert S.bin_spacing_hz(fs, 250) == 4.0 and S.observation_time_s(fs, 250) == 0.25
    assert S.bin_spacing_hz(fs, 250) * S.observation_time_s(fs, 250) == pytest.approx(1.0, abs=4 * EPS)


# --------------------------------------------------------------------------- normalisations: tones and windows
@pytest.mark.parametrize("n", [64, 100, 127])
@pytest.mark.parametrize("phi", [0.0, 0.7, -2.0])
def test_bin_centred_real_tone_single_bin_exact_amplitude(n, phi):
    A, k0, fs = 2.5, 5, 640.0
    t = np.arange(n)
    x = A * np.cos(2 * np.pi * k0 * t / n + phi)
    sp = S.amplitude_spectrum(x, fs)
    assert sp.onesided and sp.freq_hz[k0] == pytest.approx(k0 * fs / n, abs=4 * EPS * fs)
    tol = fft_tol(n, A * n) / n * 10
    assert abs(sp.values[k0] - A) <= tol
    assert abs(sp.complex_values[k0] - A * np.exp(1j * phi)) <= tol          # sign convention: X = A e^{j phi}
    others = np.delete(sp.values, k0)
    assert np.max(others) <= tol


@pytest.mark.parametrize("phi", [0.0, 0.9])
def test_one_sided_dc_and_nyquist_bins_are_not_doubled(phi):
    n, A = 64, 3.0
    t = np.arange(n)
    # DC tone A cos(phi): X[0] = n A cos(phi) -> reads A cos(phi), NOT 2 A cos(phi)
    sp = S.amplitude_spectrum(np.full(n, A * math.cos(phi)), 100.0)
    assert abs(sp.values[0] - A * abs(math.cos(phi))) <= 1e-12 and np.max(sp.values[1:]) <= 1e-12
    # Nyquist tone A cos(pi t + phi) = A cos(phi) (-1)^t -> reads A |cos(phi)| at the last bin, not doubled
    x = A * math.cos(phi) * (-1.0) ** t
    sp = S.amplitude_spectrum(x, 100.0)
    assert sp.freq_hz[-1] == 50.0
    assert abs(sp.values[-1] - A * abs(math.cos(phi))) <= 1e-12 and np.max(sp.values[:-1]) <= 1e-12
    # odd n_fft has no Nyquist bin: every bin but DC is doubled
    sp = S.amplitude_spectrum(np.cos(2 * np.pi * 3 * np.arange(9) / 9), 9.0)
    assert abs(sp.values[3] - 1.0) <= 1e-12 and sp.values.size == 5


def test_bin_centred_tone_with_hann_reads_amplitude_and_exact_neighbours():
    n, A, k0 = 128, 1.7, 9
    w = sw.hann(n, sym=False)
    x = A * np.cos(2 * np.pi * k0 * np.arange(n) / n + 0.3)
    sp = S.amplitude_spectrum(x, 1.0, w)
    # derived: Hann transform of a bin-centred tone has bins k0 (weight a0 = 1/2) and k0 +- 1 (a1/2 = 1/4): after division by
    # sum(w) = n/2 they read A and A/2
    tol = 1e-12
    assert abs(sp.values[k0] - A) <= tol
    assert abs(sp.values[k0 - 1] - A / 2) <= tol and abs(sp.values[k0 + 1] - A / 2) <= tol
    rest = np.delete(sp.values, [k0 - 1, k0, k0 + 1])
    assert np.max(rest) <= tol
    assert abs(sp.sum_w - n / 2) <= 1e-12 and abs(sp.enbw_bins - 1.5) <= 1e-12


def test_complex_tone_two_sided_sign_of_frequency():
    n, fs, A = 64, 640.0, 1.5
    t = np.arange(n)
    for k0 in (7, -7, 0):
        z = A * np.exp(1j * (2 * np.pi * k0 * t / n + 0.4))
        sp = S.amplitude_spectrum(z, fs)           # two-sided ascending (complex input)
        assert not sp.onesided and sp.shifted
        i = int(np.argmax(sp.values))
        assert sp.freq_hz[i] == pytest.approx(k0 * fs / n, abs=4 * EPS * fs)
        assert abs(sp.complex_values[i] - A * np.exp(0.4j)) <= 1e-12
        assert np.max(np.delete(sp.values, i)) <= 1e-12
    sp2 = S.amplitude_spectrum(z, fs, shifted=False)
    assert not sp2.shifted and sp2.freq_hz[0] == 0.0


def test_psd_integral_equals_mean_power_parseval_with_windows_and_padding():
    n, fs = 200, 500.0
    x = rng(9).standard_normal(n) * 0.8
    for w, m in ((None, 200), (sw.hann(n, sym=False), 200), (sw.blackman(n, sym=False), 512)):
        ww = np.ones(n) if w is None else w
        for onesided in (False, True):
            sp = S.periodogram(x, fs, w, n_fft=m, onesided=onesided)
            integral = np.sum(sp.values) * fs / m
            # one-sided doubling makes the sum over 0..fs/2 equal the two-sided sum (Hermitian)
            want = np.sum((x * ww) ** 2) / np.sum(ww ** 2)
            assert abs(integral - want) <= 40 * EPS * (math.log2(m) + 7) * want
            assert sp.unit.endswith("/ Hz") and sp.complex_values is None


def test_resolution_cell_is_independent_of_padding_but_grid_is_not():
    x = rng(1).standard_normal(100)
    a = S.periodogram(x, 1000.0, n_fft=100)
    b = S.periodogram(x, 1000.0, n_fft=1600)
    assert a.resolution_hz == b.resolution_hz == 10.0 and a.t_obs_s == b.t_obs_s == 0.1
    assert a.grid_spacing_hz == 10.0 and b.grid_spacing_hz == 0.625


# ------------------------------------------------------ MODEL statistics: white noise and quantization floor
def test_white_noise_periodogram_level_and_exponential_distribution():
    # MODEL: Gaussian white noise, rectangular window, one-sided PSD. Interior bins are independent exponentials with mean
    # 2 sigma^2 / fs and variance mean^2 -> the mean of M values has relative std 1/sqrt(M); fixed seed (deterministic).
    sigma, fs, n, r = 0.7, 1000.0, 512, 200
    xs = rng(2024).standard_normal((r, n)) * sigma
    vals = np.array([S.periodogram(x, fs).values for x in xs])        # (r, n/2 + 1)
    level = 2 * sigma ** 2 / fs
    inner = vals[:, 1:n // 2]
    m = inner.size
    assert abs(inner.mean() / level - 1) <= 4 / math.sqrt(m)           # 4 sigma, ~1.8 %
    # exponential distribution: P(v < mean) = 1 - 1/e ; binomial std sqrt(p (1 - p) / m)
    p = 1 - math.exp(-1)
    frac = np.mean(inner < level)
    assert abs(frac - p) <= 4 * math.sqrt(p * (1 - p) / m)
    # P(v > 3 mean) = e^-3
    q = math.exp(-3)
    assert abs(np.mean(inner > 3 * level) - q) <= 4 * math.sqrt(q * (1 - q) / m)


def test_white_noise_level_is_window_independent_and_edge_bins_have_half_level():
    # window normalisation sum(w^2) makes the level window independent (MODEL expectation). Hann: use every 3rd bin (bins
    # closer than 3 are correlated for Hann) so the 4/sqrt(M) bound applies. DC / Nyquist bins are chi^2_1: relative std sqrt(2).
    sigma, fs, n, r = 1.3, 200.0, 256, 300
    xs = rng(5).standard_normal((r, n)) * sigma
    w = sw.hann(n, sym=False)
    vals = np.array([S.periodogram(x, fs, w).values for x in xs])
    level = 2 * sigma ** 2 / fs
    sub = vals[:, 3:n // 2 - 2:3]
    assert abs(sub.mean() / level - 1) <= 4 / math.sqrt(sub.size)
    # edge bins (not doubled): expected level sigma^2 / fs = level / 2 (rect window, r = 2000 realisations)
    xs2 = rng(6).standard_normal((2000, 16)) * sigma
    v2 = np.array([S.periodogram(x, fs).values for x in xs2])
    for col in (0, -1):
        assert abs(v2[:, col].mean() / (level / 2) - 1) <= 4 * math.sqrt(2) / math.sqrt(2000)


def quantized_error(x_v, cfg):
    out = adc.quantize(x_v, cfg)
    return out.error_v, out


def test_quantization_noise_floor_inside_model_hypotheses():
    # MODEL (7.1): uniform white signal-independent error of variance Delta^2/12. Hypotheses: no saturation, input spanning
    # many LSB (here sigma_x = 102 LSB), a busy (noise-like) input not synchronised with the clock. Gaussian input, fixed seed.
    cfg = adc.ADCConfig(10, 4.0)
    d = cfg.step_v
    n, fs = 1 << 14, 1.0e5
    x = rng(11).standard_normal(n) * 0.8
    e, out = quantized_error(x, cfg)
    assert out.n_saturated == 0
    model = S.quantization_noise_psd_model(d, fs, onesided=True)
    assert model == pytest.approx(d * d / (6 * fs), rel=4 * EPS)
    assert S.quantization_noise_psd_model(d, fs, onesided=False) == pytest.approx(d * d / (12 * fs), rel=4 * EPS)
    # mean-square error: samples treated as independent uniform: var(e^2) = Delta^4 / 180 -> relative std 12 / sqrt(180 n);
    # tolerance 4 sigma = 2.8 % (derived; the iid assumption IS the model)
    tol_ms = 4 * 12 / math.sqrt(180 * n)
    assert abs(np.mean(e ** 2) / (d * d / 12) - 1) <= tol_ms
    sp = S.periodogram(e, fs)
    inner = sp.values[1:n // 2]
    # band averages vs the model level: 4 bands of M = 2048 exponential bins -> relative std 1/sqrt(M); plus the ms tolerance
    for b in np.array_split(inner, 4):
        assert abs(b.mean() / model - 1) <= 4 / math.sqrt(b.size) + tol_ms
    # whiteness: max / mean of M exponentials <= ln(M) + ln(1e6) with probability >= 1 - 1e-6 (derived)
    assert inner.max() / inner.mean() <= math.log(inner.size) + math.log(1e6)


def test_quantization_error_of_pure_tones_has_model_power_but_is_not_white():
    # Two incommensurate tones spanning ~100 LSB: the TOTAL error power still follows Delta^2/12 (EMPIRICAL tolerance 5 %,
    # observed 2.4 %; the iid-derived 2.8 % does not apply to a deterministic input), but the error spectrum is a line
    # spectrum (harmonics / intermodulation), so a flat Delta^2/12 LEVEL is not predicted bin by bin: max/mean ~ 160 against
    # the white-noise bound of ~23 (see the previous test). The model is an average statement, inside its hypotheses.
    cfg = adc.ADCConfig(10, 4.0)
    d = cfg.step_v
    n, fs = 1 << 14, 1.0e5
    t = np.arange(n) / fs
    x = 2.2 * np.sin(2 * np.pi * 12345.6789 * t + 0.3) + 1.1 * np.sin(2 * np.pi * 3456.789 * t + 1.0)
    e, out = quantized_error(x, cfg)
    assert out.n_saturated == 0
    assert abs(np.mean(e ** 2) / (d * d / 12) - 1) <= 0.05
    inner = S.periodogram(e, fs).values[1:n // 2]
    assert inner.max() / inner.mean() >= 50.0

def test_quantization_noise_model_fails_outside_its_hypotheses():
    cfg = adc.ADCConfig(10, 4.0)
    d = cfg.step_v
    n, fs = 1 << 12, 1.0e5
    t = np.arange(n) / fs
    model = S.quantization_noise_psd_model(d, fs)
    # (a) tiny bin-centred sine, amplitude 0.2 Delta: output code is constant 0, error = -x: a single spectral line
    k0 = 100
    x = 0.2 * d * np.sin(2 * np.pi * k0 * np.arange(n) / n)
    e, _ = quantized_error(x, cfg)
    assert np.max(np.abs(e + x)) == 0.0
    sp = S.periodogram(e, fs)
    inner = sp.values[1:n // 2]
    assert inner.max() / inner.mean() >= 1000.0          # derived bound for white error is ~ 22.8 (previous test); here a line
    assert abs(inner.mean() / model - 1) > 0.5           # level also far from Delta^2 / (6 fs)
    # (b) constant input 0.1 Delta: error constant, all power in DC
    e, _ = quantized_error(np.full(n, 0.1 * d), cfg)
    sp = S.periodogram(e, fs)
    assert np.max(sp.values[1:]) <= 1e-30 * (d * d / fs) and sp.values[0] > 0
    # (c) saturation: amplitude 1.5 V_ref clips -> n_saturated > 0 and the mean-square error far exceeds Delta^2/12
    x = 6.0 * np.sin(2 * np.pi * 12345.6789 * t)
    e, out = quantized_error(x, cfg)
    assert out.n_saturated > 0 and np.mean(e ** 2) > 100 * d * d / 12


# ----------------------------------------------------------------------------------------- 8.4 resolution, leakage
def K_direct(y, n):
    """Independent centred Dirichlet kernel: sum_n exp(-j 2 pi y (n - (N-1)/2) / N), real."""
    k = np.arange(n) - (n - 1) / 2.0
    return np.sum(np.exp(-2j * np.pi * np.outer(np.atleast_1d(y), k) / n), axis=1).real


@pytest.mark.parametrize("n", [16, 17, 64])
def test_dirichlet_kernel_equals_direct_sum_including_limits(n):
    y = np.concatenate([[0.0, 1.0, -1.0, 2.0, float(n), -float(n), 2.0 * n, 3.0 * n, 0.5, n + 0.5],
                        rng(n).uniform(-2 * n, 2 * n, 30)])
    # derived: phase arguments up to 2 pi * 2n * n/n -> error per term ~ eps * 4 pi n ; n terms
    tol = n * EPS * 4 * math.pi * n + 1e-10
    assert np.max(np.abs(S.dirichlet_kernel(y, n) - K_direct(y, n))) <= tol
    assert S.dirichlet_kernel(np.array([0.0]), n)[0] == n
    assert S.dirichlet_kernel(np.array([3.0]), n)[0] == 0.0      # exact nulls at integer offsets
    # the sign of the limit at y = j N is (-1)^{j (N-1)}: even n -> alternating, odd n -> +N
    assert S.dirichlet_kernel(np.array([float(n)]), n)[0] == n * (-1.0) ** (n - 1)
    assert S.dirichlet_kernel(np.array([2.0 * n]), n)[0] == n


def test_dirichlet_is_even_and_real_input_shape_preserved():
    y = rng(3).uniform(-10, 10, (3, 4))
    k = S.dirichlet_kernel(y, 32)
    assert k.shape == y.shape and np.max(np.abs(k - S.dirichlet_kernel(-y, 32))) <= 1e-12


@pytest.mark.parametrize("n,m", [(64, 64), (64, 256), (100, 1000), (127, 600)])
def test_padded_dft_equals_dtft_samples_and_analytic_kernel(n, m):
    # EXACT: X[k] = DTFT(f = k fs / m): padding samples the same DTFT more densely. Off-bin complex tone.
    fs, f0, amp = 800.0, 143.3, 1.7 - 0.4j
    t = np.arange(n)
    x = amp * np.exp(2j * np.pi * f0 * t / fs)
    fk = np.arange(m) * fs / m
    X = S.fft(x, m)
    closed = S.rect_tone_dtft(fk, f0, fs, n, amp)
    direct = S.dtft_direct(x, fk, fs)
    # derived: closed form error ~ eps * n (see module: sin(pi y) rounding over sin(pi y / n)); fft error as above
    tol = 20 * EPS * n + fft_tol(m, np.linalg.norm(X))
    assert np.max(np.abs(X - closed)) <= tol
    assert np.max(np.abs(X - direct)) <= tol
    # independent closed form written here (no module code)
    y = (fk - f0) * n / fs
    ref = amp * np.exp(-1j * np.pi * y * (n - 1) / n) * np.sin(np.pi * y) / np.sin(np.pi * y / n)
    assert np.max(np.abs(X - ref)) <= tol + 20 * EPS * n


def measured_width_bins(x, pad):
    """-3 dB width in bins of 1/T_obs from the zero-padded FFT magnitude (linear interpolation), written here."""
    n = x.size
    mag = np.abs(sfft.fft(x, n * pad))
    mag = np.fft.fftshift(mag)
    c = int(np.argmax(mag))
    thr = mag[c] / math.sqrt(2)
    r = c
    while mag[r + 1] >= thr:
        r += 1
    l = c
    while mag[l - 1] >= thr:
        l -= 1
    xr = r + (mag[r] - thr) / (mag[r] - mag[r + 1])
    xl = l - (mag[l] - thr) / (mag[l] - mag[l - 1])
    return (xr - xl) / pad


def test_zero_padding_never_improves_resolution_tone_width_in_hz():
    # bin-centred complex tone: the -3 dB width of its spectrum in Hz is set by T_obs, not by the padding. Closed form of the
    # width: root of |K(y)| / N = 1/sqrt 2 (finite N, here by root finding on an independent expression).
    fs, n, k0 = 1000.0, 256, 40
    x = np.exp(2j * np.pi * k0 * np.arange(n) / n)
    f = lambda y: abs(math.sin(math.pi * y) / (n * math.sin(math.pi * y / n)))
    yc = brentq(lambda y: f(y) - 1 / math.sqrt(2), 0.05, 1.0, xtol=1e-14)
    width_hz_closed = 2 * yc * fs / n
    widths = {}
    for pad in (8, 16, 64, 256):
        widths[pad] = measured_width_bins(x, pad) * fs / n
        h = 1.0 / pad
        # derived linear-interpolation bound: width error <= 2 (h^2/8) max|f''| / |f'| ; for sinc-like f at its -3 dB point
        # |f''|/|f'| <= 5 (checked by the finite difference below)
        s = 1e-4
        fpp = abs((f(yc + s) - 2 * f(yc) + f(yc - s)) / s ** 2)
        fp = abs((f(yc + s) - f(yc - s)) / (2 * s))
        assert fpp / fp <= 5.0
        assert abs(widths[pad] - width_hz_closed) <= 2 * (h * h / 8) * 5.0 * fs / n
    assert abs(widths[256] - width_hz_closed) <= 1e-3 * width_hz_closed
    # unpadded DFT spacing is the resolution cell: the padded width (0.886 cell) is below the cell but is NOT resolution
    assert 0.88 * fs / n < widths[256] < 0.89 * fs / n
    # doubling T_obs halves the width in Hz
    x2 = np.exp(2j * np.pi * (2 * k0) * np.arange(2 * n) / (2 * n))
    assert abs(measured_width_bins(x2, 64) * fs / (2 * n) - widths[256] / 2) <= 2e-3 * widths[256]


def test_off_bin_tone_leakage_levels_and_far_decay():
    # leakage of a tone delta bins off a DFT frequency: |X[k]| / (N A) = |K(k - delta)| / N at every bin (scipy.fft oracle)
    n, A, delta = 256, 1.3, 0.37
    k0 = 60
    f0 = (k0 + delta) / n
    x = A * np.exp(2j * np.pi * f0 * np.arange(n))
    X = np.abs(sfft.fft(x)) / (n * A)
    k = np.arange(n)
    y = (k - (k0 + delta))
    y = (y + n / 2) % n - n / 2           # periodic wrap of the DTFT onto the DFT grid
    want = np.abs(S.dirichlet_kernel(y, n)) / n
    assert np.max(np.abs(X - want)) <= 20 * EPS * n
    # far leakage ~ 1 / (pi |y|) for |y| << N (envelope of sinc): within 1/N relative of the exact value at 10.5 bins
    assert abs(S.dirichlet_kernel(np.array([10.5]), 4096)[0] / 4096 - 1 / (math.pi * 10.5)) <= 1e-5
    # first sidelobe of the rectangular window: -13.26 dB (maximum of |sinc| on (1, 2), by optimisation)
    r = minimize_scalar(lambda v: -abs(np.sinc(v)), bounds=(1.0, 2.0), method="bounded", options={"xatol": 1e-12})
    yy = np.linspace(1.0, 2.0, 100001)
    peak = np.max(np.abs(S.dirichlet_kernel(yy, 4096))) / 4096
    assert abs(20 * math.log10(peak) - 20 * math.log10(-r.fun)) <= 1e-4


def test_scalloping_loss_closed_form_and_measured():
    assert S.scalloping_loss_rect_db(0.0) == 0.0
    assert abs(float(S.scalloping_loss_rect_db(0.5)) - 20 * math.log10(math.pi / 2)) <= 1e-12     # 3.9224 dB = |sinc(1/2)|
    assert abs(float(S.scalloping_loss_rect_db(0.5)) - 3.92) <= 0.005
    # measured on a half-bin tone, n_fft = N (the picket fence): both neighbouring bins read the same level
    n = 128
    f0 = (20 + 0.5) / n
    x = np.exp(2j * np.pi * f0 * np.arange(n))
    X = np.abs(sfft.fft(x)) / n
    assert abs(X[20] - X[21]) <= 1e-13
    measured = -20 * math.log10(X[20])
    assert abs(measured - float(S.scalloping_loss_rect_db(0.5, n))) <= 1e-10
    # finite N differs slightly from the N -> infinity limit: 2/pi (1 + (pi/2N)^2 / 6)
    assert abs(float(S.scalloping_loss_rect_db(0.5, n)) - float(S.scalloping_loss_rect_db(0.5))) < 1e-3
    # padding by 8 reduces the picket-fence worst case to an offset of 1/16 bin: series -20 log10 sinc(d) = 8.6859 [(pi d)^2/6
    # + (pi d)^4/180 + (pi d)^6/2835] (derived Taylor series; truncation < 1e-8 dB) -> 0.0559 dB (sampling, not resolution)
    a = math.pi * 0.5 / 8
    series = 20 / math.log(10) * (a ** 2 / 6 + a ** 4 / 180 + a ** 6 / 2835)
    assert abs(float(S.scalloping_loss_rect_db(0.5 / 8)) - series) <= 1e-8


# --------------------------------------------------------------------------------------------- two-tone study
def sinc_d1(u):
    a = math.pi * u
    return math.pi * (a * math.cos(a) - math.sin(a)) / a ** 2


def sinc_d2(u):
    a = math.pi * u
    return math.pi ** 2 * ((2 - a * a) * math.sin(a) - 2 * a * math.cos(a)) / a ** 3


def curvature_Q(d, c):
    """(1 + c) K K'' + (1 - c) K'^2 with K = sinc (N -> inf), d = delta / 2: positive <=> the midpoint is a local MINIMUM
    of |S|^2 for equal-amplitude tones with relative phase cos(phi) = c (derived in the module docstring)."""
    return (1 + c) * np.sinc(d) * sinc_d2(d) + (1 - c) * sinc_d1(d) ** 2


def threshold_root(c):
    xs = np.linspace(0.05, 1.2, 4000)
    q = [curvature_Q(x, c) for x in xs]
    for i in range(len(xs) - 1):
        if q[i] < 0 <= q[i + 1]:
            return 2 * brentq(curvature_Q, xs[i], xs[i + 1], args=(c,), xtol=1e-14)
    raise AssertionError("no root")


def module_threshold(phi, n, lo=0.2, hi=2.0):
    """Smallest delta with two maxima, by bisection on the module's own predicate (1 maximum below, 2 above)."""
    assert S.two_tone_analysis(lo, phi, n).n_maxima == 1 and S.two_tone_analysis(hi, phi, n).n_maxima == 2
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if S.two_tone_analysis(mid, phi, n).n_maxima == 2:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("phi_deg", [0.0, 60.0, 90.0, 120.0])
def test_two_maxima_threshold_matches_derived_curvature_criterion(phi_deg):
    phi = math.radians(phi_deg)
    root = threshold_root(math.cos(phi))
    got = module_threshold(phi, 2048)
    # tolerance: near the pitchfork the two maxima sit at +-x*, x*^2 ~ (delta - delta_c); the grid (h = 1/256) sees them once
    # x* > h/2 -> detection lag ~ C h^2 with C <~ 30 -> 2e-3 bins; finite N shifts the root by O(1/N^2) ~ 1e-6 (EMPIRICAL margin)
    assert abs(got - root) <= 2e-3, (got, root)


def test_rayleigh_is_a_reference_not_a_separation_criterion():
    thr = {p: threshold_root(math.cos(math.radians(p))) for p in (0, 60, 90, 120)}
    # strictly decreasing with the relative phase: in phase needs MORE than Rayleigh (1 bin), quadrature LESS
    assert thr[0] > thr[60] > thr[90] > thr[120]
    assert thr[0] > 1.3 and thr[90] < 0.85
    # the module agrees on the two sides of Rayleigh at delta = 1 bin: in phase -> ONE maximum, quadrature -> TWO
    assert S.two_tone_analysis(1.0, 0.0, 2048).n_maxima == 1
    assert S.two_tone_analysis(1.0, math.pi / 2, 2048).n_maxima == 2
    # delta = 1.2 bins, in phase: one maximum although separated by more than 1 / T_obs
    assert S.two_tone_analysis(1.2, 0.0, 2048).n_maxima == 1
    # opposite phase: two lobes at ANY separation (S(0) = 0) but their positions are biased: not two resolved tones
    r = S.two_tone_analysis(0.2, math.pi, 2048)
    assert r.two_maxima and r.valley_to_peak_db < -100
    assert r.peak_bias_bins > 0.4 and not r.unbiased(0.1)
    # well separated tones: both unbiased, dip deep
    r = S.two_tone_analysis(4.0, 0.7, 2048)
    assert r.resolved_by_dip(20.0) and r.unbiased(0.1)
    # the residual bias is the other tone's sidelobe slope: at integer delta sinc(delta) = 0 and the peak of tone 1 moves by
    # u = -3 cos(phi) sinc'(delta) / pi^2 (derived: f = K(u)^2 + 2 c K(u) K(u - delta) with K(u) ~ 1 - pi^2 u^2 / 6 and
    # K(u - delta) ~ -sinc'(delta) u, so f' = -(2 pi^2 / 3) u - 2 c sinc'(delta) = 0); next-order terms: observed 3 % off
    pred = 3 * abs(math.cos(0.7)) * abs(sinc_d1(4.0)) / math.pi ** 2
    assert abs(r.peak_bias_bins - pred) <= 0.1 * pred


def test_midpoint_value_closed_form_and_symmetry():
    # |S(0)| = 2 |K(delta/2)| |cos(phi/2)| for equal amplitudes (derived: K even, S(0) = K(d) (1 + e^{j phi}))
    n = 512
    for delta, phi in ((0.9, 0.0), (1.3, 1.0), (2.2, math.pi / 2), (0.5, math.pi)):
        s0 = abs(S.two_tone_spectrum(np.array([0.0]), delta, phi, n)[0])
        want = 2 * abs(math.sin(math.pi * delta / 2) / math.sin(math.pi * delta / (2 * n))) * abs(math.cos(phi / 2))
        assert abs(s0 - want) <= 1e-9 * n
    x = np.linspace(-3, 3, 241)
    for phi in (0.3, 1.9, 3.0):
        a = np.abs(S.two_tone_spectrum(x, 1.1, phi, n))
        assert np.max(np.abs(a - a[::-1])) <= 1e-9 * n          # |S| is even in x for equal amplitudes


def synth_two_tone(n, delta, phi, pad, window=None, ratio=1.0):
    """Independent time-domain synthesis: tones at f = (k_c -+ delta/2) bins with phases referenced to the record centre."""
    t = np.arange(n) - (n - 1) / 2.0
    f1, f2 = -delta / 2.0 / n, delta / 2.0 / n
    z = np.exp(2j * np.pi * f1 * t) + ratio * np.exp(1j * phi) * np.exp(2j * np.pi * f2 * t)
    if window is not None:
        z = z * window
    X = sfft.fftshift(sfft.fft(z, n * pad))
    xb = (np.arange(n * pad) - (n * pad) // 2) / pad          # offset from the midpoint tone frequency (bins)
    return xb, X


def count_maxima(xb, X, ratio=0.5, span=4.0):
    m = np.abs(X)
    sel = np.abs(xb) <= span
    m = m[sel]
    pk = m.max()
    return int(np.sum((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]) & (m[1:-1] >= ratio * pk)))


def test_module_two_tone_response_equals_time_domain_synthesis():
    n, pad = 128, 16
    for delta, phi in ((0.8, 0.0), (1.5, 1.2), (3.0, math.pi)):
        xb, X = synth_two_tone(n, delta, phi, pad)
        sel = np.abs(xb) <= 4.0
        got = np.abs(S.two_tone_spectrum(xb[sel], delta, phi, n))
        assert np.max(np.abs(got - np.abs(X[sel]))) <= 1e-9 * n


def test_padding_does_not_create_resolution_it_only_samples_the_same_two_tone_curve():
    # tones 1.0 bin apart in phase: ONE maximum however finely the DTFT is sampled (padding 1, 4, 64); in quadrature two
    # maxima exist in the DTFT, visible once the grid is fine enough. The count tracks the analytic criterion, not the padding.
    n = 256
    for pad in (8, 64):
        xb, X = synth_two_tone(n, 1.0, 0.0, pad)
        assert count_maxima(xb, X) == 1
        xb, X = synth_two_tone(n, 1.0, math.pi / 2, pad)
        assert count_maxima(xb, X) == 2
    # in-phase delta = 0.5: one maximum at every padding
    for pad in (1, 8, 64):
        xb, X = synth_two_tone(n, 0.5, 0.0, pad)
        assert count_maxima(xb, X) == 1


def test_window_costs_resolution_two_tone_hann_versus_rectangular():
    # in phase, delta = 1.5 bins: rectangular resolves two maxima (> 1.3252), Hann does not (wider mainlobe); oracle: independent
    # time-domain synthesis with scipy's periodic Hann
    n, pad = 256, 16
    xb, Xr = synth_two_tone(n, 1.5, 0.0, pad)
    xb, Xh = synth_two_tone(n, 1.5, 0.0, pad, window=sw.hann(n, sym=False))
    assert count_maxima(xb, Xr) == 2 and count_maxima(xb, Xh) == 1
    assert S.two_tone_analysis(1.5, 0.0, n).n_maxima == 2
    assert S.two_tone_analysis(1.5, 0.0, n, window=sw.hann(n, sym=False)).n_maxima == 1
    # Hann with enough separation resolves again
    assert S.two_tone_analysis(3.0, 0.0, n, window=sw.hann(n, sym=False)).n_maxima == 2


def test_weak_second_tone_is_not_counted_as_a_maximum():
    r = S.two_tone_analysis(2.5, 0.0, 512, amp_ratio=0.0)
    assert r.n_maxima == 1 and abs(r.maxima_bins[0] + 1.25) <= 1e-3        # only tone 1 at -delta/2
    r = S.two_tone_analysis(2.5, 0.0, 512, amp_ratio=1.0)
    # peaks are pulled INWARD by the neighbour's sidelobe (in phase): bias 0.011 bins observed, bound 0.05 (EMPIRICAL)
    assert r.n_maxima == 2 and 0.0 < r.maxima_bins[0] + 1.25 < 0.05 and 0.0 < 1.25 - r.maxima_bins[1] < 0.05


# ------------------------------------------------------------------------------------------ input_status carry-over
CLEAN = {"nyquist_status": "SATISFIED", "bound_over_half_lsb": 0.001, "n_saturated": 0, "n_masked": 0, "n_warm_up": 0}


def test_input_status_certification_is_conservative():
    ok, why = S.certify_input_status(CLEAN)
    assert ok and why == ()
    assert S.certify_input_status(None) == (False, ("UNKNOWN: no Stage 7 input_status supplied",))
    assert S.certify_input_status({**CLEAN, "bound_over_half_lsb": 1.0})[0]          # bound at exactly Delta/2 is allowed
    bad = [{**CLEAN, "nyquist_status": "VIOLATED"}, {**CLEAN, "nyquist_status": "NOT_EVALUATED"},
           {**CLEAN, "bound_over_half_lsb": 1.000001}, {**CLEAN, "bound_over_half_lsb": float("nan")},
           {**CLEAN, "bound_over_half_lsb": None}, {**CLEAN, "n_saturated": 3}, {**CLEAN, "n_masked": 1},
           {**CLEAN, "input_certified": False}, {k: v for k, v in CLEAN.items() if k != "n_saturated"},
           {k: v for k, v in CLEAN.items() if k != "nyquist_status"},
           # finding C2: the mapping path applies the same criteria as dsp_record.SampledRecord.input_certified
           {**CLEAN, "n_warm_up": 50}, {**CLEAN, "n_warm_up": None}, {k: v for k, v in CLEAN.items() if k != "n_warm_up"},
           {**CLEAN, "nyquist_at_boundary": True}]
    for st in bad:
        ok, why = S.certify_input_status(st)
        assert not ok and len(why) >= 1, st
    # each of the C2 cases names its own reason (not an unrelated one)
    assert any("n_warm_up" in r for r in S.certify_input_status({**CLEAN, "n_warm_up": 50})[1])
    assert any("n_warm_up UNKNOWN" in r for r in S.certify_input_status({**CLEAN, "n_warm_up": None})[1])      # UNKNOWN, not '> 0'
    assert any("n_warm_up UNKNOWN" in r for r in S.certify_input_status({k: v for k, v in CLEAN.items() if k != "n_warm_up"})[1])
    assert any("BOUNDARY" in r for r in S.certify_input_status({**CLEAN, "nyquist_at_boundary": True})[1])
    assert S.certify_input_status({**CLEAN, "nyquist_at_boundary": False})[0]
    assert S.certify_input_status({**CLEAN, "nyquist_at_boundary": None})[0]          # not applicable (Nyquist not evaluated at a boundary)

    class Obj:
        nyquist_status = "SATISFIED"
        bound_over_half_lsb = 0.5
        n_saturated = 0
        n_warm_up = 0
    assert S.certify_input_status(Obj())[0]

    class ObjNoWarm:                       # an attribute-object WITHOUT n_warm_up is UNKNOWN -> not certified (was certified before C2)
        nyquist_status = "SATISFIED"
        bound_over_half_lsb = 0.5
        n_saturated = 0
    assert not S.certify_input_status(ObjNoWarm())[0]

    # the mapping path and the dsp_record object path agree on every flag combination (cross-check of the two certifiers)
    from fmcwsim import dsp_record as RR
    for nyq, bnd, nw, over in [("SATISFIED", False, 0, 0.1), ("SATISFIED", True, 0, 0.1), ("SATISFIED", False, 5, 0.1),
                               ("SATISFIED", False, None, 0.1), ("VIOLATED", False, 0, 0.1), ("SATISFIED", False, 0, 2.0),
                               ("SATISFIED", False, 0, float("nan"))]:
        st = RR._status("t", nyq, bnd, "r", 0.0, over, 0, 0, 0, nw, nw, "VALID", "", None)
        d = {"nyquist_status": nyq, "nyquist_at_boundary": bnd, "bound_over_half_lsb": over, "n_saturated": 0, "n_masked": 0,
             "n_warm_up": nw}
        assert S.certify_input_status(d)[0] == st.input_certified, d
        assert S.certify_input_status(st)[0] == st.input_certified, st


def test_periodogram_docstring_and_edge_bins_are_chi_square_one():
    """Finding C7b: DC and Nyquist bins of a REAL white record are chi-square(1): var / mean^2 = 2 (interior bins: 1, exponential).
    The docstring must say so. EMPIRICAL check: M = 4000 records of N = 64; the standard error of var/mean^2 for chi2(1) is
    ~ sqrt(var of sample variance / M) ~ 0.1 (kurtosis 15), so a 0.4 window is ~ 4 sigma; the interior ratio 1 has se ~ 0.03."""
    assert "chi-square" in S.periodogram.__doc__ and "INTERIOR" in S.periodogram.__doc__
    g = np.random.default_rng(777)
    x = g.standard_normal((4000, 64))
    p = np.array([S.periodogram(r, 1.0, None).values for r in x])
    dc, nyq, mid = p[:, 0], p[:, -1], p[:, 5]
    for v in (dc, nyq):
        assert abs(np.var(v, ddof=1) / np.mean(v) ** 2 - 2.0) < 0.4
    assert abs(np.var(mid, ddof=1) / np.mean(mid) ** 2 - 1.0) < 0.15


def test_spectra_carry_input_status_and_never_claim_certification_without_it():
    x = rng(1).standard_normal(64)
    sp = S.periodogram(x, 100.0)
    assert sp.input_certified is False and "UNKNOWN" in sp.input_certification_reasons[0]
    sp = S.amplitude_spectrum(x, 100.0, input_status=CLEAN)
    assert sp.input_certified is True and sp.input_status is CLEAN
    sp = S.amplitude_spectrum(x, 100.0, input_status={**CLEAN, "n_saturated": 2})
    assert sp.input_certified is False and any("n_saturated" in r for r in sp.input_certification_reasons)
    assert sp.label == "SYNTHETIC" and "no I/Q imbalance" in sp.scope
    for arr in (sp.freq_hz, sp.values):
        assert not arr.flags.writeable


# ---------------------------------------------------------------------------------------------------- refusals
def test_refusals_name_the_parameter():
    x = rng(1).standard_normal(32)
    z = cplx(32, 1)
    cases = [
        (lambda: S.fft(x, 31), "n_fft"),
        (lambda: S.dft_direct(x, 16), "n_fft"),
        (lambda: S.fft(x, 33.0), "n_fft"),
        (lambda: S.fft(x, True), "n_fft"),
        (lambda: S.fft(x, S.MAX_N_FFT + 1), "n_fft"),
        (lambda: S.dft_direct(x, 64, max_n=32), "max_n"),
        (lambda: S.fft(np.array([1.0, np.nan])), "x"),
        (lambda: S.fft(np.array([1.0, np.inf])), "x"),
        (lambda: S.fft(np.ones((2, 2))), "x"),
        (lambda: S.fft(np.array([])), "x"),
        (lambda: S.fft(np.array([True, False])), "x"),
        (lambda: S.fft(np.array(["a", "b"])), "x"),
        (lambda: S.fft(np.ma.masked_array(x, mask=[True] + [False] * 31)), "x"),
        (lambda: S.amplitude_spectrum(np.ma.masked_array(x, mask=[True] + [False] * 31), 1.0), "x"),
        (lambda: S.amplitude_spectrum(x, 0.0), "fs_hz"),
        (lambda: S.amplitude_spectrum(x, -1.0), "fs_hz"),
        (lambda: S.amplitude_spectrum(x, float("nan")), "fs_hz"),
        (lambda: S.amplitude_spectrum(x, True), "fs_hz"),
        (lambda: S.amplitude_spectrum(x, 1.0, np.ones(31)), "window"),
        (lambda: S.amplitude_spectrum(x, 1.0, np.ones(64)), "window"),
        (lambda: S.amplitude_spectrum(x, 1.0, np.zeros(32)), "window"),
        (lambda: S.amplitude_spectrum(x, 1.0, -np.ones(32)), "window"),
        (lambda: S.amplitude_spectrum(x, 1.0, np.full(32, np.nan)), "window"),
        (lambda: S.amplitude_spectrum(x, 1.0, np.ones(32, dtype=complex)), "window"),
        (lambda: S.amplitude_spectrum(z, 1.0, onesided=True), "onesided"),
        (lambda: S.periodogram(z, 1.0, onesided=True), "onesided"),
        (lambda: S.periodogram(x, 1.0, onesided="yes"), "onesided"),
        (lambda: S.periodogram(x, 1.0, shifted=1), "shifted"),
        (lambda: S.frequency_axis_twosided(8, 1.0, shifted="x"), "shifted"),
        (lambda: S.frequency_axis_onesided(0, 1.0), "n_fft"),
        (lambda: S.bin_spacing_hz(1.0, 0), "n"),
        (lambda: S.dirichlet_kernel(np.array([np.nan]), 8), "offset_bins"),
        (lambda: S.dirichlet_kernel(np.array([1.0]), 1), "n"),
        (lambda: S.dtft_direct(x, np.array([np.inf]), 1.0), "freqs_hz"),
        (lambda: S.two_tone_spectrum(np.array([0.0]), 1.0, 0.0, 64, amp_ratio=-1.0), "amp_ratio"),
        (lambda: S.two_tone_spectrum(np.array([0.0]), 1.0, 0.0, 64, window=np.ones(32)), "window"),
        (lambda: S.two_tone_analysis(-1.0, 0.0, 64), "delta_bins"),
        (lambda: S.two_tone_analysis(1.0, float("nan"), 64), "phase_rad"),
        (lambda: S.quantization_noise_psd_model(0.0, 1.0), "step_v"),
        (lambda: S.quantization_noise_psd_model(1.0, -1.0), "fs_hz"),
    ]
    for fn, param in cases:
        with pytest.raises(S.Stage8SpectrumRefusal) as e:
            fn()
        assert e.value.parameter == param, (param, str(e.value))
        assert isinstance(e.value, ValueError)


def test_masked_samples_are_never_filled_and_truncation_never_silent():
    x = np.ma.masked_array(np.arange(16.0), mask=np.arange(16) == 5)
    with pytest.raises(S.Stage8SpectrumRefusal):
        S.periodogram(x, 1.0)
    # no output of any API is shorter than requested: n_fft = N is accepted, N - 1 refused
    assert S.fft(np.ones(16), 16).size == 16
    with pytest.raises(S.Stage8SpectrumRefusal):
        S.fft(np.ones(16), 15)

