"""Extension E8a: fmcwsim/dsp_tf.py - STFT / spectrogram, ridge tracking, per-segment NLS tone fit, theory-vs-estimate comparison.
(The range-time map and the range-bin phase series are tested in tests/test_ext_e8a_rangetime.py.) SYNTHETIC (EXAMPLE values).

Oracles, none sharing code with the module under test:
  O1 closed forms: a bin-centred Hann-windowed tone reads (A/2, A, A/2) exactly; the exact chirp ridge f(t_c); the overlap-add sums of a window by
     explicit loops;
  O2 scipy.signal.ShortTimeFFT (an independent STFT implementation; window arrays come from dsp_window) and scipy.signal.check_COLA;
  O3 a direct O(N^2) DFT written in the test with an integer-residue twiddle, per segment;
  O4 the exact Fisher / CRB closed form 6 sigma_c^2 / ((2 pi)^2 A^2 T^2 N (N^2 - 1)) (Richards 7.63, complex tone) and Monte Carlo;
  O5 an independent numerical maximiser of |DTFT_w|^2 (scipy.optimize.minimize_scalar) for the first-order moment centre of an asymmetric window;
  O6 dsp_range.parabolic_bias_bound_bins (accepted module) for the deterministic bias of the parabolic interpolation.
Tolerances are DERIVED (justification beside each) or labelled EMPIRICAL / NUMERICAL. Records are <= 2^16 samples (the Monte Carlo of the CRB uses
2^16 samples = 1024 independent segments of 64 to bring the standard error of the variance ratio to 4.4 %).
"""
import dataclasses
import inspect
import math

import numpy as np
import pytest
import scipy.signal as sg
from scipy.optimize import minimize_scalar

from fmcwsim import dsp_range as DRNG
from fmcwsim import dsp_record as R
from fmcwsim import dsp_tf as TF
from fmcwsim import dsp_window as W

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
FS = 1000.0


def rec_of(x, fs=FS, t0=0.0):
    return R.from_arrays(np.asarray(x), fs, t0)


def chirp(n, f0, mu, fs=FS, amp=1.0, phase=0.3):
    t = np.arange(n) / fs
    return amp * np.exp(1j * (TWO_PI * (f0 * t + 0.5 * mu * t ** 2) + phase)), t


def direct_dft(x, n_fft):
    """O3: X[k] = sum_n x[n] exp(-j 2 pi (k n mod n_fft) / n_fft): the integer residue is reduced BEFORE the float division."""
    n = np.arange(x.size)
    k = np.arange(n_fft)[:, None]
    return np.sum(x[None, :] * np.exp(-2j * math.pi * ((k * n[None, :]) % n_fft) / n_fft), axis=1)


# ================================================================================================================ windows
def test_window_centre_is_the_symmetry_centre_and_the_moment_centre_otherwise():
    L = 64
    c, k = TF.window_centre_index(np.ones(L))
    assert c == (L - 1) / 2 and "exact" in k
    c, k = TF.window_centre_index(sg.get_window("hann", L, fftbins=False))               # sample-symmetric
    assert c == (L - 1) / 2
    for name in ("hann", "blackman"):                                                     # periodic with w[0] = 0
        c, k = TF.window_centre_index(W.make_window(name, L))
        assert c == L / 2 and "periodic" in k
    # the periodic Hamming has w[0] = 0.08: not symmetric -> first-order moment centre, different from L/2
    wh = W.make_window("hamming", L)
    c, k = TF.window_centre_index(wh)
    assert "moment" in k and abs(c - L / 2) > 0.05
    # O5: independent numerical maximiser of |DTFT_w|^2 for a chirp of small rate: the peak sits at f0 + mu c
    q = 0.02
    mu_n = q / L ** 2                                                                       # cycles / sample^2
    n = np.arange(L)

    def neg_power(f):
        d = np.sum(wh * np.exp(1j * TWO_PI * (0.5 * mu_n * n ** 2 - f * n)))
        return -(d.real ** 2 + d.imag ** 2)
    res = minimize_scalar(neg_power, bracket=(-0.01, 0.0, 0.01), tol=1e-14)
    assert res.x / mu_n == pytest.approx(c, abs=0.05)                                        # EMPIRICAL: O(q^2) residual of the first-order centre
    assert abs(res.x / mu_n - L / 2) > 0.1                                                  # the naive L/2 is wrong for this window
    # asymmetric custom window is accepted with the moment centre; degenerate / invalid ones are refused
    ramp = np.linspace(0.1, 1.0, L)
    assert TF.window_centre_index(ramp)[0] > (L - 1) / 2
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.window_centre_index(np.r_[1.0, np.zeros(L - 1)])
    assert ei.value.parameter == "window"


# ============================================================================================================ overlap / COLA
@pytest.mark.parametrize("name", ["rectangular", "hann", "hamming", "blackman"])
@pytest.mark.parametrize("hop", [8, 16, 21, 32, 64])
def test_overlap_add_sums_equal_explicit_loops_and_scipy_check_cola(name, hop):
    L = 64
    w = np.ones(L) if name == "rectangular" else W.make_window(name, L)
    oa = TF.overlap_add(w, hop)
    p1 = np.array([sum(w[r + k * hop] for k in range(L) if r + k * hop < L) for r in range(hop)])
    p2 = np.array([sum(w[r + k * hop] ** 2 for k in range(L) if r + k * hop < L) for r in range(hop)])
    assert np.max(np.abs(oa.p_sum - p1)) <= 8 * EPS * L and np.max(np.abs(oa.p_energy - p2)) <= 8 * EPS * L
    assert oa.cola_sum == bool(sg.check_COLA(w, L, L - hop)) and oa.cola_energy == bool(sg.check_COLA(w * w, L, L - hop))
    if oa.cola_sum:
        assert oa.sum_value == pytest.approx(float(np.sum(w)) / hop, rel=1e-12)
    else:
        assert math.isnan(oa.sum_value) and oa.sum_deviation > 1e-6
    if oa.cola_energy:
        assert oa.energy_value == pytest.approx(float(np.sum(w * w)) / hop, rel=1e-12)
    # known closed forms: periodic Hann is COLA for hop L/2, L/4 and its square only from L/4 (cos 2 theta term)
    if name == "hann":
        assert oa.cola_sum == (L % hop == 0 and hop <= L // 2) and oa.cola_energy == (L % hop == 0 and hop <= L // 4)


def test_overlap_add_refusals():
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.overlap_add(np.ones(16), 17)
    assert ei.value.parameter == "hop"
    for hop in (0, 2.5, True):
        with pytest.raises(TF.TimeFrequencyRefusal) as ei:
            TF.overlap_add(np.ones(16), hop)
        assert ei.value.parameter == "hop"
    with pytest.raises(TF.TimeFrequencyRefusal):
        TF.overlap_add(np.ones((4, 4)), 2)


# ====================================================================================================================== STFT
def test_bin_centred_tones_read_their_amplitude_exactly_real_and_complex():
    """O1: Hann (periodic): a bin-centred tone gives (A/2, A, A/2) in the amplitude spectrum, zero elsewhere. Tolerance DERIVED: FFT rounding
    ~ eps log2 N relative to the input norm, normalised by sum(w) = L/2 (factor 2) -> 32 eps log2(L) A."""
    L, hop, k0, a = 64, 16, 10, 0.7
    f0 = k0 * FS / L
    t = np.arange(1000) / FS
    tol = 32 * EPS * math.log2(L) * a
    S = TF.stft(rec_of(a * np.cos(TWO_PI * f0 * t + 0.9)), segment_length=L, hop=hop, window="hann")
    assert S.onesided and not S.is_iq and S.freq_hz[k0] == f0 and S.freq_hz[0] == 0.0 and S.freq_hz[-1] == FS / 2
    expect = np.zeros(L // 2 + 1)
    expect[k0], expect[k0 - 1], expect[k0 + 1] = a, a / 2, a / 2
    assert np.max(np.abs(S.values - expect[None, :])) <= tol
    Sc = TF.stft(rec_of(a * np.exp(1j * (TWO_PI * f0 * t + 0.9))), segment_length=L, hop=hop, window="hann")
    assert not Sc.onesided and Sc.is_iq and Sc.freq_hz[0] == -FS / 2 and Sc.freq_hz[L // 2 + k0] == f0
    expect_c = np.zeros(L)
    expect_c[L // 2 + k0], expect_c[L // 2 + k0 - 1], expect_c[L // 2 + k0 + 1] = a, a / 2, a / 2
    assert np.max(np.abs(Sc.values - expect_c[None, :])) <= tol
    assert np.all(np.diff(Sc.freq_hz) > 0)                                              # ascending
    # rectangular window: a bin-centred tone is a single line of height A
    Sr = TF.stft(rec_of(a * np.exp(1j * TWO_PI * f0 * t)), segment_length=L, hop=hop, window=None)
    exp_r = np.zeros(L)
    exp_r[L // 2 + k0] = a
    assert np.max(np.abs(Sr.values - exp_r[None, :])) <= tol and Sr.window_name == "rectangular"


@pytest.mark.parametrize("name", ["rectangular", "hann", "hamming", "blackman"])
@pytest.mark.parametrize("iq", [False, True])
def test_parity_with_scipy_short_time_fft_after_normalisation(name, iq):
    """O2: scipy.signal.ShortTimeFFT with the SAME window array: 'magnitude' scaling divides by sum(w), 'psd' by sqrt(f_s sum(w^2)); 'onesided2X'
    doubles the interior bins of a real record (our one-sided convention), 'centered' is the ascending two-sided axis. Complete slices only
    (between lower_border_end and upper_border_begin). Tolerance DERIVED: both are FFTs of the same data, 32 eps log2(L) max|S|."""
    L, hop, n = 64, 16, 1000
    rng = np.random.default_rng(1)
    x = rng.standard_normal(n) + (1j * rng.standard_normal(n) if iq else 0.0)
    w = np.ones(L) if name == "rectangular" else W.make_window(name, L)
    rec = rec_of(x, FS, 0.25)
    mode = "centered" if iq else "onesided2X"
    for scaling, scale_to in (("amplitude", "magnitude"), ("psd", "psd")):
        S = TF.stft(rec, segment_length=L, hop=hop, window=name, scaling=scaling)
        sft = sg.ShortTimeFFT(w, hop, FS, fft_mode=mode, scale_to=scale_to)
        p0, p1 = sft.lower_border_end[1], sft.upper_border_begin(n)[1]
        ref = np.abs(sft.stft(x, p0=p0, p1=p1)).T
        if scaling == "psd":
            ref = ref ** 2
        assert ref.shape == S.values.shape and S.n_segments == p1 - p0
        assert np.max(np.abs(S.values - ref)) <= 32 * EPS * math.log2(L) * float(np.max(ref)) * (1.0 if scaling == "amplitude" else 8.0)
        np.testing.assert_allclose(sft.f, S.freq_hz, rtol=0, atol=1e-9)
        if name in ("hann", "blackman"):      # scipy marks the window index L // 2; the periodic Hann / Blackman symmetry centre is L / 2: same instant
            np.testing.assert_allclose(sft.t(n, p0=p0, p1=p1) + 0.25, S.time_s, rtol=0, atol=1e-12)
        else:                                 # rectangular (L-1)/2 and the moment centre of the Hamming differ from L/2: stated difference
            assert np.max(np.abs(sft.t(n, p0=p0, p1=p1) + 0.25 - S.time_s)) > 1e-4


def test_segment_spectra_equal_a_direct_dft_with_the_window_applied_before_zero_padding():
    L, hop, nfft = 48, 20, 100
    rng = np.random.default_rng(2)
    x = rng.standard_normal(500) + 1j * rng.standard_normal(500)
    w = W.make_window("hamming", L)
    S = TF.stft(rec_of(x), segment_length=L, hop=hop, window="hamming", n_fft=nfft)
    assert S.n_fft == nfft and S.grid_spacing_hz == FS / nfft and S.resolution_hz == FS / L
    for k in (0, 1, S.n_segments // 2, S.n_segments - 1):
        seg = x[k * hop:k * hop + L]
        d = np.fft.fftshift(direct_dft(seg * w, nfft)) / np.sum(w)
        assert np.max(np.abs(S.complex_values[k] - d)) <= 16 * EPS * math.log2(nfft) * float(np.max(np.abs(d))) * 4
        assert np.array_equal(S.values[k], np.abs(S.complex_values[k]))
        assert S.start_index[k] == k * hop and S.start_time_s[k] == k * hop / FS
    # real record: one-sided, interior doubled
    xr = x.real
    Sr = TF.stft(rec_of(xr), segment_length=L, hop=hop, window="hamming", n_fft=nfft)
    seg = xr[hop:hop + L]
    d = direct_dft(seg * w, nfft)[: nfft // 2 + 1] / np.sum(w)
    d[1:(nfft - 1) // 2 + 1] *= 2.0
    assert np.max(np.abs(Sr.complex_values[1] - d)) <= 16 * EPS * math.log2(nfft) * float(np.max(np.abs(d))) * 4


@pytest.mark.parametrize("hop", [16, 8])
def test_psd_parseval_per_segment_and_overlap_add_energy_identity_for_cola_windows(hop):
    """Per segment (EXACT, Parseval): sum over the two-sided bins of PSD x f_s / n_fft = sum|x w|^2 / sum(w^2). Over the record (EXACT identity):
    sum_k sum_n |x[k hop + n] w[n]|^2 = sum_m |x[m]|^2 q[m], q[m] = sum_k w[m - k hop]^2 by explicit loops; for a window whose square is COLA
    q[m] = sum(w^2)/hop on the samples covered by L/hop segments (Hann periodic, hop L/4 and L/8 here)."""
    L, n = 64, 700
    rng = np.random.default_rng(3)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    w = W.make_window("hann", L)
    S = TF.spectrogram(rec_of(x), segment_length=L, hop=hop, window="hann", n_fft=128)
    assert S.scaling == "psd" and S.complex_values is None and S.cola.cola_energy
    df = FS / S.n_fft
    seg_energy = np.array([np.sum(np.abs(x[k * hop:k * hop + L] * w) ** 2) for k in range(S.n_segments)])
    psd_energy = np.sum(S.values, axis=1) * df * np.sum(w * w)
    assert np.max(np.abs(psd_energy - seg_energy) / seg_energy) <= 64 * EPS * math.log2(128)
    q = np.zeros(n)
    for k in range(S.n_segments):
        q[k * hop:k * hop + L] += w * w
    lhs = float(np.sum(seg_energy))
    rhs = float(np.sum(np.abs(x) ** 2 * q))
    assert lhs == pytest.approx(rhs, rel=64 * EPS * math.log2(n))
    interior = slice(L - hop, (S.n_segments - 1) * hop + 1)
    assert np.max(np.abs(q[interior] - np.sum(w * w) / hop)) <= 16 * EPS * (L / hop + 1)
    assert S.cola.energy_value == pytest.approx(np.sum(w * w) / hop, rel=1e-12) and S.cola.energy_value == pytest.approx(1.5 * 16 / hop)
    assert S.uncovered_tail_samples == n - ((S.n_segments - 1) * hop + L) and "energy" in S.normalization_note
    # the window sum of one hop-comb is constant too (Hann is COLA): reconstruction weights
    assert S.cola.cola_sum and S.cola.sum_value == pytest.approx(np.sum(w) / hop, rel=1e-12)


def test_non_cola_hop_is_reported_not_hidden():
    S = TF.stft(rec_of(np.ones(300, dtype=complex)), segment_length=64, hop=24, window="hann")
    assert not S.cola.cola_sum and not S.cola.cola_energy and S.cola.sum_deviation > 1e-3
    assert any("not COLA" in w for w in S.warnings)


def test_time_axis_resolution_and_overlap_fields():
    L, hop, n = 64, 16, 1000
    x = np.ones(n, dtype=complex)
    for name, centre in (("hann", L / 2), ("blackman", L / 2), (None, (L - 1) / 2)):
        S = TF.stft(rec_of(x, FS, 2.0), segment_length=L, hop=hop, window=name)
        assert S.window_centre_samples == centre
        assert np.max(np.abs(S.time_s - (2.0 + (np.arange(S.n_segments) * hop + centre) / FS))) <= 8 * EPS * 3.0
        assert S.resolution_hz == FS / L and S.segment_s == L / FS and S.hop_s == hop / FS and S.overlap_fraction == 0.75
        assert S.resolution_hz * S.segment_s == pytest.approx(1.0, rel=1e-15)               # cell x T_seg = 1
        assert S.n_segments == (n - L) // hop + 1 and S.uncovered_tail_samples == n - ((S.n_segments - 1) * hop + L)
    assert S.input_certified is False and any("tail" in w or "not covered" in w for w in S.warnings) == (S.uncovered_tail_samples > 0)


def test_zero_padding_never_improves_the_frequency_resolution_but_a_longer_segment_does():
    """Two equal tones 0.5 cell apart (cell = f_s / L) stay ONE line for every n_fft (padding only samples the same spectrum); with a segment 4 times
    longer the same tones are 2 cells apart and give two lines (rectangular window: two maxima need > 1.33 bins in phase, > 0.83 quadrature)."""
    def n_peaks(x, L, nfft):
        S = TF.stft(rec_of(x), segment_length=L, hop=L, window=None, n_fft=nfft)
        row = S.values[0]
        pk = np.flatnonzero((row[1:-1] > row[:-2]) & (row[1:-1] >= row[2:]) & (row[1:-1] > 0.5 * np.max(row)))
        return pk.size
    L = 64
    cell = FS / L
    t = np.arange(8 * L) / FS
    for ph in (0.0, -math.pi / 2):                          # centre phase quadrature / in phase (phi_c = phi_s + pi delta (N-1)/N, delta = 0.5)
        x = np.exp(1j * (TWO_PI * (200.0 - 0.25 * cell) * t)) + np.exp(1j * (TWO_PI * (200.0 + 0.25 * cell) * t + ph))
        for nfft in (L, 4 * L, 16 * L):
            assert n_peaks(x, L, nfft) == 1, (ph, nfft)
        assert n_peaks(x, 4 * L, 16 * 4 * L) == 2, ph


def test_stft_refusals_name_the_parameter():
    rec = rec_of(np.ones(200, dtype=complex))
    recr = rec_of(np.ones(200))
    cases = [
        (dict(record=np.ones(200)), "record"),
        (dict(record=rec, segment_length=3, hop=1), "segment_length"), (dict(record=rec, segment_length=2.5, hop=1), "segment_length"),
        (dict(record=rec, segment_length=True, hop=1), "segment_length"), (dict(record=rec, segment_length=201, hop=1), "segment_length"),
        (dict(record=rec, segment_length=64, hop=0), "hop"), (dict(record=rec, segment_length=64, hop=65), "hop"),
        (dict(record=rec, segment_length=64, hop=16, window="gauss"), "window"),
        (dict(record=rec, segment_length=64, hop=16, window=np.ones(63)), "window"),
        (dict(record=rec, segment_length=64, hop=16, window=-np.ones(64)), "window"),
        (dict(record=rec, segment_length=64, hop=16, n_fft=32), "n_fft"),
        (dict(record=rec, segment_length=64, hop=16, scaling="db"), "scaling"),
        (dict(record=rec, segment_length=64, hop=16, onesided=True), "onesided"),
        (dict(record=recr, segment_length=64, hop=16, onesided="yes"), "onesided"),
    ]
    for kw, param in cases:
        r = kw.pop("record")
        with pytest.raises(TF.TimeFrequencyRefusal) as ei:
            TF.stft(r, **({"segment_length": 64, "hop": 16} | kw))
        assert ei.value.parameter == param, (kw, ei.value)
    Sr = TF.stft(recr, segment_length=64, hop=16, onesided=False)
    assert not Sr.onesided and Sr.freq_hz[0] == -FS / 2


# ============================================================================================================= ridge tracking
def _ridge_error(r, f0, mu):
    return r.freq_hz - (f0 + mu * r.time_s)


@pytest.mark.parametrize("name", ["rectangular", "hann", "blackman"])
@pytest.mark.parametrize("q", [0.01, 0.1, 0.4])
def test_chirp_ridge_by_the_dtft_root_reads_the_instantaneous_frequency_at_the_segment_centre(name, q):
    """DERIVED: for a window symmetric about c_w the windowed chirp is even about c_w times a pure tone, so |DTFT| is even about f(t_c) and the root of its
    derivative IS f(t_c) while that stationary point is the maximum. Tolerance NUMERICAL: brentq xtol 1e-14 f_s = 1e-11 Hz plus the rounding of the
    sums (L eps), 1e-9 Hz. The slope of the ridge equals the chirp rate within the DERIVED bound B sum|t - t_mean| / sum (t - t_mean)^2 (the LS slope error
    for ridge errors bounded by B)."""
    L, hop = 128, 32
    mu = q / (L / FS) ** 2
    x, _ = chirp(8192, 100.0, mu)
    r = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, window=None if name == "rectangular" else name, method="dtft_root")
    assert np.all(r.status == "EVALUATED") and r.method == "dtft_root" and r.n_segments == (8192 - L) // hop + 1
    assert np.max(np.abs(_ridge_error(r, 100.0, mu))) <= 1e-9
    t = r.time_s
    bound = 1e-9 * np.sum(np.abs(t - t.mean())) / np.sum((t - t.mean()) ** 2)
    assert abs(np.polyfit(t, r.freq_hz, 1)[0] - mu) <= bound + 8 * EPS * mu
    assert np.allclose(r.quasi_stationarity[1:-1], q, rtol=1e-6) and r.quasi_stationarity_source.startswith("local slope")
    assert r.guard_bins == (1.0 if name == "rectangular" else 2.0 if name == "hann" else 3.0)


def test_ridge_amplitude_is_exact_for_a_tone_and_loses_the_chirp_spreading_for_a_chirp():
    L, hop = 128, 32
    n = 4096
    t = np.arange(n) / FS
    tone = 0.6 * np.exp(1j * (TWO_PI * 123.4 * t + 0.2))
    r = TF.track_ridge(rec_of(tone), segment_length=L, hop=hop, window="hann")
    assert np.max(np.abs(r.freq_hz - 123.4)) <= 1e-9 and np.max(np.abs(r.amplitude_v - 0.6)) <= 1e-12     # |D(f0)| = A sum(w) exactly
    mu = 0.5 / (L / FS) ** 2
    c, _ = chirp(n, 100.0, mu, amp=0.6)
    rc = TF.track_ridge(rec_of(c), segment_length=L, hop=hop, window="hann", method="dtft_root")
    # coherent-gain loss of a chirp at q = 0.5, Hann: the amplitude reading is below A (the line is spread over mu T_seg = q cells)
    assert 0.5 * 0.6 < np.max(rc.amplitude_v) < 0.6 and np.ptp(rc.amplitude_v) <= 1e-6
    # direct summation oracle of that loss
    m = np.arange(L) - L / 2
    wv = W.make_window("hann", L)
    qn = 0.5 / L ** 2
    loss = abs(np.sum(wv * np.exp(1j * math.pi * qn * m ** 2))) / np.sum(wv)
    assert rc.amplitude_v[3] == pytest.approx(0.6 * loss, rel=1e-9)
    assert 20 * math.log10(loss) > -0.2                         # the policy limit q <= 0.5 costs less than 0.2 dB (Hann)
    rect_loss = abs(np.sum(np.exp(1j * math.pi * qn * m ** 2))) / L
    assert 20 * math.log10(rect_loss) > -0.2


def test_the_periodic_hamming_has_a_small_deterministic_cubic_residual_with_its_moment_centre():
    """The first-order moment centre has an O(q^2) error in c, hence O(q^3) in the frequency (mu error): measured exponent (EMPIRICAL)."""
    L, hop = 128, 64
    errs = {}
    for q in (0.01, 0.1):
        mu = q / (L / FS) ** 2
        x, _ = chirp(4096, 100.0, mu)
        r = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, window="hamming")
        errs[q] = float(np.max(np.abs(_ridge_error(r, 100.0, mu))))
    slope = math.log10(errs[0.1] / errs[0.01])
    assert 2.5 <= slope <= 3.5 and errs[0.1] < 1e-5 and r.window_centre_samples != L / 2


@pytest.mark.parametrize("name", ["rectangular", "hann", "blackman"])
def test_parabolic_ridge_error_stays_within_the_deterministic_bias_of_the_interpolation(name):
    """The deterministic bias of the log-parabola for a TONE at a padded grid of step h = L / n_fft bins is bounded by dsp_range.parabolic_bias_bound_bins
    (O6, supremum over the offset). A chirp of q <= 0.5 changes the lobe shape slightly: EMPIRICAL margin 1.5 x. The slope error bound is the DERIVED
    LS formula with that B."""
    L, hop, nfft = 128, 32, 512
    q = 0.25
    mu = q / (L / FS) ** 2
    x, _ = chirp(8192, 100.0, mu)
    r = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, window=None if name == "rectangular" else name, method="parabolic", n_fft=nfft)
    bound_bins = DRNG.parabolic_bias_bound_bins(name, n=L, grid_step_bins=L / nfft, mode="log")
    B = 1.5 * bound_bins * FS / L
    err = np.abs(_ridge_error(r, 100.0, mu))
    ok = r.status != "COARSE_ONLY"
    assert np.all(ok) and np.max(err) <= B, (np.max(err), B)
    t = r.time_s
    assert abs(np.polyfit(t, r.freq_hz, 1)[0] - mu) <= B * np.sum(np.abs(t - t.mean())) / np.sum((t - t.mean()) ** 2)
    # the root refinement is much better than the parabola on the same data (it is exact)
    rr = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, window=None if name == "rectangular" else name, method="dtft_root", n_fft=nfft)
    assert np.max(np.abs(_ridge_error(rr, 100.0, mu))) < 1e-3 * np.max(err)
    g = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, window=None if name == "rectangular" else name, method="grid", n_fft=nfft)
    # raw peak: within half a grid step (exact for a tone; EMPIRICAL 5 % margin for the chirp of q = 0.25)
    assert np.max(np.abs(_ridge_error(g, 100.0, mu))) <= 1.05 * 0.5 * FS / nfft


def test_degenerate_parabola_is_flagged_not_computed():
    """Rectangular window and a bin-centred tone: the neighbours are at the FFT rounding floor, the log parabola is meaningless -> COARSE_ONLY (the grid
    value, which is exact here) instead of a garbage offset."""
    L = 64
    t = np.arange(1024) / FS
    f0 = 10 * FS / L
    x = np.exp(1j * TWO_PI * f0 * t)
    r = TF.track_ridge(rec_of(x), segment_length=L, hop=16, window=None, method="parabolic", n_fft=L)
    assert np.all(r.status == "COARSE_ONLY") and np.max(np.abs(r.freq_hz - f0)) == 0.0 and r.coarse_freq_hz[0] == f0


def test_real_record_ridge_matches_the_complex_ridge_away_from_the_edges():
    L, hop, q = 128, 32, 0.25
    mu = q / (L / FS) ** 2
    t = np.arange(8192) / FS
    xr = np.cos(TWO_PI * (150.0 * t + 0.5 * mu * t ** 2) + 0.3)
    rr = TF.track_ridge(rec_of(xr), segment_length=L, hop=hop, window="hann")
    xc, _ = chirp(8192, 150.0, mu)
    rc = TF.track_ridge(rec_of(xc), segment_length=L, hop=hop, window="hann")
    assert not rr.is_iq and np.all(rr.status == "EVALUATED")
    # EMPIRICAL: the image line (A/2 at -f) perturbs the peak by < 1e-4 Hz at >= 70 Hz from DC / fs/2 with Hann (sidelobes ~ 1/y^3)
    assert np.max(np.abs(rr.freq_hz - rc.freq_hz)) <= 1e-4
    assert np.max(np.abs(rr.amplitude_v - rc.amplitude_v)) <= 1e-4 and any("image" in w for w in rr.warnings)


def test_dc_offset_inside_the_guard_does_not_win_and_the_band_and_guard_options_do_what_they_say():
    L, hop = 128, 64
    t = np.arange(2048) / FS
    x = 0.2 * np.exp(1j * TWO_PI * 211.7 * t) + 1.0                                         # DC five times the tone
    r = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, window="hann")
    res = FS / L
    # the DC line leaks into the tone's neighbourhood (Hann sidelobe at 27 bins): the peak moves by a small fraction of a cell (EMPIRICAL 1e-3 cell)
    assert np.max(np.abs(r.freq_hz - 211.7)) <= 1e-3 * res and r.guard_bins == 2.0 and r.guard_hz == pytest.approx(2.0 * FS / L)
    r0 = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, window="hann", dc_guard=False)
    assert np.max(np.abs(r0.freq_hz)) <= 1e-3 * res and r0.guard_hz == 0.0               # without the guard the DC line wins
    rb = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, window="hann", band_hz=(150.0, 300.0), dc_guard=False)
    assert np.max(np.abs(rb.freq_hz - 211.7)) <= 1e-3 * res and rb.band_hz == (150.0, 300.0)
    # the estimate after the E8a DC compensation (circle fit) with the guard disabled finds the same line
    from fmcwsim import dsp_phase as PH
    comp = PH.compensate_dc_offset(rec_of(x), min_arc_rad=0.5).to_record()
    rc = TF.track_ridge(comp, segment_length=L, hop=hop, window="hann", dc_guard=False)
    assert np.max(np.abs(rc.freq_hz - 211.7)) <= 1e-6
    for kw in ({"band_hz": (300.0, 100.0)}, {"band_hz": (-900.0, 0.0)}, {"band_hz": (1.0,)}, {"band_hz": (490.0, 499.9)}):
        with pytest.raises(TF.TimeFrequencyRefusal) as ei:
            TF.track_ridge(rec_of(x), segment_length=L, hop=hop, window="hann", **kw)
        assert ei.value.parameter == "band_hz", kw


def test_all_zero_segments_have_no_line_and_the_record_flags_are_carried():
    x = np.zeros(1024, dtype=complex)
    r = TF.track_ridge(rec_of(x), segment_length=64, hop=64)
    assert np.all(r.status == "NO_LINE") and np.all(np.isnan(r.freq_hz)) and np.all(r.coarse_bin == -1)
    assert not r.input_certified and any("not certified" in w or "input_certified" in w for w in r.warnings)


def test_quasi_stationarity_is_reported_and_segments_beyond_the_limit_are_flagged_with_the_value_kept():
    L, hop = 128, 32
    T2 = (L / FS) ** 2
    x, _ = chirp(4096, 50.0, 1.0 / T2)                                                         # q = 1 (limit 0.5), sweep 250 Hz
    r = TF.track_ridge(rec_of(x), segment_length=L, hop=hop)
    assert np.all(r.status == "NOT_QUASI_STATIONARY") and np.allclose(r.quasi_stationarity, 1.0, rtol=1e-5)
    assert np.max(np.abs(_ridge_error(r, 50.0, 1.0 / T2))) <= 1e-8                            # the value is kept (it is still exact here)
    assert any("NOT" in w or "q =" in w for w in r.warnings)
    r2 = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, max_quasi_stationarity=1.5)
    assert np.all(r2.status == "EVALUATED")
    # a DECLARED rate replaces the estimated one (hypothesis) and says so
    r3 = TF.track_ridge(rec_of(x), segment_length=L, hop=hop, chirp_rate_hz_per_s=0.2 / T2)
    assert np.all(r3.status == "EVALUATED") and np.allclose(r3.quasi_stationarity, 0.2) and r3.quasi_stationarity_source == "declared chirp rate"
    # one segment only and no declared rate: q cannot be evaluated
    r4 = TF.track_ridge(rec_of(x[:L]), segment_length=L, hop=hop)
    assert r4.n_segments == 1 and r4.status[0] == "QS_UNKNOWN" and math.isnan(r4.quasi_stationarity[0])
    assert TF.quasi_stationarity_ratio(-8.0, 0.25) == 0.5
    for bad in (dict(max_quasi_stationarity=0.0), dict(method="spline"), dict(chirp_rate_hz_per_s="x")):
        with pytest.raises(TF.TimeFrequencyRefusal):
            TF.track_ridge(rec_of(x), segment_length=L, hop=hop, **bad)


# ========================================================================================================= per-segment NLS fit
def test_nls_fit_of_a_chirp_equals_the_instantaneous_frequency_at_the_unwindowed_centre_and_matches_the_rectangular_ridge():
    """The unwindowed NLS fit is symmetric about (L-1)/2: its frequency is f(t_c) with t_c = t_start + (L-1)/(2 f_s). The rectangular-window ridge by the DTFT
    root is the same ML estimator: parity within 1e-6 Hz (DERIVED: Brent on a flat maximum resolves the argument to ~ sqrt(eps) x grid step = 1e-8 x h)."""
    L, hop, q = 96, 48, 0.2
    mu = q / (L / FS) ** 2
    x, _ = chirp(3000, 120.0, mu)
    rec = rec_of(x)
    rr = TF.track_ridge(rec, segment_length=L, hop=hop, window=None, method="dtft_root")
    fit = TF.fit_segments(rec, segment_length=L, hop=hop, ridge=rr, bracket_bins=2.0)
    assert np.all(fit.status == "EVALUATED") and fit.n_segments == rr.n_segments and fit.is_iq
    assert np.max(np.abs(fit.time_s - (np.arange(fit.n_segments) * hop + (L - 1) / 2) / FS)) <= 1e-12
    assert np.max(np.abs(fit.freq_hz - (120.0 + mu * fit.time_s))) <= 1e-6
    assert np.max(np.abs(fit.freq_hz - rr.freq_hz)) <= 1e-6 and np.max(np.abs(fit.time_s - rr.time_s)) <= 1e-12
    assert np.all(np.isfinite(fit.amplitude_v)) and np.all(fit.bracket_hi_hz - fit.bracket_lo_hz <= 4.0 * FS / L + 1e-9)
    # the same fit with a declared bracket, and with the whole domain (global search of dsp_tone) agree
    fb = TF.fit_segments(rec, segment_length=L, hop=hop, f_bracket_hz=(100.0, 400.0))
    fg = TF.fit_segments(rec_of(x[:2 * L]), segment_length=L, hop=L)               # segments start at 0 and L = 2 hop: fit.freq_hz[[0, 2]]
    assert np.max(np.abs(fb.freq_hz - fit.freq_hz)) <= 1e-6
    assert fg.n_segments == 2 and np.max(np.abs(fg.freq_hz - fit.freq_hz[[0, 2]])) <= 1e-6
    assert np.all(np.isnan(fg.bracket_lo_hz))


def test_nls_segment_fit_on_a_real_chirp():
    L, hop, q = 128, 64, 0.2
    mu = q / (L / FS) ** 2
    t = np.arange(4096) / FS
    xr = 0.8 * np.cos(TWO_PI * (200.0 * t + 0.5 * mu * t ** 2) + 0.4)
    fit = TF.fit_segments(rec_of(xr), segment_length=L, hop=hop, f_bracket_hz=(100.0, 450.0))
    assert not fit.is_iq and np.all(fit.status == "EVALUATED")
    # EMPIRICAL 1e-2 Hz (measured 5e-3): the image line at -f leaks through the RECTANGULAR window of the unwindowed fit as 1/(pi y) with y = 2 f L / f_s
    # >= 51 bins -> relative 6e-3 of A/2, i.e. a frequency bias of a few 1e-3 cells (cell 7.8 Hz); it is a limitation of the real channel, not of the estimator
    assert np.max(np.abs(fit.freq_hz - (200.0 + mu * fit.time_s))) <= 1e-2
    assert np.all(np.abs(fit.amplitude_v - 0.8) <= 1e-2)


def test_segment_crb_is_the_closed_form_with_the_fitted_amplitude_and_the_monte_carlo_variance_agrees():
    """O4. Complex tone of constant frequency, circular white noise of KNOWN variance sigma_c^2: crb_std_hz^2 = 6 sigma_c^2 / ((2 pi)^2 A_hat^2 T^2 N (N^2 - 1))
    with the fitted amplitude (plumbing, rel 1e-9). Monte Carlo over 1024 independent segments (2^16 samples, L = 64: the standard error of a variance ratio
    is sqrt(2/(M-1)) = 4.4 %, 5 sigma = 22 %): the variance of the NLS estimates against the CRB of the TRUE amplitude (MODEL, EVALUATED because
    N SNR_line = 1280 >= 50)."""
    L, a, var_c, f0 = 64, 1.0, 0.05, 123.456
    n = 1 << 16
    rng = np.random.default_rng(21)
    t = np.arange(n) / FS
    x = a * np.exp(1j * (TWO_PI * f0 * t + 0.3)) + math.sqrt(var_c / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    fit = TF.fit_segments(rec_of(x), segment_length=L, hop=L, f_bracket_hz=(f0 - 8.0, f0 + 8.0), noise_variance_v2=var_c)
    assert fit.n_segments == n // L and np.all(fit.status == "EVALUATED") and np.all(fit.crb_status == "EVALUATED")
    T = 1.0 / FS
    closed = np.sqrt(6.0 * var_c / ((TWO_PI) ** 2 * fit.amplitude_v ** 2 * T ** 2 * L * (L ** 2 - 1)))
    assert np.max(np.abs(fit.crb_std_hz / closed - 1.0)) <= 1e-9
    crb_true = math.sqrt(6.0 * var_c / ((TWO_PI) ** 2 * a ** 2 * T ** 2 * L * (L ** 2 - 1)))
    m = fit.n_segments
    ratio = float(np.var(fit.freq_hz, ddof=1)) / crb_true ** 2
    assert abs(ratio - 1.0) <= 5.0 * math.sqrt(2.0 / (m - 1)), ratio
    assert abs(float(np.mean(fit.freq_hz)) - f0) <= 5.0 * crb_true / math.sqrt(m)
    # the same estimates scored through compare_beat: z-scores have mean square ~ 1 (MODEL)
    cmp_ = TF.compare_beat(fit, lambda tt: np.full_like(tt, f0))
    assert cmp_.n_used == m and cmp_.z_crb_mean_square == pytest.approx(1.0, abs=5.0 * math.sqrt(2.0 / (m - 1)) + 0.05)


def test_crb_is_not_evaluated_where_a_hypothesis_fails_with_the_reason():
    L, hop = 64, 64
    t = np.arange(2048) / FS
    x = np.exp(1j * TWO_PI * 200.0 * t)
    # no noise information: plain array (Stage 7.3 NOT_EVALUATED) and nothing declared
    f1 = TF.fit_segments(rec_of(x), segment_length=L, hop=hop, f_bracket_hz=(150.0, 250.0))
    assert np.all(f1.crb_status == "NOT_EVALUATED") and np.all(np.isnan(f1.crb_std_hz)) and f1.noise.status == "NOT_EVALUATED"
    assert all("NOT_EVALUATED" in s or "7.3" in s for s in f1.crb_reason) and any("CRB-type values NOT_EVALUATED" in w for w in f1.warnings)
    # below the NLS threshold: N SNR_line = 64 x (1 / 10) = 6.4 < 50
    f2 = TF.fit_segments(rec_of(x), segment_length=L, hop=hop, f_bracket_hz=(150.0, 250.0), noise_variance_v2=10.0)
    assert np.all(f2.crb_status == "NOT_EVALUATED") and all("below the NLS threshold" in s for s in f2.crb_reason)
    assert np.all(np.isfinite(f2.crb_std_hz))                 # the number is reported with its status, never as an evaluated comparison
    # a fast chirp: NOT_QUASI_STATIONARY -> CRB NOT_EVALUATED although the SNR is high
    T2 = (L / FS) ** 2
    xc, _ = chirp(1024, 50.0, 1.0 / T2)                      # q = 1 > 0.5 (sweeps 50 -> 300 Hz)
    f3 = TF.fit_segments(rec_of(xc), segment_length=L, hop=hop, f_bracket_hz=(40.0, 450.0), noise_variance_v2=1e-4)
    assert np.all(f3.status == "NOT_QUASI_STATIONARY") and np.all(f3.crb_status == "NOT_EVALUATED")
    assert all("NOT_QUASI_STATIONARY" in s for s in f3.crb_reason)
    # a real tone within 3 bins of f_s/2 -> EDGE
    xr = np.cos(TWO_PI * (FS / 2 - 1.0 * FS / L) * t + 0.4)
    f4 = TF.fit_segments(rec_of(xr), segment_length=L, hop=hop, f_bracket_hz=(FS / 2 - 3 * FS / L, FS / 2 - 1e-3 * FS / L), noise_variance_v2=1e-4)
    assert np.all(f4.status == "EDGE") and np.all(f4.crb_status == "NOT_EVALUATED")


def test_fit_segments_refusals():
    L = 64
    x = np.exp(1j * TWO_PI * 100.0 * np.arange(1024) / FS)
    rec = rec_of(x)
    rr = TF.track_ridge(rec, segment_length=L, hop=32)
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.fit_segments(rec, segment_length=L, hop=16, ridge=rr)
    assert ei.value.parameter == "ridge"
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.fit_segments(rec, segment_length=L, hop=32, ridge=rr, f_bracket_hz=(50.0, 150.0))
    assert ei.value.parameter == "f_bracket_hz"
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.fit_segments(rec, segment_length=L, hop=32, ridge="x")
    assert ei.value.parameter == "ridge"
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.fit_segments(rec, segment_length=L, hop=32, f_bracket_hz=(100.0, 90.0))
    assert ei.value.parameter == "f_bracket_hz"
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:                              # a DC offset of an I/Q record is not fitted (dsp_tone)
        TF.fit_segments(rec, segment_length=L, hop=32, f_bracket_hz=(50.0, 150.0), fit_dc=True)
    assert ei.value.parameter == "fit_dc"
    for kw, p in (({"noise_variance_v2": -1.0}, "noise_variance_v2"), ({"bracket_bins": 0.0}, "bracket_bins"),
                  ({"max_quasi_stationarity": -1.0}, "max_quasi_stationarity"), ({"segment_length": 2}, "segment_length")):
        a = {"segment_length": L, "hop": 32, "f_bracket_hz": (50.0, 150.0)} | kw
        with pytest.raises(TF.TimeFrequencyRefusal) as ei:
            TF.fit_segments(rec, **a)
        assert ei.value.parameter == p
    # an empty ridge entry gives NO_BRACKET, never a silent global search
    z = np.zeros(1024, dtype=complex)
    z[:512] = x[:512]
    rr2 = TF.track_ridge(rec_of(z), segment_length=L, hop=64)
    fz = TF.fit_segments(rec_of(z), segment_length=L, hop=64, ridge=rr2)
    assert np.sum(fz.status == "NO_BRACKET") == np.sum(rr2.status == "NO_LINE") > 0
    assert np.all(np.isnan(fz.freq_hz[fz.status == "NO_BRACKET"]))


# ================================================================================================================== compare
def _est_for_compare(noise=False):
    L, hop = 128, 32
    q = 0.2
    mu = q / (L / FS) ** 2
    x, _ = chirp(4096, 100.0, mu)
    rec = rec_of(x)
    return TF.track_ridge(rec, segment_length=L, hop=hop), mu


def test_compare_beat_statistics_and_the_three_ways_of_supplying_the_theory():
    est, mu = _est_for_compare()
    f_th = lambda t: 100.0 + mu * np.asarray(t)                                   # noqa: E731 (theory known to the TEST only)
    c1 = TF.compare_beat(est, f_th)
    assert c1.n_used == est.n_segments and c1.n_excluded == 0 and c1.max_abs_hz <= 1e-9 and not c1.theory_interpolated
    assert c1.theory_source.startswith("callable") and np.array_equal(c1.estimate_hz, est.freq_hz)
    # an array evaluated by the caller at the estimate times
    th = f_th(est.time_s) + 0.25
    c2 = TF.compare_beat(est, th)
    e = est.freq_hz - th
    assert c2.mean_hz == pytest.approx(float(np.mean(e)), abs=1e-12) and c2.rms_hz == pytest.approx(0.25, abs=1e-9)
    assert c2.max_abs_hz == pytest.approx(0.25, abs=1e-9) and c2.rms_bins == pytest.approx(0.25 / est.resolution_hz, abs=1e-9)
    assert c2.z_crb is None and math.isnan(c2.z_crb_mean_square)
    # a curve on its own time grid: linear interpolation, REPORTED (exact for a linear theory)
    tt = np.linspace(est.time_s[0] - 0.1, est.time_s[-1] + 0.1, 7)
    c3 = TF.compare_beat(est, f_th(tt), theory_time_s=tt)
    assert c3.theory_interpolated and "interpolated" in c3.theory_source and c3.max_abs_hz <= 1e-9
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:                                 # extrapolation refused
        TF.compare_beat(est, f_th(tt[1:-1]), theory_time_s=tt[1:-1])
    assert ei.value.parameter == "theory_time_s"
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.compare_beat(est, th[:-1])
    assert ei.value.parameter == "theoretical_beat"
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.compare_beat(est, np.full(est.n_segments, np.nan))
    assert ei.value.parameter == "theoretical_beat"
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.compare_beat("x", th)
    assert ei.value.parameter == "estimate"
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.compare_beat(est, th, theory_time_s=np.arange(5.0))
    assert ei.value.parameter == "theory_time_s"


def test_compare_beat_excludes_unevaluated_segments_and_counts_them_by_status():
    L = 128
    T2 = (L / FS) ** 2
    x, _ = chirp(4096, 50.0, 1.0 / T2)                                                   # q = 1: every segment NOT_QUASI_STATIONARY
    est = TF.track_ridge(rec_of(x), segment_length=L, hop=32)
    th = lambda t: 50.0 + np.asarray(t) / T2                                           # noqa: E731
    c = TF.compare_beat(est, th)
    assert c.n_used == 0 and c.n_excluded == est.n_segments and c.excluded_by_status["NOT_QUASI_STATIONARY"] == est.n_segments
    assert math.isnan(c.rms_hz) and math.isnan(c.max_abs_hz)
    c2 = TF.compare_beat(est, th, scored_statuses=("EVALUATED", "NOT_QUASI_STATIONARY"))
    assert c2.n_used == est.n_segments and c2.max_abs_hz <= 1e-8 and c2.scored_statuses == ("EVALUATED", "NOT_QUASI_STATIONARY")


@dataclasses.dataclass
class BeatTruth:
    f0: float
    mu: float


def test_the_theory_is_evaluation_only_the_estimate_is_unchanged_when_the_truth_is_altered_or_absent():
    truth = BeatTruth(100.0, 0.2 / (128 / FS) ** 2)
    x, _ = chirp(4096, truth.f0, truth.mu)
    rec = rec_of(x)
    e1 = TF.track_ridge(rec, segment_length=128, hop=32)
    f1 = TF.fit_segments(rec, segment_length=128, hop=32, ridge=e1, noise_variance_v2=1e-3)
    c1 = TF.compare_beat(e1, lambda t: truth.f0 + truth.mu * t)
    snap = (e1.freq_hz.copy(), f1.freq_hz.copy(), f1.crb_std_hz.copy())
    truth.f0, truth.mu = 400.0, -5.0                                                    # the theory is altered after the fact
    c2 = TF.compare_beat(e1, lambda t: truth.f0 + truth.mu * t)
    assert np.array_equal(e1.freq_hz, snap[0]) and np.array_equal(f1.freq_hz, snap[1]) and np.array_equal(f1.crb_std_hz, snap[2], equal_nan=True)
    assert c2.max_abs_hz > 100.0 > c1.max_abs_hz                                         # only the EVALUATION changed
    # a fresh estimate from the same record with no truth object anywhere is identical
    e2 = TF.track_ridge(rec, segment_length=128, hop=32)
    assert np.array_equal(e1.freq_hz, e2.freq_hz) and np.array_equal(e1.status, e2.status)
    for fn in (TF.stft, TF.spectrogram, TF.track_ridge, TF.fit_segments, TF.range_time_map, TF.range_peak_track, TF.range_bin_phase_series):
        for name in inspect.signature(fn).parameters:
            assert not any(b in name for b in ("theor", "truth", "true_", "ground", "displacement", "velocity")), (fn.__name__, name)
    assert list(inspect.signature(TF.compare_beat).parameters)[:2] == ["estimate", "theoretical_beat"]
    with pytest.raises(ValueError):
        e1.freq_hz[0] = 0.0                                                             # read-only estimate


def test_results_state_label_scope_units_kinds_conventions_and_hypotheses_and_are_read_only():
    rec = rec_of(np.exp(1j * TWO_PI * 100.0 * np.arange(1024) / FS))
    S = TF.stft(rec, segment_length=64, hop=16)
    e = TF.track_ridge(rec, segment_length=64, hop=16)
    f = TF.fit_segments(rec, segment_length=64, hop=16, ridge=e)
    c = TF.compare_beat(e, lambda t: 100.0 + 0 * t)
    for o in (S, e, f, c):
        assert o.label == "SYNTHETIC" and o.units and o.kinds
        for fld in dataclasses.fields(o):
            v = getattr(o, fld.name)
            if isinstance(v, np.ndarray):
                assert not v.flags.writeable, (type(o).__name__, fld.name)
    for o in (S, e, f):
        assert "E8a" in o.scope and o.conventions and o.validity_note
    assert e.hypotheses["quasi_stationary"] and f.hypotheses["crb"] and "MODEL" in TF.KINDS["segment_fit"]
    assert "NOT a certified bound" in TF.HYPOTHESES["crb"] and "reassign" in TF.__doc__ and "COLA" in TF.__doc__
    assert TF.QS_MAX == 0.5
