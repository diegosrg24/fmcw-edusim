"""E4 - seeded time-domain noise realizations (fmcwsim.rx_noise_time): statistics of the draws. SYNTHETIC.

Every oracle is INDEPENDENT of the module: exact rationals (fractions.Fraction) for the bin overlaps and variances,
scipy.fft / scipy.signal.welch / scipy.stats / scipy.integrate for spectra and distributions, direct summation for
covariances. Every tolerance is DERIVED (justification next to it) or labelled EMPIRICAL.

Shared derivations (D1-D4):
 D1  The module draws x = sum_k a_k cos + b_k sin with a_k, b_k ~ N(0, s0 w_k) (w_k the overlap [Hz] of the DFT bin with
     the band). Parseval: mean(x^2) = sum_k (a_k^2 + b_k^2)/2. For band edges ON the bin edges every w_k = df and
     mean(x^2) / var = chi2(2M) / (2M) EXACTLY (M bins): exact chi-square quantiles are the tolerance.
 D2  Monte Carlo over S seeds: the seed-to-seed spread is estimated from the same draws; |mean - expected| <= t_{S-1}(1 - a/2)
     s / sqrt(S) (Student), a = 1e-9 per check (deterministic seeds; the stream is numpy-version dependent, hence a tiny a).
 D3  For aligned edges (f_lo = (k0 - 1/2) df, f_hi = (k0 + M - 1/2) df, n = D M) the periodic covariance at lag j D is
     s0 df Re sum_{i<M} exp(j 2 pi (k0 + i) j / M) = 0 for j != 0 mod M (roots of unity): samples spaced by D = n / M are
     EXACTLY uncorrelated, hence independent (Gaussian). KS and moment thresholds below use that independence.
 D4  KS: DKW-Massart P(D_n > d) <= 2 exp(-2 n d^2), d = sqrt(ln(2/a) / (2 n)), a = 1e-6; skewness SE sqrt(6/n), excess
     kurtosis SE sqrt(24/n) (large-n Gaussian), threshold 5 SE.
"""
from __future__ import annotations

import dataclasses
import math
from fractions import Fraction as Fr

import numpy as np
import pytest
import scipy.fft as sfft
import scipy.integrate as sint
import scipy.signal as ssig
import scipy.stats as sst

from fmcwsim import rx_noise_time as nt

KB = 1.380649e-23                                  # SI 2019 (independent copy of the exact constant)
T0 = 290.0
SEEDS = list(range(1000, 1060))


# ------------------------------------------------------------------------------------------------ parameter sets
def aligned(n=1 << 14, df=100.0, k0=2000, M=256, R=50.0, T=T0):
    fs = df * n
    return nt.FlatBandNoisePSD(KB * T * R, (k0 - 0.5) * df, (k0 + M - 0.5) * df, R), fs, n, M, k0


PSD_A, FS_A, N_A, M_A, K0_A = aligned()


def bins_exact(psd, fs, n, f_ref=None):
    """INDEPENDENT bin overlaps (exact rationals). Real: frequency f. Envelope: f - f_ref, DFT index k modulo n."""
    lo, hi, df = Fr(psd.f_low_hz), Fr(psd.f_high_hz), Fr(fs) / n
    if f_ref is not None:
        lo, hi = lo - Fr(f_ref), hi - Fr(f_ref)
    out = {}
    k_mid = math.floor(lo / df)
    for k in range(k_mid - 2, math.ceil(hi / df) + 3):
        o = min(hi, (k + Fr(1, 2)) * df) - max(lo, (k - Fr(1, 2)) * df)
        if o > 0:
            out[k] = o
    return out, df


def m_eff_exact(ov):
    s1 = sum(ov.values())
    s2 = sum(v * v for v in ov.values())
    return float(s1 * s1 / s2)


def cov_real_oracle(psd, fs, n, lags):
    """C[L] = sum_k s0 w_k cos(2 pi k L / n), direct summation with exact weights."""
    ov, _ = bins_exact(psd, fs, n)
    k = np.array(sorted(ov), dtype=float)
    sig2 = np.array([float(Fr(psd.density_v2_hz) * ov[int(kk)]) for kk in k])
    return np.array([np.sum(sig2 * np.cos(2 * np.pi * k * L / n)) for L in lags])


def dkw(n, a=1e-6):
    return math.sqrt(math.log(2.0 / a) / (2.0 * n))


def ks_stat(x, cdf):
    x = np.sort(x)
    n = x.size
    F = cdf(x)
    i = np.arange(1, n + 1)
    return max(np.max(i / n - F), np.max(F - (i - 1) / n))


def mc_check(values, expected, a=1e-9):
    v = np.asarray(values, dtype=float)
    S = v.size
    se = v.std(ddof=1) / math.sqrt(S)
    tc = sst.t.ppf(1.0 - a / 2.0, S - 1)
    return abs(v.mean() - expected) <= tc * se, v.mean(), se, tc


# ----------------------------------------------------------------------------------------------------- T01
def test_t01_exact_variance_bins_and_effective_bins_unaligned():
    """Band edges NOT on the DFT grid: ensemble variance is exactly s0 B (rational oracle), bin counts and M_eff match."""
    psd = nt.FlatBandNoisePSD(2.5e-17, 200033.3, 225477.7, 50.0)
    fs, n = 1_638_400.0, 1 << 14
    ov, df = bins_exact(psd, fs, n)
    var_exact = Fr(psd.density_v2_hz) * sum(ov.values())
    assert var_exact == Fr(psd.density_v2_hz) * (Fr(psd.f_high_hz) - Fr(psd.f_low_hz))      # sum of overlaps = B exactly
    r = nt.realize_rf_noise(psd, fs, n, 7)
    assert r.n_band_bins == len(ov)
    assert math.isclose(r.n_effective_bins, m_eff_exact(ov), rel_tol=1e-12)
    # periodic covariance at lag 0 is the ensemble variance: = s0 B
    c0 = nt.rf_covariance_v2(psd, fs, n, [0])[0]
    assert math.isclose(c0, float(var_exact), rel_tol=1e-12)
    assert math.isclose(r.expected_variance_v2, float(var_exact), rel_tol=1e-14)
    assert math.isclose(r.expected_rms_v, math.sqrt(float(var_exact)), rel_tol=1e-14)
    assert math.isclose(r.sample_power_relative_se, 1.0 / math.sqrt(m_eff_exact(ov)), rel_tol=1e-12)
    # SE-of-sample-power derivation (D1): Var(mean x^2) = sum sigma_k^4 with sigma_k^2 = s0 w_k
    s1 = sum(float(v) for v in ov.values())
    s2 = sum(float(v) ** 2 for v in ov.values())
    assert math.isclose(math.sqrt(s2) / s1, r.sample_power_relative_se, rel_tol=1e-12)


def test_t01b_physical_kTB():
    """s0 = k T R (one-sided, Richards 2.77 as used in Stage 4.3) over B gives variance k T R B = R N."""
    T, R, B = 290.0, 50.0, 25_600.0
    psd, fs, n, M, k0 = aligned(T=T, R=R)
    assert math.isclose(psd.variance_v2, KB * T * R * B, rel_tol=1e-15)
    assert math.isclose(psd.available_power_w, KB * T * B, rel_tol=1e-15)
    r = nt.realize_rf_noise(psd, fs, n, 3)
    assert math.isclose(r.expected_variance_v2, KB * T * R * B, rel_tol=1e-14)


# ----------------------------------------------------------------------------------------------------- T02
def test_t02_sample_variance_is_exact_chi_square_aligned():
    """D1: for aligned edges mean(x^2)/var ~ chi2(2M)/(2M) exactly; every draw lies inside the a = 1e-9 two-sided
    chi-square interval (the 'N B_n k T' oracle with its derived tolerance, N_ind = 2 M independent samples)."""
    psd, fs, n, M, _ = PSD_A, FS_A, N_A, M_A, K0_A
    lo = sst.chi2.ppf(0.5e-9, 2 * M) / (2 * M)
    hi = sst.chi2.isf(0.5e-9, 2 * M) / (2 * M)
    var = KB * T0 * 50.0 * (M * 100.0)
    assert math.isclose(psd.variance_v2, var, rel_tol=1e-14)
    ratios = []
    for s in SEEDS:
        r = nt.realize_rf_noise(psd, fs, n, s)
        ratios.append(np.mean(r.samples_v ** 2) / var)
        assert lo <= ratios[-1] <= hi
    # the seed-to-seed spread equals the derived 1 / sqrt(M): std of the std estimate ~ 1 / sqrt(2 (S-1)) relative
    S = len(ratios)
    assert abs(np.std(ratios, ddof=1) * math.sqrt(M) - 1.0) <= 5.0 / math.sqrt(2.0 * (S - 1))
    assert abs(np.mean(r.samples_v)) < 1e-9 * r.expected_rms_v      # DC bin empty: |mean| zero to rounding (RF waveform only)


def test_t03_many_seed_mean_power_equals_budget_real():
    """Budget-implied vs realized power over many seeds (D2), non-aligned band, via sample_noise_power_w."""
    psd = nt.FlatBandNoisePSD(KB * T0 * 50.0, 200033.3, 225477.7, 50.0)
    fs, n = 1_638_400.0, 1 << 13
    p = [nt.sample_noise_power_w(nt.realize_rf_noise(psd, fs, n, s)) for s in range(2000, 2200)]
    ok, mean, se, tc = mc_check(p, KB * T0 * psd.bandwidth_hz)
    assert ok, (mean, se, tc)
    # the empirical spread agrees with the derived 1/sqrt(M_eff)
    ov, _ = bins_exact(psd, fs, n)
    rel = np.std(p, ddof=1) / np.mean(p)
    assert abs(rel * math.sqrt(m_eff_exact(ov)) - 1.0) <= 5.0 / math.sqrt(2.0 * (len(p) - 1))


# ----------------------------------------------------------------------------------------------------- T04
def test_t04_spectrum_exactly_band_limited_and_periodogram_exponential():
    """D1: the full-record DFT of the periodic construction has NO leakage: zero outside the band to rounding, and every
    in-band bin has |X|^2 ~ s0 w n^2/4 * chi2(2)/... i.e. normalised periodogram ~ Exp(1) (independent bins)."""
    psd, fs, n = PSD_A, FS_A, N_A
    ov, df = bins_exact(psd, fs, n)
    ks_ = np.array(sorted(ov))
    pooled = []
    for s in SEEDS[:20]:
        x = nt.realize_rf_noise(psd, fs, n, s).samples_v
        X = sfft.rfft(x)
        P = np.abs(X) ** 2
        mask = np.zeros(P.size, bool)
        mask[ks_] = True
        # |X_k|^2 = (n/2)^2 sigma_k^2 (g1^2 + g2^2) with mean (n/2)^2 sigma_k^2 * 2
        inband = P[mask] / (2.0 * (n / 2.0) ** 2 * float(Fr(psd.density_v2_hz) * ov[ks_[0]]))
        assert P[~mask].max() <= 1e-24 * P[mask].mean()          # rounding level of a 2^14 FFT (|eps|^2 ~ 1e-32 << 1e-24)
        pooled.append(inband)
    z = np.concatenate(pooled)
    d = ks_stat(z, lambda v: sst.expon.cdf(v, scale=1.0))
    assert d <= dkw(z.size)                                       # D4
    assert abs(z.mean() - 1.0) <= 5.0 / math.sqrt(z.size)        # exponential: var 1


def test_t04b_welch_flat_in_band_and_leakage_below_derived_level():
    """scipy.signal.welch (Hann, L = 2048, no overlap, detrend off), averaged over S independent seeds. The expected Welch
    PSD of the periodic process is derived exactly (D5) and compared bin by bin with the seed-averaged estimate (Student,
    Bonferroni over the bins); the out-of-band level is compared with the Hann tail bound (D6).
    D5: E P(f_j) = 2/(fs sum w^2) [a_0 C_0 + 2 sum_{m>=1} a_m C_m cos(2 pi j m / L)], a_m = sum_n w_n w_{n+m},
        C_m the periodic covariance (direct summation).
    D6: |W(v)/W(0)|^2 <= (pi/2)^2 / (pi^2 v^2 (v^2 - 1)^2) for a Hann window of L samples (|sin(pi v)| <= 1,
        x / sin x <= pi/2 on [0, pi/2]); ENBW = 3/2 bins: leakage fraction at distance d (bins) from a flat band edge
        <= (1/1.5) (pi/2)^2 / pi^2 int_d^inf v^-2 (v^2 - 1)^-2 dv; two edges added."""
    df, n, M, k0 = 100.0, 1 << 15, 1024, 4000
    psd, fs, n, M, k0 = aligned(n=n, df=df, k0=k0, M=M)
    L = 2048
    dfs = fs / L
    S = 64
    est = []
    for s in range(3000, 3000 + S):
        x = nt.realize_rf_noise(psd, fs, n, s).samples_v
        f, P = ssig.welch(x, fs=fs, window="hann", nperseg=L, noverlap=0, detrend=False, scaling="density")
        est.append(P)
    est = np.array(est)
    w = ssig.get_window("hann", L)
    a = np.correlate(w, w, "full")[L - 1:]
    C = cov_real_oracle(psd, fs, n, np.arange(L))
    j = np.arange(L // 2 + 1)
    EP = np.empty(j.size)
    for jj in j:
        EP[jj] = 2.0 / (fs * np.sum(w * w)) * (a[0] * C[0] + 2.0 * np.sum(a[1:] * C[1:] * np.cos(2 * np.pi * jj * np.arange(1, L) / L)))
    sel = slice(1, L // 2)                                         # drop DC and Nyquist (no factor 2 there)
    mean, se = est.mean(0)[sel], est.std(0, ddof=1)[sel] / math.sqrt(S)
    tc = sst.t.ppf(1.0 - 1e-6 / (2.0 * (L // 2 - 1)), S - 1)       # Bonferroni a = 1e-6 over the bins
    # absolute floor = rounding of the oracle's own summation (L terms of size <= peak: 4 L eps peak, DERIVED); below it
    # (far out-of-band, ~1e-14 of the peak) neither the oracle nor the FFT can resolve the leakage
    floor = 4.0 * L * np.finfo(float).eps * EP.max()
    assert np.all(np.abs(mean - EP[sel]) <= tc * se + floor)
    S0 = psd.density_v2_hz
    f_lo, f_hi = psd.f_low_hz, psd.f_high_hz
    fj = j * dfs

    def tail(d):
        v, _ = sint.quad(lambda t: t ** -2 * (t * t - 1.0) ** -2, d, np.inf)
        return (1.0 / 1.5) * (math.pi / 2.0) ** 2 / math.pi ** 2 * v

    # the two-sided band is one-sided in S0: in-band deficit and out-of-band leakage are bounded by the tails
    out = (fj < f_lo) | (fj > f_hi)
    dist = np.where(fj < f_lo, (f_lo - fj) / dfs, (fj - f_hi) / dfs)
    check = out & (dist >= 3.0) & (dist <= 40.0)
    assert check.sum() > 20
    for jj in np.flatnonzero(check):
        d = dist[jj]
        far = (f_hi - fj[jj]) / dfs if fj[jj] < f_lo else (fj[jj] - f_lo) / dfs
        assert EP[jj] / S0 <= tail(d) + tail(far)
    inn = (fj > f_lo) & (fj < f_hi) & (np.minimum(fj - f_lo, f_hi - fj) / dfs >= 3.0)
    assert inn.sum() > 30
    for jj in np.flatnonzero(inn):
        d1, d2 = (fj[jj] - f_lo) / dfs, (f_hi - fj[jj]) / dfs
        assert 0.0 <= 1.0 - EP[jj] / S0 <= tail(d1) + tail(d2) + 1e-12      # flat within the derived leakage
    # a full-record boxcar periodogram has exactly zero leakage (T04); here the Hann estimate also sits ~S0 in the interior
    assert abs(np.mean(est.mean(0)[np.flatnonzero(inn)]) / S0 - 1.0) <= 5.0 * np.std(est[:, np.flatnonzero(inn)].mean(1), ddof=1) / math.sqrt(S) / S0 + 1e-3


# ----------------------------------------------------------------------------------------------------- T05
def test_t05_gaussianity_on_independent_samples():
    """D3 + D4: samples spaced by D = n / M are exactly uncorrelated (verified by the oracle covariance) hence i.i.d.
    N(0, var): KS against the normal CDF, skewness, excess kurtosis."""
    psd, fs, n, M = PSD_A, FS_A, N_A, M_A
    D = n // M
    cov = cov_real_oracle(psd, fs, n, [j * D for j in range(1, M)])
    assert np.max(np.abs(cov)) <= 1e-12 * psd.variance_v2          # D3 (rounding of the summation)
    z = []
    for s in SEEDS:
        x = nt.realize_rf_noise(psd, fs, n, s).samples_v
        z.append(x[::D] / math.sqrt(psd.variance_v2))
    z = np.concatenate(z)
    N = z.size
    assert N == len(SEEDS) * M
    assert ks_stat(z, sst.norm.cdf) <= dkw(N)
    m = z.mean()
    assert abs(m) <= 5.0 / math.sqrt(N)
    assert abs(sst.skew(z)) <= 5.0 * math.sqrt(6.0 / N)
    assert abs(sst.kurtosis(z)) <= 5.0 * math.sqrt(24.0 / N)
    assert abs(z.var() - 1.0) <= 5.0 * math.sqrt(2.0 / N)


# ----------------------------------------------------------------------------------------------------- T06
def test_t06_covariance_statement_and_closed_form():
    """(i) module covariance == independent direct summation; (ii) the discrete covariance differs from the continuous
    band-limited closed form s0 [sin(2 pi f_hi tau) - sin(2 pi f_lo tau)] / (2 pi tau) by at most pi |tau| df var
    (Lipschitz, derived in the module docstring); (iii) the Monte Carlo covariance of the draws matches (D2)."""
    psd = nt.FlatBandNoisePSD(2.5e-17, 200033.3, 225477.7, 50.0)
    fs, n = 1_638_400.0, 1 << 13
    lags = np.array([0, 1, 2, 5, 17, 40, 200, 1000])
    c_mod = nt.rf_covariance_v2(psd, fs, n, lags)
    c_or = cov_real_oracle(psd, fs, n, lags)
    assert np.allclose(c_mod, c_or, rtol=1e-11, atol=1e-11 * psd.variance_v2)
    df = fs / n
    tau = lags / fs
    s0 = psd.density_v2_hz
    with np.errstate(invalid="ignore", divide="ignore"):
        closed = s0 * (np.sin(2 * np.pi * psd.f_high_hz * tau) - np.sin(2 * np.pi * psd.f_low_hz * tau)) / (2 * np.pi * tau)
    closed[0] = s0 * psd.bandwidth_hz
    assert np.all(np.abs(c_mod - closed) <= math.pi * tau * df * psd.variance_v2 + 1e-12 * psd.variance_v2)
    est = np.zeros((100, lags.size))
    for i in range(100):
        x = nt.realize_rf_noise(psd, fs, n, 4000 + i).samples_v
        est[i] = [np.mean(x * np.roll(x, -L)) for L in lags]       # circular lag: C[L] exactly (periodic process)
    for c in range(lags.size):
        ok, mean, se, tc = mc_check(est[:, c], c_or[c])
        assert ok, (lags[c], mean, se, tc, c_or[c])


# ----------------------------------------------------------------------------------------------------- T07
def test_t07_seed_reproducibility_and_independence():
    psd, fs, n = PSD_A, FS_A, N_A
    a = nt.realize_rf_noise(psd, fs, n, 11)
    b = nt.realize_rf_noise(psd, fs, n, 11)
    assert a.samples_v.tobytes() == b.samples_v.tobytes() and a.seed == 11
    assert a.numpy_version == np.__version__
    c = nt.realize_rf_noise(psd, fs, n, 12)
    assert a.samples_v.tobytes() != c.samples_v.tobytes()
    rho = np.dot(a.samples_v, c.samples_v) / math.sqrt(np.dot(a.samples_v, a.samples_v) * np.dot(c.samples_v, c.samples_v))
    # two independent records: corr SE ~ 1 / sqrt(N_ind), N_ind = 2 M_eff (Nyquist-rate independent samples)
    assert abs(rho) <= 5.0 / math.sqrt(2.0 * a.n_effective_bins)
    # the same seed with a different record length is a different draw, not a truncation (documented: n changes the bins)
    d = nt.realize_rf_noise(psd, fs, n, 11, plane="antenna_port")
    assert d.samples_v.tobytes() == a.samples_v.tobytes()          # the plane label does not change the draw
    # seed as a numpy integer is accepted and equal
    assert nt.realize_rf_noise(psd, fs, n, np.int64(11)).samples_v.tobytes() == a.samples_v.tobytes()


def test_t07b_envelope_seed_reproducibility():
    psd, fs, n = PSD_A, FS_A, N_A
    e1 = nt.realize_envelope_noise(psd, fs, n, 5)
    e2 = nt.realize_envelope_noise(psd, fs, n, 5)
    e3 = nt.realize_envelope_noise(psd, fs, n, 6)
    assert e1.samples_envelope_v.tobytes() == e2.samples_envelope_v.tobytes()
    assert e1.samples_envelope_v.tobytes() != e3.samples_envelope_v.tobytes()
    zz = np.vdot(e1.samples_envelope_v, e3.samples_envelope_v)
    assert abs(zz) / math.sqrt(np.vdot(e1.samples_envelope_v, e1.samples_envelope_v).real
                               * np.vdot(e3.samples_envelope_v, e3.samples_envelope_v).real) <= 5.0 / math.sqrt(e1.n_effective_bins)


# ----------------------------------------------------------------------------------------------------- T08
def test_t08_sampling_and_band_refusals():
    psd, fs, n = PSD_A, FS_A, N_A
    R = nt.NoiseTimeRefusal
    with pytest.raises(R) as ei:
        nt.realize_rf_noise(psd, 2.0 * psd.f_high_hz, n, 1)         # fs = 2 f_hi: not strictly above Nyquist
    assert ei.value.parameter == "fs_hz"
    nt.realize_rf_noise(psd, 2.0 * psd.f_high_hz + 150.0, n, 1)    # df = 27.5 Hz: f_hi <= fs/2 - df/2 holds, accepted
    # band touching DC
    low = nt.FlatBandNoisePSD(1e-18, 10.0, 25600.0, 50.0)
    with pytest.raises(R) as ei:
        nt.realize_rf_noise(low, fs, n, 1)
    assert ei.value.parameter == "f_low_hz"
    with pytest.raises(R) as ei:
        nt.realize_rf_noise(psd, fs, n + 1, 1)                      # odd n
    assert ei.value.parameter == "n"
    with pytest.raises(R) as ei:
        nt.realize_rf_noise(psd, fs, 8, 1)
    assert ei.value.parameter == "n"
    with pytest.raises(R) as ei:
        nt.realize_rf_noise(psd, fs, 64, 1)                         # band of 25.6 kHz holds < 8 bins at df = 25.6 kHz
    assert ei.value.parameter == "n"
    for bad_seed in (-1, 1.5, True, "1", None):
        with pytest.raises(R) as ei:
            nt.realize_rf_noise(psd, fs, n, bad_seed)
        assert ei.value.parameter == "seed"
    for bad_fs in (0.0, -1.0, math.nan, math.inf, True):
        with pytest.raises(R) as ei:
            nt.realize_rf_noise(psd, bad_fs, n, 1)
        assert ei.value.parameter == "fs_hz"
    with pytest.raises(R) as ei:
        nt.realize_rf_noise("psd", fs, n, 1)
    assert ei.value.parameter == "psd"
    with pytest.raises(R) as ei:
        nt.realize_rf_noise(psd, fs, n, 1, plane="mixer")
    assert ei.value.parameter == "plane"
    with pytest.raises(R):
        nt.FlatBandNoisePSD(-1.0, 1.0, 2.0, 50.0)
    with pytest.raises(R):
        nt.FlatBandNoisePSD(1.0, 2.0, 2.0, 50.0)
    with pytest.raises(R):
        nt.FlatBandNoisePSD(1.0, 1.0, 2.0, 0.0)
    assert issubclass(R, ValueError)


def test_t08b_nyquist_edge_is_exact_boundary():
    """The band may end at fs/2 - df/2 (last full bin) and not beyond (derived from the bin layout)."""
    n, df = 1 << 12, 100.0
    fs = n * df
    top = fs / 2 - df / 2
    ok = nt.FlatBandNoisePSD(1e-18, top - 20 * df, top, 50.0)
    r = nt.realize_rf_noise(ok, fs, n, 1)
    assert r.n_band_bins == 20
    over = nt.FlatBandNoisePSD(1e-18, top - 20 * df, top + 1.0, 50.0)
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.realize_rf_noise(over, fs, n, 1)
    assert ei.value.parameter == "fs_hz"
    X = np.abs(sfft.rfft(r.samples_v)) ** 2
    nz = np.flatnonzero(X > 1e-24 * X.max())
    last = n // 2 - 1                                              # top = (n/2 - 1/2) df is the upper edge of bin n/2 - 1
    assert nz.min() == last - 19 and nz.max() == last


# ----------------------------------------------------------------------------------------------------- T09
def envelope_psd_and_ref(M=256, df=100.0, m0=-128, n=1 << 14, R=50.0):
    """Aligned baseband band bins m0 .. m0+M-1 (edges on bin edges); f_ref = k0 df - (m0 df): RF band = aligned set A."""
    psd, fs, n, M, k0 = aligned(n=n, df=df, M=M, R=R)
    f_ref = (k0 - m0) * df
    return psd, fs, n, M, f_ref, m0


def test_t09_envelope_variances_and_budget_factor():
    """E|z|^2 = 2 s0 B_n, Var I = Var Q = s0 B_n = R N (project peak convention), D1 for the total power, D2 for I and Q."""
    psd, fs, n, M, f_ref, m0 = envelope_psd_and_ref()
    var = psd.variance_v2
    assert math.isclose(var, KB * T0 * 50.0 * M * 100.0, rel_tol=1e-14)
    tot, vi, vq = [], [], []
    lo = sst.chi2.ppf(0.5e-9, 2 * M) / (2 * M)
    hi = sst.chi2.isf(0.5e-9, 2 * M) / (2 * M)
    for s in SEEDS:
        e = nt.realize_envelope_noise(psd, fs, n, s, f_ref_hz=f_ref)
        z = e.samples_envelope_v
        p = np.mean(np.abs(z) ** 2) / (2.0 * var)
        assert lo <= p <= hi                                          # D1: mean|z|^2 / E|z|^2 ~ chi2(2M)/(2M)
        tot.append(p)
        vi.append(np.mean(z.real ** 2))
        vq.append(np.mean(z.imag ** 2))
        assert e.expected_mean_square_v2 == 2.0 * var and e.expected_quadrature_variance_v2 == var
    for v in (vi, vq):
        ok, mean, se, tc = mc_check(v, var)
        assert ok, (mean, se, tc, var)
    assert np.all(e.i_v == e.samples_envelope_v.real) and np.all(e.q_v == e.samples_envelope_v.imag)
    assert not e.i_v.flags.writeable


def test_t10_envelope_circularity_independence_decimated():
    """D3 for the complex envelope: samples spaced D = n / M uncorrelated => independent complex Gaussians.
    (i) E[z^2] = 0: |mean z^2| Rayleigh with E|m|^2 = 2 P^2 / N (P = E|z|^2, circular Gaussian E|z|^4 = 2 P^2):
        P(|m| > r) = exp(-N r^2 / (2 P^2)) <= a, a = 1e-6  =>  r = P sqrt(2 ln(1/a) / N).
    (ii) I-Q correlation coefficient: SE 1 / sqrt(N), 5 SE.  (iii) var I = var Q = s0 B (SE sqrt(2/N), 5 SE)."""
    psd, fs, n, M, f_ref, m0 = envelope_psd_and_ref()
    D = n // M
    var = psd.variance_v2
    cov = nt.envelope_covariance_v2(psd, fs, n, f_ref, [j * D for j in range(1, M)])
    assert np.max(np.abs(cov)) <= 1e-12 * 2.0 * var
    z = np.concatenate([nt.realize_envelope_noise(psd, fs, n, s, f_ref_hz=f_ref).samples_envelope_v[::D] for s in SEEDS])
    N = z.size
    P = 2.0 * var
    assert abs(np.mean(z * z)) <= P * math.sqrt(2.0 * math.log(1e6) / N)
    I, Q = z.real, z.imag
    rho = np.mean(I * Q) / math.sqrt(np.mean(I * I) * np.mean(Q * Q))
    assert abs(rho) <= 5.0 / math.sqrt(N)
    assert abs(np.mean(I * I) / var - 1.0) <= 5.0 * math.sqrt(2.0 / N)
    assert abs(np.mean(Q * Q) / var - 1.0) <= 5.0 * math.sqrt(2.0 / N)
    assert ks_stat(I / math.sqrt(var), sst.norm.cdf) <= dkw(N) and ks_stat(Q / math.sqrt(var), sst.norm.cdf) <= dkw(N)
    # |z|^2 / P ~ Exp(1) for a circular complex Gaussian
    assert ks_stat(np.abs(z) ** 2 / P, lambda v: sst.expon.cdf(v)) <= dkw(N)


def test_t11_envelope_spectrum_and_covariance_statement():
    """Two-sided envelope PSD = 2 s0 inside [f_lo - f_ref, f_hi - f_ref], zero outside (full-record DFT); covariance of the
    draws vs the module statement and an independent summation; I/Q cross-covariance zero at all lags for a centred band
    and non-zero (but zero at lag 0) for an off-centre reference carrier."""
    psd, fs, n, M, f_ref, m0 = envelope_psd_and_ref()
    ov, df = bins_exact(psd, fs, n, f_ref=f_ref)
    ks_ = np.array(sorted(ov))
    assert ks_.min() == m0 and ks_.max() == m0 + M - 1            # bins -128 .. 127
    pooled = []
    for s in SEEDS[:20]:
        z = nt.realize_envelope_noise(psd, fs, n, s, f_ref_hz=f_ref).samples_envelope_v
        P = np.abs(sfft.fft(z)) ** 2
        mask = np.zeros(n, bool)
        mask[ks_ % n] = True
        assert P[~mask].max() <= 1e-24 * P[mask].mean()
        # |Z_m|^2 = n^2 s0 df (g1^2 + g2^2): mean 2 n^2 s0 df
        pooled.append(P[mask] / (2.0 * n * n * psd.density_v2_hz * float(df)))
    zz = np.concatenate(pooled)
    assert ks_stat(zz, sst.expon.cdf) <= dkw(zz.size)
    # covariance statement vs direct summation (exact weights)
    lags = np.array([0, 1, 3, 10, 64, 200])
    k = ks_.astype(float)
    sig = np.array([float(Fr(2) * Fr(psd.density_v2_hz) * ov[int(kk)]) for kk in k])
    c_or = np.array([np.sum(sig * np.exp(2j * np.pi * k * L / n)) for L in lags])
    c_mod = nt.envelope_covariance_v2(psd, fs, n, f_ref, lags)
    assert np.allclose(c_mod, c_or, rtol=1e-11, atol=1e-11 * 2 * psd.variance_v2)
    # centred band (default f_ref): the envelope band is symmetric about 0 => covariance real => E[I(m+L) Q(m)] = 0
    c_cen = nt.envelope_covariance_v2(psd, fs, n, psd.center_hz, lags)
    assert np.all(np.abs(c_cen.imag) <= 1e-9 * c_cen.real.max())
    c_off = nt.envelope_covariance_v2(psd, fs, n, psd.center_hz - 3000.0, lags)      # off-centre: complex covariance
    assert abs(c_off[3].imag) > 1e-3 * abs(c_off[0])                                 # 10-sample lag: I-Q cross-covariance
    assert abs(c_off[0].imag) <= 1e-12 * abs(c_off[0])                               # but zero at lag 0
    # Monte Carlo: E[z[m+L] conj z[m]] (circular lag) from the draws
    est = np.zeros((80, lags.size), complex)
    for i in range(80):
        z = nt.realize_envelope_noise(psd, fs, n, 5000 + i, f_ref_hz=f_ref).samples_envelope_v
        est[i] = [np.mean(np.roll(z, -L) * np.conj(z)) for L in lags]
    for c in range(lags.size):
        for part in (np.real, np.imag):
            ok, mean, se, tc = mc_check(part(est[:, c]), part(c_or[c]))
            assert ok, (lags[c], mean, se, tc)


def test_t12_envelope_sampling_conditions_and_oversampling():
    """fs >= B_n needed (+ one bin); complex sampling at fs = B_n + df is accepted; fs < B_n refused; oversampling leaves the
    per-component variance unchanged (power is band power, not sample-rate dependent) and the spectrum zero outside the band."""
    psd = nt.FlatBandNoisePSD(1e-18, 1_000_000.0 - 12_800.0, 1_000_000.0 + 12_800.0, 50.0)   # B = 25.6 kHz
    B = psd.bandwidth_hz
    n = 1 << 12
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.realize_envelope_noise(psd, 0.9 * B, n, 1)
    assert ei.value.parameter == "fs_hz"
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.realize_envelope_noise(psd, B, n, 1)                    # fs = B_n exactly: edge bins would alias (needs B + df)
    assert ei.value.parameter == "fs_hz"
    # df = fs / n; the band must fit in +-(fs/2 - df/2), i.e. B <= fs - df  =>  fs >= B n / (n - 1)
    r = nt.realize_envelope_noise(psd, B * n / (n - 1.0) * (1 + 1e-9), n, 1)
    assert r.n_band_bins >= nt.MIN_BAND_BINS and r.fs_hz >= B
    for fs in (2 * B, 8 * B, 64 * B):
        n2 = 1 << 15
        pw = [np.mean(np.abs(nt.realize_envelope_noise(psd, fs, n2, s).samples_envelope_v) ** 2) / (2 * psd.variance_v2)
              for s in range(60)]
        ok, mean, se, tc = mc_check(pw, 1.0)
        assert ok, (fs, mean, se)
        Z = np.abs(sfft.fft(nt.realize_envelope_noise(psd, fs, n2, 3).samples_envelope_v)) ** 2
        df = fs / n2
        freq = sfft.fftfreq(n2, 1.0 / fs)
        out = np.abs(freq) > B / 2 + df
        assert Z[out].max() <= 1e-24 * Z.max()
    # an RF-rate real record with the same band is refused when fs <= 2 f_hi (RF sampling), but the envelope is not
    with pytest.raises(nt.NoiseTimeRefusal):
        nt.realize_rf_noise(psd, 4 * B, n, 1)


# ----------------------------------------------------------------------------------------------------- T13
def test_t13_result_object_pattern():
    r = nt.realize_rf_noise(PSD_A, FS_A, N_A, 1)
    e = nt.realize_envelope_noise(PSD_A, FS_A, N_A, 1)
    for obj, key in ((r, "samples_v"), (e, "samples_envelope_v")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            obj.n = 3
        assert not getattr(obj, key).flags.writeable and not obj.t_s.flags.writeable
        assert obj.label == "SYNTHETIC" and "NOT" in obj.scope
        assert obj.kinds[key] == "realization"
        for k in ("n_effective_bins", "sample_power_relative_se"):
            assert obj.kinds[k] == "model_prediction"
        assert obj.kinds["t_s"] == "coordinate" and obj.kinds["fs_hz"] == "parameter"
        assert set(obj.kinds) == set(obj.units)
        assert set(obj.kinds.values()) <= {"deterministic_value", "bound", "estimate", "indicator", "parameter",
                                           "coordinate", "representation", "realization", "model_prediction"}
        for k in ("gaussianity", "zero_mean", "stationarity", "whiteness_in_band", "independence", "classical_psd"):
            assert k in obj.assumptions
        assert "periodic" in obj.covariance
        assert obj.validity_note and obj.provenance
        assert obj.seed == 1 and obj.stream == ()
        with pytest.raises(TypeError):
            obj.units["x"] = "y"
    assert r.t_s[1] - r.t_s[0] == pytest.approx(1.0 / FS_A, rel=1e-15)
    assert nt.realize_rf_noise(PSD_A, FS_A, N_A, 1, t0_s=2.5).t_s[0] == 2.5
    with pytest.raises(dataclasses.FrozenInstanceError):
        PSD_A.f_low_hz = 1.0


def test_t14_rf_spectrum_input_is_reused():
    """A mixer_noise.RFNoiseSpectrum is accepted directly: s0 = N0 R (its own voltage_density_v2_hz)."""
    from fmcwsim import mixer_noise as mn
    sp = mn.RFNoiseSpectrum(density_w_hz=KB * T0, f_low_hz=199950.0, f_high_hz=225550.0, impedance_ohm=50.0)
    r = nt.realize_rf_noise(sp, FS_A, N_A, 9)
    assert math.isclose(r.psd.density_v2_hz, KB * T0 * 50.0, rel_tol=1e-15)
    assert r.samples_v.tobytes() == nt.realize_rf_noise(PSD_A, FS_A, N_A, 9).samples_v.tobytes()
    e = nt.realize_envelope_noise(sp, FS_A, N_A, 9)
    assert math.isclose(e.expected_mean_square_v2, 2 * KB * T0 * 50.0 * 25600.0, rel_tol=1e-14)


@pytest.mark.skipif(np.__version__ != "2.5.4", reason="stream pin valid for the recorded numpy version only")
def test_t15_stream_pin_numpy_2_5_4():
    """EMPIRICAL regression pin (NOT a scientific oracle): the first samples for seed 12345 under numpy 2.5.4. Different
    numpy versions may produce another stream; the pin documents the dependence."""
    r = nt.realize_rf_noise(PSD_A, FS_A, N_A, 12345)
    ref = PIN
    assert np.allclose(r.samples_v[:4], ref, rtol=1e-10, atol=0.0)


PIN = [2.014098982188271e-08, -9.009573367073942e-11, -2.5704547071677624e-08, -4.032109468015661e-08]


# ----------------------------------------------------------------------------------------------------- T16
def test_t16_zero_mean_rf_to_rounding_but_envelope_mean_is_random():
    """E4-R02. D1 for the real waveform: DC and Nyquist bins are empty, so |sample mean| = 0 to rounding for every draw.
    DERIVED for the envelope: z = ifft(spec) with spec[0] = n sig_0 (g0 + j g1) gives mean(z) = sig_0 (g0 + j g1), hence
    E|mean z|^2 = 2 sig_0^2 = 2 s0 w_0 (w_0 = overlap of the baseband DC bin with the band, exact rational oracle) when the
    band contains f_ref, and mean(z) = 0 to rounding when it does not. Student interval a = 1e-9 over the seeds."""
    psd, fs, n, M, f_ref, m0 = envelope_psd_and_ref()
    for s in SEEDS[:10]:
        r = nt.realize_rf_noise(psd, fs, n, s)
        assert abs(np.mean(r.samples_v)) <= 1e-9 * r.expected_rms_v
    ov, df = bins_exact(psd, fs, n, f_ref=f_ref)
    assert 0 in ov                                           # baseband DC bin is inside the band (bins -128 .. 127)
    w0 = float(ov[0])
    m2 = [abs(np.mean(nt.realize_envelope_noise(psd, fs, n, s, f_ref_hz=f_ref).samples_envelope_v)) ** 2 for s in SEEDS]
    ok, mean, se, tc = mc_check(m2, 2.0 * psd.density_v2_hz * w0)
    assert ok, (mean, se, tc)
    # rms|z| = sqrt(2 s0 B); the sample mean of one draw is of order rms / sqrt(M_eff) and is NOT rounding level
    rms = math.sqrt(2.0 * psd.variance_v2)
    assert np.sqrt(np.mean(m2)) > 1e-3 * rms
    # band that does not contain the f_ref bin: baseband bins 10 .. 265
    f_ref_off = f_ref - (10 - m0) * df
    ov2, _ = bins_exact(psd, fs, n, f_ref=f_ref_off)
    assert 0 not in ov2
    for s in SEEDS[:10]:
        z = nt.realize_envelope_noise(psd, fs, n, s, f_ref_hz=float(f_ref_off)).samples_envelope_v
        assert abs(np.mean(z)) <= 1e-9 * rms
    # the documented assumptions say so: the envelope has its own zero_mean text
    r = nt.realize_rf_noise(psd, fs, n, 1)
    e = nt.realize_envelope_noise(psd, fs, n, 1)
    assert r.assumptions["zero_mean"] != e.assumptions["zero_mean"]
    assert "NOT zero" in e.assumptions["zero_mean"] and "rounding" in r.assumptions["zero_mean"]
    assert set(e.assumptions) == set(r.assumptions)


# ----------------------------------------------------------------------------------------------------- T17
def test_t17_envelope_band_overflowing_on_one_side_only_is_refused():
    """E4-R01: the band must fit in +-(fs/2 - df/2) on BOTH sides after the shift by f_ref; an overflow on ONE side is a
    refusal naming fs_hz (same for the covariance helper and the registry). Exact boundary: n = 1024, fs = 256 Hz,
    df = 0.25 Hz (exact binary), edge = 127.875 Hz: a band ending exactly at the edge is accepted (bins 0 .. 511 = 512 bins,
    bin 0 half weight) and 0.001 Hz beyond is refused, on each side."""
    n = 1024
    fs = 256.0
    assert fs / 2 - fs / n / 2 == 127.875
    s0 = 1e-18
    for f_ref, lo, hi in ((1000.0, 1000.0, 1127.875), (1127.875, 1000.0, 1127.875)):        # band at the edge: accepted
        psd = nt.FlatBandNoisePSD(s0, lo, hi, 50.0)
        assert nt.realize_envelope_noise(psd, fs, n, 1, f_ref_hz=f_ref).n_band_bins == 512
        nt.envelope_covariance_v2(psd, fs, n, f_ref, [0])
    # (f_ref, lo, hi, fs): upper side only overflows, lower side only overflows (the other edge of the band is inside)
    for f_ref, lo, hi, f_s in ((1000.0, 1000.0, 1127.876, fs), (1127.875, 999.999, 1127.875, fs),
                               (1000.0, 1000.0, 1100.0, 150.0), (1100.0, 1000.0, 1100.0, 150.0)):
        psd = nt.FlatBandNoisePSD(s0, lo, hi, 50.0)
        for call in (lambda: nt.realize_envelope_noise(psd, f_s, n, 1, f_ref_hz=f_ref),
                     lambda: nt.envelope_covariance_v2(psd, f_s, n, f_ref, [0])):
            with pytest.raises(nt.NoiseTimeRefusal) as ei:
                call()
            assert ei.value.parameter == "fs_hz", (f_ref, lo, hi, f_s)
    reg = nt.NoiseRegistry().add(nt.NoiseSource("a", "pa", "receiver_output", nt.FlatBandNoisePSD(s0, 1000.0, 1100.0, 50.0)))
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        reg.realize_envelope(150.0, n, 1, f_ref_hz=1000.0)          # upper side overflows only (edge 74.93 Hz < 100 Hz)
    assert ei.value.parameter == "fs_hz"

# ----------------------------------------------------------------------------------------------------- T18
def test_t18_input_validation_stream_psd_lags_seed_bounds():
    """E4-R03 + seed bounds: named refusals instead of silent truncation or raw numpy / attribute errors."""
    psd, fs, n = PSD_A, FS_A, N_A
    R = nt.NoiseTimeRefusal
    # stream: None / () / list / tuple of non-negative integers < 2**32 accepted; the key is part of the draw
    base = nt.realize_rf_noise(psd, fs, n, 1)
    assert nt.realize_rf_noise(psd, fs, n, 1, stream=None).samples_v.tobytes() == base.samples_v.tobytes()
    assert nt.realize_rf_noise(psd, fs, n, 1, stream=()).samples_v.tobytes() == base.samples_v.tobytes()
    a = nt.realize_rf_noise(psd, fs, n, 1, stream=(1,))
    assert a.stream == (1,) and a.samples_v.tobytes() != base.samples_v.tobytes()
    assert nt.realize_rf_noise(psd, fs, n, 1, stream=[1]).samples_v.tobytes() == a.samples_v.tobytes()
    assert nt.realize_rf_noise(psd, fs, n, 1, stream=(np.int64(1),)).stream == (1,)
    assert nt.realize_rf_noise(psd, fs, n, 1, stream=(2 ** 32 - 1,)).stream == (2 ** 32 - 1,)
    # (1.5,) used to be truncated to (1,) silently: now refused; every other malformed key is named 'stream'
    for bad in ((1.5,), ("a",), (-1,), (2 ** 32,), (True,), "ab", 5, (None,), ((1,),), 1.0):
        for call in (lambda: nt.realize_rf_noise(psd, fs, n, 1, stream=bad),
                     lambda: nt.realize_envelope_noise(psd, fs, n, 1, stream=bad)):
            with pytest.raises(R) as ei:
                call()
            assert ei.value.parameter == "stream", bad
    # psd of the covariance helpers
    for bad in ("x", None, 3.0, (1.0, 2.0, 3.0, 4.0)):
        with pytest.raises(R) as ei:
            nt.rf_covariance_v2(bad, fs, n, [0])
        assert ei.value.parameter == "psd"
        with pytest.raises(R) as ei:
            nt.envelope_covariance_v2(bad, fs, n, psd.center_hz, [0])
        assert ei.value.parameter == "psd"
    # a mixer_noise.RFNoiseSpectrum is accepted by the helpers and gives the covariance of the equivalent FlatBandNoisePSD
    from fmcwsim import mixer_noise as mn_
    sp = mn_.RFNoiseSpectrum(density_w_hz=KB * T0, f_low_hz=psd.f_low_hz, f_high_hz=psd.f_high_hz, impedance_ohm=50.0)
    assert np.array_equal(nt.rf_covariance_v2(sp, fs, n, [0, 3]), nt.rf_covariance_v2(nt.FlatBandNoisePSD.from_rf_spectrum(sp), fs, n, [0, 3]))
    # lags: finite real numbers, 1-D only
    for bad in ([math.nan], [0, math.inf], [-math.inf], [1 + 1j], ["a"], [[0, 1], [2, 3]], [[1], [1, 2]], None, [True], "3"):
        with pytest.raises(R) as ei:
            nt.rf_covariance_v2(psd, fs, n, bad)
        assert ei.value.parameter == "lags", bad
        with pytest.raises(R) as ei:
            nt.envelope_covariance_v2(psd, fs, n, psd.center_hz, bad)
        assert ei.value.parameter == "lags", bad
    c = nt.rf_covariance_v2(psd, fs, n, 3)                         # a scalar lag is one lag; ints and floats agree
    assert c.shape == (1,)
    assert np.array_equal(c, nt.rf_covariance_v2(psd, fs, n, [3.0]))
    assert np.array_equal(c, nt.rf_covariance_v2(psd, fs, n, np.array([3])))
    # seed bounds [0, 2**128)
    for bad_seed in (-1, 2 ** 128):
        with pytest.raises(R) as ei:
            nt.realize_rf_noise(psd, fs, n, bad_seed)
        assert ei.value.parameter == "seed"
    assert nt.realize_rf_noise(psd, fs, n, 2 ** 128 - 1).seed == 2 ** 128 - 1
    assert nt.realize_rf_noise(psd, fs, n, 0).seed == 0
