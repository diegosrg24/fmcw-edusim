"""Stage 8, task E: fmcwsim/dsp_range.py - 8.6 stationary range and 8.9 range-Doppler coupling (triangle pairing). SYNTHETIC.

Oracles (none shares code with dsp_range):
  O1 closed forms written out here: the N -> infinity window kernel of the cosine-series windows, |W(x)|/N = |sin pi x|/pi |a0/x - a1 x/(x^2-1) +
     a2 x/(x^2-4)| (derived in this file from the sum of shifted sinc terms), and the Dirichlet kernel of Richards' worked example;
  O2 direct O(N^2) DFT sums of scipy.signal windows (get_window, fftbins=True = periodic form) at arbitrary offsets: the finite-N kernel;
  O3 the Stage 5 analytic beat: the signed frequency of the Stage 5 I/Q output measured as the slope of np.unwrap(np.angle(z)) versus time
     (the INDEPENDENT SIGNED TEST, repeated here on this task's own records; no FFT, no dsp_radar), and the exact rational Stage 3.3 model;
  O4 the UNQUANTIZED Stage 6 output (record.x_ref_v) transformed by a direct DFT sum, with a RIGOROUS interval for the effect of the
     quantization (|error| <= Delta/2 + Stage 6 bound) and of the image line, evaluated at all 2^6 corners of the log-magnitude box
     (the parabolic estimate is a ratio of affine functions, monotone in each variable, so the extremes sit at the corners).
Every tolerance is DERIVED (justification beside it) or labelled EMPIRICAL. Nothing is weakened to pass.
"""
import dataclasses
import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.signal

import test_nb_b2_moving_target as M3
import test_stage5_iq as T5
import test_stage5_mixer as T51
from fmcwsim import adc
from fmcwsim import dsp_radar as dr
from fmcwsim import dsp_range as RG
from fmcwsim import dsp_record as DR
from fmcwsim import dsp_tone as DT
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as F
from fmcwsim import iq as iqm
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import stage7 as S7
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
C0 = 299_792_458.0
TS = T5.TS
NAMES = ("rectangular", "hann", "hamming", "blackman")
CS = {"rectangular": (1.0,), "hann": (0.5, 0.5), "hamming": (0.54, 0.46), "blackman": (0.42, 0.5, 0.08)}
SCIPY_NAME = {"rectangular": "boxcar", "hann": "hann", "hamming": "hamming", "blackman": "blackman"}


# ================================================================================================ independent oracles
def swin(name, n):
    """Periodic window from scipy (independent of dsp_window)."""
    return scipy.signal.get_window(SCIPY_NAME[name], n, fftbins=True)


def dtft_sum(x, f_bins):
    """Direct sum X(f) = sum_n x[n] exp(-j 2 pi f n / N) at offsets f in bins of f_s/N (O(N M), no FFT)."""
    n = np.arange(len(x))
    f = np.atleast_1d(np.asarray(f_bins, dtype=float))
    return np.array([np.sum(x * np.exp(-2j * np.pi * fi * n / len(x))) for fi in f])


def kern_inf(name, x):
    """|W(x)| / N of the periodic cosine-series window for N -> infinity (O1): each cosine term is a pair of sinc lines, and
    sin(pi (x -+ m)) = (-1)^m sin(pi x), so |W|/N = |sin pi x|/pi |a0/x - a1 x/(x^2-1) + a2 x/(x^2-4)| (a_m of the series)."""
    a = CS[name]
    x = np.asarray(x, dtype=float)
    t = a[0] / x
    if len(a) > 1:
        t = t - a[1] * x / (x * x - 1.0)
    if len(a) > 2:
        t = t + a[2] * x / (x * x - 4.0)
    return np.abs(np.sin(np.pi * x)) / np.pi * np.abs(t)


def kern_fin(name, n):
    """|W(x)| of the SCIPY window by direct sums (O2)."""
    w = swin(name, n)
    return lambda x: np.abs(dtft_sum(w, x))


def hp_oracle(kern, d, h, mode="log"):
    """h p [bins]: the parabolic estimate from the three kernel magnitudes at x = -h-d, -d, h-d (independent re-implementation)."""
    m = np.asarray(kern(np.array([-h - d, -d, h - d])), dtype=float)
    a, b, c = (np.log(m) if mode == "log" else m)
    return h * 0.5 * (a - c) / (a - 2.0 * b + c)


def p_interval(mags, etas, h):
    """[min, max] of h p [bins] when each log-magnitude is perturbed by at most +-eta_j: all 64 corners (monotone ratio of affine functions)."""
    a0 = np.log(np.asarray(mags, dtype=float))
    vals = []
    for s in itertools.product((-1.0, 1.0), repeat=3):
        a, b, c = a0 + np.array(s) * np.asarray(etas)
        den = a - 2.0 * b + c
        assert den < 0.0, "the perturbed three samples are not a concave peak: the interval is inconclusive"
        vals.append(h * 0.5 * (a - c) / den)
    return min(vals), max(vals)


def phase_slope(t, z):
    """Signed frequency [Hz] of a complex tone: least-squares slope of the unwrapped phase (O3; no FFT, no dsp_radar)."""
    ph = np.unwrap(np.angle(z))
    dt = t - t.mean()
    return float(np.sum(dt * (ph - ph.mean())) / np.sum(dt * dt)) / (2.0 * math.pi)


# ============================================================================================ A: bias, closed forms
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("h", [1.0, 0.5, 0.25])
def test_parabolic_estimate_matches_the_n_infinity_closed_form(name, h):
    """The module's exact-kernel parabola at N = 2^15 against the sinc-sum closed form (O1). DERIVED tolerance 1e-6 bins: Dirichlet
    versus sinc differ by the relative factor (pi y / N)^2 / 6 <= 2e-8 for |y| <= 3.5 (every term of the window sum), the log of a
    magnitude changes by at most that, and h p changes by at most ~ 3 x that x h (|a-c|/|D| <= 2 on the main lobe) <~ 1.2e-7."""
    n = 1 << 15
    d = np.concatenate([np.linspace(-0.5 * h, -0.01 * h, 24), np.linspace(0.01 * h, 0.5 * h, 24)])
    got = RG.parabolic_estimate_offset_bins(name, d, n=n, grid_step_bins=h)
    ref = np.array([hp_oracle(lambda x: kern_inf(name, x), di, h) for di in d])
    assert np.max(np.abs(got - ref)) <= 1e-6
    # the same through the bias function
    assert np.max(np.abs(RG.parabolic_bias_bins(name, d, n=n, grid_step_bins=h) - (ref - d))) <= 1e-6


@pytest.mark.parametrize("name", NAMES)
def test_parabolic_estimate_matches_the_finite_n_kernel(name):
    """Finite N = 256: exact kernel of the module (closed form of dsp_window) against the direct DFT sum of the scipy window (O2).
    DERIVED tolerance: each direct sum has rounding ~ eps N^(1/2) |W(0)|-relative 1e-13; log errors <= 1e-12 / m_min; m_min >= 0.1 N
    for |x| <= 1.5 offsets (rect null excluded) -> h p error <= 1e-10; 1e-8 bins is a 100x margin."""
    n, h = 256, 1.0
    kern = kern_fin(name, n)
    for d in (-0.45, -0.3, -0.11, 0.07, 0.25, 0.43, 0.5):
        got = float(RG.parabolic_estimate_offset_bins(name, d, n=n, grid_step_bins=h))
        assert got == pytest.approx(hp_oracle(kern, d, h), abs=1e-8)
    # a custom ndarray window takes the exact-sum path and gives the same numbers
    w = swin(name, n)
    for d in (-0.3, 0.2, 0.41):
        assert float(RG.parabolic_estimate_offset_bins(w, d, grid_step_bins=h)) == pytest.approx(
            float(RG.parabolic_estimate_offset_bins(name, d, n=n, grid_step_bins=h)), abs=1e-8)


@pytest.mark.parametrize("name", ("rectangular", "hann", "blackman"))
def test_bias_is_odd_and_zero_at_the_bin_centre(name):
    """|W| is exactly even for these windows (the periodic Hann / Blackman have w[0] = 0 up to 1e-17, the Dirichlet kernel is even), so
    the bias is odd in d. At d = 0 the neighbours are equal, p = 0 exactly (rectangular: neighbours are exact zeros, log undefined: excluded)."""
    n, h = 4096, 1.0
    for d in (0.05, 0.2, 0.37, 0.5):
        b1 = float(RG.parabolic_bias_bins(name, d, n=n, grid_step_bins=h))
        b2 = float(RG.parabolic_bias_bins(name, -d, n=n, grid_step_bins=h))
        assert b1 == pytest.approx(-b2, abs=1e-10)
    if name != "rectangular":
        assert abs(float(RG.parabolic_bias_bins(name, 0.0, n=n, grid_step_bins=h))) <= 1e-12
    else:
        assert math.isnan(float(RG.parabolic_estimate_offset_bins(name, 0.0, n=n)))             # log of an exact zero: reported, not invented


def test_rectangular_n_infinity_bias_closed_form():
    """Rectangular, N -> inf, h = 1: |W| ~ |sin pi d| / (pi |x|) so the three log magnitudes differ only by -ln|x|: p = (1/2) ln((1-d)/(1+d)) /
    ln(d^2/(1-d^2)) (derived by hand here). DERIVED tolerance 1e-6 bins as in the N = 2^15 test above."""
    for d in (0.1, 0.25, 0.4, 0.5):
        p = 0.5 * math.log((1 - d) / (1 + d)) / math.log(d * d / (1 - d * d)) if d != 0.5 else 0.5 * math.log(1 / 3) / math.log(0.25 / 0.75)
        assert float(RG.parabolic_estimate_offset_bins("rectangular", d, n=1 << 15)) == pytest.approx(p, abs=1e-6)
    assert float(RG.parabolic_bias_bins("rectangular", 0.5, n=1 << 15)) == pytest.approx(0.5 - 0.5, abs=1e-6)   # d = 1/2: p = 1/2, bias 0


@pytest.mark.parametrize("name,h", [(n_, h_) for n_ in NAMES for h_ in (1.0, 0.5, 0.125)])
def test_bias_bound_is_the_supremum_of_the_bias(name, h):
    """The bound against a 16x finer scan of the closed-form oracle (O1). EMPIRICAL margin 0.2 % relative: the module scans 2 x 512 + 1 offsets of a
    smooth function (under-read ~ (1/2) |b''| (step/2)^2 ~ 1e-6 relative), the oracle 16x finer."""
    n = 1 << 15
    bound = RG.parabolic_bias_bound_bins(name, n=n, grid_step_bins=h)
    d = np.linspace(-0.5 * h, 0.5 * h, 16 * 1024 + 1)
    d = d[np.abs(d) > 1e-4 * h]
    fine = max(abs(hp_oracle(lambda x: kern_inf(name, x), di, h) - di) for di in d[::8])
    assert bound == pytest.approx(fine, rel=2e-3)
    assert bound >= fine * (1 - 2e-3)
    # zero padding (smaller h) makes the interpolation bias fall quickly; the window orders the bound at h = 1
    if h == 1.0 and name == "rectangular":
        assert bound > RG.parabolic_bias_bound_bins("hann", n=n, grid_step_bins=1.0) > RG.parabolic_bias_bound_bins("blackman", n=n)


def test_bias_bound_values_are_pinned():
    """Numbers of the closed-form scan (h = 1, N -> inf), computed independently here and pinned to 1e-3 relative (documents them)."""
    expect = {}
    for name in NAMES:
        d = np.linspace(-0.5, 0.5, 2001)
        d = d[np.abs(d) > 1e-4]
        expect[name] = max(abs(hp_oracle(lambda x: kern_inf(name, x), di, 1.0) - di) for di in d)
        assert RG.parabolic_bias_bound_bins(name, n=1 << 15) == pytest.approx(expect[name], rel=2e-3)
    assert expect["rectangular"] == pytest.approx(0.167, abs=2e-3) and expect["hann"] == pytest.approx(0.016, abs=5e-4)
    assert expect["blackman"] == pytest.approx(0.0066, abs=3e-4)


def test_richards_worked_example_linear_magnitude_form():
    """Richards 2nd ed. 5.96-5.97 worked example (PDF p. 383, CONFIRMED by the literature task): complex tone 1.35 kHz at f_s = 5 kHz, K = M = 20,
    rectangular window, |Y[5]| = 15.15, parabolic interpolation of |Y| gives 1295.4 Hz. Offset 1350/250 - 5 = 0.4 bins. The printed value has
    0.1 Hz resolution: tolerance 0.06 Hz. (The text's 'apparent peak 1500 Hz' is the probable erratum noted in LITERATURE_STATUS: not used.)"""
    n = 20
    kdir = lambda y: abs(math.sin(math.pi * y) / math.sin(math.pi * y / n))
    assert kdir(0.4) == pytest.approx(15.15, abs=0.005)
    est_bins = float(RG.parabolic_estimate_offset_bins("rectangular", 0.4, n=n, grid_step_bins=1.0, mode="linear"))
    assert (5.0 + est_bins) * 250.0 == pytest.approx(1295.4, abs=0.06)
    # the same number written independently from the Dirichlet kernel (Richards 5.96-5.97 form)
    ym, y0, yp = kdir(-1.4), kdir(-0.4), kdir(0.6)
    assert 0.5 * (ym - yp) / (ym - 2 * y0 + yp) == pytest.approx(est_bins, abs=1e-12)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("h", [1.0, 0.5])
def test_raw_peak_bound_is_the_worst_case_argmax_error(name, h):
    """Brute force: slide a true frequency over one grid step, take the arg-max of the direct-sum spectrum of the scipy window (O2), record the largest
    distance to the truth. It must not exceed the module's bound and must reach it to within the sweep step (tightness); h/2 for an even |W|.
    N = 64 -> 128 offsets of one bin cost 128 direct sums."""
    n = 64
    kern = kern_fin(name, n)
    bound = RG.raw_peak_bound_bins(name, n=n, grid_step_bins=h)
    worst = 0.0
    grid = np.array([-h, 0.0, h])
    for t in np.linspace(-0.5 * h - 0.01, 0.5 * h + 0.01, 241):
        m = kern(grid - t)                                   # |W| at (grid - true)
        k = int(np.argmax(m))
        worst = max(worst, abs(grid[k] - t))
    assert worst <= bound + 1e-9
    assert bound - worst <= 0.5 * h / 120.0 + 1e-9          # sweep step is h/240 per side
    # R-05: |W(x)| is EVEN for every real window (W(-x) = conj W(x)), the periodic Hamming window included, so the bound is exactly h/2 for all four.
    # (The earlier branch accepted [0.5 h, 0.5 h (1 + 2/n)] for Hamming, which a mutant dropping the second flip point could not violate.)
    assert bound == pytest.approx(0.5 * h, abs=1e-9)


def test_scalloping_loss_matches_closed_form():
    """Rectangular straddle loss at half a bin: -20 log10 |K(1/2)|/N with K the Dirichlet kernel; N -> inf 3.9224 dB (Richards 5.82-5.84)."""
    n = 1 << 14
    exact = -20.0 * math.log10(abs(math.sin(math.pi * 0.5) / math.sin(math.pi * 0.5 / n)) / n)
    assert RG.scalloping_loss_db("rectangular", 0.5, n=n) == pytest.approx(exact, abs=1e-9)
    assert RG.scalloping_loss_db("rectangular", 0.5, n=n) == pytest.approx(20 * math.log10(math.pi / 2), abs=1e-4)
    for name in NAMES:
        assert RG.scalloping_loss_db(name, 0.0, n=256) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("call,param", [
    (lambda: RG.parabolic_estimate_offset_bins("hann", 0.1), "n"),
    (lambda: RG.parabolic_estimate_offset_bins("kaiser", 0.1, n=64), "window"),
    (lambda: RG.parabolic_estimate_offset_bins("hann", 0.1, n=64, grid_step_bins=2.0), "grid_step_bins"),
    (lambda: RG.parabolic_estimate_offset_bins("hann", 0.1, n=64, mode="cubic"), "interpolation"),
    (lambda: RG.parabolic_bias_bound_bins("hann", n=64, n_scan=2), "n_scan"),
    (lambda: RG.raw_peak_bound_bins(np.ones(32), n=33), "n"),
])
def test_bias_helpers_refuse_with_named_parameter(call, param):
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        call()
    assert e.value.parameter == param and isinstance(e.value, ValueError)


# ====================================================================================== B: noise-free synthetic records
S_SYN, TC_SYN, FS_SYN = 5.0e10, 10e-3, 100e3          # EXAMPLE chirp: B = 500 MHz in 10 ms; f_s = 100 kHz
TAU_SYN = 1.0e-3                                       # declared tau_max
RAMP_UP = RG.RampSpec(S_SYN, 0.0, TC_SYN, TAU_SYN)
RAMP_DN = RG.RampSpec(-S_SYN, 0.0, TC_SYN, TAU_SYN)
K_R = C0 / (2.0 * S_SYN)                               # m per Hz


def syn_record(f_b, *, iq, n=1100, amp=1.0, phi=0.3, fs=FS_SYN, t0=0.0):
    t = t0 + np.arange(n) / fs
    ph = 2.0 * np.pi * f_b * (t - t0) + phi
    return DR.from_arrays(amp * np.exp(1j * ph) if iq else amp * np.cos(ph), fs, t0)


def check_geometry(est, f_true, name, n_fft_ratio):
    """Peak bin = nearest grid point (raw bound) and the offset d of the truth from it in analysis bins."""
    n = est.analysis.n
    bin_hz = est.fs_hz / n
    d = (f_true - est.peak.raw_freq_hz) / bin_hz
    h = n / est.n_fft
    assert abs(d) <= 0.5 * h + 1e-9, (d, h)
    return d, h, bin_hz


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("pad", [1, 4])
@pytest.mark.parametrize("R", [12.3, 17.77, 30.41])
def test_iq_range_error_equals_the_closed_form_bias(name, pad, R):
    """Noise-free complex tone at f_b = -2 S R/c (up ramp): the range error is EXACTLY the deterministic bias of the parabola at the true offset d,
    (R_hat - R) = -(c/2S) (h p - d) bin_spacing, with (h p - d) the O2 direct-sum kernel oracle. DERIVED tolerance 1e-8 bins: FFT rounding
    ~ 1e-15 relative in each magnitude, magnitudes >= 1e-3 of the peak -> log error <= 1e-12 -> h p error <= 1e-10."""
    f_b = -2.0 * S_SYN * R / C0
    rec = syn_record(f_b, iq=True)
    n_fft = None if pad == 1 else pad * 900
    est = RG.estimate_range(rec, RAMP_UP, window=name, n_fft=n_fft)
    assert est.route == "iq" and est.analysis.n == 900 and est.window_name == name
    d, h, bin_hz = check_geometry(est, f_b, name, pad)
    assert est.peak.interpolation_status == "EVALUATED"
    e_bins = (est.f_hat_hz - f_b) / bin_hz
    ref = hp_oracle(kern_fin(name, 900), d, h) - d
    assert e_bins == pytest.approx(ref, abs=1e-8)
    assert est.range_m - R == pytest.approx(-K_R * e_bins * bin_hz, abs=1e-6)
    assert abs(est.range_m - R) <= est.interp_bias_bound_m + 1e-9                      # the module's own supremum
    assert abs(est.range_raw_m - R) <= est.raw_peak_bound_m + 1e-9
    # window coherent gain and ENBW of the analysis window (closed forms of the cosine series, typed here)
    a_ = CS[name]
    assert est.coherent_gain == pytest.approx(a_[0], rel=1e-12) and est.enbw_bins == pytest.approx((a_[0] ** 2 + 0.5 * sum(c_ * c_ for c_ in a_[1:])) / a_[0] ** 2, rel=1e-12)
    # exact scale of the spacing / cell: recomputed from the analysis window, independent formulas
    assert est.bin_spacing_hz == FS_SYN / 900 and est.analysis.t_obs_s == 900 / FS_SYN
    assert est.resolution_cell_m == pytest.approx(C0 / (2.0 * S_SYN * 900 / FS_SYN), rel=1e-14)
    # amplitude: reading / g(d_hat) with the exact kernel
    g = lambda x: float(kern_fin(name, 900)(np.array([x]))[0] / kern_fin(name, 900)(np.array([0.0]))[0])
    d_hat = (est.f_hat_hz - est.peak.raw_freq_hz) / bin_hz
    assert est.peak.reading_v == pytest.approx(g(-d), rel=1e-9)
    assert est.amplitude_v == pytest.approx(g(-d) / g(-d_hat), rel=1e-9)
    assert est.peak.scalloping_loss_db == pytest.approx(-20 * math.log10(g(-d_hat)), abs=1e-8)


def test_zero_padding_never_changes_the_resolution():
    f_b = -2.0 * S_SYN * 21.0 / C0
    rec = syn_record(f_b, iq=True)
    a = RG.estimate_range(rec, RAMP_UP, window="hann")
    b = RG.estimate_range(rec, RAMP_UP, window="hann", n_fft=8 * 900)
    assert a.resolution_cell_m == b.resolution_cell_m and a.bin_spacing_hz == b.bin_spacing_hz
    assert b.grid_spacing_hz == pytest.approx(a.grid_spacing_hz / 8) and b.grid_cell_m < a.resolution_cell_m
    assert a.mainlobe_3db_m == pytest.approx(b.mainlobe_3db_m, rel=1e-9)             # the window's -3 dB width does not narrow
    assert b.interp_bias_bound_m < a.interp_bias_bound_m                              # the bias bound DOES shrink with the grid
    assert abs(b.range_m - 21.0) <= b.interp_bias_bound_m + 1e-9


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("R", [12.3, 30.41])
def test_real_route_equals_the_direct_sum_oracle_with_the_image(name, R):
    """Real cosine: the spectrum contains the image at -f; the module must equal a parabola on the DIRECT-SUM magnitudes of A cos (O2, both
    lines). DERIVED tolerance 1e-7 bins (direct-sum / FFT rounding ~ 1e-13 relative, as above, margin for the image-induced tiny curvature)."""
    f_b = 2.0 * S_SYN * R / C0                          # |f_b|: the real channel sees the magnitude
    rec = syn_record(f_b, iq=False)
    est = RG.estimate_range(rec, RAMP_DN if R < 20 else RAMP_UP, window=name)       # the sign of S is irrelevant for the real route
    assert est.route == "real" and est.sign_observable is False and "NOT observable" in est.sign_status
    n = est.analysis.n
    w = swin(name, n)
    x = rec.samples[est.analysis.start:est.analysis.stop]
    bin_hz = FS_SYN / n
    f0 = est.peak.raw_freq_hz
    mags = np.abs(dtft_sum(w * x, f0 / bin_hz + np.array([-1.0, 0.0, 1.0])))
    p = 0.5 * (np.log(mags[0]) - np.log(mags[2])) / (np.log(mags[0]) - 2 * np.log(mags[1]) + np.log(mags[2]))
    assert est.f_hat_hz == pytest.approx(f0 + p * bin_hz, abs=1e-7 * bin_hz)
    assert est.range_m == pytest.approx(C0 * (f0 + p * bin_hz) / (2 * S_SYN), abs=1e-7 * bin_hz * K_R)
    assert est.range_m > 0 and abs(est.range_m - R) <= est.raw_peak_bound_m
    assert est.range_axis_m[0] == 0.0 and np.all(np.diff(est.range_axis_m) > 0)        # one-sided positive axis, R = c f/(2|S|)


@pytest.mark.parametrize("name", ("hann", "blackman"))
def test_signs_up_down_and_the_mirror_negative_control(name):
    """I/Q: the up ramp (S > 0) puts the line at f_b = -S tau < 0, the down ramp (S < 0) at f_b = +|S| tau > 0, both give R > 0. A flipped
    sign (conjugated record, or a wrong slope sign) gives R < 0: REFUSED (allow_nonphysical), and with the override it returns -R."""
    R = 25.0
    f = 2.0 * S_SYN * R / C0
    up = RG.estimate_range(syn_record(-f, iq=True), RAMP_UP, window=name)
    dn = RG.estimate_range(syn_record(+f, iq=True), RAMP_DN, window=name)
    assert up.f_hat_hz < 0 < dn.f_hat_hz and abs(up.range_m - R) <= up.interp_bias_bound_m + 1e-9 and abs(dn.range_m - R) <= dn.interp_bias_bound_m + 1e-9
    for rec, ramp in ((syn_record(+f, iq=True), RAMP_UP), (syn_record(-f, iq=True), RAMP_DN)):        # wrong-sign line for this ramp
        with pytest.raises(RG.Stage8RangeRefusal) as e:
            RG.estimate_range(rec, ramp, window=name)
        assert e.value.parameter == "allow_nonphysical" and "never clipped" in str(e.value)
        est = RG.estimate_range(rec, ramp, window=name, allow_nonphysical=True)
        assert abs(est.range_m + R) <= est.interp_bias_bound_m + 1e-9 and any("NONPHYSICAL" in s for s in est.flags)
    # conjugating a correct record is the same mistake
    z = syn_record(-f, iq=True)
    zc = DR.from_arrays(np.conj(z.samples), z.fs, z.t0)
    with pytest.raises(RG.Stage8RangeRefusal):
        RG.estimate_range(zc, RAMP_UP, window=name)
    # real route: sign not observable, S sign irrelevant, same |range|
    r = syn_record(f, iq=False)
    a, b = RG.estimate_range(r, RAMP_UP, window=name), RG.estimate_range(r, RAMP_DN, window=name)
    assert a.range_m == b.range_m and not a.sign_observable


def test_delay_offset_is_subtracted_and_declared():
    """The beat measures the TOTAL delay 2R/c + (tau_rx - tau_lo): f_b = -S (2R/c + delta). Without the declaration the range reads R + c delta/2
    (here 0.15 ms -> 22.5 km would be absurd, so a 40 ns offset: 6 m); with it the range is R."""
    R, dly = 25.0, 4.0e-8
    rec = syn_record(-S_SYN * (2 * R / C0 + dly), iq=True)
    raw = RG.estimate_range(rec, RAMP_UP, window="hann")
    dec = RG.estimate_range(rec, RAMP_UP, window="hann", delay_offset_s=dly)
    assert raw.range_m - R == pytest.approx(C0 * dly / 2.0, abs=raw.interp_bias_bound_m + 1e-9)
    assert abs(dec.range_m - R) <= dec.interp_bias_bound_m + 1e-9 and dec.range_axis_m[np.argmin(np.abs(dec.freq_hz - dec.f_hat_hz))] != raw.range_axis_m[0]


def test_degenerate_neighbours_are_reported_not_invented():
    """Rectangular window and a tone EXACTLY on a bin: the neighbours are zero up to the FFT rounding floor, ln(0) is meaningless: the interpolation is
    NOT_EVALUATED and the raw grid peak is returned with the half-bin bound (never a number from rounding noise)."""
    k = 120
    f_b = -k * FS_SYN / 900
    est = RG.estimate_range(syn_record(f_b, iq=True), RAMP_UP, window="rectangular")
    assert est.peak.interpolation_status.startswith("NOT_EVALUATED") and est.f_hat_hz == est.peak.raw_freq_hz == pytest.approx(f_b, abs=1e-9)
    assert est.range_m == est.range_raw_m and abs(est.range_m - (-C0 * f_b / (2 * S_SYN))) <= 1e-9
    assert est.peak.amplitude_corrected is False and "UNCORRECTED" in est.amplitude_status and est.peak.reading_v == pytest.approx(1.0, abs=1e-12)
    assert any("NOT_EVALUATED" in f for f in est.flags)
    # a tone on a bin with Hann has non-zero neighbours: evaluated, bias 0
    est2 = RG.estimate_range(syn_record(f_b, iq=True), RAMP_UP, window="hann")
    assert est2.peak.interpolation_status == "EVALUATED" and est2.f_hat_hz == pytest.approx(f_b, abs=1e-8)


@pytest.mark.parametrize("mode", ["linear", "none"])
def test_interpolation_modes(mode):
    R = 30.41
    f_b = -2.0 * S_SYN * R / C0
    est = RG.estimate_range(syn_record(f_b, iq=True), RAMP_UP, window="hann", interpolation=mode)
    d, h, bin_hz = check_geometry(est, f_b, "hann", 1)
    if mode == "none":
        assert est.f_hat_hz == est.peak.raw_freq_hz and np.isnan(est.interp_bias_bound_m) and est.peak.offset_grid_steps == 0.0
        assert est.peak.interpolation_status.startswith("NOT_REQUESTED") and abs(est.range_m - R) <= est.raw_peak_bound_m
    else:
        ref = hp_oracle(kern_fin("hann", 900), d, h, mode="linear") - d
        assert (est.f_hat_hz - f_b) / bin_hz == pytest.approx(ref, abs=1e-8)
        assert est.interp_bias_bound_m == pytest.approx(
            K_R * bin_hz * RG.parabolic_bias_bound_bins("hann", n=900, mode="linear"), rel=1e-12)


def test_custom_window_array_takes_the_exact_sum_path():
    n = 900
    w = scipy.signal.windows.kaiser(n, 6.0, sym=False)
    R = 19.3
    f_b = -2.0 * S_SYN * R / C0
    est = RG.estimate_range(syn_record(f_b, iq=True), RAMP_UP, window=w)
    assert est.window_name is None
    d, h, bin_hz = check_geometry(est, f_b, "hann", 1)
    kern = lambda x: np.abs(dtft_sum(w, x))
    assert (est.f_hat_hz - f_b) / bin_hz == pytest.approx(hp_oracle(kern, d, h) - d, abs=1e-8)
    assert abs(est.range_m - R) <= est.interp_bias_bound_m + 1e-9


def test_settled_window_checks_and_recomputed_resolution():
    """tau_max = 1 ms, T_c = 10 ms, record of 1100 samples at 100 kHz: the settled samples are t in [1, 10) ms -> indices 100 ... 999. A window
    starting earlier holds Stage 5 TRANSITION samples; one ending at or after t = T_c holds samples of the next segment: both REFUSED
    (`index_range`). A valid sub-window recomputes T_obs, the bin spacing and the range cell from ITS length."""
    f_b = -2.0 * S_SYN * 25.0 / C0
    rec = syn_record(f_b, iq=True, n=1100)
    full = RG.estimate_range(rec, RAMP_UP)
    assert (full.analysis.start, full.analysis.stop, full.analysis.n) == (100, 1000, 900) and full.analysis.source.startswith("default")
    for bad in [(99, 600), (50, 500), (150, 1001), (150, 1050), (0, 1100)]:
        with pytest.raises(RG.Stage8RangeRefusal) as e:
            RG.estimate_range(rec, RAMP_UP, index_range=bad)
        assert e.value.parameter == "index_range"
    sub = RG.estimate_range(rec, RAMP_UP, index_range=(150, 1000), window="hann")
    assert sub.analysis.n == 850 and sub.bin_spacing_hz == FS_SYN / 850 and sub.analysis.t_obs_s == 850 / FS_SYN
    assert sub.resolution_cell_m == pytest.approx(C0 / (2 * S_SYN * 850 / FS_SYN), rel=1e-14) and sub.analysis.source == "caller index_range"
    assert sub.resolution_cell_m > full.resolution_cell_m                         # a shorter window resolves less
    # the exact boundary samples: first settled and last settled accepted
    assert RG.estimate_range(rec, RAMP_UP, index_range=(100, 999)).analysis.n == 899
    with pytest.raises(RG.Stage8RangeRefusal):
        RG.estimate_range(rec, RAMP_UP, index_range=(100, 1000 + 1))
    # a record that does not reach the settled part
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.estimate_range(syn_record(f_b, iq=True, n=110), RAMP_UP)
    assert e.value.parameter == "ramp"
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.RampSpec(S_SYN, 0.0, 1e-3, 1e-3)
    assert e.value.parameter == "tau_max_s"


def test_refusals_name_the_parameter():
    rec = syn_record(-1.0e4, iq=True)
    recr = syn_record(1.0e4, iq=False)
    cases = [
        (lambda: RG.estimate_range("not a record", RAMP_UP), "record"),
        (lambda: RG.estimate_range(rec, "ramp"), "ramp"),
        (lambda: RG.estimate_range(rec, RAMP_UP, n_targets=2), "n_targets"),
        (lambda: RG.estimate_range(rec, RAMP_UP, n_targets=True), "n_targets"),
        (lambda: RG.estimate_range(rec, RAMP_UP, n_targets=0), "n_targets"),
        (lambda: RG.estimate_range(rec, RAMP_UP, window="kaiser"), "window"),
        (lambda: RG.estimate_range(rec, RAMP_UP, window=np.ones(10)), "window"),
        (lambda: RG.estimate_range(rec, RAMP_UP, window=None), "window"),
        (lambda: RG.estimate_range(rec, RAMP_UP, n_fft=100), "n_fft"),
        (lambda: RG.estimate_range(rec, RAMP_UP, n_fft=True), "n_fft"),
        (lambda: RG.estimate_range(rec, RAMP_UP, interpolation="cubic"), "interpolation"),
        (lambda: RG.estimate_range(rec, RAMP_UP, delay_offset_s=math.nan), "delay_offset_s"),
        (lambda: RG.estimate_range(rec, RAMP_UP, chain_gain=0.0), "chain_gain"),
        (lambda: RG.estimate_range(rec, RAMP_UP, c_mps=-3.0), "c_mps"),
        (lambda: RG.estimate_range(rec, RAMP_UP, noise_variance_v2=-1.0), "noise_variance_v2"),
        (lambda: RG.estimate_range(rec, RAMP_UP, allow_nonphysical="yes"), "allow_nonphysical"),
        (lambda: RG.estimate_range(rec, RAMP_UP, index_range=(1, 2, 3)), "index_range"),
        (lambda: RG.estimate_range(rec, RAMP_UP, index_range=(150.0, 600)), "index_range"),
        (lambda: RG.estimate_range(rec, RAMP_UP, index_range=(150, 160)), "index_range"),
        (lambda: RG.estimate_range(rec, RAMP_UP, search_band_hz=(5e3, 1e3)), "search_band_hz"),
        (lambda: RG.estimate_range(recr, RAMP_UP, search_band_hz=(-5e3, 1e3)), "search_band_hz"),
        (lambda: RG.estimate_range(rec, RAMP_UP, search_band_hz=(1e3, 9e4)), "search_band_hz"),
        (lambda: RG.estimate_range(rec, RAMP_UP, search_band_hz="band"), "search_band_hz"),
        (lambda: RG.RampSpec(0.0, 0.0, 1e-2, 1e-3), "slope_hz_per_s"),
        (lambda: RG.RampSpec(math.nan, 0.0, 1e-2, 1e-3), "slope_hz_per_s"),
        (lambda: RG.TriangleSpec(-1.0, 0.0, 1e-2, 1e-3, 0.1), "slope_hz_per_s"),
        (lambda: RG.TriangleSpec(1.0, 0.0, 1e-2, 1e-3, -0.1), "wavelength_m"),
    ]
    for call, param in cases:
        with pytest.raises(RG.Stage8RangeRefusal) as e:
            call()
        assert e.value.parameter == param and isinstance(e.value, ValueError), (param, str(e.value))


def test_warm_up_samples_in_the_record_are_refused_unknown_is_reported():
    rec = syn_record(-1.0e4, iq=True)
    flagged = dataclasses.replace(rec, input_status=dataclasses.replace(rec.input_status, n_warm_up=3))
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.estimate_range(flagged, RAMP_UP)
    assert e.value.parameter == "warm_up" and "exclude_warm_up=True" in str(e.value)
    est = RG.estimate_range(rec, RAMP_UP)                                    # plain arrays: n_warm_up None = UNKNOWN, said so
    assert est.warm_up_status.startswith("UNKNOWN") and not est.input_certified
    clean = dataclasses.replace(rec, input_status=dataclasses.replace(rec.input_status, n_warm_up=0))
    assert RG.estimate_range(clean, RAMP_UP).warm_up_status.startswith("NONE")


def test_single_target_status_and_a_second_component():
    """One tone: SINGLE_PEAK. Two tones (second 0.2 of the first, i.e. -14 dB, far above the Hann side lobes -31.5 dB): OTHER_COMPONENT_PRESENT,
    the strongest peak is reported, the second one located. The status is a description, not a detection."""
    f1, f2 = -2.0 * S_SYN * 25.0 / C0, -2.0 * S_SYN * 40.0 / C0
    r1 = syn_record(f1, iq=True)
    one = RG.estimate_range(r1, RAMP_UP, window="hann")
    assert one.single_target_status.startswith("SINGLE_PEAK") and "OTHER_COMPONENT_PRESENT" not in one.flags
    z = r1.samples + 0.2 * np.exp(1j * (2 * np.pi * f2 * r1.t_s + 1.0))
    two = RG.estimate_range(DR.from_arrays(z, FS_SYN, 0.0), RAMP_UP, window="hann")
    assert two.single_target_status.startswith("OTHER_COMPONENT_PRESENT") and "OTHER_COMPONENT_PRESENT" in two.flags
    assert abs(two.range_m - 25.0) <= 0.5 * two.resolution_cell_m                    # strongest peak; the weak one perturbs it a little
    assert abs(two.other_peak.freq_hz - f2) <= 0.5 * two.bin_spacing_hz and two.other_peak.level_db == pytest.approx(20 * math.log10(0.2), abs=1.5)


def test_a_stronger_component_in_the_dc_guard_is_flagged_not_hidden():
    """A strong tone inside the guard of the DC lobe is outside the search band: the flag says so (the reported peak is the strongest INSIDE the band)."""
    z = syn_record(-2.0 * S_SYN * 25.0 / C0, iq=True).samples + 50.0 * np.exp(1j * 2 * np.pi * 150.0 * np.arange(1100) / FS_SYN)
    est = RG.estimate_range(DR.from_arrays(z, FS_SYN, 0.0), RAMP_UP, window="hann")
    assert any("ABOVE the reported peak lies outside the search band" in f for f in est.flags)
    assert abs(est.range_m - 25.0) <= 2 * est.resolution_cell_m


def test_a_peak_near_the_nyquist_frequency_is_flagged():
    f = 0.5 * FS_SYN - 2.5 * FS_SYN / 900
    est = RG.estimate_range(syn_record(f, iq=False), RAMP_UP, window="hann")
    assert any("Nyquist" in s for s in est.flags) and est.nyquist_margin_hz == pytest.approx(0.5 * FS_SYN - f, abs=est.bin_spacing_hz)



# ================================================================ C: Stage 3 -> 4 -> 5 -> 6 (unity) -> 7 -> Stage 8 range, end to end
W_SAW = M3.SAW                                           # 2.1475 GHz + 505 MHz in 20 ms, no idle (EXAMPLE values)
S_SAW = W_SAW.cfg.B / W_SAW.cfg.Tc
TC_SAW = W_SAW.cfg.Tc
FS_LAB, N_LAB, T0_LAB, REP = 20000.0, 380, 0.041, 2
ADC16 = adc.ADCConfig(16, 0.05)                           # Delta = 0.1 V / 65536 = 1.526 uV
T_START = REP * W_SAW.T_rep


def lab_cfg5(R, iq, v=0.0, w=W_SAW, delays=None):
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, M3.TXC, M3.ANT, M3.A_IN, (TS(R, v),)), antenna=T5.ANT_FA, chain=T51.EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, T51.MULT, iqm.IQConfig() if iq else None, delays, ml.LeakageConfig())


_CACHE = {}


def lab_record(R, iq, *, chain=None, adc_cfg=ADC16, declared=8000.0, n=N_LAB, t0=T0_LAB, tol=None, sigma=None, aaf=None):
    key = (R, iq, id(chain), adc_cfg, declared, n, t0, tol, sigma)
    if key not in _CACHE:
        kw = {} if tol is None else {"output_tolerance_v": tol}
        cfg6 = S6.Stage6Config(chain=chain or CAS.IFChain(), stage5=lab_cfg5(R, iq), aaf=aaf, **kw)
        r7 = S7.simulate(cfg6, FS_LAB, n, t0, adc_cfg, masked_policy="flag", declared_fb_max_hz=None if aaf else declared)
        _CACHE[key] = (DR.from_stage7(r7, analog_noise_sigma_v=sigma), r7, cfg6)
    return _CACHE[key]


def lab_ramp(R, *, margin=1.0):
    return RG.RampSpec(S_SAW, T_START, TC_SAW, margin * 2.0 * R / C0)


def stage5_amplitude(R, iq, t, f_true_signed):
    """Amplitude A of the Stage 5 beat at the instants t from the UNQUANTIZED Stage 5 output (O3): I/Q: mean |z| (and its flatness checked);
    real: least-squares a cos + b sin at the analytic frequency."""
    if iq:
        r4, r = T5._mixiq(W_SAW, [TS(R, 0.0)], t, T5.IDEAL, ant=T5.ANT_FA)
        a = np.abs(np.asarray(r.complex_difference_v))
        assert np.max(a) - np.min(a) <= 1e-6 * np.mean(a)           # constant amplitude in the settled part (EMPIRICAL flatness of Stage 5)
        return float(np.mean(a))
    sim = s5.simulate(lab_cfg5(R, False), t)
    x = np.asarray(sim.difference_v)
    M = np.stack([np.cos(2 * np.pi * f_true_signed * t), np.sin(2 * np.pi * f_true_signed * t)], axis=1)
    ab, res, *_ = np.linalg.lstsq(M, x, rcond=None)
    assert np.max(np.abs(M @ ab - x)) <= 1e-5 * np.hypot(*ab)         # the real beat is a pure tone (EMPIRICAL 1e-5 of the amplitude)
    return float(np.hypot(*ab))


def rigorous(est, rec, name, A, f_true, *, iq, eps_q):
    """Interval [lo, hi] (bins) of h p for the ACTUAL record: ideal single-tone magnitudes (O2 kernel) perturbed by the quantization (|error| <= eps_q per
    sample, so the reading changes by at most sqrt(2) eps_q for z and 2 eps_q for the doubled one-sided real reading since w >= 0) and, for the real route,
    by the image line: |ln(m_actual / m_ideal)| <= -ln(1 - rho - e) with rho = |W(f + f0)| / |W(f - f0)| and e = err / m_ideal."""
    n = est.analysis.n
    bin_hz = rec.fs / n
    h = n / est.n_fft
    kern = kern_fin(name, n)
    sw = float(np.sum(swin(name, n)))
    d = (f_true - est.peak.raw_freq_hz) / bin_hz
    xs = np.array([-h - d, -d, h - d])
    ideal = A * kern(xs) / sw
    err = (math.sqrt(2.0) if iq else 2.0) * eps_q
    rho = np.zeros(3) if iq else kern((est.peak.raw_freq_hz + np.array([-h, 0.0, h]) * bin_hz + f_true) / bin_hz) / kern(xs)
    e = err / ideal
    assert np.all(rho + e < 0.5), (rho, e)
    eta = -np.log(1.0 - rho - e)
    lo, hi = p_interval(ideal, eta, h)
    return d, h, bin_hz, lo, hi, ideal, rho + e


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("iq", [True, False], ids=["iq", "real"])
@pytest.mark.parametrize("R", [10.0, 23.7, 40.0])
def test_end_to_end_range_lies_in_the_rigorous_interval(R, iq, name):
    """Stage 3 -> 4 -> 5 -> 6 (UNITY chain) -> 7 (16 bit) -> Stage 8 range. The error h p - d of the estimate lies in the interval computed from the
    ideal-tone magnitudes (O2 kernel, true f_b = -+2 S R/c typed here) perturbed by the quantization (|e| <= Delta/2 + the Stage 6 bound) and the image
    line: DERIVED, see `rigorous`. |R_hat - R| is therefore bounded by (c/2S) bin max|h p - d| over the corners; the amplitude readout is bounded by
    the same corners. The record is input_certified (unity chain, Nyquist declared SATISFIED, bound ~ 1e-8 V = 0.012 x Delta/2, nothing saturated)."""
    rec, r7, _ = lab_record(R, iq)
    assert rec.input_certified and rec.input_status.nyquist_status == "SATISFIED" and rec.input_status.bound_over_half_lsb < 0.05
    est = RG.estimate_range(rec, lab_ramp(R), window=name, chain_gain=1.0)
    assert est.route == ("iq" if iq else "real") and est.input_certified and est.reasons_not_certified == ()
    assert est.analysis.n == N_LAB and est.warm_up_status.startswith("NONE")
    tau = 2.0 * R / C0
    f_true = -S_SAW * tau if iq else S_SAW * tau              # signed beat for the up ramp (typed here: f_b = -S tau); real: |f_b|
    t = rec.t_s[est.analysis.start:est.analysis.stop]
    A = stage5_amplitude(R, iq, t, f_true)
    eps_q = ADC16.step_v / 2.0 + rec.input_status.analog_error_bound_max_v
    d, h, bin_hz, lo, hi, ideal, pert = rigorous(est, rec, name, A, f_true, iq=iq, eps_q=eps_q)
    e_bins = (est.f_hat_hz - f_true) / bin_hz
    assert lo - d - 1e-9 <= e_bins <= hi - d + 1e-9, (lo - d, e_bins, hi - d)
    bound_m = (C0 / (2 * S_SAW)) * bin_hz * max(abs(lo - d), abs(hi - d))
    assert abs(est.range_m - R) <= bound_m + 1e-9
    assert bound_m <= 3.0 * est.interp_bias_bound_m + 0.05 * est.resolution_cell_m          # the interval is not vacuous (EMPIRICAL sanity: image + quantization small)
    if abs(d) <= 0.45 * h:
        assert abs(est.range_raw_m - R) <= est.raw_peak_bound_m + 1e-9
    # amplitude, Stage 5 amplitude (chain gain 1): corners of d_hat and of the reading perturbation
    sw = float(np.sum(swin(name, est.analysis.n)))
    kern = kern_fin(name, est.analysis.n)
    g = lambda x: float(kern(np.array([x]))[0]) / sw
    ds = np.linspace(lo, hi, 41)
    gmax, gmin = max(g(-x) for x in ds), min(g(-x) for x in ds)
    s = pert[1]
    lo_a, hi_a = ideal[1] * (1 - s) / gmax, ideal[1] * (1 + s) / gmin
    assert lo_a * (1 - 1e-9) <= est.amplitude_v <= hi_a * (1 + 1e-9)
    assert abs(est.amplitude_v - A) <= max(abs(lo_a - A), abs(hi_a - A)) + 1e-12 and est.amplitude_stage5_v == est.amplitude_v
    assert abs(est.amplitude_v - A) <= 0.05 * A                                        # EMPIRICAL sanity: within 5 % of the Stage 5 amplitude (rect straddle corrected)
    assert est.range_axis_m[int(np.argmin(np.abs(est.freq_hz - est.f_hat_hz)))] == pytest.approx(R, abs=est.resolution_cell_m)


@pytest.mark.parametrize("R", [10.0, 40.0])
def test_independent_signed_test_on_the_range_records(R):
    """THE INDEPENDENT SIGNED TEST (O3) on this task's own records: the signed frequency of the Stage 5 I/Q output over the analysis window, measured as the
    slope of the unwrapped phase (no FFT, no dsp_radar), is -S tau (negative for the up ramp, R > 0) to the DERIVED fit tolerance of the radar test
    (phase error <= (pi/2) e/|z| per sample, e = Stage 5 complex difference bound, times sum|dt|/sum dt^2 / 2 pi); the I/Q route of dsp_range reports a
    NEGATIVE f_hat in the interval of that value; the real route reports its magnitude; the negative controls (conjugate, flipped slope) fail."""
    rec, r7, _ = lab_record(R, True)
    recr, _, _ = lab_record(R, False)
    est = RG.estimate_range(rec, lab_ramp(R), window="hann")
    estr = RG.estimate_range(recr, lab_ramp(R), window="hann")
    t = rec.t_s[est.analysis.start:est.analysis.stop]
    r4, r = T5._mixiq(W_SAW, [TS(R, 0.0)], t, T5.IDEAL, ant=T5.ANT_FA)
    assert not np.any(r.in_transition) and not np.any(r4.uncertain)
    z = np.asarray(r.complex_difference_v)
    slope = phase_slope(t, z)
    dt = t - t.mean()
    e = float(np.max(np.asarray(r.complex_difference_error_bound_v)))
    tol = (math.pi / 2) * e / float(np.min(np.abs(z))) * float(np.sum(np.abs(dt)) / np.sum(dt * dt)) / (2 * math.pi)
    f_exact = -S_SAW * 2.0 * R / C0                        # f_b = -S tau, typed here
    assert abs(slope - f_exact) <= tol + 1e-9 and tol < 1e-3 and slope < 0
    A = stage5_amplitude(R, True, t, slope)
    eps_q = ADC16.step_v / 2.0 + rec.input_status.analog_error_bound_max_v
    for e_, rec_, sgn, iq_ in ((est, rec, -1.0, True), (estr, recr, +1.0, False)):       # the measured |slope| is the truth of both routes
        d, h, bin_hz, lo, hi, _, _ = rigorous(e_, rec_, "hann", A, sgn * abs(slope), iq=iq_, eps_q=eps_q)
        tolerance_hz = bin_hz * max(abs(lo - d), abs(hi - d))                              # DERIVED interval of the estimator error (see `rigorous`)
        assert abs(e_.f_hat_hz - sgn * abs(slope)) <= tolerance_hz + 1e-9 and tolerance_hz < 0.01 * bin_hz
    assert est.f_hat_hz < 0 < estr.f_hat_hz and not estr.sign_observable
    # negative controls: the opposite sign convention would put the line at +|f|: R < 0, refused
    assert abs(phase_slope(t, np.conj(z)) + slope) <= 1e-9 and phase_slope(t, np.conj(z)) > 0
    conj = DR.from_arrays(np.conj(rec.samples), rec.fs, rec.t0)
    with pytest.raises(RG.Stage8RangeRefusal) as ex:
        RG.estimate_range(conj, lab_ramp(R), window="hann")
    assert ex.value.parameter == "allow_nonphysical"
    wrong = RG.RampSpec(-S_SAW, T_START, TC_SAW, 2.0 * R / C0)
    with pytest.raises(RG.Stage8RangeRefusal) as ex:
        RG.estimate_range(rec, wrong, window="hann")
    assert ex.value.parameter == "allow_nonphysical"


def test_not_certified_flags_are_carried_never_promoted():
    """Nyquist VIOLATED (declared f_b,max over f_s/2), saturation and the Stage 6 bound over half an LSB each decertify the record and the range result
    carries every reason; the numbers are still computed (descriptions, no certified accuracy)."""
    R = 10.0
    viol, _, _ = lab_record(R, True, declared=15000.0)
    est = RG.estimate_range(viol, lab_ramp(R), window="hann")
    assert not est.input_certified and any("Nyquist" in s for s in est.reasons_not_certified) and abs(est.range_m - R) < 0.1
    assert est.accuracy_statement.startswith("Stage 8 produces NO certified accuracy bound")
    sat, r7, _ = lab_record(R, True, adc_cfg=adc.ADCConfig(16, 0.005))               # |x| ~ 7.4 mV > 5 mV: clips
    est = RG.estimate_range(sat, lab_ramp(R), window="hann")
    assert r7.channels[0].n_saturated > 0 and not est.input_certified and any("saturated" in s for s in est.reasons_not_certified)
    assert est.input_status.n_saturated > 0
    # the real route without any f_b,max: Nyquist NOT_EVALUATED decertifies as well
    nofb, _, _ = lab_record(R, False, declared=None)
    est = RG.estimate_range(nofb, lab_ramp(R), window="hann")
    assert not est.input_certified and est.input_status.nyquist_status == "NOT_EVALUATED"


# -------------------------------------------------------------------------------- LP chain: labelled qualitative case
LP5K = F.design("butterworth", 4, 5000.0)


def test_lp_chain_case_reports_the_stage6_bound_and_decertifies():
    """LABELLED QUALITATIVE CASE (not an exact oracle): a real 4th-order Butterworth LP (5 kHz, passband gain |H(f)| = 1/sqrt(1 + (f/fc)^8), closed form,
    equal to the if_filter response) with cfg6.output_tolerance_v OVERRIDDEN to 1000 V so that Stage 6 accepts its huge certified transient bound. The
    record is NOT certified (bound_over_half_lsb >> 1) and says so; the range and the Stage-5 amplitude (through the stated |H(f_b)|) are still
    close to the truth - EMPIRICAL margins: half a range cell, 2 % of the amplitude."""
    R = 10.0
    f_b = S_SAW * 2.0 * R / C0
    chain = CAS.IFChain(lpf=LP5K)
    for iq in (False, True):
        rec, r7, _ = lab_record(R, iq, chain=chain, n=300, t0=0.045, tol=1000.0,
                                aaf=S6.AAFSpec(fs_hz=FS_LAB, band_of_interest_hz=(0.0, 5000.0), range_of_interest_m=15.0) if not iq else None,
                                declared=2000.0)
        assert not rec.input_certified and rec.input_status.bound_over_half_lsb > 1e5
        assert any("bound_over_half_lsb" in s for s in rec.input_status.reasons_not_certified)
        hg = 1.0 / math.sqrt(1.0 + (f_b / 5000.0) ** 8)
        assert hg == pytest.approx(10 ** (float(F.response(LP5K, np.array([f_b])).mag_db[0]) / 20.0), rel=2e-3)
        est = RG.estimate_range(rec, RG.RampSpec(S_SAW, T_START, TC_SAW, 2 * R / C0), window="hann", chain_gain=hg)
        assert not est.input_certified and est.input_status.analog_error_bound_max_v == pytest.approx(r7.channels[0].analog_error_bound_max_v)
        assert est.input_status.bound_over_half_lsb == pytest.approx(r7.channels[0].bound_over_half_lsb)
        assert abs(est.range_m - R) <= 0.5 * est.resolution_cell_m
        A = stage5_amplitude(R, iq, rec.t_s[est.analysis.start:est.analysis.stop], -f_b if iq else f_b)
        assert est.amplitude_stage5_v == pytest.approx(A, rel=0.02)


def test_warm_up_samples_of_a_real_lp_chain_are_refused_until_excluded():
    """Genuine Stage 6 warm-up (chain at rest at t0): the scene of test_stage8_record (scaled, 500 Hz Butterworth, f_s = 2^17, 900 samples from 3 ms).
    The record that includes them is refused by the range estimator (named `warm_up`); the record with exclude_warm_up=True is accepted."""
    import test_stage8_record as TR
    r7 = S7.simulate(TR.CFG_LP, TR.FS_LP, TR.N_LP, TR.T0_LP, adc.ADCConfig(12, 64.0))
    inc = DR.from_stage7(r7)
    assert inc.input_status.n_warm_up and inc.input_status.n_warm_up > 0
    ramp = RG.RampSpec(TR.S_CH, 0.0, TR.TC, 2.0 * 1.0 / TR.C_S + TR.TAU_RX - TR.TAU_LO)
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.estimate_range(inc, ramp, window="hann")
    assert e.value.parameter == "warm_up"
    exc = DR.from_stage7(r7, exclude_warm_up=True)
    est = RG.estimate_range(exc, ramp, window="hann")
    assert est.warm_up_status == "NONE in the record (excluded explicitly by from_stage7)" and est.analysis.n == exc.N




# ====================================================== C4: scaled scene - Stage 5 transition samples and the Stage 5.3 delay offset
W_SC = wf.make_waveform(wf.example_scaled("sawtooth"))     # f0 1 kHz, B 4 kHz, Tc 10 ms, idle 2.25 ms (EXAMPLE, scaled propagation speed c = 1000 m/s)
C_SC, S_SC, TC_SC, TREP_SC = 1000.0, 4.0e5, 10e-3, 12.25e-3
TAU_RX, TAU_LO = 0.25e-3, 0.1e-3
FS_SC, N_SC, T0_SC, REP_SC = 8600.0, 95, 0.025, 2
ADC_SC = adc.ADCConfig(16, 8.0)


def sc_cfg5(R, iq, delays):
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(W_SC, M3.TXC, M3.ANT, 0.3, (TS(R, 0.0),), c=C_SC, delay_model="exact"), antenna=T5.ANT_SA,
                         chain=T51.EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, T51.MULT, iqm.IQConfig() if iq else None, delays, ml.LeakageConfig())


def sc_record(R, iq, delays):
    cfg6 = S6.Stage6Config(chain=CAS.IFChain(), stage5=sc_cfg5(R, iq, delays))
    r7 = S7.simulate(cfg6, FS_SC, N_SC, T0_SC, ADC_SC, masked_policy="flag", declared_fb_max_hz=1500.0)
    return DR.from_stage7(r7), r7


def test_settled_start_equals_the_first_sample_stage5_does_not_flag_as_transition():
    """With zero mixer delays the beat of a target at R = 1 m (tau = 2 ms, T_c = 10 ms) is stationary from t_start + tau. Stage 5 itself flags
    `in_transition` (t and t - tau on different segments) on the earlier samples: the first sample the module accepts is the first one Stage 5 does NOT flag,
    the sample before it IS flagged, and every sample at / after the module's stop (t >= T_c) is flagged as well."""
    R = 1.0
    rec, _ = sc_record(R, True, md.DelayConfig())
    ramp = RG.RampSpec(S_SC, REP_SC * TREP_SC, TC_SC, 2.0 * R / C_SC)
    est = RG.estimate_range(rec, ramp, window="hann", c_mps=C_SC)
    r4, r = T5._mixiq(W_SC, [TS(R, 0.0)], rec.t_s, T5.IDEAL, ant=T5.ANT_SA, c=C_SC)
    assert not np.any(r4.uncertain)
    flag = np.asarray(r.in_transition, dtype=bool)
    flag = flag if flag.ndim == 1 else flag[0]
    i0, i1 = est.analysis.start, est.analysis.stop
    assert 5 < i0 < 25 and np.all(flag[:i0]) and not np.any(flag[i0:i1])
    assert not flag[i0]                                                  # the first accepted sample is not a transition sample
    assert i1 < rec.N and not flag[i1 - 1] and np.all(flag[i1:])         # the first sample at / after t = T_c is flagged too (the next segment)
    assert est.analysis.n == i1 - i0 and est.analysis.t_first_s >= REP_SC * TREP_SC + 2.0 * R / C_SC - 1e-12
    # a window that includes the last transition sample is refused
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.estimate_range(rec, ramp, window="hann", index_range=(i0 - 1, i1))
    assert e.value.parameter == "index_range" and "transition" in str(e.value)


def test_delay_offset_of_the_stage5_mixer_delay_block_end_to_end():
    """tau_rx = 0.25 ms, tau_lo = 0.1 ms (Stage 5.3): the beat is f_b = -S (2R/c + 0.15 ms). Declared `delay_offset_s` = tau_rx - tau_lo gives R inside
    the rigorous interval; without it the range reads R + c delta/2 = 1.075 m. tau_max = 2R/c + delta = 2.15 ms (the settled start)."""
    R, delta = 1.0, TAU_RX - TAU_LO
    for iq in (True, False):
        rec, r7 = sc_record(R, iq, md.DelayConfig(TAU_RX, TAU_LO))
        ramp = RG.RampSpec(S_SC, REP_SC * TREP_SC, TC_SC, 2.0 * R / C_SC + delta)
        est = RG.estimate_range(rec, ramp, window="hann", delay_offset_s=delta, chain_gain=1.0, c_mps=C_SC)
        bare = RG.estimate_range(rec, ramp, window="hann", c_mps=C_SC)
        f_true = (-1.0 if iq else 1.0) * S_SC * (2.0 * R / C_SC + delta)
        t = rec.t_s[est.analysis.start:est.analysis.stop]
        sim = s5.simulate(sc_cfg5(R, iq, md.DelayConfig(TAU_RX, TAU_LO)), t)
        z = np.asarray(sim.complex_difference_v) if iq else None
        if iq:
            A = float(np.mean(np.abs(z)))
        else:
            x = np.asarray(sim.difference_v)
            M = np.stack([np.cos(2 * np.pi * f_true * t), np.sin(2 * np.pi * f_true * t)], axis=1)
            A = float(np.hypot(*np.linalg.lstsq(M, x, rcond=None)[0]))
        eps_q = ADC_SC.step_v / 2.0 + rec.input_status.analog_error_bound_max_v
        d, h, bin_hz, lo, hi, _, _ = rigorous(est, rec, "hann", A, f_true, iq=iq, eps_q=eps_q)
        assert abs(est.range_m - R) <= (C_SC / (2 * S_SC)) * bin_hz * max(abs(lo - d), abs(hi - d)) + 1e-9
        assert bare.range_m - est.range_m == pytest.approx(C_SC * delta / 2.0, abs=1e-12)
        assert bare.range_m == pytest.approx(R + 0.075, abs=0.01)
        # the scaled scene states its propagation speed c = 1000 m/s through `c_mps`
        assert est.analysis.n == 67 and est.analysis.start == 15 and est.input_certified


# ================================================================== E: 8.9 range-Doppler coupling, triangle pairing (Stage 5 -> ADC -> Stage 8)
import test_stage8_radar as TRD            # the exact rational oracle `_oracle_beat` and `_frac_mean` of the radar-convention tests (read only)

TRI = M3.TRI                                # 2.1475 GHz, 505 MHz, 20 ms per ramp (EXAMPLE lab-like values)
S_TRI = TRI.cfg.B / TRI.cfg.Tc
FS_TRI, N_TRI, REP_TRI = 40000.0, 1600, 2
T0_TRI = REP_TRI * TRI.T_rep + 0.37 / FS_TRI             # both windows start 0.37 samples after their ramp start: same relative position
T_TRI = T0_TRI + np.arange(N_TRI) / FS_TRI
LAM_C = dr.wavelength(TRI.cfg.f0 + TRI.cfg.B / 2.0)      # NOMINAL centre-carrier wavelength
ADC_TRI = adc.ADCConfig(16, 0.01)                        # Delta = 0.02 V / 65536 = 0.31 uV; |z| ~ 0.47 mV


def tri_record(specs, *, iq=True, adc_cfg=ADC_TRI):
    """Stage 5 output of a (moving) target scene at the record instants, quantized by the Stage 7.1 ADC: (record, z or x, Stage 5 result)."""
    if iq:
        r4, r = T5._mixiq(TRI, specs, T_TRI, T5.IDEAL, ant=T5.ANT_FA)
        z = np.asarray(r.complex_difference_v)
        assert not np.any(np.isnan(z)) and not np.any(r.in_transition) and not np.any(r4.uncertain)
        oi, oq = adc.quantize(z.real, adc_cfg, t_s=T_TRI), adc.quantize(z.imag, adc_cfg, t_s=T_TRI)
        return DR.from_adc_output((oi, oq), FS_TRI, T0_TRI), z, r
    r4, r = T51._mix(TRI, specs, T_TRI, ant=T5.ANT_FA)
    x = np.asarray(r.difference_v)
    assert not np.any(np.isnan(x))
    return DR.from_adc_output(adc.quantize(x, adc_cfg, t_s=T_TRI), FS_TRI, T0_TRI), x, r


def tri_spec(r_max):
    return RG.triangle_from_chirp(TRI, REP_TRI, tau_max_s=2.0 * r_max / C0)


def oracle_beats(R, v, res):
    """Exact rational beats (O3) at the centres of the two analysis windows and the time-centres."""
    out = []
    for ramp, down in ((res.up, False), (res.down, True)):
        a = ramp.analysis
        tm = TRD._frac_mean(T_TRI[a.start:a.stop])
        out.append(float(TRD._oracle_beat(TRI, REP_TRI, tm, R, v, down)[0]))
    return tuple(out)


def interval_ramp(ramp, name, f_hz, z_win, f_true, *, iq, eps_q, extra_abs, drift_hz):
    """Rigorous interval (bins) of h p - d for one ramp window of the triangle record (see `rigorous`): amplitude A = mean |z|; `extra_abs` = amplitude
    modulation (<= (max - min)/2 of |z|) added to the error budget (X changes by at most extra_abs * sum w); drift allowance = 0.25 (drift/bin)^2 bins
    (EMPIRICAL: second-order broadening of the line by the in-window beat drift 2 S v T/c, ~ 0.01 bins at 10 Hz)."""
    n = ramp.analysis.n
    fs = FS_TRI
    bin_hz = fs / n
    h = n / (n if ramp.freq_hz.size in (n, n + 1) else ramp.freq_hz.size)
    n_fft = int(round(n / h))
    A = float(np.mean(np.abs(z_win))) if iq else float(np.hypot(*np.linalg.lstsq(np.stack(
        [np.cos(2 * np.pi * f_true * T_TRI[ramp.analysis.start:ramp.analysis.stop]), np.sin(2 * np.pi * f_true * T_TRI[ramp.analysis.start:ramp.analysis.stop])], 1),
        z_win, rcond=None)[0]))
    kern = kern_fin(name, n)
    sw = float(np.sum(swin(name, n)))
    f_grid = ramp.peaks[0].raw_freq_hz
    d = (f_true - f_grid) / bin_hz
    xs = np.array([-h - d, -d, h - d])
    ideal = A * kern(xs) / sw
    err = (math.sqrt(2.0) if iq else 2.0) * eps_q + extra_abs
    rho = np.zeros(3) if iq else kern((f_grid + np.array([-h, 0.0, h]) * bin_hz + f_true) / bin_hz) / kern(xs)
    e = err / ideal
    assert np.all(rho + e < 0.5)
    lo, hi = p_interval(ideal, -np.log(1.0 - rho - e), h)
    allow = 0.25 * (drift_hz / bin_hz) ** 2
    return (lo - d - allow) * bin_hz, (hi - d + allow) * bin_hz            # Hz


@pytest.mark.parametrize("name", ["hann", "blackman"])
@pytest.mark.parametrize("R", [40.0, 17.3])
@pytest.mark.parametrize("v", [+3.0, -3.0, +0.5, 0.0])
def test_triangle_signed_against_the_stage5_beat_of_a_moving_target(v, R, name):
    """Stage 5 I/Q beat of a moving target (R_ref at t = 0, R(t) = R_ref + v t), quantized at 16 bit, one triangle repetition. Oracles: (O3) the signed beat of
    each ramp measured as the unwrapped-phase slope and the exact rational Stage 3.3 beat at the window centre (they must agree: this is the independent
    signed test on THIS record: f_up < 0 < f_down, the Doppler sign follows the sign of -v); then the module's f_up, f_down inside the rigorous
    interval of the interpolation (plus the labelled drift allowance); (R, f_D, v) from the dsp_radar algebra; the Doppler of the plain algebra carries
    the DERIVED migration factor (1 - lambda S dt/(2c)), removed in the labelled `migration_*` fields."""
    rec, z, r = tri_record([TS(R, v)])
    res = RG.estimate_triangle(rec, tri_spec(R + 1.0), window=name)
    assert res.route == "iq" and res.form == "signed" and res.pairing_status == "UNIQUE_SINGLE_TARGET" and not res.input_certified
    assert res.up.analysis.n == res.down.analysis.n == 800 and res.up.analysis.start == 0 and res.down.analysis.start == 800
    fo = oracle_beats(R, v, res)
    eps_q = ADC_TRI.step_v / 2.0 + float(np.max(np.asarray(r.complex_difference_error_bound_v)))
    drift = 2.0 * S_TRI * abs(v) * 0.02 / C0
    tol = []
    for tag, ramp, f_est, f_o in (("up", res.up, res.up_hz[0], fo[0]), ("down", res.down, res.down_hz[0], fo[1])):
        a = ramp.analysis
        zw = z[a.start:a.stop]
        # independent signed test: measured slope == exact rational beat (Stage 5 follows the exact model), sign from the ramp
        sl = phase_slope(T_TRI[a.start:a.stop], zw)
        dtt = T_TRI[a.start:a.stop] - T_TRI[a.start:a.stop].mean()
        e5 = float(np.max(np.asarray(r.complex_difference_error_bound_v)))
        tol5 = (math.pi / 2) * e5 / float(np.min(np.abs(zw))) * float(np.sum(np.abs(dtt)) / np.sum(dtt * dtt)) / (2 * math.pi)
        assert abs(sl - f_o) <= tol5 + 1e-9 and tol5 < 1e-3
        assert (f_o < 0) == (tag == "up") and np.sign(f_est) == np.sign(f_o)
        am = np.abs(zw)
        lo, hi = interval_ramp(ramp, name, f_est, zw, f_o, iq=True, eps_q=eps_q, extra_abs=0.5 * float(np.max(am) - np.min(am)), drift_hz=drift)
        err = f_est - f_o
        assert lo - 1e-9 <= err <= hi + 1e-9, (tag, lo, err, hi)
        tol.append(max(abs(lo), abs(hi)))
    e = res.estimate
    # algebra: typed independently
    assert e.range_m == pytest.approx(C0 * (res.down_hz[0] - res.up_hz[0]) / (4 * S_TRI), rel=1e-12)
    assert e.doppler_hz == pytest.approx(0.5 * (res.up_hz[0] + res.down_hz[0]), rel=1e-12, abs=1e-12)
    assert e.velocity_mps == pytest.approx(-LAM_C * e.doppler_hz / 2.0, rel=1e-12, abs=1e-12) and e.hypothesis == "signed"
    # against the algebra of the ORACLE beats: errors propagate linearly (R: c/(4S) per Hz of each beat; f_D: 1/2)
    R_o, fD_o = C0 * (fo[1] - fo[0]) / (4 * S_TRI), 0.5 * (fo[0] + fo[1])
    assert abs(e.range_m - R_o) <= C0 * (tol[0] + tol[1]) / (4 * S_TRI) + 1e-12 and abs(e.doppler_hz - fD_o) <= 0.5 * (tol[0] + tol[1]) + 1e-12
    # kinematic truth: R refers to the mean of the window centres; the rational oracle differs from it by derived first-order terms (<= 1e-4 m here)
    R_t = R + v * res.range_time_s
    assert abs(R_o - R_t) <= 1e-4 and abs(e.range_m - R_t) <= C0 * (tol[0] + tol[1]) / (4 * S_TRI) + 1e-4
    # Doppler: plain algebra vs the first-order centre-carrier truth: |f_D - f_D,c| <= |v| B / c (migration term, DERIVED in the module docstring) + method
    fD_c = dr.doppler_from_velocity(v, LAM_C)
    assert abs(e.doppler_hz - fD_c) <= abs(v) * TRI.cfg.B / C0 * 1.0001 + 0.5 * (tol[0] + tol[1]) + 1e-9
    assert np.sign(e.doppler_hz) == -np.sign(v) or v == 0.0 or abs(e.doppler_hz) < 0.5 * (tol[0] + tol[1])
    # migration: factor and corrected velocity
    fac = 1.0 - LAM_C * S_TRI * res.centre_separation_s / (2.0 * C0)
    assert res.migration_factor == pytest.approx(fac, rel=1e-12) and res.centre_separation_s == pytest.approx(0.02, abs=1e-12)
    assert res.migration_status.startswith("EVALUATED") and fac == pytest.approx(1 - 505e6 / (2 * (2.1475e9 + 252.5e6)), abs=1e-6)
    assert res.doppler_migration_corrected_hz == pytest.approx(e.doppler_hz / fac, rel=1e-12, abs=1e-12)
    # carrier asymmetry of the two windows (they sit 0.37 samples after the ramp starts: x_c below T_c/2): DERIVED relative error of f_c, then velocity
    xc = (0.37 + 399.5) / FS_TRI
    asym = 2.0 * S_TRI * abs(0.5 * TRI.cfg.Tc - xc) / (2.0 * (TRI.cfg.f0 + TRI.cfg.B / 2.0))
    assert abs(res.velocity_migration_corrected_mps - v) <= abs(v) * (asym + 1e-6) + LAM_C / 2.0 * 0.5 * (tol[0] + tol[1]) / fac + 1e-9
    assert res.range_time_s == pytest.approx(T0_TRI + 0.5 * (399.5 + 1199.5) / FS_TRI, abs=1e-9)
    # sawtooth-style apparent ranges of the two ramps bracket the truth: coupling bias of opposite sign on the two ramps (receding looks farther on the UP ramp)
    bu, bd = res.apparent_range_up_m[0] - R_t, res.apparent_range_down_m[0] - R_t
    if abs(v) > 0.4:
        assert np.sign(bu) == np.sign(v) and np.sign(bd) == -np.sign(v)
    assert 0.5 * (res.apparent_range_up_m[0] + res.apparent_range_down_m[0]) == pytest.approx(e.range_m, abs=1e-9)


def test_triangle_refusals_and_resolution():
    rec, z, r = tri_record([TS(40.0, 3.0)])
    spec = tri_spec(41.0)
    cases = [
        (lambda: RG.estimate_triangle("x", spec), "record"),
        (lambda: RG.estimate_triangle(rec, "spec"), "spec"),
        (lambda: RG.estimate_triangle(rec, spec, n_targets=0), "n_targets"),
        (lambda: RG.estimate_triangle(rec, spec, n_targets=9), "n_targets"),
        (lambda: RG.estimate_triangle(rec, spec, window="kaiser"), "window"),
        (lambda: RG.estimate_triangle(rec, spec, n_fft=10), "n_fft"),
        (lambda: RG.estimate_triangle(rec, spec, interpolation="cubic"), "interpolation"),
        (lambda: RG.estimate_triangle(rec, spec, delay_offset_s=math.inf), "delay_offset_s"),
        (lambda: RG.estimate_triangle(rec, spec, r_max_m=-1.0), "r_max_m"),
        (lambda: RG.estimate_triangle(rec, spec, v_max_mps=0.0), "v_max_mps"),
        (lambda: RG.estimate_triangle(rec, spec, c_mps=0.0), "c_mps"),
        (lambda: RG.estimate_triangle(rec, spec, allow_nonphysical=1), "allow_nonphysical"),
        (lambda: RG.estimate_triangle(rec, RG.TriangleSpec(S_TRI, T0_TRI + 0.05, 0.02, 1e-6, 0.1)), "ramp"),     # the record does not cover those ramps
        (lambda: RG.ramp_from_chirp(M3.SAW, 1, tau_max_s=1e-6, down=True), "down"),
        (lambda: RG.ramp_from_chirp("chirp", 1, tau_max_s=1e-6), "chirp"),
        (lambda: RG.triangle_from_chirp(M3.SAW, 1, tau_max_s=1e-6), "chirp"),
    ]
    for call, param in cases:
        with pytest.raises(RG.Stage8RangeRefusal) as e:
            call()
        assert e.value.parameter == param, (param, str(e.value))
    # warm-up
    flagged = dataclasses.replace(rec, input_status=dataclasses.replace(rec.input_status, n_warm_up=2))
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.estimate_triangle(flagged, spec)
    assert e.value.parameter == "warm_up"
    # resolution: recomputed from the common window of the two ramps, exact; zero padding does not change it
    a = RG.estimate_triangle(rec, spec, window="hann")
    b = RG.estimate_triangle(rec, spec, window="hann", n_fft=4 * 800)
    assert a.range_resolution_m == pytest.approx(C0 / (2 * S_TRI * 0.02), rel=1e-14) == b.range_resolution_m
    assert b.up.grid_spacing_hz == a.up.grid_spacing_hz / 4 and b.range_method_bound_m < a.range_method_bound_m


def test_wrong_slope_sign_or_conjugated_record_is_refused_not_clipped():
    rec, z, r = tri_record([TS(40.0, 0.5)])
    conj = DR.from_arrays(np.conj(rec.samples), rec.fs, rec.t0)
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.estimate_triangle(conj, tri_spec(41.0))
    assert e.value.parameter == "allow_nonphysical" and "never clipped" in str(e.value)
    res = RG.estimate_triangle(conj, tri_spec(41.0), allow_nonphysical=True)
    assert res.estimate.range_m < 0 and any("NONPHYSICAL" in f for f in res.flags) and res.estimate.range_m == pytest.approx(-40.0, abs=0.5)


def test_real_route_triangle_lists_every_sign_hypothesis():
    """Real channel: only |f| per ramp. H1 (2SR/c > |f_D|) is the regime of the scene and equals the signed I/Q estimate; the module lists EVERY hypothesis
    of dsp_radar and states that H1 cannot be verified from two magnitudes."""
    R, v = 40.0, 3.0
    recr, x, rr = tri_record([TS(R, v)], iq=False)
    reci, z, ri = tri_record([TS(R, v)])
    res = RG.estimate_triangle(recr, tri_spec(R + 1.0), window="hann")
    ref = RG.estimate_triangle(reci, tri_spec(R + 1.0), window="hann")
    assert res.route == "real" and res.form == "magnitude" and res.pairing_status == "SIGN_HYPOTHESES" and any("NOT observable" in f for f in res.flags)
    names = [c.hypothesis for c in res.candidates]
    assert "H1" in names and set(names) <= {"H1", "H2", "H3"} and len(names) == len(set(names))
    p, q = abs(res.up_hz[0]), abs(res.down_hz[0])
    h1 = [c for c in res.candidates if c.hypothesis == "H1"][0]
    assert h1.range_m == pytest.approx(C0 * (p + q) / (4 * S_TRI), rel=1e-12) and h1.doppler_hz == pytest.approx(0.5 * (q - p), rel=1e-12, abs=1e-12)
    assert dr.triangle_magnitude_validity(R, dr.doppler_from_velocity(v, LAM_C), S_TRI)
    # the real record, through the image and the same quantization, agrees with the I/Q estimate within the sum of the two methods' bounds (EMPIRICAL factor 3)
    assert abs(h1.range_m - ref.estimate.range_m) <= 3 * res.range_method_bound_m and abs(h1.doppler_hz - ref.estimate.doppler_hz) <= 3 * res.doppler_method_bound_hz
    assert np.sign(h1.doppler_hz) == -np.sign(v) and np.sign(h1.velocity_mps) == np.sign(v)
    assert res.assignments.unique is False                    # no declared rule: never unique
    # each hypothesis satisfies its defining algebra (dsp_radar docstring), typed here
    for c in res.candidates:
        a = 0.5 * (p + q) if c.hypothesis == "H1" else 0.5 * (q - p) if c.hypothesis == "H2" else 0.5 * (p - q)
        assert c.range_m == pytest.approx(C0 * a / (2 * S_TRI), rel=1e-12, abs=1e-9)


# ------------------------------------------------------------------------------------------------- two targets: ghosts
def test_two_targets_every_pairing_is_returned_and_ambiguous():
    """K = 2 declared. Two Stage 5 targets A (R = 30 m, v = +2) and B (R = 55 m, v = -3): per ramp two peaks (the nearer, stronger one first), 4 candidate
    pairings, 2 consistent assignments, pairing_status = AMBIGUOUS: the true pairing (0,0),(1,1) and the GHOST pairing (0,1),(1,0) whose range is near the
    mean of the two (derived: (f_dn_j - f_up_i) c/(4S) with f_up = -2SR/c + f_D). Candidates equal the algebra of the ORACLE beats to the interval."""
    RA, vA, RB, vB = 30.0, 2.0, 55.0, -3.0
    rec, z, r = tri_record([TS(RA, vA), TS(RB, vB)])
    res = RG.estimate_triangle(rec, tri_spec(RB + 1.0), window="hann", n_targets=2)
    assert res.pairing_status == "AMBIGUOUS" and len(res.candidates) == 4 and res.assignments.n_assignments == 2 and res.assignments.unique is False
    assert res.estimate is None and res.n_targets == 2 and any("ambiguous" in f for f in res.flags) and res.declared_rule is None
    assert all(len(p) == 2 for p in (res.up.peaks, res.down.peaks))
    assert res.up.peaks[0].level_db == 0.0 and res.up.peaks[1].level_db < -5.0 and not res.up.peaks[1].could_be_sidelobe
    # oracle beats of A and B on each ramp (exact rational, window-centre times of the module's windows)
    fo = {}
    for tag, ramp, down in (("up", res.up, False), ("dn", res.down, True)):
        a = ramp.analysis
        tm = TRD._frac_mean(T_TRI[a.start:a.stop])
        fo[tag] = [float(TRD._oracle_beat(TRI, REP_TRI, tm, R_, v_, down)[0]) for R_, v_ in ((RA, vA), (RB, vB))]
    # peak i is the same target on both ramps (amplitude order) - check by frequency proximity to the oracle
    assert abs(res.up_hz[0] - fo["up"][0]) < 5.0 and abs(res.up_hz[1] - fo["up"][1]) < 5.0 and abs(res.down_hz[0] - fo["dn"][0]) < 5.0 and abs(res.down_hz[1] - fo["dn"][1]) < 5.0
    tol = 3.0                                                  # Hz: interpolation of a two-line spectrum, EMPIRICAL (0.06 bin); the single-target tests use rigorous intervals
    by = {(c.i_up, c.j_down): c for c in res.candidates}
    for (i, j), c in by.items():
        R_o = C0 * (fo["dn"][j] - fo["up"][i]) / (4 * S_TRI)
        fD_o = 0.5 * (fo["up"][i] + fo["dn"][j])
        assert abs(c.range_m - R_o) <= C0 * 2 * tol / (4 * S_TRI) and abs(c.doppler_hz - fD_o) <= tol
        assert c.hypothesis == "signed" and c.physical and c.declared_ok
    # true pairs near the true ranges (migration bias in v: the Doppler uses dt = T_c); ghosts near the mean of the two ranges, with a mixed Doppler
    assert abs(by[(0, 0)].range_m - (RA + vA * res.range_time_s)) < 0.1 and abs(by[(1, 1)].range_m - (RB + vB * res.range_time_s)) < 0.1
    mean_R = 0.5 * (RA + RB)
    for k in ((0, 1), (1, 0)):
        assert abs(by[k].range_m - mean_R) < 3.0                 # ghost range ~ (R_A + R_B)/2 + O(Doppler): 3 m EMPIRICAL envelope of c f_D/(4S)
        assert not (abs(by[k].range_m - RA) < 1.0 or abs(by[k].range_m - RB) < 1.0)          # a ghost is NOT at either true range
    truth = {c.index for c in (by[(0, 0)], by[(1, 1)])}
    assert truth in [set(a) for a in res.assignments.assignments] and len(res.assignment_candidates()) == 2
    assert np.sign(by[(0, 0)].velocity_mps) == +1 and np.sign(by[(1, 1)].velocity_mps) == -1          # signed velocities of the true pairs: A recedes, B approaches
    assert "AMBIGUOUS" in res.summary()


def test_a_declared_rule_can_make_a_wrong_pairing_unique():
    """With r_max = 45 m declared, target B (55 m) is excluded and only the GHOST assignment (both ghosts ~ 42 m) survives; the candidate (B, B) at 54.7 m stays listed with declared_ok = False: the status says
    UNIQUE_BY_DECLARED_RULE and names the rule, i.e. uniqueness is a property of the DECLARED rule, not of the data. (A wrong rule gives a unique wrong answer.)"""
    rec, z, r = tri_record([TS(30.0, 2.0), TS(55.0, -3.0)])
    res = RG.estimate_triangle(rec, tri_spec(56.0), window="hann", n_targets=2, r_max_m=45.0)
    assert res.pairing_status == "UNIQUE_BY_DECLARED_RULE" and res.declared_rule == "r_max = 45.0 m, v_max = None m/s (declared by the caller)"
    assert res.assignments.n_assignments == 1 and {(c.i_up, c.j_down) for c in res.assignment_candidates()[0]} == {(0, 1), (1, 0)}
    assert len(res.candidates) == 4 and [(c.i_up, c.j_down) for c in res.candidates if not c.declared_ok] == [(1, 1)]    # the excluded one stays LISTED, flagged
    # a velocity rule: the ghosts carry Doppler (f_up,i + f_dn,j)/2 ~ +-2 kHz, i.e. |v| ~ 129 m/s: a DECLARED |v| <= 100 m/s removes them and leaves the TRUE
    # assignment; |v| <= 200 m/s removes nothing: AMBIGUOUS again (the rule, not the data, decides)
    res2 = RG.estimate_triangle(rec, tri_spec(56.0), window="hann", n_targets=2, v_max_mps=100.0)
    assert res2.pairing_status == "UNIQUE_BY_DECLARED_RULE" and {(c.i_up, c.j_down) for c in res2.assignment_candidates()[0]} == {(0, 0), (1, 1)}
    assert all(abs(c.velocity_mps) > 120.0 for c in res2.candidates if (c.i_up, c.j_down) in ((0, 1), (1, 0)))
    res3 = RG.estimate_triangle(rec, tri_spec(56.0), window="hann", n_targets=2, v_max_mps=200.0)
    assert res3.pairing_status == "AMBIGUOUS" and res3.assignments.n_assignments == 2


def synth_triangle(up_tones, dn_tones, *, fs=100e3, tc=10e-3, n=2000, s=5.0e10, lam=0.1396):
    """Noise-free I/Q record of ONE triangle repetition made of complex tones (frequency, amplitude) per ramp."""
    t = np.arange(n) / fs
    z = np.zeros(n, dtype=complex)
    for lo, hi, tones in ((0, n // 2, up_tones), (n // 2, n, dn_tones)):
        for f, a in tones:
            z[lo:hi] += a * np.exp(2j * np.pi * f * t[lo:hi] + 0.4j)
    return DR.from_arrays(z, fs, 0.0), RG.TriangleSpec(s, 0.0, tc, 1e-4, lam)


def test_nonphysical_ghost_removed_only_by_a_declared_rule():
    """Synthetic: A = (f_up -100 Hz... ) tones chosen so that one ghost pairing has f_down < f_up (R < 0): the R >= 0 test removes that
    assignment in the enumeration, but only a DECLARED rule may call the survivor unique."""
    sa, sb = 5.0e10, 5.0e10
    # A: 2SR/c = 3000 Hz, f_D = 0 ; B: 2SR/c = 500 Hz, f_D = +4000 Hz (approaching fast) -> f_up_B = +3500, f_dn_B = +4500
    up = [(-3000.0, 1.0), (3500.0, 0.6)]
    dn = [(3000.0, 1.0), (4500.0, 0.6)]
    rec, spec = synth_triangle(up, dn)
    res = RG.estimate_triangle(rec, spec, window="hann", n_targets=2)
    # without a declared rule the status is never "unique": the physical test R >= 0 alone leaves ONE assignment (dsp_radar convention) and says so
    assert res.pairing_status == "AMBIGUOUS" and res.assignments.n_assignments == 1 and any("no rule was declared" in f for f in res.flags)
    by = {(c.i_up, c.j_down): c for c in res.candidates}
    assert by[(0, 0)].range_m == pytest.approx(C0 * 6000.0 / (4 * sa), abs=0.05) and by[(1, 1)].range_m == pytest.approx(C0 * 1000.0 / (4 * sa), abs=0.05)
    assert by[(1, 0)].range_m < 0 and not by[(1, 0)].physical and by[(0, 1)].physical        # f_dn_A = 3000 < f_up_B = 3500: negative range
    assert by[(1, 1)].velocity_mps == pytest.approx(-0.1396 * 4000.0 / 2, abs=0.1396 / 2 * res.doppler_method_bound_hz)     # approaching fast: v < 0
    ruled = RG.estimate_triangle(rec, spec, window="hann", n_targets=2, r_max_m=1000.0)
    assert ruled.pairing_status == "UNIQUE_BY_DECLARED_RULE" and {(c.i_up, c.j_down) for c in ruled.assignment_candidates()[0]} == {(0, 0), (1, 1)}


def test_peak_counts_and_sidelobe_flag():
    """K = 2 declared but one tone only: refused (named n_targets), never a made-up second target. A second tone 40 dB down (under the Hann peak side-lobe
    level, -31.5 dB) is found as a local maximum and FLAGGED could_be_sidelobe; one 20 dB down is not."""
    rec, spec = synth_triangle([(-3000.0, 1.0)], [(-3000.0, 1.0)])
    with pytest.raises(RG.Stage8RangeRefusal) as e:                                 # a band of two grid points (101 Hz apart) holds ONE local maximum
        RG.estimate_triangle(rec, spec, window="hann", n_targets=2, search_band_hz=(-3100.0, -2900.0))
    assert e.value.parameter == "n_targets" and "unresolved targets" in str(e.value)
    # a noise-free one-tone record on an unpadded grid has NO second local maximum (the side-lobe samples |sin(pi d)| g(k) fall monotonically): refused
    one, spec1 = synth_triangle([(-3000.0, 1.0)], [(3000.0, 1.0)])
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.estimate_triangle(one, spec1, window="hann", n_targets=2)
    assert e.value.parameter == "n_targets"
    # with a little white noise (1e-4, -80 dB) the second 'peak' is a noise-floor maximum: found, but FLAGGED (never taken for a target)
    rng = np.random.default_rng(8)
    noisy = DR.from_arrays(one.samples + 1e-4 * (rng.standard_normal(2000) + 1j * rng.standard_normal(2000)), one.fs, 0.0)
    res1 = RG.estimate_triangle(noisy, spec1, window="hann", n_targets=2)
    assert res1.up.peaks[1].could_be_sidelobe and res1.down.peaks[1].could_be_sidelobe and any("side lobe" in f for f in res1.flags)
    weak, spec = synth_triangle([(-3000.0, 1.0), (-9000.0, 0.01)], [(3000.0, 1.0), (9000.0, 0.01)])
    res = RG.estimate_triangle(weak, spec, window="hann", n_targets=2)
    assert res.up.peaks[1].could_be_sidelobe and any("side lobe" in f for f in res.flags)
    mid, spec = synth_triangle([(-3000.0, 1.0), (-9000.0, 0.1)], [(3000.0, 1.0), (9000.0, 0.1)])
    assert not RG.estimate_triangle(mid, spec, window="hann", n_targets=2).up.peaks[1].could_be_sidelobe
    # the weak line is a real local maximum: its frequency is found to within the Hann bias bound
    assert res.up_hz[1] == pytest.approx(-9000.0, abs=res.up.interp_bias_bound_hz + 1.0)


# ---------------------------------------------------------------------------------------------- sawtooth coupling bias
@pytest.mark.parametrize("v", [+3.0, -3.0])
def test_sawtooth_range_doppler_coupling_bias_against_its_closed_form(v):
    """Stage 5 I/Q beat of a MOVING target on a SAWTOOTH ramp analysed with the stationary range formula: R_apparent = R - c f_D/(2S) (receding, v > 0:
    f_D < 0: reads FARTHER). (1) the module's range is inside the rigorous interval of the stationary formula applied to the exact rational beat;
    (2) that apparent range minus the true range R(t_c) equals the closed form -c f_D/(2S) (dsp_radar) with the EXACT Doppler -2 v f_tx/(c+v) of the
    window centre, to the derived first-order remainder (2 S R (3cv + v^2)/(c (c+v)^2) + 2 f v^2/(c(c+v)) in Hz, from the radar-convention test);
    (3) it is about one range cell, so it cannot be ignored."""
    R = 40.0
    saw = M3.SAW
    n_rep = 2
    t0 = n_rep * saw.T_rep + 0.37 / FS_TRI
    t = t0 + np.arange(800) / FS_TRI
    r4, r = T5._mixiq(saw, [TS(R, v)], t, T5.IDEAL, ant=T5.ANT_FA)
    z = np.asarray(r.complex_difference_v)
    a5 = ADC_TRI
    rec = DR.from_adc_output((adc.quantize(z.real, a5, t_s=t), adc.quantize(z.imag, a5, t_s=t)), FS_TRI, t0)
    est = RG.estimate_range(rec, RG.RampSpec(S_TRI, n_rep * saw.T_rep, saw.cfg.Tc, 2 * (R + 1) / C0), window="hann")
    tm = TRD._frac_mean(t)
    f_b, R_t, f_t, s_sig, tau, f_old = TRD._oracle_beat(saw, n_rep, tm, R, v, False)
    assert float(s_sig) == S_TRI
    R_app_exact = -C0 * float(f_b) / (2.0 * S_TRI)                       # the stationary formula applied to the EXACT beat
    eps_q = a5.step_v / 2.0 + float(np.max(np.asarray(r.complex_difference_error_bound_v)))
    am = np.abs(z)
    lo, hi = interval_ramp(RG.RampAnalysis(S_TRI, est.analysis, est.freq_hz, est.spectrum_v, (est.peak,), "hann", est.bin_spacing_hz, est.grid_spacing_hz, 0, 0, 0),
                           "hann", est.f_hat_hz, z, float(f_b), iq=True, eps_q=eps_q, extra_abs=0.5 * float(np.max(am) - np.min(am)),
                           drift_hz=2 * S_TRI * abs(v) * 0.02 / C0)
    assert lo - 1e-9 <= (est.f_hat_hz - float(f_b)) <= hi + 1e-9
    assert abs(est.range_m - R_app_exact) <= C0 * max(abs(lo), abs(hi)) / (2 * S_TRI) + 1e-9
    fD_exact = float(-(2 * dr_frac(v) / (dr_frac(C0) + dr_frac(v))) * f_old)
    bias = est.coupling_bias_m(fD_exact)
    assert bias == pytest.approx(float(dr.range_doppler_coupling_bias(fD_exact, S_TRI)), rel=1e-14)
    first = dr.beat_frequency(float(R_t), v, S_TRI, dr.wavelength(float(f_t)))
    remainder_hz = abs(float(f_b) - first) + 64 * EPS * abs(first)
    assert (R_app_exact - float(R_t)) == pytest.approx(bias, abs=C0 * remainder_hz / (2 * S_TRI) + 1e-9)
    assert np.sign(bias) == np.sign(v) and abs(bias) > 0.5 * est.resolution_cell_m          # receding reads farther; about a range cell
    assert est.range_m - float(R_t) == pytest.approx(bias, abs=C0 * max(abs(lo), abs(hi)) / (2 * S_TRI) + C0 * remainder_hz / (2 * S_TRI) + 1e-9)
    # no correction is applied silently: the estimate carries the stationary assumption
    assert "R - c f_D / (2 S)" in est.stationary_assumption


def dr_frac(x):
    from fractions import Fraction
    return Fraction(float(x))


# ================================================================================================== CRB (MODEL) cross-checks
def test_crb_value_equals_dsp_tone_and_the_closed_form():
    """MODEL value: c/(2 S) sqrt(CRB_f) with CRB_f the EXACT complex-tone bound 6 sigma_c^2 / ((2 pi)^2 A^2 T^2 N (N^2 - 1)) (typed here, equal to
    dsp_tone.crb_frequency_complex and to the exact Fisher-matrix inverse dsp_tone.crb_frequency_exact('complex')); real: 4 x that (closed form), whose
    deviation from the exact real Fisher inverse is <= 5/N (EMPIRICAL statement of the dsp_tone docstring, interior of the band)."""
    n, var = 900, 1.0e-4
    f_b = -2.0 * S_SYN * 30.41 / C0
    est = RG.estimate_range(syn_record(f_b, iq=True), RAMP_UP, window="hann", noise_variance_v2=var)
    A = est.amplitude_v
    typed = 6.0 * var / ((2 * np.pi) ** 2 * A ** 2 * (1 / FS_SYN) ** 2 * n * (n * n - 1.0))
    assert est.crb_status == "EVALUATED" and est.range_crb_std_m == pytest.approx(C0 / (2 * S_SYN) * math.sqrt(typed), rel=1e-12)
    assert DT.crb_frequency_complex(A, var, FS_SYN, n) == pytest.approx(typed, rel=1e-12)
    assert DT.crb_frequency_exact("complex", A, var, FS_SYN, n, f_b) == pytest.approx(typed, rel=1e-8)
    assert "MODEL" in est.crb_note and "A, phi, f unknown" in est.crb_note
    f_r = 2.0 * S_SYN * 30.41 / C0
    estr = RG.estimate_range(syn_record(f_r, iq=False), RAMP_UP, window="hann", noise_variance_v2=var)
    assert estr.range_crb_std_m == pytest.approx(C0 / (2 * S_SYN) * math.sqrt(4.0 * 6.0 * var / ((2 * np.pi) ** 2 * estr.amplitude_v ** 2 * (1 / FS_SYN) ** 2 * n * (n * n - 1.0))), rel=1e-12)
    exact_real = DT.crb_frequency_exact("real", estr.amplitude_v, var, FS_SYN, n, abs(estr.f_hat_hz))
    assert abs(4.0 * typed * (A / estr.amplitude_v) ** 2 / exact_real - 1.0) <= 5.0 / n
    # a real tone within 3 bins of DC: the closed form is not valid there -> NOT_EVALUATED with the reason
    near = RG.estimate_range(syn_record(2.6 * FS_SYN / 900, iq=False), RAMP_UP, window="hann", noise_variance_v2=var, search_band_hz=(100.0, 40000.0))
    assert near.crb_status == "NOT_EVALUATED" and np.isnan(near.range_crb_std_m) and "interact" in near.crb_note


def test_crb_needs_a_declared_variance_or_a_valid_7_3_status():
    """Without `noise_variance_v2` and without Stage 7.3 validity VALID the CRB is NOT_EVALUATED (never a silent default). With the record's 7.3
    status VALID the total variance is sum over channels (sigma^2 + Delta^2/12)."""
    R = 10.0
    rec0, _, _ = lab_record(R, True)
    est0 = RG.estimate_range(rec0, lab_ramp(R), window="hann")
    assert est0.crb_status == "NOT_EVALUATED" and np.isnan(est0.range_crb_std_m) and "7.3" in est0.crb_note
    sig = ADC16.step_v                                       # alpha = Delta / sigma = 1: inside the 7.3 validity (alpha <= 2.178, test_stage8_record)
    rec1, _, _ = lab_record(R, True, sigma=sig)
    assert rec1.input_status.validity_7_3 == "VALID"
    est1 = RG.estimate_range(rec1, lab_ramp(R), window="hann")
    tot = 2.0 * (sig ** 2 + ADC16.step_v ** 2 / 12.0)
    n = est1.analysis.n
    expect = C0 / (2 * S_SAW) * math.sqrt(6.0 * tot / ((2 * np.pi) ** 2 * est1.amplitude_v ** 2 * (1 / FS_LAB) ** 2 * n * (n * n - 1.0)))
    assert est1.crb_status == "EVALUATED" and est1.range_crb_std_m == pytest.approx(expect, rel=1e-12)
    # the declared variance wins over the record
    est2 = RG.estimate_range(rec1, lab_ramp(R), window="hann", noise_variance_v2=4.0 * tot)
    assert est2.range_crb_std_m == pytest.approx(2.0 * expect, rel=1e-12)
    # 7.3 OUT_OF_VALIDITY -> NOT_EVALUATED
    rec3, _, _ = lab_record(R, True, sigma=ADC16.step_v / 10.0)
    assert rec3.input_status.validity_7_3 == "OUT_OF_VALIDITY"
    assert RG.estimate_range(rec3, lab_ramp(R), window="hann").crb_status == "NOT_EVALUATED"


def test_monte_carlo_the_estimator_cannot_beat_the_model_bound():
    """M = 300 noisy I/Q records (white circular Gaussian noise, total variance 2 sigma^2 known), fixed true f_b: the sample variance of the estimated
    range against the CRB corrected for the estimator's own bias slope, CRB_b = (1 + b')^2 CRB (Cramer-Rao for a biased estimator, b' = d(bias)/d(f) from the
    exact kernel by a central difference). DERIVED statistics: s^2 / sigma^2 has standard deviation sqrt(2/(M-1)) = 8.2 %, so s^2 / CRB_b >= 1 - 3 x 8.2 %
    = 0.755 must hold; an upper efficiency limit of 12 (EMPIRICAL, the interpolated-FFT estimator is not efficient) guards against a gross error."""
    M, sig = 300, 0.02
    R = 30.41
    f_b = -2.0 * S_SYN * R / C0
    rng = np.random.default_rng(20261127)
    base = syn_record(f_b, iq=True)
    out = []
    for _ in range(M):
        z = base.samples + sig * (rng.standard_normal(base.N) + 1j * rng.standard_normal(base.N))
        out.append(RG.estimate_range(DR.from_arrays(z, FS_SYN, 0.0), RAMP_UP, window="hann", noise_variance_v2=2 * sig ** 2))
    r = np.array([e.range_m for e in out])
    crb_std = np.mean([e.range_crb_std_m for e in out])
    d0 = (f_b - out[0].peak.raw_freq_hz) / (FS_SYN / 900)
    db = 1e-3
    bprime = float((RG.parabolic_bias_bins("hann", d0 + db, n=900) - RG.parabolic_bias_bins("hann", d0 - db, n=900)) / (2 * db))
    ratio = float(np.var(r, ddof=1)) / ((1.0 + bprime) ** 2 * crb_std ** 2)
    assert 0.755 <= ratio <= 12.0, (ratio, bprime, np.std(r), crb_std)
    assert abs(float(np.mean(r)) - R) <= 4.0 * float(np.std(r, ddof=1)) / math.sqrt(M) + out[0].interp_bias_bound_m          # unbiased up to the method bias


# ----------------------------------------------------- 8.9 through Stage 6.2b + Stage 7: real channel, ONE LP filter (labelled qualitative case)
def test_real_triangle_through_stage6_single_filter_and_stage7_is_labelled_not_certified():
    """Stage 6 routes a MOVING-target / triangle scene only for the REAL channel with ONE filter (6.2b; no I/Q route, no multi-section chain): a 4th-order
    Butterworth LP at 15 kHz (|H| = 0.9986 at the 6.8 kHz beats) with cfg6.output_tolerance_v OVERRIDDEN to 1000 V (the certified transient bound is ~1 V).
    The Stage 7 record is NOT certified (bound_over_half_lsb ~ 1e5 >> 1) and the 8.9 result carries that; the magnitude hypotheses H1 / H3 are listed;
    H1 equals the signed estimate of the I/Q Stage 5 record of the same scene within the interpolation bounds (EMPIRICAL factor 3: image + quantization)."""
    R, v = 40.0, 3.0
    chain = CAS.IFChain(lpf=F.design("butterworth", 4, 15000.0))
    cfg6 = S6.Stage6Config(chain=chain, stage5=lab_cfg5(R, False, v=v, w=TRI), output_tolerance_v=1000.0)
    r7 = S7.simulate(cfg6, FS_TRI, N_TRI, T0_TRI, ADC_TRI, masked_policy="flag", declared_fb_max_hz=8000.0)
    rec = DR.from_stage7(r7)
    assert r7.route == "real" and not rec.input_certified and rec.input_status.bound_over_half_lsb > 1e3
    res = RG.estimate_triangle(rec, tri_spec(R + 1.0), window="hann")
    assert not res.input_certified and any("bound_over_half_lsb" in s for s in res.reasons_not_certified)
    assert res.input_status.bound_over_half_lsb == pytest.approx(r7.channels[0].bound_over_half_lsb)
    reci, z, ri = tri_record([TS(R, v)])
    ref = RG.estimate_triangle(reci, tri_spec(R + 1.0), window="hann")
    names = [c.hypothesis for c in res.candidates]
    assert res.pairing_status == "SIGN_HYPOTHESES" and "H1" in names and "H3" in names and res.assignments.unique is False
    h1 = [c for c in res.candidates if c.hypothesis == "H1"][0]
    assert abs(h1.range_m - ref.estimate.range_m) <= 3 * res.range_method_bound_m and abs(h1.doppler_hz - ref.estimate.doppler_hz) <= 3 * res.doppler_method_bound_hz
    h3 = [c for c in res.candidates if c.hypothesis == "H3"][0]
    assert h3.range_m < 1.0 and abs(h3.velocity_mps) > 100.0                 # the alternative reading (Doppler > beat) is implausible here, but it is LISTED, not discarded


# ============================================================================== FIX PASS (R-02 ... R-07): scaled triangle, bounds, c_mps
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n", [16, 64, 900])
@pytest.mark.parametrize("h", [1.0, 0.5])
def test_r05_raw_peak_bound_is_exactly_half_a_grid_step_for_every_window(name, n, h):
    """|W| is even for any real window, so the worst-case arg-max error is h/2 exactly (the claim that the periodic Hamming window exceeds it was false)."""
    assert RG.raw_peak_bound_bins(name, n=n, grid_step_bins=h) == pytest.approx(0.5 * h, abs=1e-12)


def dirichlet_ratio_db(x, n):
    """O1: 20 log10 |K(x)|/N for the rectangular window of N samples (Dirichlet kernel), x in bins of f_s/N (no code of the module)."""
    return 20.0 * math.log10(abs(math.sin(math.pi * x) / (n * math.sin(math.pi * x / n))))


@pytest.mark.parametrize("R", [0.5, 0.8, 0.9])
def test_r04_real_route_bound_can_be_exceeded_and_says_so_while_iq_stays_inside(R):
    """Review R-04: the METHOD bound `interp_bias_bound_m` is for an ideal single complex tone WITHOUT image. A REAL record has the image at -f, 2 f bins
    away (1.5 to 2.7 bins here: near DC, the worst case), and a rectangular window leaks it at -19 ... -33 dB: the interpolation error EXCEEDS the bound
    (measured +13 %, +66 %, +35 %), while the I/Q record of the same tone stays inside. The result must therefore carry a per-result applicability
    statement and the image level, equal to the independent Dirichlet-kernel value 20 log10 |K(2 f_hat/bin)|/N (O1)."""
    f = 2.0 * S_SYN * R / C0
    re = RG.estimate_range(syn_record(f, iq=False), RAMP_UP, window="rectangular")
    iq = RG.estimate_range(syn_record(-f, iq=True), RAMP_UP, window="rectangular")
    assert abs(re.range_m - R) > re.interp_bias_bound_m                    # the bound is NOT valid here: that is the point of the flag
    assert abs(iq.range_m - R) <= iq.interp_bias_bound_m + 1e-9
    n = re.analysis.n
    assert re.image_leakage_db == pytest.approx(dirichlet_ratio_db(2.0 * re.f_hat_hz / (re.fs_hz / n), n), abs=1e-6)
    assert re.bound_applicability.startswith("NOT GUARANTEED") and "image" in re.bound_applicability
    assert any("do not include the image line" in s for s in re.flags)
    assert not iq.bound_applicability.startswith("NOT GUARANTEED") and math.isnan(iq.image_leakage_db)
    assert not any("image line" in s for s in iq.flags) and "applicability" in re.summary()


def test_r04_image_leakage_is_a_kernel_level_and_falls_with_the_window_sidelobes():
    """Hann (-18 dB/octave side lobes) leaks the image 40-100 dB lower than the rectangular window at the same frequency (a necessary ordering, O1)."""
    f = 2.0 * S_SYN * 5.0 / C0
    rect = RG.estimate_range(syn_record(f, iq=False), RAMP_UP, window="rectangular")
    hann = RG.estimate_range(syn_record(f, iq=False), RAMP_UP, window="hann")
    assert hann.image_leakage_db < rect.image_leakage_db - 40.0 and rect.image_leakage_db == pytest.approx(
        dirichlet_ratio_db(2.0 * rect.f_hat_hz / (rect.fs_hz / rect.analysis.n), rect.analysis.n), abs=1e-6)


# ---- scaled triangle (f0 = 1 kHz, B = 4 kHz, T_c = 10 ms, c = 1000 m/s): the carrier / speed terms of the range and the 0.333 Doppler factor
W_TRI_SC = wf.make_waveform(wf.example_scaled("triangle"))
F0_SC, B_SC, TC_T, S_T = 1.0e3, 4.0e3, 10e-3, 4.0e5
FS_T, TAU_T = 100e3, 2.6e-3                                         # f_s = 100 kHz (200 samples per ms), declared tau_max = 2.6 ms
LAM_SC = C_SC / (F0_SC + 0.5 * B_SC)                                # centre-carrier wavelength 1/3 m
_TRI_SC_CACHE = {}


def sc_triangle(R, v):
    """Stage 5 I/Q output of a moving target (R(t) = R + v t) for ONE triangle repetition; the 4 masked boundary instants (NaN) lie OUTSIDE both settled
    analysis windows (asserted) and are zero-filled ONLY so that a contiguous SampledRecord can be built."""
    if (R, v) not in _TRI_SC_CACHE:
        t = np.arange(0, int(round(2 * TC_T * FS_T))) / FS_T
        r4, r = T5._mixiq(W_TRI_SC, [TS(R, v)], t, T5.IDEAL, ant=T5.ANT_SA, c=C_SC)
        z = np.asarray(r.complex_difference_v)
        bad = ~np.isfinite(z)
        _TRI_SC_CACHE[(R, v)] = (DR.from_arrays(np.where(bad, 0.0, z), FS_T, 0.0), bad)
    return _TRI_SC_CACHE[(R, v)]


def f_tx_tri_sc(t):
    x = math.fmod(t, 2 * TC_T)
    return F0_SC + S_T * x if x < TC_T else F0_SC + B_SC - S_T * (x - TC_T)


def exact_beat_tri_sc(t, R_t, v):
    """O3: the exact Stage 3.3 beat f_b = kappa f(t_tx) - f(t) with f(t_tx) = f(t) - s tau, kappa = (c - v)/(c + v), tau = 2 R(t)/(c + v)."""
    tau = 2.0 * R_t / (C_SC + v)
    x = math.fmod(t, 2 * TC_T)
    s = S_T if x < TC_T else -S_T
    return (C_SC - v) / (C_SC + v) * (f_tx_tri_sc(t) - s * tau) - f_tx_tri_sc(t)


@pytest.mark.parametrize("R,v", [(1.0, 5.0), (1.0, -5.0), (0.9, 3.0), (1.0, 0.0)])
def test_r03_range_of_the_triangle_equals_the_range_at_the_mean_time_plus_the_carrier_and_speed_terms(R, v):
    """R-03 (and R-02 for the factor 0.333): (a) ORACLE ALGEBRA, no estimator: the exact beats at the two window centres give R_alg = c (f_d - f_u)/(4 S);
    the derived first-order model R_alg = R(t_m)(1 - 3 v/c) + v (t_m - (t_start + T_c)) holds to a second-order remainder. The residual is
    <= 6 (v/c)^2 R + 2 |v| (|v|/c) |t_m - T_c| (DERIVED order: kappa c/(c+v) = 1 - 3 v/c + O((v/c)^2) and c v/(c + v) = v (1 - v/c); the coefficients 6 and 2 are
    EMPIRICAL, observed 4 and 1). Mutants of the formula (no carrier term, wrong sign, factor 1 instead of 3) violate it by > 3x. (b) MODULE on the Stage 5 record:
    |R_est - R_alg| <= method bound + drift allowance; the module's fields equal the typed formulas with its own corrected velocity; R(t_m) ALONE is NOT
    within the method bound for v != 0 (the documented gap of the review: 3x the bound)."""
    rec, bad = sc_triangle(R, v)
    spec = RG.triangle_from_chirp(W_TRI_SC, 0, tau_max_s=TAU_T, c_mps=C_SC)
    res = RG.estimate_triangle(rec, spec, window="hann", c_mps=C_SC)
    for a in (res.up.analysis, res.down.analysis):
        assert not bad[a.start:a.stop].any()                       # the zero-filled instants are outside both analysis windows
    tu = 0.5 * (res.up.analysis.t_first_s + res.up.analysis.t_last_s)
    td = 0.5 * (res.down.analysis.t_first_s + res.down.analysis.t_last_s)
    tm = 0.5 * (tu + td)
    assert res.range_time_s == pytest.approx(tm, abs=1e-12)
    fu, fd = exact_beat_tri_sc(tu, R + v * tu, v), exact_beat_tri_sc(td, R + v * td, v)
    r_alg = C_SC * (fd - fu) / (4.0 * S_T)
    r_tm = R + v * tm
    carrier, speed = v * (tm - TC_T), -3.0 * v / C_SC * r_tm
    tol_a = 6.0 * (v / C_SC) ** 2 * R + 2.0 * abs(v) * (abs(v) / C_SC) * abs(tm - TC_T) + 1e-9
    assert abs(r_alg - (r_tm + carrier + speed)) <= tol_a, (r_alg - r_tm, carrier + speed)
    if v != 0.0:
        assert abs(r_alg - (r_tm + speed)) > 3 * tol_a or abs(carrier) < 3 * tol_a            # negative control: drop the carrier term
        assert abs(r_alg - (r_tm + carrier)) > 3 * tol_a                                      # drop the speed term
        assert abs(r_alg - (r_tm - carrier + speed)) > 3 * tol_a                              # wrong sign of the carrier term
        assert abs(r_alg - (r_tm + carrier - speed / 3.0)) > 3 * tol_a                        # factor 1 instead of 3
    # (b) the module
    est = res.estimate
    drift = 2.0 * S_T * abs(v) * (res.up.analysis.t_obs_s) / C_SC                              # Hz: beat drift over one window
    allow = 2.0 * 0.25 * (drift / (FS_T / res.up.analysis.n)) ** 2 * (FS_T / res.up.analysis.n) * C_SC / (4.0 * S_T)       # both ramps, EMPIRICAL (see interval_ramp)
    assert abs(est.range_m - r_alg) <= res.range_method_bound_m + allow + 1e-9
    assert abs(est.range_m - (r_tm + carrier + speed)) <= res.range_method_bound_m + allow + tol_a + 1e-9
    if v != 0.0:
        assert abs(est.range_m - r_tm) > res.range_method_bound_m                              # the plain 'range at the mean time' is NOT within the bound
    vc = res.velocity_migration_corrected_mps
    assert res.range_terms_status.startswith("EVALUATED")
    assert res.range_carrier_term_m == pytest.approx(vc * (res.range_time_s - (spec.t_start_s + spec.t_c_s)), rel=1e-12, abs=1e-15)
    assert res.range_speed_term_m == pytest.approx(-3.0 * vc / C_SC * est.range_m, rel=1e-12, abs=1e-15)
    # (R-02) the plain Doppler / velocity carry f0 / f_c = 1/3; the corrected value is within the interpolation bias amplified by 1/factor
    assert res.migration_factor == pytest.approx(F0_SC / (F0_SC + 0.5 * B_SC), rel=1e-12) and spec.wavelength_m == pytest.approx(LAM_SC, rel=1e-12)
    if v != 0.0:
        assert abs(est.velocity_mps) < 0.5 * abs(v)                                            # uncorrected: about v / 3 (+ bias), not v
        assert est.velocity_mps * v > 0 and abs(est.velocity_mps - v * res.migration_factor) <= res.velocity_method_bound_mps + 1e-9
        # corrected velocity: the method bound of the two peak frequencies propagated through f_D = (f_u + f_d)/2 and divided by the factor (DERIVED)
        assert abs(vc - v) <= res.velocity_method_bound_mps / res.migration_factor + 1e-9, (vc, v)
    assert "f_0 / f_c" in inspect_doc(RG.estimate_triangle) or "migration_factor" in inspect_doc(RG.estimate_triangle)


def inspect_doc(fn):
    return fn.__doc__ or ""


def test_r03_terms_are_not_evaluated_without_one_signed_pair():
    """Real route / several targets: no signed pair, no migration correction: both terms NaN with a NOT_EVALUATED status (never a made-up number)."""
    rec, _ = sc_triangle(1.0, 5.0)
    spec = RG.triangle_from_chirp(W_TRI_SC, 0, tau_max_s=TAU_T, c_mps=C_SC)
    real = DR.from_arrays(rec.samples.real.copy(), FS_T, 0.0)
    res = RG.estimate_triangle(real, spec, window="hann", c_mps=C_SC)
    assert math.isnan(res.range_carrier_term_m) and math.isnan(res.range_speed_term_m) and res.range_terms_status.startswith("NOT_EVALUATED")
    assert res.bound_applicability.startswith("NOT GUARANTEED") and any("image line" in s for s in res.flags)


def test_r07_triangle_velocity_uses_the_declared_speed_of_propagation():
    """R-07: before the fix triangle_from_chirp(chirp) for the scaled scene used the SI c in the wavelength and the velocity was off by c_SI/c_scene
    = 3e5 (probe: +5.4e5 m/s for a true 5). Now the spec records its c_mps and estimate_triangle REFUSES a different one; with the scene's c the velocity is
    -lambda f_D/2 with lambda = c/(f0 + B/2) = 1/3 m (typed independently), i.e. the plain-algebra value (factor 1/3 of R-02), not 3e5 x larger."""
    rec, _ = sc_triangle(1.0, 5.0)
    default = RG.triangle_from_chirp(W_TRI_SC, 0, tau_max_s=TAU_T)                       # SI c
    assert default.c_mps == dr.C0 and default.wavelength_m == pytest.approx(dr.C0 / (F0_SC + 0.5 * B_SC), rel=1e-15)
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.estimate_triangle(rec, default, window="hann", c_mps=C_SC)
    assert e.value.parameter == "c_mps" and "wavelength" in str(e.value)
    spec = RG.triangle_from_chirp(W_TRI_SC, 0, tau_max_s=TAU_T, c_mps=C_SC)
    assert spec.c_mps == C_SC and spec.wavelength_m == pytest.approx(1.0 / 3.0, rel=1e-15)
    res = RG.estimate_triangle(rec, spec, window="hann", c_mps=C_SC)
    assert res.estimate.velocity_mps == pytest.approx(-(1.0 / 3.0) * res.estimate.doppler_hz / 2.0, rel=1e-12)
    assert abs(res.estimate.velocity_mps) < 10.0 and not any("NOT_EVALUATED" in s for s in res.flags)
    # an explicit wavelength is still recorded together with its c
    assert RG.triangle_from_chirp(W_TRI_SC, 0, tau_max_s=TAU_T, wavelength_m=0.5, c_mps=C_SC).c_mps == C_SC
    # a hand-built spec carries no c: with the SI c nothing is said, with another c the consistency is reported NOT_EVALUATED (not refused)
    hand = RG.TriangleSpec(S_T, 0.0, TC_T, TAU_T, LAM_SC)
    assert hand.c_mps is None
    res2 = RG.estimate_triangle(rec, hand, window="hann", c_mps=C_SC)
    assert any("NOT_EVALUATED" in s and "c_mps" in s for s in res2.flags) and res2.estimate.velocity_mps == res.estimate.velocity_mps
    for bad in (0.0, -1.0, math.inf, True, "c"):
        with pytest.raises(RG.Stage8RangeRefusal) as e:
            RG.triangle_from_chirp(W_TRI_SC, 0, tau_max_s=TAU_T, c_mps=bad)
        assert e.value.parameter == "c_mps"
    with pytest.raises(RG.Stage8RangeRefusal) as e:
        RG.TriangleSpec(S_T, 0.0, TC_T, TAU_T, LAM_SC, c_mps=-1.0)
    assert e.value.parameter == "c_mps"
