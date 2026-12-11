"""Stage 8.5 tests: data windows (fmcwsim/dsp_window.py). SYNTHETIC.

Oracles are independent of the code under test: scipy.signal.windows (window samples), scipy.fft (DFT), exact
Fractions (cosine-series identities), a naive full-matrix DTFT written in this file, and the N -> inf sinc-series
closed form of the window transform W(x)/N = sum_m (a_m / 2) [sinc(x - m) + sinc(x + m)] (a_0 counted once; the (-1)^m of the window series is cancelled by the half-sample centring phase of the periodic form),
located with scipy.optimize. Every tolerance is DERIVED (justification next to it) or labelled EMPIRICAL.

Finite-N note used throughout: the exact transform is the complex Dirichlet sum; its magnitude differs from the sinc series
by O(1/N^2) relative (the imaginary parts are O(m/N) and enter in quadrature), so with N = 4096 the difference is
<~ 1e-6 relative, i.e. below every tolerance below (which add it explicitly as FINITE_N).
"""
import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.fft as sfft
import scipy.signal.windows as sw
from scipy.optimize import brentq, minimize_scalar

from fmcwsim import dsp_window as W

EPS = np.finfo(float).eps
NAMES = W.WINDOW_NAMES
SCIPY = {"hann": sw.hann, "hamming": sw.hamming, "blackman": sw.blackman}
N_BIG = 4096
FINITE_N = 1e-5          # derived: O(1/N^2) = 6e-8 relative for N = 4096, times a generous factor 100 for the
#                          quadrature / null-region terms; also covers the optimiser tolerance


def winf(name, x):
    """N -> inf normalised window transform |W(x)| / a_0 from the cosine series (independent closed form)."""
    a = W.COSINE_SERIES[name]
    v = a[0] * np.sinc(x)
    for m in range(1, len(a)):
        v = v + (a[m] / 2.0) * (np.sinc(x - m) + np.sinc(x + m))
    return np.abs(v) / a[0]


def second_derivative(f, x, s=2e-3):
    return (f(x + s) - 2.0 * f(x) + f(x - s)) / (s * s)


# ------------------------------------------------------------------------------------------------ window samples
@pytest.mark.parametrize("name", ["hann", "hamming", "blackman"])
@pytest.mark.parametrize("n", [8, 64, 100, 257])
def test_window_samples_equal_scipy_periodic(name, n):
    # derived: each sample is a sum of <= 3 terms of magnitude <= 0.5: rounding of a few eps
    w = W.make_window(name, n)
    assert w.dtype == float and isinstance(w, np.ndarray)
    assert np.max(np.abs(w - SCIPY[name](n, sym=False))) <= 8 * EPS


def test_rectangular_is_ones_and_periodic_symmetry():
    assert np.array_equal(W.make_window("rectangular", 32), np.ones(32))
    for name in ("hann", "hamming", "blackman"):
        w = W.make_window(name, 64)
        # periodic form: symmetric about n = N/2 (w[N/2 + k] = w[N/2 - k]), NOT about (N-1)/2
        assert np.max(np.abs(w[32 + np.arange(1, 32)] - w[32 - np.arange(1, 32)])) <= 8 * EPS
        assert abs(w[1] - w[63]) <= 8 * EPS and abs(w[0] - w[63]) > 1e-4   # not the symmetric form


# ------------------------------------------------------------------------- exact identities: coherent gain, ENBW
def test_closed_forms_match_hard_numbers_and_exact_fractions():
    # quoted constants: Hann CG 0.5 ENBW 1.5; Hamming CG 0.54 ENBW 1.3628; Blackman CG 0.42 ENBW 1.7268
    assert W.coherent_gain_closed_form("hann") == 0.5 and W.enbw_bins_closed_form("hann") == 1.5
    assert W.coherent_gain_closed_form("hamming") == 0.54 and abs(W.enbw_bins_closed_form("hamming") - 1.3628) < 5e-5
    assert W.coherent_gain_closed_form("blackman") == 0.42 and abs(W.enbw_bins_closed_form("blackman") - 1.7268) < 5e-5
    # exact rationals (independent of float): ENBW = (a0^2 + 1/2 sum a_m^2) / a0^2
    for name, coef in (("hann", ("1/2", "1/2")), ("hamming", ("54/100", "46/100")),
                       ("blackman", ("42/100", "50/100", "8/100"))):
        a = [Fraction(c) for c in coef]
        exact = (a[0] ** 2 + Fraction(1, 2) * sum(c * c for c in a[1:])) / a[0] ** 2
        assert abs(W.enbw_bins_closed_form(name) - float(exact)) <= 4 * EPS
        assert W.coherent_gain_closed_form(name) == float(a[0])


def test_documented_enbw_digits_match_the_exact_values():
    """Finding C7a: the module docstring quoted Hamming ENBW as 1.36276 (exact: 0.3974/0.2916 = 1.3628258, i.e. 1.36283 rounded).
    The documented 6-digit constants must be the rounded EXACT rationals (tolerance 5e-6 = half a unit of the last quoted digit)."""
    exact = {"hamming": (Fraction(54, 100) ** 2 + Fraction(1, 2) * Fraction(46, 100) ** 2) / Fraction(54, 100) ** 2,
             "blackman": (Fraction(42, 100) ** 2 + Fraction(1, 2) * (Fraction(50, 100) ** 2 + Fraction(8, 100) ** 2)) / Fraction(42, 100) ** 2}
    assert abs(float(exact["hamming"]) - 1.3628258) < 1e-7 and abs(float(exact["blackman"]) - 1.72676) < 5e-6
    doc = W.__doc__
    assert "1.36283" in doc and "1.36276" not in doc
    assert abs(1.36283 - float(exact["hamming"])) < 5e-6 and abs(1.72676 - float(exact["blackman"])) < 5e-6
    assert "1.72676" in doc


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n", [16, 64, 255, 1024])
def test_measured_cg_enbw_equal_closed_form(name, n):
    # derived: cosines are orthogonal on the DFT grid for N > 2M (M <= 2), so sums are exact; the numeric sums carry
    # pairwise-summation error <= ~eps log2 N relative -> 20 eps log2 N covers it with margin
    w = W.make_window(name, n)
    tol = 20 * EPS * math.log2(n) + 1e-15
    assert abs(W.coherent_gain(w) - W.coherent_gain_closed_form(name)) <= tol
    assert abs(W.enbw_bins(w) - W.enbw_bins_closed_form(name)) <= tol * 2
    assert abs(W.snr_loss_db(w) - 10 * math.log10(W.enbw_bins_closed_form(name))) <= 1e-12
    assert abs(W.enbw_hz(w, 1000.0) - W.enbw_bins_closed_form(name) * 1000.0 / n) <= 1e-12


def test_enbw_not_exact_for_too_short_window_is_documented_by_refusal():
    with pytest.raises(W.Stage8WindowRefusal) as e:
        W.make_window("blackman", 4)
    assert e.value.parameter == "n"


# ------------------------------------------------------------------ window transform: numerical vs closed form
def naive_dtft(w, x):
    n = np.arange(w.size)
    return np.exp(-2j * np.pi * np.outer(np.atleast_1d(x), n) / w.size) @ w


@pytest.mark.parametrize("name", NAMES)
def test_window_dtft_equals_naive_matrix_and_fft_and_closed_form(name):
    n = 64
    w = W.make_window(name, n)
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.uniform(-30, 30, 25), [0.0, 0.5, 1.0, 2.5, 63.3]])
    # derived: phase argument up to 2 pi |x| ~ 200 -> per-term error ~ eps * 200; N terms of weight <= 1: N * eps * 2 pi |x|
    tol = n * EPS * 2 * math.pi * 63.3 + 1e-12
    ref = naive_dtft(w, x)
    assert np.max(np.abs(W.window_dtft(w, x) - ref)) <= tol
    assert np.max(np.abs(W.window_dtft_closed_form(name, n, x) - ref)) <= tol
    # integer offsets: equals scipy.fft of the window (exact grid)
    k = np.arange(n)
    assert np.max(np.abs(W.window_dtft(w, k) - sfft.fft(w))) <= tol
    assert np.max(np.abs(W.window_dtft_closed_form(name, n, k) - sfft.fft(w))) <= 1e-9


def test_dirichlet_complex_exact_integers():
    n = 12
    y = np.array([0.0, 1.0, -5.0, 12.0, -24.0, 36.0, 7.0])
    out = W.dirichlet_complex(y, n)
    want = np.array([12, 0, 0, 12, 12, 12, 0], dtype=complex)
    assert np.array_equal(out, want)


# ---------------------------------------------------------------------------------------------- scalloping loss
def test_scalloping_loss_matches_series_and_richards_rounded():
    # N -> inf worst-case loss from the independent sinc series
    for name in NAMES:
        w = W.make_window(name, N_BIG)
        want = -20 * math.log10(winf(name, 0.5))
        assert abs(W.scalloping_loss_db(w) - want) <= FINITE_N
    assert abs(W.scalloping_loss_db(W.make_window("rectangular", N_BIG)) - 20 * math.log10(math.pi / 2)) <= FINITE_N
    # Richards Table 5.2 (PDF p. 374, read visually): worst-case straddle loss at M = 100: rect 3.9, Hann 1.4, Hamming 1.7 dB.
    # tolerance 0.05 dB = half of the table's rounding to 0.1 dB (derived); the periodic form is used here (EMPIRICAL form
    # difference is below the rounding, observed < 0.03 dB)
    for name, lit in (("rectangular", 3.9), ("hann", 1.4), ("hamming", 1.7)):
        assert abs(W.scalloping_loss_db(W.make_window(name, 100)) - lit) <= 0.08


def test_scalloping_loss_is_monotone_in_offset_and_zero_at_zero():
    w = W.make_window("hann", 256)
    vals = [W.scalloping_loss_db(w, d) for d in (0.0, 0.1, 0.25, 0.4, 0.5)]
    assert vals[0] == 0.0 and all(b > a for a, b in zip(vals, vals[1:]))


# ---------------------------------------------------------------------------------------------- mainlobe width
def sinc_width(name):
    xc = brentq(lambda x: winf(name, x) - 1 / math.sqrt(2), 0.05, 3.0, xtol=1e-14)
    return 2 * xc, xc


@pytest.mark.parametrize("name", NAMES)
def test_width_3db_refined_matches_closed_form(name):
    width, _ = sinc_width(name)
    w = W.make_window(name, N_BIG)
    assert abs(W.mainlobe_width_3db_bins(w, 8, refine=True) - width) <= FINITE_N
    assert abs(W.mainlobe_width_3db_bins(w, 64, refine=True) - width) <= FINITE_N


def test_rectangular_width_value():
    # sinc(x) = 1/sqrt(2) at x = 0.44295 -> width 0.88589 bins (computed here by root finding, not typed in)
    width, xc = sinc_width("rectangular")
    assert abs(np.sinc(xc) - 1 / math.sqrt(2)) <= 1e-13 and 0.8858 < width < 0.8860


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("pad", [4, 16, 64, 256])
def test_width_unrefined_interpolation_error_is_bounded_and_pad_independent(name, pad):
    # derived: linear interpolation of f between nodes spaced h = 1/pad errs by <= h^2/8 max|f''|; the crossing moves by
    # that divided by |f'|; the full width is twice the half width. f from the independent sinc series.
    width, xc = sinc_width(name)
    f = lambda x: winf(name, x)
    h = 1.0 / pad
    s = 1e-3
    fpp = max(abs(second_derivative(f, xc + d, s)) for d in np.linspace(-h, h, 9))
    fp = abs((f(xc + s) - f(xc - s)) / (2 * s))
    bound = 2 * (h * h / 8.0) * fpp / fp + FINITE_N
    w = W.make_window(name, N_BIG)
    got = W.mainlobe_width_3db_bins(w, pad, refine=False)
    assert abs(got - width) <= bound
    assert abs(W.mainlobe_width_3db_bins(w, pad, refine=True) - width) <= FINITE_N


def test_zero_padding_never_narrows_the_mainlobe_in_hz():
    # the width in Hz = width_bins * fs / N: more padding converges to the SAME value, it never shrinks below it
    fs, n = 1000.0, 1024
    w = W.make_window("rectangular", n)
    width_hz = {p: W.mainlobe_width_3db_bins(w, p, refine=False) * fs / n for p in (4, 8, 16, 32, 64, 128)}
    ref_hz = sinc_width("rectangular")[0] * fs / n
    spread = max(width_hz.values()) - min(width_hz.values())
    # derived: all pads are within their own interpolation bounds of ref (previous test); coarse pad 4 bound dominates
    assert spread <= 2 * 2 * (1 / 8.0) * (1 / 16.0) * 5.0 * fs / n      # |f''|/|f'| <= 5 for sinc at its -3 dB point
    assert abs(width_hz[128] - ref_hz) <= 1e-3 * ref_hz
    # doubling the observation time halves the width in Hz (resolution is 1 / T_obs)
    w2 = W.make_window("rectangular", 2 * n)
    assert abs(W.mainlobe_width_3db_bins(w2, 128, refine=True) * fs / (2 * n) - ref_hz / 2) <= 1e-6 * ref_hz


# ---------------------------------------------------------------------- peak sidelobe level and mainlobe edge
@pytest.mark.parametrize("name", NAMES)
def test_peak_sidelobe_level_vs_closed_form_with_grid_bound(name):
    pad = 64
    w = W.make_window(name, N_BIG)
    got = W.peak_sidelobe_level_db(w, pad)
    edge = W.mainlobe_edge_bins(w, pad)
    f = lambda x: winf(name, x)
    # true peak: maximise the closed form over the beyond-edge region (dense scan then bounded optimisation)
    xs = np.linspace(edge, 12.0, 24001)
    xg = xs[int(np.argmax(f(xs)))]
    res = minimize_scalar(lambda x: -f(x), bounds=(xg - 0.01, xg + 0.01), method="bounded",
                          options={"xatol": 1e-12})
    true_pk = -res.fun
    true_db = 20 * math.log10(true_pk)
    h = 1.0 / pad
    fpp = max(abs(second_derivative(f, xg + d)) for d in np.linspace(-h, h, 9))
    under = 0.5 * fpp * (h / 2) ** 2                      # derived worst under-read of a sampled smooth maximum
    bound_db = 20 * math.log10(true_pk / (true_pk - under)) + FINITE_N
    assert true_db - bound_db <= got <= true_db + FINITE_N
    # the sidelobes lie beyond the edge, never on the mainlobe: edge = first null position (integer for these windows)
    null = {"rectangular": 1.0, "hann": 2.0, "hamming": 2.0, "blackman": 3.0}[name]
    # derived: W(x) = sum_m (a_m/2)[sinc(x - m) + sinc(x + m)] vanishes at every integer x > M (all sinc terms are zero
    # there), and the padded grid contains the integers, so the sampled first local minimum IS the null (to rounding)
    assert abs(edge - null) <= 1e-12


def test_rectangular_first_sidelobe_value():
    # first sinc sidelobe: maximise |sinc| on (1, 2): -13.26 dB (computed, not typed)
    r = minimize_scalar(lambda x: -abs(np.sinc(x)), bounds=(1.0, 2.0), method="bounded", options={"xatol": 1e-12})
    assert abs(20 * math.log10(-r.fun) + 13.2615) < 5e-4
    got = W.peak_sidelobe_level_db(W.make_window("rectangular", N_BIG), 256)
    assert abs(got - 20 * math.log10(-r.fun)) <= 2e-3


def test_richards_table_5_2_consistency_empirical():
    # Richards Table 5.2, PDF p. 374 (read visually 2026-11-27), M = 100: peak sidelobe (positive dB) rect 13.3, Hann 31.5,
    # Hamming 42.6; processing loss Hann 1.8, Hamming 1.4; 3-dB width relative to rectangular Hann 1.65, Hamming 1.49.
    # The table is rounded to 0.1 dB (+-0.05 derived) and his window form (periodic or symmetric) is UNKNOWN: the margin
    # beyond the rounding is EMPIRICAL: 0.1 dB for levels, 0.06 for the width ratios (observed differences < 0.03).
    n = 100
    rect_w = W.mainlobe_width_3db_bins(W.make_window("rectangular", n), 256, refine=True)
    for name, psl, loss, ratio in (("rectangular", 13.3, 0.0, 1.0), ("hann", 31.5, 1.8, 1.65), ("hamming", 42.6, 1.4, 1.49)):
        m = W.window_metrics(W.make_window(name, n), label=name, pad_factor=256)
        assert abs(-m.peak_sidelobe_level_db - psl) <= 0.1
        assert abs(m.snr_loss_db - loss) <= 0.1
        assert abs(m.mainlobe_width_3db_bins / rect_w - ratio) <= 0.06


# ------------------------------------------------------------------------------------ trade-off and decay
def test_tradeoff_resolution_versus_sidelobe_is_quantitative():
    ms = {m.label: m for m in W.window_tradeoff(1024, pad_factor=64)}
    order = ["rectangular", "hann", "hamming", "blackman"]
    # lower peak sidelobe <-> larger ENBW; Blackman has the lowest sidelobes and the widest mainlobe, rectangular the opposite
    psl = {k: ms[k].peak_sidelobe_level_db for k in order}
    assert psl["rectangular"] > psl["hann"] > psl["hamming"] > psl["blackman"]
    assert ms["rectangular"].enbw_bins < ms["hamming"].enbw_bins < ms["hann"].enbw_bins < ms["blackman"].enbw_bins
    assert (ms["rectangular"].mainlobe_width_3db_bins < ms["hamming"].mainlobe_width_3db_bins
            < ms["hann"].mainlobe_width_3db_bins < ms["blackman"].mainlobe_width_3db_bins)
    assert ms["rectangular"].mainlobe_edge_bins < ms["hann"].mainlobe_edge_bins < ms["blackman"].mainlobe_edge_bins
    # Hamming: lowest FIRST sidelobe of the 3-term-or-fewer family but Hann decays faster (far sidelobes)
    assert ms["hamming"].peak_sidelobe_level_db < ms["hann"].peak_sidelobe_level_db - 10.0
    assert ms["hann"].sidelobe_beyond_10_bins_db < ms["hamming"].sidelobe_beyond_10_bins_db - 15.0
    # closed-form columns are filled and agree
    assert ms["hann"].closed_form_enbw_bins == 1.5 and ms["hann"].closed_form_coherent_gain == 0.5
    txt = W.tradeoff_table(tuple(ms[k] for k in order))
    assert "blackman" in txt and txt.count("\n") == 4
    assert set(ms["hann"].kinds) >= {"peak_sidelobe_level_db", "enbw_bins"} and "EMPIRICAL" in ms["hann"].kinds["peak_sidelobe_level_db"]


def test_window_applied_after_padding_is_a_truncated_window_with_high_sidelobes():
    # Richards pp. 374-375 (text): a window longer than the data (applied to the padded record) is truncated and asymmetric
    # and the sidelobes grow. Negative control for 'apply the window before zero padding' (EMPIRICAL difference, > 10 dB).
    n = 128
    good = W.sidelobe_level_beyond_db(W.make_window("hann", n), 5.0, 64)
    truncated = W.make_window("hann", 2 * n)[:n]            # first half of a 2N Hann: what a padded-length window gives
    bad = W.sidelobe_level_beyond_db(truncated, 5.0, 64)   # (a truncated ramp has no mainlobe null: measured beyond 5 bins)
    assert bad > good + 20.0        # observed 30 dB (-24 vs -54 dB re peak)


# ---------------------------------------------------------------------------------------------------- refusals
def test_refusals_name_the_parameter():
    w = W.make_window("hann", 64)
    cases = [
        (lambda: W.make_window("kaiser", 64), "name"),
        (lambda: W.make_window("hann", 7), "n"),
        (lambda: W.make_window("hann", True), "n"),
        (lambda: W.make_window("hann", 64.0), "n"),
        (lambda: W.cosine_series("nope"), "name"),
        (lambda: W.mainlobe_width_3db_bins(w, 0), "pad_factor"),
        (lambda: W.mainlobe_width_3db_bins(w, 10 ** 6), "pad_factor"),
        (lambda: W.coherent_gain(np.zeros(16)), "window"),
        (lambda: W.coherent_gain(-np.ones(16)), "window"),
        (lambda: W.coherent_gain(np.array([1.0, np.nan, 1.0])), "window"),
        (lambda: W.coherent_gain(np.ones((4, 4))), "window"),
        (lambda: W.coherent_gain(np.ones(16, dtype=complex)), "window"),
        (lambda: W.coherent_gain(np.ma.masked_array(np.ones(16), mask=[True] + [False] * 15)), "window"),
        (lambda: W.sidelobe_level_beyond_db(w, 40.0), "from_bins"),
        (lambda: W.sidelobe_level_beyond_db(w, -1.0), "from_bins"),
        (lambda: W.enbw_hz(w, 0.0), "fs_hz"),
        (lambda: W.window_dtft(w, np.array([np.nan])), "x_bins"),
        (lambda: W.window_dtft_closed_form("hann", 64, np.array([np.inf])), "x_bins"),
        (lambda: W.dirichlet_complex(np.array([1.0]), 1), "n"),
    ]
    for fn, param in cases:
        with pytest.raises(W.Stage8WindowRefusal) as e:
            fn()
        assert e.value.parameter == param, (param, str(e.value))
        assert isinstance(e.value, ValueError)


def test_no_crossing_is_refused_not_guessed():
    # a window whose |W| never drops below 1/sqrt 2 within N/2 bins (a single-sample impulse: flat transform, no mainlobe
    # width, no mainlobe edge) is refused, not given an invented width
    imp = np.zeros(32)
    imp[0] = 1.0
    with pytest.raises(W.Stage8WindowRefusal) as e:
        W.mainlobe_width_3db_bins(imp, 4)
    assert e.value.parameter == "window"
    with pytest.raises(W.Stage8WindowRefusal):
        W.mainlobe_edge_bins(imp, 4)


