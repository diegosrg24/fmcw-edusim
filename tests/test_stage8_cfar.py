"""Stage 8, task C: fmcwsim/dsp_cfar.py - CA-CFAR core on a 1-D / 2-D power array. SYNTHETIC.

Oracles, none sharing code with dsp_cfar:
  O1 alpha = N (P_fa^(-1/N) - 1) against exact rationals (P_fa = r^(-N), alpha = N (r - 1)), 50-digit Decimal arithmetic,
     scipy.stats.f.sf (x N / G ~ F(2, 2N)) and a numerical integral of the Gamma moment-generating function;
  O2 brute-force loops (python ints / math.fsum) over the training cells of every cell under test;
  O3 Monte Carlo of i.i.d. exponential cells; tolerance = k binomial standard errors (k = 5: a false failure has
     probability ~6e-7 per assertion, and every seed is fixed so the run is deterministic);
  O4 exact deterministic arithmetic for the masking demonstration.
Tolerances are DERIVED (justification beside each) or labelled EMPIRICAL.
"""
import math
import time
from decimal import Decimal, getcontext
from fractions import Fraction as F

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.signal import windows

from fmcwsim import dsp_cfar as cf

getcontext().prec = 50
EPS = float(np.finfo(float).eps)


# ============================================================================ alpha (O1)
@pytest.mark.parametrize("n,r", [(1, 10), (2, 5), (4, 2), (16, 3), (32, 2)])
def test_alpha_exact_rationals(n, r):
    """P_fa = r^-N  =>  P_fa^(-1/N) = r  =>  alpha = N (r - 1): exact. DERIVED float tolerance: float(P_fa) has a relative
    error <= u = 2^-53, which changes r by r u / N, hence alpha by r u; log/expm1 add a few u: 16 eps relative is generous."""
    pfa = F(1, r ** n)
    alpha = F(n * (r - 1))
    got = cf.ca_cfar_alpha(n, float(pfa))
    assert got == pytest.approx(float(alpha), rel=16 * EPS)
    # exact inverse relation in rationals: (1 + alpha/N)^(-N) = P_fa
    assert (1 + alpha / n) ** (-n) == pfa
    assert cf.ca_cfar_pfa(n, float(alpha)) == pytest.approx(float(pfa), rel=64 * EPS * n)


@pytest.mark.parametrize("n", [1, 2, 8, 16, 32, 64, 1000])
@pytest.mark.parametrize("pfa", [1e-2, 1e-4, 1e-6, 1e-9])
def test_alpha_decimal_and_independent_distributions(n, pfa):
    d = Decimal(repr(pfa))
    a_dec = n * (d ** (-Decimal(1) / n) - 1)                      # 50-digit
    a = cf.ca_cfar_alpha(n, pfa)
    assert a == pytest.approx(float(a_dec), rel=1e-13)            # EMPIRICAL float margin (cancellation r-1 for large N, small L)
    # independent route 1: x N / G ~ F(2, 2N) for x ~ Exp(1), G ~ Gamma(N, 1) (derivation in the module docstring)
    assert stats.f.sf(a, 2, 2 * n) == pytest.approx(pfa, rel=1e-8)          # EMPIRICAL scipy accuracy
    # independent route 2: P_fa = E[exp(-(alpha/N) G)] by numerical integration over the Gamma(N) density
    gmax = n + 80.0 * math.sqrt(n) + 120.0                                   # the Gamma(N) mass beyond is < 1e-30
    scale = 1.0 / (1.0 + a / n)                                             # decay length of exp(-(a/N+1) g) for N = 1
    edges = np.concatenate(([0.0], np.geomspace(scale * 1e-3, gmax, 60)))
    val = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):                               # piecewise: the integrand is sharply peaked
        val += integrate.quad(lambda g: math.exp(-(a / n) * g) * stats.gamma.pdf(g, n), lo, hi, epsabs=0, epsrel=1e-12)[0]
    assert val == pytest.approx(pfa, rel=1e-6)                              # EMPIRICAL quadrature accuracy


def test_threshold_excess_behaviour_with_n():
    """alpha decreases monotonically to -ln(P_fa) as N grows (CFAR threshold-factor excess -> 0). DERIVED series:
    alpha = N expm1(L/N) = L + L^2/(2N) + L^3/(6N^2) + ..., L = -ln P_fa."""
    pfa = 1e-6
    L = -math.log(pfa)
    ns = np.array([2, 4, 8, 16, 32, 64, 128, 1024, 10 ** 5, 10 ** 7])
    al = cf.ca_cfar_alpha(ns, pfa)
    assert np.all(np.diff(al) < 0) and np.all(al > L)
    assert cf.ca_cfar_alpha(10 ** 7, pfa) == pytest.approx(L + L * L / (2 * 10 ** 7), rel=1e-10)
    ex = cf.threshold_excess_db(ns, pfa)
    assert np.all(np.diff(ex) < 0) and ex[-1] < 1e-5
    assert cf.threshold_excess_db(16, pfa) == pytest.approx(10 * math.log10(cf.ca_cfar_alpha(16, pfa) / L), rel=1e-12)
    assert cf.threshold_excess_db(10 ** 5, pfa) == pytest.approx(10 / math.log(10) * L / (2 * 10 ** 5), rel=2e-4)


# ============================================================================ brute force (O2)
def _brute(power, n_train, n_guard, pfa, edge, valid=None, min_train=None):
    """Independent O(n N) reference: python loops, math.fsum, alpha by Decimal."""
    p = np.asarray(power, dtype=float)
    ndim = p.ndim
    t = (n_train,) * ndim if isinstance(n_train, int) else tuple(n_train)
    g = (n_guard,) * ndim if isinstance(n_guard, int) else tuple(n_guard)
    h = tuple(a + b for a, b in zip(t, g))
    if ndim == 1:
        p2, v2 = p[:, None], (np.ones_like(p, dtype=bool) if valid is None else valid)[:, None]
        h, g = (h[0], 0), (g[0], 0)
    else:
        p2, v2 = p, (np.ones(p.shape, dtype=bool) if valid is None else valid)
    n0, n1 = p2.shape
    n_nom = (2 * h[0] + 1) * (2 * h[1] + 1) - (2 * g[0] + 1) * (2 * g[1] + 1)
    mt = max(1, n_nom // 2) if min_train is None else min_train
    det = np.zeros((n0, n1), bool)
    ev = np.zeros((n0, n1), bool)
    thr = np.full((n0, n1), np.nan)
    ne = np.zeros((n0, n1), np.int64)
    for i in range(n0):
        for j in range(n1):
            cells = []
            for a in range(i - h[0], i + h[0] + 1):
                for b in range(j - h[1], j + h[1] + 1):
                    if abs(a - i) <= g[0] and abs(b - j) <= g[1]:
                        continue                                    # guard region incl. the CUT
                    if 0 <= a < n0 and 0 <= b < n1 and v2[a, b]:
                        cells.append(float(p2[a, b]))
            n = len(cells)
            ok = v2[i, j] and ((n == n_nom) if edge == "not_evaluated" else (n >= mt)) and n >= 1
            if ok:
                ev[i, j] = True
                ne[i, j] = n
                a_dec = n * (Decimal(repr(pfa)) ** (-Decimal(1) / n) - 1)
                thr[i, j] = float(a_dec) * (math.fsum(cells) / n)
                det[i, j] = p2[i, j] > thr[i, j]
    sh = p.shape
    return det.reshape(sh), ev.reshape(sh), thr.reshape(sh), ne.reshape(sh)


def _compare(r, ref, power):
    det, ev, thr, ne = ref
    assert np.array_equal(r.evaluated, ev)
    assert np.array_equal(r.n_train_eff, ne)
    assert np.array_equal(np.isnan(r.threshold), ~ev)
    # DERIVED: integer-valued power below 2^53/n has EXACT prefix sums, so the training sum and mean are exact in both codes;
    # the only difference is alpha (expm1/log vs 50-digit Decimal): a few u relative (cancellation r - 1 <= 4x here).
    assert np.allclose(r.threshold[ev], thr[ev], rtol=1e-13, atol=0)
    # the comparison cells are not borderline (else a rounding difference could flip a detection legitimately)
    pw, th = np.asarray(power, float)[ev], thr[ev]
    assert np.all(np.abs(pw - th)[th > 0] / th[th > 0] > 1e-11)
    assert np.array_equal(r.detections, det)
    assert not np.any(r.detections & ~r.evaluated)


@pytest.mark.parametrize("edge", ["not_evaluated", "truncate"])
@pytest.mark.parametrize("nt,ng,pfa", [(4, 1, 1e-2), (8, 0, 1e-3), (2, 3, 1e-1), (1, 0, 1e-2)])
def test_1d_matches_brute_force(edge, nt, ng, pfa):
    rng = np.random.default_rng(100 + nt + ng)
    x = rng.integers(0, 40, size=300).astype(float)                # integer-valued power
    x[50] = 5000.0
    x[180:183] = 0.0                                               # exact zeros in the training window of neighbours
    r = cf.ca_cfar(x, nt, ng, pfa, edge=edge)
    _compare(r, _brute(x, nt, ng, pfa, edge), x)
    assert r.n_detections > 0 and r.detections[50] == r.evaluated[50]


def test_1d_crosses_chunk_boundaries():
    """The row chunking of the prefix sums (512 rows minimum) is invisible: 10000 cells, window 2 x 40 + guard."""
    rng = np.random.default_rng(7)
    x = rng.integers(0, 1000, size=10_000).astype(float)
    r = cf.ca_cfar(x, 40, 3, 1e-3, edge="truncate")
    _compare(r, _brute(x, 40, 3, 1e-3, "truncate"), x)


@pytest.mark.parametrize("edge", ["not_evaluated", "truncate"])
@pytest.mark.parametrize("nt,ng", [((3, 4), (1, 1)), ((2, 2), (0, 0)), ((4, 0), (1, 0)), (3, 1)])
def test_2d_matches_brute_force(edge, nt, ng):
    rng = np.random.default_rng(31)
    x = rng.integers(0, 30, size=(23, 19)).astype(float)
    x[10, 9] = 4000.0
    r = cf.ca_cfar(x, nt, ng, 1e-2, edge=edge)
    _compare(r, _brute(x, nt, ng, 1e-2, edge), x)
    # the training region is a RING: perturbing the CUT, a guard cell or a cell outside the window changes nothing
    nt_, ng_ = (nt, ng)
    gh = (ng_, ng_) if isinstance(ng_, int) else ng_
    th = (nt_, nt_) if isinstance(nt_, int) else nt_
    i, j = 11, 9
    base = cf.ca_cfar(x, nt, ng, 1e-2, edge="truncate").threshold[i, j]
    y = x.copy()
    y[i, j] += 1e3                                                  # the CUT itself
    y[i + gh[0], j + gh[1]] += 1e3                                  # guard-region corner (inside the guard window)
    assert cf.ca_cfar(y, nt, ng, 1e-2, edge="truncate").threshold[i, j] == base
    z = x.copy()
    z[i + gh[0] + 1, j] += 1.0 if th[0] > 0 else 0.0                # first training row
    if th[0] > 0:
        assert cf.ca_cfar(z, nt, ng, 1e-2, edge="truncate").threshold[i, j] > base


def test_2d_degenerate_axis_equals_independent_rows():
    """n_train = (0, t) makes each ROW an independent 1-D CFAR: same numbers as the 1-D call row by row."""
    rng = np.random.default_rng(5)
    x = rng.integers(0, 50, size=(6, 80)).astype(float)
    r2 = cf.ca_cfar(x, (0, 5), (0, 2), 1e-3, edge="truncate")
    for k in range(6):
        r1 = cf.ca_cfar(x[k], 5, 2, 1e-3, edge="truncate")
        assert np.array_equal(r1.detections, r2.detections[k]) and np.array_equal(r1.n_train_eff, r2.n_train_eff[k])
        assert np.array_equal(np.nan_to_num(r1.threshold, nan=-1), np.nan_to_num(r2.threshold[k], nan=-1))


def test_strict_inequality_and_scale_invariance():
    # power == threshold is NOT a detection (strict >): all-zero training cells give a threshold of exactly 0 (exact integer
    # sums), and 0 > 0 is False in every cell; a lone 1.0 is a detection (1 > 0)
    x0 = np.zeros(60)
    r0 = cf.ca_cfar(x0, 8, 2, 1e-2)
    assert np.all(r0.threshold[r0.evaluated] == 0.0) and r0.n_detections == 0
    x0[30] = 1.0
    r0 = cf.ca_cfar(x0, 8, 2, 1e-2)
    assert r0.threshold[30] == 0.0 and r0.detections[30] and r0.n_detections == 1
    # scale invariance (the 'constant' in CFAR): scaling the power by a power of two scales thresholds exactly
    rng = np.random.default_rng(3)
    x = rng.exponential(size=500)
    r = cf.ca_cfar(x, 8, 2, 1e-2)
    assert r.n_detections > 0
    for k in (-30, 17):
        s = cf.ca_cfar(x * 2.0 ** k, 8, 2, 1e-2)
        assert np.array_equal(s.detections, r.detections)
        assert np.array_equal(s.threshold[r.evaluated], r.threshold[r.evaluated] * 2.0 ** k)


# ============================================================================ Monte Carlo P_fa (O3)
def _sigma(p, n):
    return math.sqrt(p * (1 - p) / n)


def test_pfa_1d_iid_exponential_independent_cuts():
    """Cells i.i.d. Exp(1) (square law of complex Gaussian noise). The detections of two CUTs whose windows do not overlap are
    independent, so CUTs spaced by 2 (n_train + n_guard) + 1 form independent Bernoulli(P_fa) trials: the count is
    Binomial; tolerance 5 sigma. Fixed seed."""
    rng = np.random.default_rng(20261127)
    nt, ng = 8, 2
    step = 2 * (nt + ng) + 1
    for pfa, ncut in ((1e-2, 150_000), (1e-3, 300_000)):
        z = (rng.standard_normal(ncut * step) + 1j * rng.standard_normal(ncut * step)) / math.sqrt(2)
        r = cf.ca_cfar(np.abs(z) ** 2, nt, ng, pfa)
        idx = np.flatnonzero(r.evaluated)[::step]
        k = int(np.count_nonzero(r.detections[idx]))
        assert abs(k / idx.size - pfa) <= 5 * _sigma(pfa, idx.size), (pfa, k / idx.size)
    # mean-independence: the same record scaled by 1e6 gives the same detections (exponential law with another mu)
    assert np.array_equal(cf.ca_cfar(1e6 * np.abs(z) ** 2, nt, ng, 1e-3).detections, r.detections)


def test_pfa_1d_depends_on_n_through_alpha_only():
    """Different N, same design P_fa: the measured rate is the design value for each N (the CFAR property)."""
    rng = np.random.default_rng(99)
    pfa = 1e-2
    for nt in (2, 4, 16):
        step = 2 * nt + 1
        ncut = 100_000
        r = cf.ca_cfar(rng.exponential(size=ncut * step), nt, 0, pfa)
        idx = np.flatnonzero(r.evaluated)[::step]
        k = int(np.count_nonzero(r.detections[idx]))
        assert abs(k / idx.size - pfa) <= 5 * _sigma(pfa, idx.size), (nt, k / idx.size)


def test_pfa_2d_iid_exponential():
    rng = np.random.default_rng(424242)
    pfa, t, g = 1e-2, (4, 4), (1, 1)
    H = (t[0] + g[0], t[1] + g[1])
    step = (2 * H[0] + 1, 2 * H[1] + 1)
    x = rng.exponential(size=(step[0] * 300, step[1] * 300))
    r = cf.ca_cfar(x, t, g, pfa)
    ii = np.arange(H[0], x.shape[0] - H[0], step[0])
    jj = np.arange(H[1], x.shape[1] - H[1], step[1])
    sel = r.detections[np.ix_(ii, jj)]
    assert np.all(r.evaluated[np.ix_(ii, jj)]) and sel.size >= 85_000
    assert abs(sel.mean() - pfa) <= 5 * _sigma(pfa, sel.size), sel.mean()
    assert r.n_train_nominal == (2 * 5 + 1) ** 2 - 3 ** 2 == 112


def test_pfa_at_the_edge_with_truncation_is_exact_for_iid_noise():
    """edge='truncate': alpha is recomputed for N_eff, so the false-alarm rate at the first cells (one-sided windows) is
    still the design value for i.i.d. exponential noise. 2e5 independent ROWS (axis-0 half-width 0 makes each row its own
    1-D CFAR), the rate measured per column; 5 sigma."""
    rng = np.random.default_rng(8)
    pfa, rows, nt, ng = 1e-2, 200_000, 8, 2
    x = rng.exponential(size=(rows, 30))
    r = cf.ca_cfar(x, (0, nt), (0, ng), pfa, edge="truncate", min_train=3)
    n_eff_col = r.n_train_eff[0]
    assert n_eff_col[0] == nt and n_eff_col[2] == nt and r.truncated[0, 0] and not r.truncated[0, 14]
    for col in (0, 1, 5, 9, 10, 14):
        rate = r.detections[:, col].mean()
        assert abs(rate - pfa) <= 5 * _sigma(pfa, rows), (col, rate, r.n_train_eff[0, col])
    # the cells that need N_eff < min_train are NOT_EVALUATED, never silently thresholded
    r2 = cf.ca_cfar(x[:1000], (0, nt), (0, ng), pfa, edge="truncate", min_train=nt + 1)
    assert not r2.evaluated[:, 0].any() and np.all(np.isnan(r2.threshold[:, 0])) and not r2.detections[:, 0].any()


# ============================================================================ the known limitation: target masking (O4)
def test_second_target_is_masked_by_the_first_exact_arithmetic():
    """CA-CFAR limitation, DEMONSTRATED. Constant noise level mu = 1 (no randomness), N = 16 (8 per side), P_fa = 1e-6,
    guard 1. A target of power A2 = 100 (20 dB) alone is detected; with a stronger neighbour A1 = 1000 inside its training
    window the estimate becomes (15 mu + A1)/16 and the threshold rises above A2: the target is MISSED. Exact algebra."""
    n, nt, ng, pfa = 16, 8, 1, 1e-6
    alpha = cf.ca_cfar_alpha(n, pfa)
    assert alpha == pytest.approx(21.94197929058648, rel=1e-12)       # 16 (1e6^(1/16) - 1), 50-digit value 21.94197929...
    x = np.ones(80)
    i2 = 40
    x[i2] = 100.0
    alone = cf.ca_cfar(x, nt, ng, pfa)
    assert alone.noise_estimate[i2] == 1.0 and alone.threshold[i2] == pytest.approx(alpha, rel=1e-15) and alone.detections[i2]
    x[i2 - 4] = 1000.0                                               # stronger target 4 cells away: in the leading training cells
    both = cf.ca_cfar(x, nt, ng, pfa)
    assert both.noise_estimate[i2] == (15.0 + 1000.0) / 16.0         # exact in float: 1015/16
    assert both.threshold[i2] == pytest.approx(alpha * 1015.0 / 16.0, rel=1e-14) and both.threshold[i2] > 100.0
    assert not both.detections[i2]                                    # MASKED
    assert both.detections[i2 - 4]                                    # the strong one is still found (its window holds noise only)
    # outside the training window (distance > guard + n_train = 9 cells) there is no masking
    x2 = np.ones(80)
    x2[i2] = 100.0
    x2[i2 - 10] = 1000.0
    assert cf.ca_cfar(x2, nt, ng, pfa).detections[i2]
    # a guard cell does not help: the neighbour at distance 1 is inside the guard region (excluded), distance 2 is not
    x3 = np.ones(80)
    x3[i2] = 100.0
    x3[i2 - 1] = 1000.0
    assert cf.ca_cfar(x3, nt, ng, pfa).detections[i2]
    x3[i2 - 1] = 1.0
    x3[i2 - 2] = 1000.0
    assert not cf.ca_cfar(x3, nt, ng, pfa).detections[i2]


# ============================================================================ validity statement: windowed / coloured noise (EMPIRICAL)
def test_pfa_on_windowed_noise_is_not_the_design_value_empirical():
    """EMPIRICAL (fixed seed; values recorded in IMPLEMENTATION_NOTES): the DFT of window-weighted white complex Gaussian
    noise has CORRELATED adjacent bins, hypothesis H0-a fails, and the design P_fa is NOT reproduced for Hann / Blackman,
    with or without guard cells; for the rectangular window (independent bins) it is. Independent trials = independent rows."""
    rng = np.random.default_rng(20261127)
    rows, N, pfa, col = 40_000, 128, 1e-2, 40
    x = (rng.standard_normal((rows, N)) + 1j * rng.standard_normal((rows, N))) / math.sqrt(2)
    sig = _sigma(pfa, rows)
    out = {}
    for name, w in (("rect", np.ones(N)), ("hann", windows.hann(N, sym=False)), ("blackman", windows.blackman(N, sym=False))):
        P = np.abs(np.fft.fft(x * w, axis=1)) ** 2
        for g in (0, 2):
            r = cf.ca_cfar(P, (0, 8), (0, g), pfa)
            out[(name, g)] = float(r.detections[:, col].mean())
    assert abs(out[("rect", 0)] - pfa) <= 5 * sig and abs(out[("rect", 2)] - pfa) <= 5 * sig        # white: independent bins
    for name in ("hann", "blackman"):
        for g in (0, 2):
            assert abs(out[(name, g)] - pfa) > 5 * sig, (name, g, out[(name, g)])                 # NOT the design value
    # direction (EMPIRICAL, this seed): without guard the correlated neighbours inflate the estimate (fewer alarms),
    # with 2 guard cells the estimate is more variable than for independent cells (more alarms)
    assert out[("hann", 0)] < pfa < out[("hann", 2)]
    assert out[("blackman", 0)] < pfa < out[("blackman", 2)]


# ============================================================================ refusals, flags, numerics
@pytest.mark.parametrize("call,param", [
    (lambda: cf.ca_cfar(np.ones(50), 4, 1, 0.0), "pfa"),
    (lambda: cf.ca_cfar(np.ones(50), 4, 1, 1.0), "pfa"),
    (lambda: cf.ca_cfar(np.ones(50), 4, 1, True), "pfa"),
    (lambda: cf.ca_cfar(np.ones(50), 0, 1, 1e-3), "n_train"),
    (lambda: cf.ca_cfar(np.ones(50), 4.0, 1, 1e-3), "n_train"),
    (lambda: cf.ca_cfar(np.ones(50), 4, -1, 1e-3), "n_guard"),
    (lambda: cf.ca_cfar(np.ones((5, 5)), (2, 2, 2), 1, 1e-3), "n_train"),
    (lambda: cf.ca_cfar(np.ones((5, 5)), (0, 0), (1, 1), 1e-3), "n_train"),
    (lambda: cf.ca_cfar(np.ones(50), 4, 1, 1e-3, edge="wrap"), "edge"),
    (lambda: cf.ca_cfar(np.ones(50), 4, 1, 1e-3, min_train=0), "min_train"),
    (lambda: cf.ca_cfar(np.ones(50), 4, 1, 1e-3, min_train=9), "min_train"),
    (lambda: cf.ca_cfar(np.ones(50), 4, 1, 1e-3, sum_rtol=0.0), "sum_rtol"),
    (lambda: cf.ca_cfar(np.ones(50), 4, 1, 1e-3, valid=np.ones(49, bool)), "valid"),
    (lambda: cf.ca_cfar(np.ones(50), 4, 1, 1e-3, valid=np.ones(50)), "valid"),
    (lambda: cf.ca_cfar(np.array([]), 4, 1, 1e-3), "power"),
    (lambda: cf.ca_cfar(np.ones((2, 2, 2)), 1, 1, 1e-3), "power"),
    (lambda: cf.ca_cfar(np.ones(5), 4, 1, 1e-3), "power"),                       # shorter than the window, edge not evaluated
    (lambda: cf.ca_cfar(np.array([1.0, np.nan] + [1.0] * 30), 2, 1, 1e-3), "power"),
    (lambda: cf.ca_cfar(np.array([1.0, -1.0] + [1.0] * 30), 2, 1, 1e-3), "power"),
    (lambda: cf.ca_cfar(np.ones(30, dtype=complex), 2, 1, 1e-3), "power"),
    (lambda: cf.ca_cfar(np.ones(30, dtype=bool), 2, 1, 1e-3), "power"),
    (lambda: cf.ca_cfar_alpha(0, 1e-3), "n_train"),
    (lambda: cf.ca_cfar_alpha(4.5, 1e-3), "n_train"),
    (lambda: cf.ca_cfar_alpha(1, 1e-323), "pfa"),                               # alpha overflows to inf: refused
    (lambda: cf.ca_cfar_pfa(4, -1.0), "alpha"),
])
def test_refusals_name_the_parameter(call, param):
    with pytest.raises(cf.Stage8Refusal) as ei:
        call()
    assert ei.value.parameter == param and isinstance(ei.value, ValueError)


def test_masked_cells_are_never_filled_and_edge_flags():
    rng = np.random.default_rng(12)
    x = rng.integers(1, 30, size=120).astype(float)
    valid = np.ones(120, bool)
    valid[[30, 31, 70]] = False
    y = x.copy()
    y[~valid] = np.nan                                     # masked cells may hold NaN: never read
    r = cf.ca_cfar(y, 6, 1, 1e-2, edge="truncate", valid=valid)
    ref = _brute(np.where(valid, x, 0.0), 6, 1, 1e-2, "truncate", valid=valid)
    _compare(r, ref, np.where(valid, x, 0.0))
    assert not r.evaluated[30] and not r.evaluated[31] and not r.evaluated[70] and not r.detections[[30, 31, 70]].any()
    assert r.truncated[25] and r.n_train_eff[25] < 12 and r.n_train_eff[100] == 12 and not r.truncated[100]
    # not_evaluated mode: every CUT whose window touches an invalid cell is NOT_EVALUATED
    rn = cf.ca_cfar(y, 6, 1, 1e-2, valid=valid)
    _compare(rn, _brute(np.where(valid, x, 0.0), 6, 1, 1e-2, "not_evaluated", valid=valid), np.where(valid, x, 0.0))
    assert not rn.evaluated[np.arange(23, 38)].any()             # an invalid cell at distance >= 2 is a training cell
    # the invalid cell 70 lies in the GUARD region of CUTs 69 and 71 only: those two are evaluated, CUT 70 itself is not
    assert rn.evaluated[69] and rn.evaluated[71] and not rn.evaluated[70] and not rn.evaluated[[66, 68, 72, 74]].any()
    assert rn.evaluated[60] and rn.evaluated[39]
    assert not rn.evaluated[:7].any() and not rn.evaluated[-7:].any() and rn.evaluated[7]
    # no filling: an invalid cell holding a huge finite value does not change any threshold
    big = x.copy()
    big[~valid] = 1e12
    assert np.array_equal(np.nan_to_num(cf.ca_cfar(big, 6, 1, 1e-2, edge="truncate", valid=valid).threshold, nan=-1),
                          np.nan_to_num(r.threshold, nan=-1))


def test_noise_estimate_never_negative_when_training_cells_are_zero():
    """2-D: the four-corner integral-image formula is NOT monotone in floating point. With exactly-zero training cells around a
    guard region of non-integer power, outer - guard comes out as a tiny NEGATIVE number (about -1e-16 relative to the prefix
    sums) in about a third of the draws, although the true training sum is 0. The estimate is clamped at 0 (a power sum cannot be
    negative; |error| <= sum_error_bound), so thresholds are never negative. (In 1-D the two-corner difference is monotone in
    floating point and the clamp is provably inactive: there it is a harmless guard.)"""
    n_raw_negative = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        x = rng.exponential(size=(40, 40)) * 10 ** rng.uniform(-2, 2)
        x[16:25, 16:25] = 0.0                                              # training ring (G+1..H) zero, H = 4
        x[18:23, 18:23] = rng.exponential(size=(5, 5)) * 100.0             # guard region + CUT: non-integer power
        r = cf.ca_cfar(x, (2, 2), (2, 2), 1e-3, sum_rtol=1e30)       # near the zero block the default rightly REFUSES
        assert r.evaluated[20, 20] and r.n_train_eff[20, 20] == 9 ** 2 - 5 ** 2
        assert np.all(r.noise_estimate[r.evaluated] >= 0.0) and np.all(r.threshold[r.evaluated] >= 0.0)
        assert r.noise_estimate[20, 20] <= r.sum_error_bound[20, 20] / r.n_train_eff[20, 20] + 0.0
        n_raw_negative += int(r.noise_estimate[20, 20] == 0.0)
    assert n_raw_negative >= 5                                            # the situation did occur (clamp exercised)

def test_result_is_read_only_and_labelled():
    r = cf.ca_cfar(np.ones(40), 4, 1, 1e-2)
    for name in ("detections", "evaluated", "threshold", "noise_estimate", "n_train_eff", "alpha", "truncated", "sum_error_bound"):
        assert not getattr(r, name).flags.writeable
    assert r.n_evaluated == int(r.evaluated.sum()) and r.n_detections == 0
    assert r.n_train_nominal == 8 and r.pfa == 1e-2 and r.edge == "not_evaluated"
    assert len(r.assumptions) == 4 and "no clutter model" in r.validity_note and "P_d" in r.validity_note
    assert np.all(r.threshold[r.evaluated] == pytest.approx(cf.ca_cfar_alpha(8, 1e-2)))      # constant array -> mean 1
    assert np.all(r.sum_error_bound[r.evaluated] >= 0) and np.all(np.isnan(r.sum_error_bound[~r.evaluated]))


def test_dynamic_range_refusal_and_override():
    """A 1e28 cell in the same chunk makes the worst-case prefix-sum error exceed sum_rtol (default 1e-3): REFUSED, never a
    silent wrong threshold. The error bound is chunk-local: a far chunk is unaffected; raising sum_rtol explicitly accepts."""
    rng = np.random.default_rng(2)
    x = rng.exponential(size=20_000)
    x[100] = 1e28
    with pytest.raises(cf.Stage8Refusal) as ei:
        cf.ca_cfar(x, 8, 2, 1e-3)
    assert ei.value.parameter == "sum_rtol"
    r = cf.ca_cfar(x, 8, 2, 1e-3, sum_rtol=1e30)
    near, far = r.sum_error_bound[500], r.sum_error_bound[15_000]
    assert near > 1e5 * far and far < 1e-6                              # chunk-local (4096-row chunks)
    # the 100 dB (1e10) case of a strong target is accepted by default and its bound is tiny relative to the sums
    y = rng.exponential(size=20_000)
    y[100] = 1e10
    ok = cf.ca_cfar(y, 8, 2, 1e-3)
    assert ok.detections[100] and np.nanmax(ok.sum_error_bound / np.maximum(ok.noise_estimate * ok.n_train_eff, 1e-300)) < 1e-3


def test_linear_cost_independent_of_window_size():
    """O(n): the time is independent of the window (prefix sums). A brute force would be ~1000x slower for n_train = 2000 than 2.
    Loose factor (best of 3) so the test is not a timing lottery: EMPIRICAL."""
    x = np.random.default_rng(1).exponential(size=1 << 18)

    def best(nt):
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            cf.ca_cfar(x, nt, 2, 1e-3, edge="truncate")
            ts.append(time.perf_counter() - t0)
        return min(ts)

    assert best(2000) < 8.0 * best(2) + 0.05
    t0 = time.perf_counter()
    cf.ca_cfar(np.random.default_rng(1).exponential(size=(1024, 1024)), (8, 8), (2, 2), 1e-4)
    assert time.perf_counter() - t0 < 30.0

