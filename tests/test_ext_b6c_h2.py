"""PB6c part 2 -- the sampling-density mechanism of R-OSC-SFCW-COHERENT-INPUT-ERROR: is it 1 / h^2? SYNTHETIC.

PB4 states (support-matrix text, not separately verified until here) that the refusal `declaration_contradicted` of the accepted propagator for an oscillating SFCW 'coherent' record at a GHz carrier
follows the second divided difference of the Stage 1 phase rounding of the E5 samples, growing as 1 / h^2 with the sample spacing h. This file MEASURES it on the PB1 scene (2.1475 GHz, 5.05 MHz steps, dwell
0.2 ms, an oscillating target at 1.5 m, 'coherent' phase model, multiplier mixer, real channel): the E5 mixer is run on short uniform windows INSIDE a settled dwell at 9 grid steps h from 1 ns to 10 us (4 decades) and
at six different dwells; the accepted `ext_if.propagate` is the accepted check (`if_iq._check_declared_derivatives`).

HYPOTHESIS (DERIVED): the E5 samples u_k = s(t_k) + e_k with s smooth (|s''| <= K, K = the declared curvature, 0.093 V/s^2) and e_k the Stage 1 phase rounding: white, independent of h, std sigma. For uniform
h the second divided difference (u_{k+1} - 2 u_k + u_{k-1}) / h^2 = s'' + (e_{k+1} - 2 e_k + e_{k-1}) / h^2, whose rms is sqrt(6) sigma / h^2 once sigma sqrt(6) / h^2 >> K: the exponent is -2 IF the rounding is
white and h-independent (a consistency statement of the hypothesis, NOT independent evidence about it). Fix pass (review finding F3): the Stage 1 rounding is deterministic, not exactly white or h-independent,
so the LOCAL exponent varies with h; the pooled value of this grid (-1.998 +- 0.016, the OLS standard error of a 9-point line) understates that variation. An independent grid of the reviewer (13 steps, 8 other
dwells) gave a pooled -1.995 +- 0.013 and local values -1.91 (1 ns .. 0.1 us) and -2.06 (0.1 us .. 10 us); sigma_eq = rms h^2 / sqrt(6) drifts from 1.5e-9 to 2.0e-9 V. The honest statement is therefore
'-2.0 with a local range of about -1.9 .. -2.1' (statistical + window dependent), measured on 1 ns .. 10 us and EXTRAPOLATED, not measured, to the dwell-scale spacings (0.01 .. 0.5 dwell) of a real
record, where the 4 e / h^2 > K transition is window dependent (last test). The statistical tolerance of the pooled exponent is 3 standard errors (OLS); the dwell-to-dwell scatter is measured by a bootstrap.
"""
import math

import numpy as np
import pytest

import test_ext_e5_common as C5
from fmcwsim import ext_if as xif
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt

W = C5.SFCW
T_STEP = float(W.T_step)
CFG = C5.cfgx(W, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "coherent", mixer=C5.MIX_MULT)       # the PB1 / PB4 scene (real channel)
OBSERVED_SLOPE = -1.998                                                                        # observed: -1.9981 +- 0.0162 (standard error); EMPIRICAL pin
H_GRID = (1.0e-9, 3.0e-9, 1.0e-8, 3.0e-8, 1.0e-7, 3.0e-7, 1.0e-6, 3.0e-6, 1.0e-5)                   # 4 decades
DWELLS = (3, 11, 37, 62, 85, 120)
CHAIN = cas.IFChain(lpf=flt.design("butterworth", 2, 800.0))


def window(h, dwell, n=None):
    """Sample instants of a uniform window INSIDE the settled part of one dwell (starts 0.2 T_step after the dwell start; n samples, at most half a dwell long)."""
    n = int(min(40, 0.5 * T_STEP / h)) if n is None else n
    return dwell * T_STEP + 0.2 * T_STEP + h * np.arange(n)


_CACHE = {}


def e5(h, dwell, n=None):
    key = (h, dwell, n)
    if key not in _CACHE:
        _CACHE[key] = em.simulate(CFG, window(h, dwell, n))
    return _CACHE[key]


def dd2_of(u, h):
    return (u[2:] - 2.0 * u[1:-1] + u[:-2]) / h ** 2


def ols_slope(x, y):
    """Slope and its standard error of the least-squares line (n - 2 degrees of freedom)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm = x - x.mean()
    b = float(np.sum(xm * (y - y.mean())) / np.sum(xm ** 2))
    r = y - y.mean() - b * xm
    se = math.sqrt(float(np.sum(r ** 2)) / (x.size - 2) / float(np.sum(xm ** 2)))
    return b, se


@pytest.fixture(scope="module")
def measured():
    """{h: (rms of the second divided difference per window, polynomial-residual sigma per window, max |dd2| per window)} from the E5 samples."""
    out = {}
    for h in H_GRID:
        rms, sig, mx = [], [], []
        for d in DWELLS:
            res = e5(h, d)
            u = np.asarray(res.if_signal_v, dtype=float)
            t = window(h, d)
            dd2 = dd2_of(u, h)
            rms.append(float(np.sqrt(np.mean(dd2 ** 2))))
            mx.append(float(np.max(np.abs(dd2))))
            p = np.polyfit(t - t.mean(), u, 2)                                          # the smooth part of the window (degree 2: the dwell value is constant to ~1e-13 relative)
            r = u - np.polyval(p, t - t.mean())
            sig.append(math.sqrt(float(np.sum(r ** 2)) / (u.size - 3)))
        out[h] = (np.array(rms), np.array(sig), np.array(mx))
    return out


def test_second_divided_difference_of_the_e5_samples_is_h_to_the_minus_2(measured):
    """Fit log10(rms dd2) vs log10(h) over 4 decades (9 grid steps, the mean over six dwells at each): slope -2 within 3 standard errors (DERIVED hypothesis above), standard error < 0.05
    (the test has power: a mechanism ~ h^-1 or h^-3 is rejected at > 15 sigma). The smooth curvature K = 0.093 V/s^2 is below 0.1 % of the measured rms at every h (so the measured quantity IS the
    rounding term). The observed pooled exponent (-1.998, OLS standard error 0.016) is pinned: EMPIRICAL 0.03. The OLS standard error is STATISTICAL only; the local exponents and the dwell-to-dwell
    scatter are tested in the next test (fix pass F3)."""
    lh = np.log10(np.array(H_GRID))
    ly = np.array([np.mean(np.log10(measured[h][0])) for h in H_GRID])
    slope, se = ols_slope(lh, ly)
    assert abs(slope + 2.0) <= 3.0 * se and se < 0.05, (slope, se)
    assert min(float(np.mean(measured[h][0])) for h in H_GRID) > 100.0 * 0.0935                # the mean rms is >= 100 x the declared curvature at the coarsest step (19.9 V/s^2 at 10 us: 213 x)
    assert slope == pytest.approx(OBSERVED_SLOPE, abs=0.03), slope                              # EMPIRICAL pin of the observed value, tolerance 2 standard errors of a re-realization (cross-platform libm rounding)


def test_the_local_exponent_varies_with_h_and_the_dwell_scatter_exceeds_the_ols_standard_error(measured):
    """Fix pass F3. The pooled exponent hides the h dependence of the (deterministic, not exactly white) rounding: (a) the LOCAL exponents of the two halves of the grid (h <= 1e-7 s and h >= 1e-7 s, 5
    points each) are each within [-2.15, -1.85] (EMPIRICAL window: the reviewer's independent grid gave -1.91 and -2.06, this grid -1.956 and -1.991; the window is the honest 'about -1.9 .. -2.1', NOT
    -2 exactly); (b) the dwell-to-dwell scatter of the pooled exponent, measured by a seeded bootstrap over the six dwells (a re-sampling of the six per-dwell log rms profiles), is LARGER than the OLS
    standard error (observed 0.029 against 0.016): the quoted uncertainty of the exponent is the larger one, so the claim '-2.0 +- 0.03 (dwell scatter), range of local values -1.9 .. -2.1' is what the
    data support; (c) the equivalent sigma_eq = rms h^2 / sqrt(6) is NOT constant over the grid (it drifts by tens of percent: the rounding is not exactly h-independent) but stays within a factor 2
    (EMPIRICAL: the reviewer observed 1.5e-9 .. 2.0e-9 V on his grid)."""
    lh = np.log10(np.array(H_GRID))
    ly = np.array([np.mean(np.log10(measured[h][0])) for h in H_GRID])
    lo_half, hi_half = slice(0, 5), slice(4, 9)
    assert H_GRID[4] == 1.0e-7 and lo_half.stop - lo_half.start == 5 and hi_half.stop - hi_half.start == 5
    for sel in (lo_half, hi_half):
        b, _ = ols_slope(lh[sel], ly[sel])
        assert -2.15 <= b <= -1.85, b
    arr = np.array([np.log10(measured[h][0]) for h in H_GRID])                                  # (9 grid steps, 6 dwells)
    rng = np.random.default_rng(20261128)
    boot = [ols_slope(lh, arr[:, rng.integers(0, arr.shape[1], arr.shape[1])].mean(axis=1))[0] for _ in range(2000)]
    _, se_ols = ols_slope(lh, ly)
    assert float(np.std(boot)) > se_ols and float(np.std(boot)) < 0.1, (float(np.std(boot)), se_ols)
    sig_eq = np.array([float(np.mean(measured[h][0])) * h ** 2 / math.sqrt(6.0) for h in H_GRID])
    assert float(np.max(sig_eq) / np.min(sig_eq)) < 2.0 and float(np.max(sig_eq) / np.min(sig_eq)) > 1.0001


def test_the_rounding_noise_is_independent_of_h_and_explains_the_second_difference(measured):
    """sigma (the standard deviation of the residual of a degree-2 fit of every window, n - 3 degrees of freedom) does not depend on h (slope of log sigma vs log h = 0 within 3 standard errors) and
    reproduces the second difference: rms dd2 = sqrt(6) sigma / h^2 (white noise, DERIVED) within 25 % per h on the mean over six dwells (EMPIRICAL: the windows hold 10-40 samples and the rounding
    of consecutive samples is deterministic, not exactly white; the per-window values differ by factors up to 26; observed ratio 0.78 .. 1.08)."""
    lh = np.log10(np.array(H_GRID))
    ls = np.array([np.mean(np.log10(measured[h][1])) for h in H_GRID])
    slope, se = ols_slope(lh, ls)
    assert abs(slope) <= 3.0 * se and se < 0.05, (slope, se)
    for h in H_GRID:
        pred = math.sqrt(6.0) * float(np.mean(measured[h][1])) / h ** 2
        got = float(np.mean(measured[h][0]))
        assert got == pytest.approx(pred, rel=0.25), (h, got, pred)
    sigma = float(np.mean([np.mean(measured[h][1]) for h in H_GRID]))
    peak = 0.1003                                                                               # |u|max of the scene (V), from the E5 samples
    assert 1.0e-10 < sigma < 5.0e-9 and sigma / peak < 5.0e-8                                   # relative to the peak: below the 5e-8 rad of the PB4 text (which is the order of eps |phi|)


def propagates(res, e):
    try:
        xif.propagate(res, CHAIN, output_tolerance_v=5.0, oscillating_swept="derived", settling_policy="flag", input_error_bound_v=e)
        return True
    except ValueError as ex:
        assert "contradicted" in str(ex), str(ex)[:200]                                         # the ONLY refusal in play is the declaration check
        return False


def e_min_bisect(res):
    """Smallest assumed input_error_bound_v that the accepted propagator does not contradict (bisection on the accepted check, relative resolution 1e-6)."""
    lo, hi = 0.0, 1.0e-6
    assert propagates(res, hi)
    while hi - lo > 1.0e-6 * hi:
        mid = 0.5 * (lo + hi)
        if propagates(res, mid):
            hi = mid
        else:
            lo = mid
    return hi


def e_min_predicted(res, h):
    """The two necessary conditions of the accepted check, re-derived with numpy (if_iq._check_declared_derivatives docstring): |du| <= L h + 2 e (first divided difference) and
    |dd2| <= Kmax (1 + 1e-9) + 4 e / h^2 (second); the smallest e that satisfies both on the regular cells (the 8 eps |u| slack of the accepted check is ~1e-17 V: below the resolution)."""
    d = xif.declared_inputs(res, oscillating_swept="derived")["real"]
    L, K = np.asarray(d.input_lipschitz_v_per_s, float), np.asarray(d.curvature_v_per_s2, float)
    u = np.asarray(d.u_v, float)
    du = np.diff(u)
    e1 = float(np.max(np.abs(du) - L * h)) / 2.0
    dd2 = dd2_of(u, h)
    e2 = float(np.max((np.abs(dd2) - np.maximum(K[:-1], K[1:]) * (1.0 + 1e-9)) * h * h)) / 4.0
    return max(e1, e2, 0.0), e1, e2


@pytest.mark.parametrize("h", [1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5])
def test_the_accepted_propagator_contradicts_the_declaration_until_the_assumed_input_error_reaches_the_rounding(h):
    """The accepted propagator REFUSES (declaration_contradicted) with no assumed input error at every one of these grid steps (several samples in one dwell) and stops refusing at e_min, the value
    that the independent numpy re-derivation of its two checks predicts to 1e-4 relative (DERIVED: bisection resolution 1e-6). e_min is the rounding of the samples (1e-10 .. 1e-9 V, h-independent
    to within a factor 10: EMPIRICAL), NOT 1 / h^2: the 1 / h^2 is how that rounding shows in the second difference."""
    res = e5(h, 11)
    assert propagates(res, 0.0) is False                                                        # the default (no assumed input error) is refused
    e_obs = e_min_bisect(res)
    e_pred, e1, e2 = e_min_predicted(res, h)
    assert e_obs == pytest.approx(e_pred, rel=1.0e-4), (e_obs, e_pred, e1, e2)
    assert 1.0e-11 < e_obs < 5.0e-9
    assert propagates(res, 1.01 * e_obs) is True and propagates(res, 0.99 * e_obs) is False
    # which check refuses: the first divided difference (Lipschitz) at the finest steps (L h is below the rounding), the second (curvature) from 1e-8 on
    if h <= 1.0e-9:
        assert e1 >= e2
    else:
        assert e2 >= e1



WINDOWS_TRANSITION = (3, 11, 37, 62, 85, 120, 140, 170)


def refusal_pattern(h, n):
    """String over eight dwells: 'R' = the accepted propagator REFUSES (declaration_contradicted) with no assumed input error, '.' = it runs."""
    out = ""
    for d in WINDOWS_TRANSITION:
        res = em.simulate(CFG, d * T_STEP + 0.05 * T_STEP + h * np.arange(n))
        out += "." if propagates(res, 0.0) else "R"
    return out


def test_refusal_depends_on_the_sampling_density_through_4_e_over_h2_against_the_curvature():
    """Refusal (no assumed input error) iff 4 e / h^2 > K with e the rounding of the window (the two-sided check above): with e ~ 5e-10 V (the median e_min at 10 us) and K = 0.093 V/s^2 the
    scale is h_c = 2 sqrt(e / K) = 1.5e-4 s, 0.7 of the 0.2 ms dwell. DERIVED consequence tested: at h <= 0.15 h_c (>= 9 samples per dwell: 1e-5, 2e-5 s) EVERY window is refused; around h_c (3 samples,
    7e-5 s) the outcome depends on the window, because e is a realization (some windows run, some are refused): the 'refused whenever SEVERAL samples fall in a dwell' of the PB4 text is true for
    >= 8 samples per dwell and a window-dependent transition below ~6 (EMPIRICAL: observed patterns 'RRRRRRRR' at 1e-5 and 2e-5, '.RRR.RRR' at 7e-5)."""
    e_typ = float(np.median([e_min_bisect(e5(1.0e-5, d)) for d in DWELLS]))
    k_max = float(np.max(np.asarray(xif.declared_inputs(e5(1.0e-5, 11), oscillating_swept="derived")["real"].curvature_v_per_s2)))
    h_c = 2.0 * math.sqrt(e_typ / k_max)
    assert 0.3 * T_STEP < h_c < 1.0 * T_STEP, h_c                                               # EMPIRICAL scale (observed 1.5e-4 s = 0.75 dwell)
    for h, n in ((1.0e-5, 10), (2.0e-5, 8)):
        assert h <= 0.15 * h_c * 1.0001 and refusal_pattern(h, n) == "R" * len(WINDOWS_TRANSITION)
    patt = refusal_pattern(7.0e-5, 3)
    assert "R" in patt and "." in patt, patt                                                    # transition: window dependent
