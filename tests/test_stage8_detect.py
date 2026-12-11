"""Stage 8, task G: fmcwsim/dsp_detect.py - 8.11 multiple targets + CA-CFAR on the range-Doppler map. SYNTHETIC (EXAMPLE values).

SCOPE under test: "8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)". Clutter is REFUSED
naming the parameter 'clutter'; nothing here claims a clutter model, P_d theory or OS / GO / SO CFAR.

Oracles, none sharing code with the module under test:
  O1 np.fft of w^2 for the window-induced cell correlation, closed forms (Hann 2/3, 1/6, 0; rectangular Dirichlet);
  O2 a brute-force double loop over the CFAR training cells (variance inflation, thresholds) written here;
  O3 Monte Carlo on white complex Gaussian records with fixed seeds (binomial / between-record standard errors);
  O4 exact arithmetic for the cell-averaging masking demonstration (constant background);
  O5 the mpmath roots of the two-line midpoint curvature (tests/test_stage8_slowtime.threshold_oracle) for the separability thresholds;
  O6 Stage 3-5 multi-target scenes (two stationary / moving targets) measured with direct numpy, controlled relative phase through the complex
     reflection, and the closed-form Dirichlet leakage of a rectangular window.
Tolerances are DERIVED (justification beside each) or labelled EMPIRICAL / POLICY.
"""
import dataclasses
import math

import numpy as np
import pytest

import test_stage8_rdmap as T
from fmcwsim import dsp_cfar as cf
from fmcwsim import dsp_detect as dd
from fmcwsim import dsp_rdmap as rm
from fmcwsim import dsp_record as R
from fmcwsim import stage8
from test_stage8_slowtime import threshold_oracle

SCOPE_TEXT = "8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)"
FS, MS, T_REP, S_SLOPE, LAM, C_S = T.FS, T.MS, T.T_REP, T.S_SLOPE, T.LAM, T.C_S


def noise_map(wr, wd, seed, m=64, s2=1.0, real=False, **kw):
    """A noise-only map of a seeded white (complex or real) Gaussian record (plain array: never certified)."""
    r = np.random.default_rng(seed)
    n = m * MS
    x = r.standard_normal(n) * math.sqrt(s2 if real else s2 / 2)
    if not real:
        x = x + 1j * r.standard_normal(n) * math.sqrt(s2 / 2)
    return T.build(R.from_arrays(x, FS), window_range=wr, window_doppler=wd, beat_sign=-1 if real else None, **kw)


def with_cells(mp, cells):
    return dataclasses.replace(mp, values=np.asarray(cells, dtype=complex))


def iid_cells(shape, seed, mean=1.0):
    r = np.random.default_rng(seed)
    return (r.standard_normal(shape) + 1j * r.standard_normal(shape)) * math.sqrt(mean / 2)


@pytest.fixture(scope="module")
def rect_base():
    return noise_map("rectangular", "rectangular", 1)


@pytest.fixture(scope="module")
def hann_base():
    return noise_map("hann", "hann", 1)


# ================================================================================================================== scope statements
def test_scope_constants_and_every_report_state_the_partial_scope():
    assert dd.SCOPE_8_11_STATUS == {"multiple_targets": "IMPLEMENTED", "ca_cfar": "IMPLEMENTED", "clutter": "DEFERRED"}
    assert stage8.SCOPE_8_11_STATUS == dd.SCOPE_8_11_STATUS and dd.SCOPE_8_11_TEXT == SCOPE_TEXT == stage8.SCOPE_8_11_TEXT
    for mod in (dd, stage8):
        assert SCOPE_TEXT in mod.__doc__ and "'clutter': 'DEFERRED'" in mod.__doc__
    assert SCOPE_TEXT in dd.SCOPE and SCOPE_TEXT in stage8.SCOPE
    mp = noise_map("rectangular", "rectangular", 3)
    det = dd.ca_cfar_map(mp, n_train=(4, 4), n_guard=(1, 1), pfa=1e-2)
    assert det.scope_8_11 == SCOPE_TEXT and dict(det.scope_8_11_status) == dd.SCOPE_8_11_STATUS and SCOPE_TEXT in det.report()
    sp, ms = dd.separability(mp), dd.masking_report(mp, 0.5, 0.0, -30.0)
    for r in (sp, ms):
        assert r.scope_8_11 == SCOPE_TEXT and dict(r.scope_8_11_status) == dd.SCOPE_8_11_STATUS
    pm = dd.measure_pfa([noise_map("rectangular", "rectangular", s) for s in range(10)], n_train=(4, 4), n_guard=(1, 1), pfa=1e-2, noise_only=True)
    assert pm.scope_8_11 == SCOPE_TEXT and pm.label == "EMPIRICAL"
    with pytest.raises(TypeError):                                    # the copies carried by results are read-only (the module constant is a plain dict)
        det.scope_8_11_status["clutter"] = "IMPLEMENTED"


@pytest.mark.parametrize("request_value", [True, False, 0, 1.0, "gaussian", {"model": "weibull"}, ()])
def test_any_clutter_request_is_refused_naming_the_parameter(rect_base, request_value):
    for call in (lambda: dd.refuse_clutter(request_value),
                 lambda: dd.ca_cfar_map(rect_base, n_train=(2, 2), n_guard=(1, 1), pfa=1e-2, clutter=request_value),
                 lambda: rm.range_doppler_map(rect_base.matrix, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, c_mps=C_S, clutter=request_value)):
        with pytest.raises(ValueError) as ei:
            call()
        assert ei.value.parameter == "clutter" and "DEFERRED" in str(ei.value)
    assert dd.refuse_clutter(None) is None
    assert issubclass(dd.Stage8Refusal, ValueError)


# ======================================================================================================== window-induced correlation
def corr_oracle(w, n_fft, lag):
    """O1: |FFT_nfft(w^2)[lag]| / sum(w^2) with numpy (independent evaluation of the same definition)."""
    return abs(np.fft.fft(w * w, n_fft)[lag % n_fft]) / np.sum(w * w)


@pytest.mark.parametrize("name", ["rectangular", "hann", "hamming", "blackman"])
@pytest.mark.parametrize("n,n_fft", [(63, 63), (64, 64), (63, 126), (32, 128)])
def test_window_cell_correlation_matches_the_fft_of_the_squared_window(name, n, n_fft):
    w = T.scipy_window(name, n)
    for lag in (0, 1, 2, 3, 5, -1, -2):
        assert dd.window_cell_correlation(w, n_fft, lag) == pytest.approx(corr_oracle(w, n_fft, lag), abs=1e-13)
    assert dd.window_cell_correlation(w, n_fft, 0) == pytest.approx(1.0, abs=1e-14)
    assert dd.window_cell_correlation(w, n_fft, 2) == pytest.approx(dd.window_cell_correlation(w, n_fft, -2), abs=1e-14)


def test_closed_forms_hann_rectangular_and_zero_padding():
    """Hann (periodic, n_fft = N): w^2 = 3/8 - cos(theta)/2 + cos(2 theta)/8 => |C| = 2/3, 1/6, 0, 0 at lags 1, 2, 3, 4 (EXACT, N > 4).
    Rectangular n_fft = N: 0 for every lag != 0 (orthogonal DFT cells). Rectangular zero padded by P: the Dirichlet kernel
    |sin(pi lag N / n_fft)| / (N |sin(pi lag / n_fft)|) (EXACT): P = 2, lag 1 -> ~2/pi."""
    for n in (16, 63, 64):
        h = T.scipy_window("hann", n)
        got = [dd.window_cell_correlation(h, n, L) for L in (1, 2, 3, 4)]
        assert got == pytest.approx([2 / 3, 1 / 6, 0.0, 0.0], abs=1e-14)
        r = [dd.window_cell_correlation(np.ones(n), n, L) for L in range(1, 6)]
        assert max(r) <= 1e-14
    n = 64
    for pad in (2, 4):
        c = dd.window_cell_correlation(np.ones(n), pad * n, 1)
        assert c == pytest.approx(abs(math.sin(math.pi * n / (pad * n)) / (n * math.sin(math.pi / (pad * n)))), rel=1e-12)
    assert dd.window_cell_correlation(np.ones(n), 2 * n, 1) == pytest.approx(2 / math.pi, rel=2e-3)
    for bad in (dict(window=np.ones(8), n_fft=4, lag=1), dict(window=np.ones(8), n_fft=8, lag=1.5), dict(window=np.zeros(8), n_fft=8, lag=1),
                dict(window=np.ones((2, 2)), n_fft=8, lag=1)):
        with pytest.raises(dd.Stage8Refusal):
            dd.window_cell_correlation(**bad)


# ================================================================================================= predicted training-window correlation
def brute_training(axes, n_train, n_guard, pfa):
    """O2: explicit double loop. axes: sequence of (window, n_fft); returns (N, VIF, max CUT-training power correlation)."""
    nd = len(axes)
    t = (n_train,) * nd if isinstance(n_train, int) else n_train
    g = (n_guard,) * nd if isinstance(n_guard, int) else n_guard
    h = [a + b for a, b in zip(t, g)]
    offs = []
    rngs = [range(-hk, hk + 1) for hk in h]
    import itertools
    for o in itertools.product(*rngs):
        if all(abs(o[a]) <= g[a] for a in range(nd)):
            continue
        offs.append(o)

    def c2(delta):
        v = 1.0
        for a in range(nd):
            v *= corr_oracle(axes[a][0], axes[a][1], delta[a])
        return v * v
    n = len(offs)
    s = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                s += c2(tuple(offs[i][a] - offs[j][a] for a in range(nd)))
    return n, 1.0 + s / n, max(c2(o) for o in offs)


def test_training_correlation_equals_the_brute_force_double_loop_1d_and_2d():
    hann = T.scipy_window("hann", 64)
    tc = dd.training_correlation(((hann, 64),), 8, 2, 1e-2)
    n, vif, cmax = brute_training(((hann, 64),), 8, 2, 1e-2)
    assert tc.n_train == n == 16 and tc.vif == pytest.approx(vif, rel=1e-12) and tc.cut_corr_max == pytest.approx(cmax, abs=1e-15)
    # hand calculation (module docstring): per block of 8 cells 14 ordered pairs at lag 1 (4/9) and 12 at lag 2 (1/36); two blocks 6 cells apart
    assert vif == pytest.approx(1 + 2 * (14 * 4 / 9 + 12 / 36) / 16, rel=1e-12) == pytest.approx(1.8194444, rel=1e-6)
    assert tc.n_eff == pytest.approx(16 / vif, rel=1e-12)
    alpha = 16 * (1e-2 ** (-1 / 16) - 1)
    assert tc.alpha == pytest.approx(alpha, rel=1e-12)
    assert tc.pfa_moment_matched == pytest.approx((1 + alpha / tc.n_eff) ** (-tc.n_eff), rel=1e-12) and not tc.ok and len(tc.reasons) == 1
    # 2-D separable, small: train (2, 1) beyond guard (1, 2), different windows and zero padding
    w1, w2 = T.scipy_window("blackman", 32), T.scipy_window("hamming", 63)
    for nf in ((32, 63), (64, 63), (32, 126)):
        axes = ((w1, nf[0]), (w2, nf[1]))
        tc2 = dd.training_correlation(axes, (2, 1), (1, 2), 1e-3)
        n2, vif2, cmax2 = brute_training(axes, (2, 1), (1, 2), 1e-3)
        assert tc2.n_train == n2 and tc2.vif == pytest.approx(vif2, rel=1e-10) and tc2.cut_corr_max == pytest.approx(cmax2, abs=1e-14)


def test_rectangular_unpadded_window_has_no_correlation_and_padding_or_a_small_guard_create_it():
    r = np.ones(64)
    tc = dd.training_correlation(((r, 64), (r, 64)), (3, 3), (1, 1), 1e-2)
    assert tc.vif == pytest.approx(1.0, abs=1e-12) and tc.cut_corr_max <= 1e-28 and tc.ok and tc.reasons == ()
    assert tc.pfa_moment_matched == pytest.approx(1e-2, rel=1e-9) and tc.n_train == 9 * 9 - 3 * 3          # N_eff = N: exact up to rounding
    tp = dd.training_correlation(((r, 128), (r, 64)), (3, 3), (1, 1), 1e-2)          # zero padding x2 along axis 0 correlates adjacent cells
    assert not tp.ok and tp.vif > 1.5 and tp.reasons
    h = T.scipy_window("hann", 64)
    g0 = dd.training_correlation(((h, 64),), 8, 0, 1e-2)
    assert g0.cut_corr_max == pytest.approx((2 / 3) ** 2, rel=1e-12) and g0.pfa_moment_matched is None            # power correlation |C(1)|^2 = 4/9
    g1 = dd.training_correlation(((h, 64),), 8, 1, 1e-2)
    assert g1.cut_corr_max == pytest.approx((1 / 6) ** 2, rel=1e-12) and g1.pfa_moment_matched is None             # nearest training cell at lag 2: 1/36 > 0.01
    assert len(g1.reasons) == 2 and any("CUT is correlated" in r for r in g1.reasons) and any("training cells are correlated" in r for r in g1.reasons)
    assert dd.training_correlation(((h, 64),), 8, 2, 1e-2).reasons[0].startswith("the training cells are correlated")      # guard 2: only the VIF reason
    g2 = dd.training_correlation(((h, 64),), 8, 2, 1e-2)
    assert g2.cut_corr_max <= 1e-28 and g2.pfa_moment_matched is not None                                          # lag >= 3: exactly uncorrelated
    for bad in (dict(axes=(), n_train=1, n_guard=0), dict(axes=((r, 64),), n_train=0, n_guard=1), dict(axes=((r, 64),), n_train=2, n_guard=-1)):
        with pytest.raises(dd.Stage8Refusal):
            dd.training_correlation(bad["axes"], bad["n_train"], bad["n_guard"], 1e-2)
    with pytest.raises(dd.Stage8Refusal) as ei:
        dd.training_correlation(((r, 64),), 2, 1, 1.5)
    assert ei.value.parameter == "pfa"


def test_moment_matched_pfa_against_monte_carlo_on_windowed_white_noise():
    """O3 + EMPIRICAL. 20 000 independent white complex records, N = 64, periodic Hann, CA-CFAR with 8 + 8 training cells and 2 guard cells.
    Design P_fa 0.01; the training cells are correlated (VIF 1.82, N_eff 8.8) so the measured rate is NOT the design value: ~0.0148 against the
    moment-matched MODEL value 0.01544 (the Gamma approximation is not exact; EMPIRICAL margin: measured / model in [0.90, 1.05], and far from
    the design value). Standard error from the between-record scatter: ~1 %. With NO guard cell the CUT is correlated with its neighbours:
    the model is withheld (None) and the measured rate drops BELOW the design value (0.006)."""
    rng = np.random.default_rng(20261127)
    n, rows = 64, 20000
    w = T.scipy_window("hann", n)
    x = (rng.standard_normal((rows, n)) + 1j * rng.standard_normal((rows, n))) / math.sqrt(2)
    p = np.abs(np.fft.fft(x * w, axis=1)) ** 2
    for guard in (2, 0):
        res = cf.ca_cfar(p, (0, 8), (0, guard), 1e-2)
        rate = res.detections.sum(axis=1) / res.evaluated.sum(axis=1)
        mean, se = float(rate.mean()), float(rate.std(ddof=1) / math.sqrt(rows))
        tc = dd.training_correlation(((w, n),), 8, guard, 1e-2)
        if guard == 2:
            assert tc.pfa_moment_matched == pytest.approx(0.015443, abs=2e-6)
            assert 0.90 <= mean / tc.pfa_moment_matched <= 1.05 and mean > 1.3e-2 and (mean - 1e-2) / se > 20      # design value NOT recovered
        else:
            assert tc.pfa_moment_matched is None and mean < 0.7e-2 and (1e-2 - mean) / se > 20


# =============================================================================================================== measured data check
def test_noise_check_consistent_on_iid_circular_exponential_cells_and_rejects_each_violation(rect_base):
    shape = rect_base.values.shape
    mask = np.array(rect_base.valid)
    ok = dd.noise_hypotheses_check(with_cells(rect_base, iid_cells(shape, 11)), mask)
    assert ok.status == "CONSISTENT" and ok.reasons == () and ok.n_cells == shape[0] * shape[1]
    assert abs(ok.cv - 1.0) <= ok.cv_tol and ok.circularity <= ok.circularity_tol and ok.cv_tol == pytest.approx(5 / math.sqrt(ok.n_cells))
    assert all(v <= ok.lag_tol[k] for k, v in ok.lag_correlation.items()) and set(ok.lag_correlation) == {(a, l) for a in (0, 1) for l in (1, 2, 3)}
    assert ok.circularity_tol == pytest.approx(math.sqrt(2 * math.log(1e6) / ok.n_cells), rel=1e-12)
    r = np.random.default_rng(5)
    # (a) not circular: purely real Gaussian cells
    real_cells = r.standard_normal(shape) * 1.0
    bad = dd.noise_hypotheses_check(with_cells(rect_base, real_cells), mask)
    assert bad.status == "REJECTED" and any("not circular" in x for x in bad.reasons)
    # (b) not exponential: circular but heavy-tailed power (log-normal magnitude)
    heavy = np.exp(1.0 * r.standard_normal(shape)) * np.exp(2j * np.pi * r.random(shape))
    bad = dd.noise_hypotheses_check(with_cells(rect_base, heavy), mask)
    assert bad.status == "REJECTED" and any("not exponential" in x for x in bad.reasons) and bad.cv > 1.5
    # (b2) a MILDLY non-exponential power (Gamma shape 1.4, CV = 0.845: 10 standard errors from 1): only the CV check can see it
    gam = np.sqrt(r.gamma(1.4, 1 / 1.4, size=shape)) * np.exp(2j * np.pi * r.random(shape))
    mild = dd.noise_hypotheses_check(with_cells(rect_base, gam), mask)
    assert mild.status == "REJECTED" and len(mild.reasons) == 1 and "not exponential" in mild.reasons[0] and abs(mild.cv - 0.845) < 0.03
    # (c) correlated along range (smoothing kernel) -> lag checks along axis 1
    c = iid_cells(shape, 12)
    c = c.copy()
    c[:, 1:] = 0.8 * c[:, 1:] + 0.6 * c[:, :-1]
    bad = dd.noise_hypotheses_check(with_cells(rect_base, c), mask)
    assert bad.status == "REJECTED" and any("axis 1 at lag 1" in x for x in bad.reasons) and bad.lag_correlation[(1, 1)] > 0.4
    # (d) level not homogeneous along range (coloured): a x4 power ramp
    ramp = iid_cells(shape, 13) * np.sqrt(1.0 + 3.0 * np.arange(shape[1]) / shape[1])[None, :]
    bad = dd.noise_hypotheses_check(with_cells(rect_base, ramp), mask)
    assert bad.status == "REJECTED" and any("not homogeneous along axis 1" in x for x in bad.reasons)
    # (e) a target inside the declared region
    t = iid_cells(shape, 14)
    t[10, 20] = 40.0
    bad = dd.noise_hypotheses_check(with_cells(rect_base, t), mask)
    assert bad.status == "REJECTED"
    # (f) too few cells: NOT_EVALUATED (never CONSISTENT by default)
    few = np.zeros(shape, dtype=bool)
    few[:5, :5] = True
    nev = dd.noise_hypotheses_check(with_cells(rect_base, iid_cells(shape, 15)), few)
    assert nev.status == "NOT_EVALUATED" and nev.n_cells == 25
    zero = dd.noise_hypotheses_check(with_cells(rect_base, np.zeros(shape)), mask)
    assert zero.status == "REJECTED" and "identically zero" in zero.reasons[0]
    for badmask in (np.zeros((2, 2), dtype=bool), mask.astype(int), None):
        with pytest.raises(dd.Stage8Refusal) as ei:
            dd.noise_hypotheses_check(rect_base, badmask)
        assert ei.value.parameter == "noise_mask"
    with pytest.raises(dd.Stage8Refusal):
        dd.noise_hypotheses_check("map", mask)
    # invalid cells (a real map's DC column) are dropped from the declared region
    rm_real = noise_map("rectangular", "rectangular", 4, real=True)
    full = np.ones(rm_real.values.shape, dtype=bool)
    assert dd.noise_hypotheses_check(rm_real, full).n_cells == int(rm_real.valid.sum()) < full.sum()


def test_measured_window_correlation_equals_the_predicted_one_and_rectangular_is_clean():
    """Hann: the measured adjacent-cell correlation of windowed white noise equals the PREDICTED window correlation 2/3, 1/6, 0 along both axes
    (a sample correlation of n_pairs pairs has standard error ~1/sqrt(n_pairs): tolerance 5 /sqrt(n_pairs)); rectangular: below the 3.7/sqrt(n)
    tolerance and CONSISTENT; the Hann map is REJECTED by the data check as well as by the prediction."""
    hn = noise_map("hann", "hann", 21)
    nc = dd.noise_hypotheses_check(hn, np.array(hn.valid))
    n = nc.n_cells
    for axis in (0, 1):
        w = hn.window_doppler if axis == 0 else hn.window_range
        nf = hn.n_fft_doppler if axis == 0 else hn.n_fft_range
        for lag in (1, 2, 3):
            assert nc.lag_correlation[(axis, lag)] == pytest.approx(dd.window_cell_correlation(w, nf, lag), abs=5 / math.sqrt(n))
    assert nc.status == "REJECTED" and any("axis 0 at lag 1" in x for x in nc.reasons)
    rc = noise_map("rectangular", "rectangular", 22)
    nr = dd.noise_hypotheses_check(rc, np.array(rc.valid))
    assert nr.status == "CONSISTENT", nr.reasons
    # zero padding x2 of a rectangular range window: lag-1 correlation 2/pi measured and predicted, rejected
    zp = noise_map("rectangular", "rectangular", 23, n_fft_range=2 * T.K)
    nz = dd.noise_hypotheses_check(zp, np.array(zp.valid))
    assert nz.lag_correlation[(1, 1)] == pytest.approx(dd.window_cell_correlation(np.ones(T.K), 2 * T.K, 1), abs=0.02) and nz.status == "REJECTED"


# ===================================================================================================================== CA-CFAR on the map
def brute_cfar(power, valid, nt, ng, pfa):
    """O2: direct loops. Returns (evaluated, threshold); the window must fit and hold only valid cells ('not_evaluated' policy)."""
    h = (nt[0] + ng[0], nt[1] + ng[1])
    n_nom = (2 * h[0] + 1) * (2 * h[1] + 1) - (2 * ng[0] + 1) * (2 * ng[1] + 1)
    alpha = n_nom * (pfa ** (-1.0 / n_nom) - 1.0)
    ev = np.zeros(power.shape, dtype=bool)
    thr = np.full(power.shape, np.nan)
    for i in range(power.shape[0]):
        for j in range(power.shape[1]):
            if not (h[0] <= i < power.shape[0] - h[0] and h[1] <= j < power.shape[1] - h[1]) or not valid[i, j]:
                continue
            tot, ok = 0.0, True
            for di in range(-h[0], h[0] + 1):
                for dj in range(-h[1], h[1] + 1):
                    if abs(di) <= ng[0] and abs(dj) <= ng[1]:
                        continue
                    if not valid[i + di, j + dj]:
                        ok = False
                    tot += power[i + di, j + dj]
            if ok:
                ev[i, j], thr[i, j] = True, alpha * tot / n_nom
    return ev, thr


@pytest.mark.parametrize("real", [False, True])
def test_map_cfar_equals_the_brute_force_loops_including_invalid_columns(real):
    base = noise_map("rectangular", "rectangular", 31, m=24, real=real)
    cells = iid_cells(base.values.shape, 32)
    mp = with_cells(base, cells)
    nt, ng = (2, 3), (1, 1)
    det = dd.ca_cfar_map(mp, n_train=nt, n_guard=ng, pfa=1e-3)
    ev, thr = brute_cfar(mp.power, np.array(mp.valid), nt, ng, 1e-3)
    assert np.array_equal(det.evaluated, ev) and det.status == "EVALUATED"
    assert np.allclose(det.cfar.threshold[ev], thr[ev], rtol=1e-12, atol=0)                 # prefix sums of O(1) cells: ~1e-14 relative
    assert np.array_equal(det.detections, ev & (mp.power > np.nan_to_num(thr, nan=np.inf)))
    assert det.cfar.n_train_nominal == 7 * 9 - 3 * 3 and det.n_train == nt and det.n_guard == ng and det.edge == "not_evaluated"
    if real:
        assert not det.evaluated[:, 0].any() and not det.evaluated[:, 1:1 + 3 + 1 + 0].any()          # DC column invalid: cells whose window touches it NOT_EVALUATED
        assert not det.detections[:, 0].any()


def test_a_planted_target_is_detected_at_its_cell_and_clustered_and_a_far_pair_gives_two_targets():
    base = noise_map("rectangular", "rectangular", 41, m=32)
    cells = iid_cells(base.values.shape, 42)
    cells[16, 20] = 30.0                                          # |z|^2 = 900 against an exponential(1) background, design P_fa 1e-3: threshold ~ 17
    cells[8, 45] = 25.0 * np.exp(0.3j)
    mp = with_cells(base, cells)
    det = dd.ca_cfar_map(mp, n_train=(4, 4), n_guard=(1, 1), pfa=1e-4, noise_mask=np.array(mp.valid))
    tg = {(t.row, t.col): t for t in det.targets}
    assert (16, 20) in tg and (8, 45) in tg and tg[(16, 20)].amplitude_v == pytest.approx(30.0) and tg[(16, 20)].power_v2 == pytest.approx(900.0)
    assert det.targets[0].power_v2 >= det.targets[1].power_v2
    t = tg[(16, 20)]
    assert t.range_m == pytest.approx(mp.range_m[20]) and t.velocity_mps == pytest.approx(mp.velocity_mps[16]) and t.doppler_hz == pytest.approx(mp.doppler_hz[16])
    assert not t.training_contaminated and t.ratio_to_noise == pytest.approx(900.0 / det.cfar.noise_estimate[16, 20]) and t.ratio_to_noise > 100
    assert t.input_certified is False and not det.input_certified and any("input_certified = False" in w for w in det.warnings)
    assert det.n_detections >= 2 and t.cluster_cells == 1               # the planted cell is its own cluster (cells were set directly, no leakage)


def test_cell_averaging_masking_in_exact_arithmetic_and_the_contamination_flag():
    """O4. Constant background power 1 (deterministic, so every sum is exact): CUT power 100, N = 7*7-3*3 = 40 training cells, design P_fa 1e-2:
    alpha = 40 (1e-2^(-1/40) - 1) = 4.99.. A strong neighbour of power 1e4 inside the window raises the mean to (1e4 + 39)/40 = 251 and the
    threshold to 1251 > 100: the weak target is MASKED (the known CA-CFAR limitation, never hidden); the strong target stays detected and carries
    training_contaminated = True when the weak one is also detected (here: both strong)."""
    base = noise_map("rectangular", "rectangular", 51, m=32)
    shape = base.values.shape
    p = np.ones(shape)
    p[16, 30] = 100.0
    alone = dd.ca_cfar_map(with_cells(base, np.sqrt(p)), n_train=(2, 2), n_guard=(1, 1), pfa=1e-2)
    n_nom = (2 * 3 + 1) ** 2 - (2 * 1 + 1) ** 2
    alpha = n_nom * (1e-2 ** (-1.0 / n_nom) - 1.0)
    assert alone.cfar.n_train_nominal == n_nom == 40 and alone.cfar.alpha[16, 30] == pytest.approx(alpha, rel=1e-12)
    assert alone.cfar.threshold[16, 30] == pytest.approx(alpha * 1.0, rel=1e-12) and alone.detections[16, 30] and alone.n_detections == 1
    q = p.copy()
    q[16, 33] = 1.0e4                                              # 3 cells away: inside the training window (half-width 3), outside the guard (1)
    masked = dd.ca_cfar_map(with_cells(base, np.sqrt(q)), n_train=(2, 2), n_guard=(1, 1), pfa=1e-2)
    mean = (1.0e4 + (n_nom - 1) * 1.0) / n_nom                      # the CUT itself (guard) is not in its training sum: 1 strong + 39 unit cells
    assert masked.cfar.threshold[16, 30] == pytest.approx(alpha * mean, rel=1e-12) and alpha * mean > 100.0
    assert not masked.detections[16, 30]                             # the weak target is MASKED
    assert masked.detections[16, 33] and len(masked.targets) == 1
    both = q.copy()
    both[16, 30] = 1.0e4
    two = dd.ca_cfar_map(with_cells(base, np.sqrt(both)), n_train=(2, 2), n_guard=(1, 1), pfa=1e-2)
    assert len(two.targets) == 2 and all(t.training_contaminated for t in two.targets) and any("MASKING" in w for w in two.warnings)
    # distance > guard + n_train removes the effect (exact: the strong cell leaves the window)
    far = p.copy()
    far[16, 36] = 1.0e4                                              # 6 cells away > half-width 3
    f = dd.ca_cfar_map(with_cells(base, np.sqrt(far)), n_train=(2, 2), n_guard=(1, 1), pfa=1e-2)
    assert f.detections[16, 30] and f.detections[16, 36] and not any(t.training_contaminated for t in f.targets)
    # a neighbour inside the guard window is NOT in the training sum
    g = p.copy()
    g[16, 31] = 1.0e4
    gg = dd.ca_cfar_map(with_cells(base, np.sqrt(g)), n_train=(2, 2), n_guard=(1, 1), pfa=1e-2)
    assert gg.detections[16, 30] and gg.cfar.threshold[16, 30] == pytest.approx(alpha * 1.0, rel=1e-12)


def brute_footprint(power, det, evaluated, nt, ng, alpha, noise_estimate):
    """O: the masking footprint by explicit loops over the training offsets (independent of dsp_detect's correlate-based evaluation)."""
    h = (nt[0] + ng[0], nt[1] + ng[1])
    floor = np.full(power.shape, np.nan)
    loss = np.full(power.shape, np.nan)
    n = (2 * h[0] + 1) * (2 * h[1] + 1) - (2 * ng[0] + 1) * (2 * ng[1] + 1)
    for i in range(power.shape[0]):
        for j in range(power.shape[1]):
            if not evaluated[i, j]:
                continue
            pd = 0.0
            for di in range(-h[0], h[0] + 1):
                for dj in range(-h[1], h[1] + 1):
                    if abs(di) <= ng[0] and abs(dj) <= ng[1]:
                        continue
                    if det[i + di, j + dj]:
                        pd += power[i + di, j + dj]
            s = noise_estimate[i, j] * n
            floor[i, j] = alpha[i, j] * pd / n
            loss[i, j] = 0.0 if pd == 0.0 else (math.inf if s - pd <= 0 else 10 * math.log10(s / (s - pd)))
    return floor, loss


def test_mr02_masking_footprint_equals_the_brute_force_loops_and_never_exceeds_the_threshold(rect_base):
    """MR-02, part (i): EXACT arithmetic. A seeded exponential background with strong cells; floor = alpha P_D / N and the threshold rise
    10 log10(S / (S - P_D)) against explicit loops (rel 1e-9: the prefix sums of dsp_cfar and the direct correlation differ by rounding only);
    invariants: threshold >= floor everywhere (S >= P_D for non-negative cells), loss >= 0, risk == (loss > tol) | elevated."""
    shape = rect_base.values.shape
    rng = np.random.default_rng(91)
    p = rng.exponential(1.0, size=shape)
    for (i, j, v) in ((10, 12, 1e4), (10, 15, 3e2), (20, 40, 5e3), (21, 41, 4e3), (5, 30, 2e2)):
        p[i, j] = v
    mp = with_cells(rect_base, np.sqrt(p) * np.exp(0.3j))
    nt, ng = (2, 2), (1, 1)
    det = dd.ca_cfar_map(mp, n_train=nt, n_guard=ng, pfa=1e-3)
    ref_floor, ref_loss = brute_footprint(mp.power, det.detections, det.evaluated, nt, ng, det.cfar.alpha, det.cfar.noise_estimate)
    ev = det.evaluated
    assert det.n_detections >= 5 and ev.sum() > 1000
    np.testing.assert_allclose(det.masking_floor_v2[ev], ref_floor[ev], rtol=1e-9, atol=0.0)
    fin = ev & np.isfinite(ref_loss)
    np.testing.assert_allclose(det.masking_loss_db[fin], ref_loss[fin], rtol=1e-9, atol=1e-9)
    assert np.all(np.isnan(det.masking_floor_v2[~ev])) and np.all(np.isnan(det.masking_loss_db[~ev])) and not det.masking_risk[~ev].any()
    assert np.all(det.cfar.threshold[ev] >= det.masking_floor_v2[ev] * (1 - 1e-9)) and np.all(det.masking_loss_db[ev] >= 0.0)
    assert np.array_equal(det.masking_risk, ev & ((np.nan_to_num(det.masking_loss_db, nan=0.0) > dd.MASK_LOSS_DB) | det.background_elevated))
    assert det.n_masking_risk_undetected == int(np.count_nonzero(det.masking_risk & ~det.detections)) > 0
    assert det.n_masking_risk == int(np.count_nonzero(det.masking_risk)) > det.n_masking_risk_undetected      # detected cells in the footprint exist too
    for arr in (det.masking_floor_v2, det.masking_loss_db, det.masking_risk, det.background_elevated):
        assert not arr.flags.writeable
    assert any("MASKING-RISK" in w for w in det.warnings) and "masking footprint" in det.report()


def test_mr02_a_completely_masked_weak_target_is_flagged_by_the_footprint_not_by_training_contaminated():
    """MR-02, the reviewer's defect in exact arithmetic (the existing test, extended): constant background 1, CUT power 100, strong cell 1e4
    three cells away inside the window (N = 40, P_fa 1e-2): the weak target is MASKED, the list holds ONE target, training_contaminated is
    False BY CONSTRUCTION, and before MR-02 nothing said that a target could be missing. Now: floor = alpha 1e4 / 40 = 1247 > 100 (the weak
    target can never be detected), loss = 10 log10((1e4 + 39) / 39), risk at the weak cell, a MASKING-RISK warning and a report line."""
    base = noise_map("rectangular", "rectangular", 51, m=32)
    p = np.ones(base.values.shape)
    p[16, 33] = 1.0e4
    weak = p.copy()
    weak[16, 30] = 100.0
    det = dd.ca_cfar_map(with_cells(base, np.sqrt(weak)), n_train=(2, 2), n_guard=(1, 1), pfa=1e-2)
    n_nom = 40
    alpha = n_nom * (1e-2 ** (-1.0 / n_nom) - 1.0)
    assert not det.detections[16, 30] and len(det.targets) == 1 and (det.targets[0].row, det.targets[0].col) == (16, 33)
    assert not det.targets[0].training_contaminated                                               # the flag cannot see a fully masked target
    assert det.masking_floor_v2[16, 30] == pytest.approx(alpha * 1.0e4 / n_nom, rel=1e-12) and det.masking_floor_v2[16, 30] > 100.0
    assert det.masking_loss_db[16, 30] == pytest.approx(10 * math.log10((1.0e4 + 39.0) / 39.0), rel=1e-12)
    assert det.masking_risk[16, 30] and det.n_masking_risk_undetected > 0 and det.n_masking_risk >= det.n_masking_risk_undetected
    risk_warns = [w for w in det.warnings if w.startswith("MASKING-RISK")]
    assert len(risk_warns) == 1 and "WITHOUT any flag" in risk_warns[0] and "training_contaminated" in risk_warns[0]
    assert "masking footprint" in det.report() and "WITHOUT a flag" in det.report() and "PARTIAL masking only" in det.report()
    assert "PARTIAL masking" in dd.__doc__ and "masked completely is NOT in `targets`" in dd.__doc__
    assert any("PARTIAL masking" in a for a in det.assumptions)
    # the same weak target 6 cells away (outside the window): detected, loss 0, no risk at its cell
    far = weak.copy()
    far[16, 33] = 1.0
    far[16, 36] = 1.0e4
    f = dd.ca_cfar_map(with_cells(base, np.sqrt(far)), n_train=(2, 2), n_guard=(1, 1), pfa=1e-2)
    assert f.detections[16, 30] and f.masking_loss_db[16, 30] == 0.0 and not f.masking_risk[16, 30] and f.masking_floor_v2[16, 30] == 0.0
    t = next(t for t in f.targets if (t.row, t.col) == (16, 30))
    assert t.masking_loss_db == 0.0
    # a target whose window holds the strong one but that is still detected carries the loss number (PARTIAL masking, quantified)
    both = p.copy()
    both[16, 30] = 1.0e4
    two =dd.ca_cfar_map(with_cells(base, np.sqrt(both)), n_train=(2, 2), n_guard=(1, 1), pfa=1e-2)
    tw = {(t.row, t.col): t for t in two.targets}
    assert tw[(16, 30)].training_contaminated and tw[(16, 30)].masking_loss_db == pytest.approx(10 * math.log10((1.0e4 + 39.0) / 39.0), rel=1e-12)
    # no detection at all: nothing flagged, no warning
    quiet = dd.ca_cfar_map(with_cells(base, np.ones(base.values.shape)), n_train=(2, 2), n_guard=(1, 1), pfa=1e-2)
    assert quiet.n_detections == 0 and quiet.n_masking_risk == 0 and not any("MASKING" in w for w in quiet.warnings)
    assert np.all(quiet.masking_loss_db[quiet.evaluated] == 0.0) and np.all(quiet.masking_floor_v2[quiet.evaluated] == 0.0)


def _two_tone_noise_record(strong, weak, noise_v2, m=32, seed=5):
    n = np.arange(T.MS)[None, :]
    mm = np.arange(m)[:, None]
    z = 0
    for (a, k0, d0) in (strong, weak):
        th = 2 * np.pi * ((-k0 * T.FS / T.K) * (n - T.JLO) / T.FS + (d0 / (m * T.T_REP)) * mm * T.T_REP) + 0.3
        z = z + a * np.exp(1j * th)
    r = np.random.default_rng(seed)
    z = z + (r.standard_normal(z.shape) + 1j * r.standard_normal(z.shape)) * math.sqrt(noise_v2 / 2)
    return R.from_arrays(z.reshape(-1), T.FS)


def test_mr02_sidelobe_skirt_masks_a_weak_target_with_the_rectangular_window_and_the_footprint_says_so():
    """MR-02, part (ii), the reviewer's map scenario: complex noise 1e-4 V^2, strong off-grid tone 10 V, weak tone 0.02 V (-54 dB) 14 range
    cells away on the same Doppler row, CFAR (3,3)/(2,2), P_fa 1e-6. The rectangular window leaks ~ 10 / (pi 14) = 0.23 V there (-33 dB):
    the weak target is missing, `training_contaminated` is False, and before MR-02 NOTHING said so. The footprint (elevated background) flags the
    weak cell and warns; Hann and Blackman detect the weak target (EMPIRICAL scenario; the cell is read from the Blackman detection)."""
    rec = _two_tone_noise_record((10.0, 10.4, 3.4), (0.02, 24.4, 3.4), 1e-4)
    out = {}
    for wn in ("rectangular", "hann", "blackman"):
        mp = T.build(rec, window_range=wn, window_doppler=wn)
        out[wn] = (mp, dd.ca_cfar_map(mp, n_train=(3, 3), n_guard=(2, 2), pfa=1e-6))
    bl = out["blackman"][1]
    cells = {(t.row, t.col): t for t in bl.targets}
    strong_cell = max(cells, key=lambda c: cells[c].power_v2)
    weak_cell = next(c for c in cells if c != strong_cell)
    assert abs(cells[weak_cell].amplitude_v / cells[strong_cell].amplitude_v) < 0.01 and weak_cell[0] == strong_cell[0]
    assert weak_cell in {(t.row, t.col) for t in out["hann"][1].targets}                         # Hann also finds it
    mr, dr_ = out["rectangular"]
    assert len(dr_.targets) == 1 and (dr_.targets[0].row, dr_.targets[0].col) == strong_cell and not dr_.detections[weak_cell]
    assert not any(t.training_contaminated for t in dr_.targets)                                 # the old flag is blind to this
    assert dr_.cfar.threshold[weak_cell] > 0.02 ** 2 * 100                                        # the sensitivity limit is far above the weak target (EXACT reason)
    assert dr_.masking_risk[weak_cell] and dr_.background_elevated[weak_cell] and dr_.n_masking_risk_undetected > 0
    assert dr_.background_reference_v2 is not None and dr_.cfar.noise_estimate[weak_cell] > 10 * 1e-4 / (T.K * 32)
    assert any(w.startswith("MASKING-RISK") and "elevated background" in w for w in dr_.warnings)
    assert "masking footprint" in dr_.report()
    assert not out["blackman"][1].masking_risk[weak_cell]                                         # Blackman: skirt below the noise there, no flag at that cell


@pytest.mark.parametrize("wr,wd", [("rectangular", "rectangular"), ("hann", "hann"), ("blackman", "hamming")])
def test_mr02_a_homogeneous_noise_only_map_is_not_flagged_beyond_the_modelled_rate(wr, wd):
    """MR-02: false flags of the elevated-background test (ELEV_P = 1e-6 per cell, DESIGN under the MODEL Gamma law of the estimate with shape
    N_eff) on 40 seeded noise-only maps of unit variance (1170 evaluated cells each). The moment matching is approximate and the cells are
    correlated, so the rate is EMPIRICAL: the bound is 1e-4 (100 x design; measured value in the notes). A MASKING-RISK warning on a map
    WITHOUT any detection could only come from an elevated cell: it must be rare (<= 5 % of the maps)."""
    tot = fl = warned = clean = 0
    for s in range(40):
        det = dd.ca_cfar_map(noise_map(wr, wd, 1000 + s), n_train=(3, 3), n_guard=(2, 2), pfa=1e-6)
        tot += det.cfar.n_evaluated
        fl += int(det.background_elevated.sum())
        if det.n_detections == 0:                      # (windowed correlated noise gives a rare detection at 1e-6: counted separately)
            clean += 1
            warned += int(any("MASKING-RISK" in w for w in det.warnings))
        assert det.background_reference_v2 == pytest.approx(det.cfar.noise_estimate[det.evaluated].mean(), rel=0.25)   # unit variance: the reference is its level
    assert fl / tot <= 1e-4, fl / tot
    assert clean >= 36 and warned <= 0.05 * clean


def test_mr02_elevated_background_refusals_and_not_evaluated_cases(rect_base):
    mp = with_cells(rect_base, iid_cells(rect_base.values.shape, 71))
    det = dd.ca_cfar_map(mp, n_train=(3, 3), n_guard=(1, 1), pfa=1e-2)
    for bad in (0.0, 1.0, -1.0, True):
        with pytest.raises(dd.Stage8Refusal) as ei:
            dd.elevated_background(det.cfar, det.training_correlation, p=bad)
        assert ei.value.parameter == "p"
    # too few evaluated cells: NOT_EVALUATED (nothing flagged, reference None), never a silent zero
    none_ev = dd.ca_cfar_map(dataclasses.replace(mp, valid=np.zeros(mp.values.shape, dtype=bool)), n_train=(3, 3), n_guard=(1, 1), pfa=1e-2)
    assert none_ev.background_reference_v2 is None and not none_ev.background_elevated.any() and none_ev.n_masking_risk == 0
    with pytest.raises(dd.Stage8Refusal) as ei:
        dd.masking_footprint(mp, det.cfar, (3, 3), (1, 1), tol_db=-1.0)
    assert ei.value.parameter == "tol_db"
    with pytest.raises(dd.Stage8Refusal) as ei:
        dd.masking_footprint(mp, dd.ca_cfar_map(mp, n_train=(3, 3), n_guard=(1, 1), pfa=1e-2).cfar, (3, 3), (1, 1), tol_db=float("nan"))
    assert ei.value.parameter == "tol_db"


def test_mr05_the_vif_policy_tolerance_changes_the_moment_matched_pfa_by_about_three_percent_at_n16():
    """MR-05. VIF - 1 <= 0.05 (POLICY) at N = 16, P_fa = 1e-2: (1 + alpha / N_eff)^(-N_eff) / P_fa - 1 with N_eff = N / 1.05 is +3.04 %
    (computed from the closed form with dsp_cfar.ca_cfar_alpha), 1.3 % at N = 40: the comment said ~ 2 %."""
    assert dd.VIF_TOL == 0.05
    for n, expect in ((16, 0.0304), (40, 0.0128), (64, 0.0081)):
        a = cf.ca_cfar_alpha(n, 1e-2)
        ne = n / (1.0 + dd.VIF_TOL)
        assert (1.0 + a / ne) ** (-ne) / 1e-2 - 1.0 == pytest.approx(expect, abs=6e-5)


def test_design_pfa_status_is_checked_not_assumed(rect_base, hann_base):
    shape = rect_base.values.shape
    iid = with_cells(rect_base, iid_cells(shape, 61))
    mask = np.array(rect_base.valid)
    # (1) rectangular, unpadded, iid cells, noise region declared and consistent -> the design value may be quoted (as MODEL)
    ok = dd.ca_cfar_map(iid, n_train=(4, 4), n_guard=(1, 1), pfa=1e-2, noise_mask=mask)
    assert ok.pfa_design_status == "EVALUATED" and ok.pfa_design_reasons == () and ok.noise_check.status == "CONSISTENT"
    assert ok.pfa_moment_matched == pytest.approx(1e-2, rel=1e-12) and "design P_fa status: EVALUATED" in ok.report()
    # (2) the same cells WITHOUT a declared noise region: the data check was not made -> NOT_EVALUATED, and the report says so
    nm = dd.ca_cfar_map(iid, n_train=(4, 4), n_guard=(1, 1), pfa=1e-2)
    assert nm.pfa_design_status == "NOT_EVALUATED" and nm.noise_check is None and any("no declared noise-only region" in r for r in nm.pfa_design_reasons)
    assert "NOT tested on data" in nm.report() and "design P_fa status: NOT_EVALUATED" in nm.report()
    # (3) Hann metadata: the window prediction alone makes it NOT_EVALUATED even for iid cells (the status follows the window, not luck)
    hn = dd.ca_cfar_map(with_cells(hann_base, iid_cells(shape, 62)), n_train=(4, 4), n_guard=(1, 1), pfa=1e-2, noise_mask=np.array(hann_base.valid))
    assert hn.pfa_design_status == "NOT_EVALUATED" and any("training cells are correlated" in r for r in hn.pfa_design_reasons)
    assert hn.training_correlation.vif > 1.5 and not hn.training_correlation.ok
    # (4) real noise through a Hann window: predicted AND measured rejections
    hn2 = dd.ca_cfar_map(noise_map("hann", "hann", 63), n_train=(4, 4), n_guard=(2, 2), pfa=1e-2, noise_mask=np.array(hann_base.valid))
    assert hn2.pfa_design_status == "NOT_EVALUATED" and hn2.noise_check.status == "REJECTED"
    assert hn2.pfa_moment_matched is not None and hn2.training_correlation.cut_corr_max <= 1e-12            # guard 2 decorrelates the CUT; VIF stays > 1
    # (5) zero padding of the range window correlates the cells
    zp = dd.ca_cfar_map(noise_map("rectangular", "rectangular", 64, n_fft_range=2 * T.K), n_train=(4, 4), n_guard=(1, 1), pfa=1e-2)
    assert zp.pfa_design_status == "NOT_EVALUATED" and not zp.training_correlation.ok


def test_edge_policies_refusals_and_window_larger_than_the_map(rect_base):
    mp = with_cells(rect_base, iid_cells(rect_base.values.shape, 71))
    ne_n = (mp.values.shape[0] - 8) * (mp.values.shape[1] - 8)              # complete windows only (half-width 4 per axis)
    tr = dd.ca_cfar_map(mp, n_train=(3, 3), n_guard=(1, 1), pfa=1e-2, edge="truncate")
    assert mp.values.size >= tr.cfar.n_evaluated > ne_n and tr.cfar.truncated.any() and any("truncate" in w for w in tr.warnings)   # N_eff >= N // 2 only
    ne = dd.ca_cfar_map(mp, n_train=(3, 3), n_guard=(1, 1), pfa=1e-2)
    assert ne.cfar.n_evaluated == (mp.values.shape[0] - 8) * (mp.values.shape[1] - 8) and any("NOT_EVALUATED" in w for w in ne.warnings)
    for kw, param in ((dict(pfa=0.0), "pfa"), (dict(pfa=1.0), "pfa"), (dict(n_train=(1, 2, 3)), "n_train"), (dict(n_guard=(-1, 1)), "n_guard"),
                      (dict(edge="wrap"), "edge"), (dict(n_train=(40, 40)), "power"), (dict(sum_rtol=0.0), "sum_rtol"), (dict(min_train=0, edge="truncate"), "min_train")):
        args = dict(n_train=(3, 3), n_guard=(1, 1), pfa=1e-2)
        args.update(kw)
        with pytest.raises(dd.Stage8Refusal) as ei:
            dd.ca_cfar_map(mp, **args)
        assert ei.value.parameter == param, (kw, ei.value.parameter)
    with pytest.raises(dd.Stage8Refusal) as ei:
        dd.ca_cfar_map("map", n_train=1, n_guard=1, pfa=0.1)
    assert ei.value.parameter == "rdmap"
    huge = np.ones(mp.values.shape)
    huge[10, 10] = 1e9                                               # 180 dB: the prefix-sum rounding bound exceeds sum_rtol -> refused, not silently wrong
    with pytest.raises(dd.Stage8Refusal) as ei:
        dd.ca_cfar_map(with_cells(rect_base, huge), n_train=(3, 3), n_guard=(1, 1), pfa=1e-2)
    assert ei.value.parameter == "sum_rtol"
    mkd = dataclasses.replace(mp, valid=np.zeros(mp.values.shape, dtype=bool))
    none_ev = dd.ca_cfar_map(mkd, n_train=(3, 3), n_guard=(1, 1), pfa=1e-2)
    assert none_ev.status.startswith("NOT_EVALUATED") and none_ev.n_detections == 0 and not none_ev.evaluated.any()


def test_report_lists_the_assumptions_the_scope_and_carried_flags(hann_base):
    det = dd.ca_cfar_map(noise_map("hann", "hann", 81), n_train=(4, 4), n_guard=(2, 2), pfa=1e-2, noise_mask=np.array(hann_base.valid))
    rep = det.report()
    for needle in (SCOPE_TEXT, "independent identically distributed EXPONENTIAL", "training window free of targets", "NOT assumed",
                   "design P_fa status: NOT_EVALUATED", "VIF = ", "measured noise check", "input_certified = False", "NO certified accuracy bound",
                   "clutter is DEFERRED"):
        assert needle in rep, needle
    assert len(det.assumptions) >= 5 and det.label == "SYNTHETIC"


# ======================================================================================================================= measure_pfa
def test_measure_pfa_recovers_the_design_value_only_where_the_hypotheses_hold_and_reports_the_rest_as_empirical():
    """EMPIRICAL (fixed seeds). Rectangular unpadded map: status EVALUATED, the measured rate is within 5 between-record standard errors of the
    design value. Hann map (guard 2): NOT_EVALUATED; the measured rate is ABOVE the design value and within the EMPIRICAL margin [0.90, 1.05] of
    the moment-matched MODEL value (0.0117): the deviation is reported, labelled EMPIRICAL, never explained away."""
    rect = [noise_map("rectangular", "rectangular", s) for s in range(60)]
    pm = dd.measure_pfa(rect, n_train=(4, 4), n_guard=(1, 1), pfa=1e-2, noise_only=True)
    assert pm.label == "EMPIRICAL" and pm.design_status == "EVALUATED" and pm.consistent_fraction >= 0.9
    assert pm.consistent_with_design_5se and abs(pm.z) <= 5 and pm.n_records == 60 and pm.n_false_alarms == round(pm.p_hat * pm.n_cells_evaluated)
    assert pm.p_hat == pytest.approx(1e-2, rel=0.1) and "design hypotheses hold" in pm.note
    hann = [noise_map("hann", "hann", 1000 + s) for s in range(60)]
    ph = dd.measure_pfa(hann, n_train=(4, 4), n_guard=(2, 2), pfa=1e-2, noise_only=True)
    assert ph.design_status == "NOT_EVALUATED" and ph.consistent_fraction == 0.0 and not ph.consistent_with_design_5se and ph.p_hat > 1e-2
    assert ph.pfa_moment_matched is not None and 0.90 <= ph.p_hat / ph.pfa_moment_matched <= 1.05 and "do NOT hold" in ph.note
    assert ph.se_between > 0 and ph.ratio_to_design == pytest.approx(ph.p_hat / 1e-2)


def test_measure_pfa_refusals():
    maps = [noise_map("rectangular", "rectangular", s, m=16) for s in range(10)]
    for val in (False, None, 1, "yes"):
        with pytest.raises(dd.Stage8Refusal) as ei:
            dd.measure_pfa(maps, n_train=(2, 2), n_guard=(1, 1), pfa=1e-2, noise_only=val)
        assert ei.value.parameter == "noise_only"
    with pytest.raises(dd.Stage8Refusal) as ei:
        dd.measure_pfa(maps[:9], n_train=(2, 2), n_guard=(1, 1), pfa=1e-2, noise_only=True)
    assert ei.value.parameter == "maps"
    mixed = maps[:9] + [noise_map("hann", "rectangular", 99, m=16)]
    with pytest.raises(dd.Stage8Refusal) as ei:
        dd.measure_pfa(mixed, n_train=(2, 2), n_guard=(1, 1), pfa=1e-2, noise_only=True)
    assert ei.value.parameter == "maps"
    with pytest.raises(dd.Stage8Refusal) as ei:
        dd.measure_pfa(maps, n_train=(2, 2), n_guard=(1, 1), pfa=2.0, noise_only=True)
    assert ei.value.parameter == "pfa"


# ======================================================================================================== multiple targets: separability
@pytest.mark.parametrize("name,phase,key", [("rectangular", 0.0, "in_phase"), ("rectangular", math.pi / 2, "quadrature"), ("hann", 0.0, "in_phase"),
                                            ("hann", math.pi / 2, "quadrature"), ("blackman", 0.0, "in_phase"), ("blackman", math.pi / 2, "quadrature"),
                                            ("hamming", 0.0, "in_phase")])
def test_separability_thresholds_match_the_mpmath_roots_and_grow_with_the_enbw(name, phase, key):
    """O5: the first root above 0.3 bin of the midpoint curvature of the N -> infinity window transform (mpmath, 30 digits); the finite-N
    value (K = 63, M = 64) differs by O(1/N^2) <= 0.003 bins (tolerance 0.01). Conversions: bins x cell (EXACT)."""
    mp = noise_map(name, name, 91)
    rep = dd.separability(mp)
    oracle = threshold_oracle(name, phase)
    for ax, n in ((rep.range_axis, T.K), (rep.velocity_axis, 64)):
        # tolerance as tests/test_stage8_slowtime: phase 0 -> O(1/N^2) <= 0.01; otherwise the half-sample offset between the record centre (N-1)/2
        # and the periodic window's symmetry centre N/2 moves the root by O(1/N): 8/N bins (EMPIRICAL there: observed 3.3/N)
        tol = 0.01 if phase == 0.0 else 8.0 / n
        assert ax.status[key] == "EVALUATED" and ax.threshold_bins[key] == pytest.approx(oracle, abs=tol) and ax.n_samples == n
        assert ax.threshold_units[key] == pytest.approx(ax.threshold_bins[key] * ax.rayleigh_cell, rel=1e-14)
        assert ax.ratio_to_rayleigh[key] == pytest.approx(ax.threshold_bins[key], rel=1e-14)
        assert ax.enbw_bins == pytest.approx({"rectangular": 1.0, "hann": 1.5, "hamming": 1.36283, "blackman": 1.72676}[name], rel=2e-3)
    assert rep.range_axis.unit == "m" and rep.velocity_axis.unit == "m/s"
    assert rep.range_axis.rayleigh_cell == pytest.approx(mp.range_resolution_m) and rep.velocity_axis.rayleigh_cell == pytest.approx(mp.velocity_resolution_mps)
    assert rep.scope_8_11 == SCOPE_TEXT


def test_separability_table_ordering_and_custom_phases_and_refusals(rect_base):
    ths = {n: dd.separability(noise_map(n, n, 92)).range_axis.threshold_bins["in_phase"] for n in ("rectangular", "hamming", "hann", "blackman")}
    assert ths["rectangular"] < ths["hamming"] < ths["hann"] < ths["blackman"]                           # ordered by the window ENBW (1 < 1.36 < 1.5 < 1.73)
    assert dd.separability(rect_base).range_axis.threshold_bins["in_phase"] == pytest.approx(1.3252, abs=0.005)
    assert dd.separability(rect_base).range_axis.threshold_bins["quadrature"] == pytest.approx(0.8296, abs=0.005)
    pi = dd.separability(rect_base, phases={"opposite": math.pi}).range_axis
    assert pi.status["opposite"] == "NO_THRESHOLD" and pi.threshold_bins["opposite"] is None and pi.threshold_units["opposite"] is None
    with pytest.raises(dd.Stage8Refusal):
        dd.separability(rect_base, phases={})
    with pytest.raises(dd.Stage8Refusal):
        dd.separability("map")


# ============================================================================== Stage 3-5 multi-target scenes (O6)
def phasor_at_centre(z_single, f_b, jlo, jhi):
    """Complex amplitude of a pure tone at the centre of the kept window, by direct numpy projection (no module under test)."""
    n = np.arange(jlo, jhi)
    nc = 0.5 * (jlo + jhi - 1)
    return np.mean(z_single[n] * np.exp(-2j * np.pi * f_b * (n - nc) / FS))


def two_static_scene(delta_cells, rel_phase, amp=1.5, r1=0.5):
    """Two stationary targets of EQUAL beat amplitude with the relative phase `rel_phase` (rad, at the centre of the kept window) set through the
    complex reflection of target 2; returns (plain-array record, [z1, z2, z_total], R2)."""
    r2 = r1 + delta_cells * T.CELL_R
    s1, s2 = T.calibrated(r1, 0.0, amp), T.calibrated(r2, 0.0, amp)
    nrep = 8
    z1 = T.stage5_beat([(r1, 0.0, 1.0, s1)], nrep).reshape(nrep, MS)[3]
    z2 = T.stage5_beat([(r2, 0.0, 1.0, s2)], nrep).reshape(nrep, MS)[3]
    fb1, fb2 = -2 * S_SLOPE * r1 / C_S, -2 * S_SLOPE * r2 / C_S
    meas = np.angle(phasor_at_centre(z2, fb2, T.JLO, T.JHI)) - np.angle(phasor_at_centre(z1, fb1, T.JLO, T.JHI))
    gamma = np.exp(1j * (rel_phase - meas))
    zt = T.stage5_beat([(r1, 0.0, 1.0, s1), (r2, 0.0, gamma, s2)], nrep)
    zt = zt.reshape(nrep, MS)
    after = np.angle(phasor_at_centre(zt[3] - z1, fb2, T.JLO, T.JHI)) - np.angle(phasor_at_centre(z1, fb1, T.JLO, T.JHI))
    assert abs(np.angle(np.exp(1j * (after - rel_phase)))) <= 1e-6                                 # the controlled relative phase is what the scene has
    sup = zt[3] - z1 - T.stage5_beat([(r2, 0.0, gamma, s2)], nrep).reshape(nrep, MS)[3]
    assert np.max(np.abs(sup[T.JLO:T.JHI])) <= 1e-9                                                   # coherent superposition of the Stage 3-5 scene
    return zt, r2


def count_maxima_between(mag, lo, hi):
    inner = mag[lo:hi + 1]
    return int(np.sum((inner[1:-1] > inner[:-2]) & (inner[1:-1] > inner[2:])))


@pytest.mark.parametrize("rel_phase,delta,expect", [(0.0, 1.0, 1), (0.0, 1.7, 2), (math.pi / 2, 0.45, 1), (math.pi / 2, 1.2, 2)])
def test_two_stationary_targets_near_the_resolution_cell_follow_the_predicted_threshold(rel_phase, delta, expect):
    """TG-03 / TG-04 follow-up on a Stage 3-5 scene: two stationary equal targets delta_R = delta x c/(2 S t_fast). Rectangular window; the
    predicted two-maxima thresholds are 1.325 cells (in phase) and 0.830 cells (quadrature). A 16x padded range grid (1/16 cell: the continuous
    response is sampled finely) shows ONE maximum below the threshold and TWO above it, for the relative phase measured / set at the record
    centre. Margins >= 0.3 cell from the predicted threshold (grid + O(1/N^2) effects)."""
    zt, r2 = two_static_scene(delta, rel_phase)
    flat = zt.reshape(-1)
    bad = ~np.isfinite(flat)
    assert not np.any((np.flatnonzero(bad) % MS >= T.JLO) & (np.flatnonzero(bad) % MS < T.JHI))      # non-finite instants only outside the kept window
    rec = R.from_arrays(np.where(bad, 0.0, flat), FS)                                                 # placeholders never reach the matrix
    mp = T.build(rec, window_range="rectangular", window_doppler="rectangular", n_fft_range=16 * T.K)
    rep = dd.separability(mp)
    th = rep.range_axis.threshold_bins["in_phase" if rel_phase == 0.0 else "quadrature"]
    assert (delta > th) == (expect == 2) and abs(delta - th) >= 0.3
    row = mp.values.shape[0] // 2
    assert abs(mp.velocity_mps[row]) < 1e-12
    mag = np.abs(mp.values[row])
    # the I/Q axis is ascending in f_b: line 1 (R1 = 0.5) sits at f_b1 = -400 Hz, line 2 further left (more negative)
    idx = lambda f: int(round(f / (FS / (16 * T.K)))) + (16 * T.K) // 2
    fb1, fb2 = -2 * S_SLOPE * 0.5 / C_S, -2 * S_SLOPE * r2 / C_S
    lo, hi = idx(fb2), idx(fb1)
    assert lo < hi and abs((hi - lo) / 16.0 - delta) <= 1 / 16
    assert count_maxima_between(mag, lo - 8, hi + 8) == expect
    # padding does not change the resolution cell: the same scene unpadded (grid = 1 cell) cannot be read below one cell
    assert rep.range_axis.rayleigh_cell == pytest.approx(T.CELL_R)


def test_two_moving_targets_opposite_velocity_resolved_and_a_close_same_direction_pair_is_not():
    """Stage 5 moving scenes (plain arrays): opposite velocities +-0.5 m/s from the same start range -> TWO Doppler maxima of comparable
    strength; a close same-direction pair (+0.5, +0.55 m/s, ~0.1 velocity cell apart) -> at most ONE peak above half the single-target peak
    amplitude whatever the (unknown) relative phase (for phase pi the two lines nearly cancel: two weak lobes, not two targets)."""
    r0 = 0.8
    kw = dict(t_keep_start_s=T.KEEP_LO_M, window_range="hann", window_doppler="rectangular", n_fft_doppler=256)
    single = {}
    for v in (0.5, 0.55, -0.5):
        rec, _ = T._moving_record([(r0, v, 1.0, T.calibrated(r0, v))])
        single[v] = rm.find_peaks(T.build(rec, **kw), 1)[0]
    rec, _ = T._moving_record([(r0, 0.5, 1.0, T.calibrated(r0, 0.5)), (r0, -0.5, 1.0, T.calibrated(r0, -0.5))])
    mp = T.build(rec, **kw)
    a = [p for p in rm.find_peaks(mp, 6) if p.amplitude_v >= 0.5 * min(single[0.5].amplitude_v, single[-0.5].amplitude_v)]
    assert len(a) == 2 and a[0].velocity_mps * a[1].velocity_mps < 0
    rec2, _ = T._moving_record([(r0, 0.5, 1.0, T.calibrated(r0, 0.5)), (r0, 0.55, 1.0, T.calibrated(r0, 0.55))])
    mp2 = T.build(rec2, **kw)
    close = [p for p in rm.find_peaks(mp2, 6) if p.amplitude_v >= 0.5 * single[0.5].amplitude_v]
    assert len(close) <= 1
    sep_cells = abs(single[0.5].velocity_mps - single[0.55].velocity_mps) / mp2.velocity_resolution_mps
    assert sep_cells < 0.4                                                           # the pair is far below the 0.83-cell quadrature threshold


# ============================================================================================================= sidelobe masking
def dirichlet_sup_db(n, delta, nb, step=1.0 / 4096):
    x = np.arange(max(0.0, delta - nb), delta + nb + step, step)
    d = np.abs(np.sin(np.pi * x) / (n * np.sin(np.pi * x / n)))
    return 20 * math.log10(float(np.max(d)))


def test_masking_level_equals_the_dirichlet_closed_form_and_masking_report_adds_the_axes(rect_base):
    w = np.ones(T.K)
    for delta in (1.5, 3.0, 6.5, 10.25):
        assert dd.masking_level_db(w, delta) == pytest.approx(dirichlet_sup_db(T.K, delta, 0.5), abs=0.005)
        if delta % 1:                                              # (an integer offset is a null: -300 dB of rounding, not comparable)
            at_delta = 20 * math.log10(abs(math.sin(math.pi * delta) / (T.K * math.sin(math.pi * delta / T.K))))
            assert dd.masking_level_db(w, delta, neighbourhood_bins=0.0) == pytest.approx(at_delta, abs=1e-9)
            assert at_delta <= dirichlet_sup_db(T.K, delta, 0.5) + 1e-9
    assert dd.masking_level_db(w, 0.0, neighbourhood_bins=0.0) == pytest.approx(0.0, abs=1e-12)
    assert dd.masking_level_db(T.scipy_window("hann", T.K), 6.5) < dd.masking_level_db(w, 6.5) - 25                   # Hann leaks far less at 6.5 cells
    mp = noise_map("rectangular", "hann", 95)
    dr_, dv_ = 6.5 * mp.range_resolution_m, 3.0 * mp.velocity_resolution_mps
    rep = dd.masking_report(mp, dr_, dv_, -30.0)
    lr = dirichlet_sup_db(T.K, 6.5, 0.5)
    lv = dd.masking_level_db(T.scipy_window("hann", 64), 3.0)
    assert rep.delta_range_bins == pytest.approx(6.5) and rep.delta_velocity_bins == pytest.approx(3.0)
    assert rep.leakage_range_db == pytest.approx(lr, abs=0.005) and rep.leakage_velocity_db == pytest.approx(lv, abs=1e-9)
    assert rep.leakage_db == pytest.approx(rep.leakage_range_db + rep.leakage_velocity_db, abs=1e-12) and rep.leakage_db < -50          # leakages ADD in dB
    for margin, masked in ((+0.01, False), (-0.01, True), (0.0, True)):
        r2 = dd.masking_report(mp, dr_, dv_, rep.leakage_db + margin)
        assert r2.masked == masked and r2.margin_db == pytest.approx(margin, abs=1e-9)
    rr = dd.masking_report(mp, dr_, 0.0, -20.0)
    assert rr.delta_velocity_bins == 0.0 and rr.leakage_velocity_db == pytest.approx(0.0, abs=1e-9) and not rr.masked
    assert dd.masking_report(mp, -dr_, 0.0, -20.0).leakage_db == pytest.approx(rr.leakage_db)                       # |delta|
    for bad in (dict(delta_range_m=0.0, delta_velocity_mps=0.0), dict(delta_range_m=math.nan, delta_velocity_mps=0.0)):
        with pytest.raises(dd.Stage8Refusal):
            dd.masking_report(mp, weak_to_strong_db=-10.0, **bad)
    with pytest.raises(dd.Stage8Refusal):
        dd.masking_report(mp, 1.0, 1.0, math.inf)


@pytest.mark.parametrize("weak_db", [-10.0, -40.0])
def test_masking_on_a_stage3_to_5_scene_weak_target_at_6_5_cells(weak_db):
    """O6. Rectangular window, K = 40 kept samples (cell 0.25 m), strong target R1 = 0.5 m (beat cell 2.0), weak target R2 = 0.5 + 6.5 cells (beat
    cell 8.5): the strong target's leakage there is 1/(K sin(6.5 pi/K)) = -25.8 dB. The map value at the weak cell is |A1 d e^{ja} + A2 e^{jb}|,
    which lies in [A1 d - A2, A1 d + A2] (triangle inequality). -10 dB: the weak target stands >= 14 dB above the leakage (not masked: the
    module says so); -40 dB: the cell reads within -2.0 / +1.6 dB of the leakage alone, indistinguishable (MASKED)."""
    jlo = 40
    kk = 80 - jlo
    cell = C_S / (2 * S_SLOPE * kk / FS)
    r1 = 0.5
    r2 = r1 + 6.5 * cell
    a1, a2 = 1.5, 1.5 * 10 ** (weak_db / 20)
    nrep = 8
    s1, s2 = T.calibrated(r1, 0.0, a1, jlo), T.calibrated(r2, 0.0, a2, jlo)
    z = T.stage5_beat([(r1, 0.0, 1.0, s1), (r2, 0.0, 1.0, s2)], nrep)
    ok = np.isfinite(z)
    assert not np.any((np.flatnonzero(~ok) % MS >= jlo) & (np.flatnonzero(~ok) % MS < 80))
    rec = R.from_arrays(np.where(ok, z, 0.0), FS)
    mp = T.build(rec, t_keep_start_s=jlo / FS, t_keep_stop_s=80 / FS, window_range="rectangular", window_doppler="rectangular", n_fft_range=2 * kk)
    assert mp.range_resolution_m == pytest.approx(cell, rel=1e-12)
    row = mp.values.shape[0] // 2
    f1, f2 = -2 * S_SLOPE * r1 / C_S, -2 * S_SLOPE * r2 / C_S
    c = lambda f: int(round(f / (FS / (2 * kk)))) + kk
    leak = 1.0 / (kk * abs(math.sin(math.pi * 6.5 / kk)))
    got = float(np.abs(mp.values[row, c(f2)]))
    assert abs(c(f1) - c(f2)) == 13                                                                                  # 13 padded cells = 6.5 cells apart
    assert abs(float(np.abs(mp.values[row, c(f1)])) - a1) <= a2 * leak * (1 + 1e-6) + 1e-9                         # the weak target's own leakage perturbs the strong cell
    assert a1 * leak - a2 - 1e-6 <= got <= a1 * leak + a2 + 1e-6
    rep = dd.masking_report(mp, r2 - r1, 0.0, weak_db)
    assert abs(20 * math.log10(leak) - rep.leakage_db) <= 1.0 and rep.masked == (weak_db == -40.0)
    excess = 20 * math.log10(got / (a1 * leak))
    if weak_db == -10.0:
        assert excess >= 14.0 and not rep.masked
    else:
        assert -2.1 <= excess <= 1.7 and rep.masked
