"""Increment 1.6a — chirp API unification (reviews 1.4 S9 and 1.4 post-resolution P10).

Questions answered:
  (Q1) Does the chirp TX signal accept a phase offset phi0 with the same meaning as CW/SFCW (phi(0) = phi0)?
  (Q2) Does the chirp TX signal use the same sampling rule (`sampling_guard`) as CW/SFCW, also when fs is None?
  (Q3) Does an explicit base-class call Waveform.signal(w, t) still bypass the CW/SFCW guard?

All results SYNTHETIC. Tolerances are float64 rounding bounds derived in each test; exact equalities are used
wherever both sides perform the same floating-point operations.
"""
import numpy as np
import pytest

from fmcwsim import waveform as wf

EPS = np.finfo(float).eps


def chirps():
    return [wf.example_scaled("sawtooth"), wf.example_scaled("triangle")]


# --- Q1: phi0 ------------------------------------------------------------------------------------------------
def test_phi0_default_is_bit_identical_to_pre_16a_formula():
    """phi0 = 0 (default): output must equal A cos(phase_analytic(t, cfg, model)) bit for bit, i.e. exactly the
    pre-1.6a computation (phase_analytic already defaulted to phi0 = 0.0)."""
    for c in chirps():
        t = wf.time_axis(3 * c.T_rep, 1e6)
        for model in ("vco", "reset"):
            ref = 1.7 * np.cos(wf.phase_analytic(t, c, model=model))
            assert np.array_equal(wf.tx_signal(t, c, A=1.7, model=model, fs=1e6), ref)
            assert np.array_equal(wf.tx_signal(t, c, A=1.7, model=model), ref)


def test_phi0_is_the_phase_at_t0_and_at_every_reset():
    """ANALYTIC: phi(0) = phi0 for both models (n = 0, tau = 0, local phase 0, so phi0 + 0 is exact).
    'reset' model: at every repetition start t = n T_rep the boundary is snapped (tau = 0 exactly), so
    phi = phi0 + 0 exactly and s = A cos(phi0) bit for bit."""
    for c in chirps():
        for phi0 in (0.0, 0.3, -2.0, np.pi / 3, 10.0):
            for model in ("vco", "reset"):
                assert wf.tx_signal(np.array([0.0]), c, A=2.5, model=model, phi0=phi0)[0] == 2.5 * np.cos(phi0)
            tb = np.arange(-3, 7) * c.T_rep
            s = wf.tx_signal(tb, c, A=2.5, model="reset", phi0=phi0, strict=False)   # sparse instants: opt-in
            assert np.all(s == 2.5 * np.cos(phi0))


def test_phi0_is_a_constant_phase_offset():
    """s(t; phi0) = A cos(phi(t; 0) + phi0). The two sides add phi0 at different points of the float sum
    (phi0 + n P + local vs (0 + n P + local) + phi0), so they agree to rounding: each sum of <= 3 terms of
    magnitude <= Phi = max|phi| + |phi0|; with unit roundoff u = eps/2 per addition the two sides differ by
    <= 2 eps Phi in phase, and with cos (1-Lipschitz, ~1 ulp in the math library) and the product by A:
    |ds| <= A (2 eps Phi + 3 eps) (closure re-verification Y3; an earlier draft over-counted this as 4 eps Phi).
    Tolerance used: A * 8 eps Phi (a priori margin, not fitted).
    PRECONDITION (final verification 1.6a W2): the partial sums are bounded by Phi only if max|n P| <= max|phi|
    over the grid. That holds here (the grid [-T_rep, 3 T_rep) contains |phi| >= 2P) but NOT on grids confined
    to repetition n = -1 near t = 0-, where |nP| = P >> |phi| (cancellation); there this formula fails (ratio ~17
    scaled, ~6e6 lab-like) and test_phi0_offset_near_zero_in_repetition_minus_one uses the grid-independent
    bound A [2 eps (max|phi| + P + |phi0|) + 3 eps]. Measured on this test's phi0 set: worst 0.917 A eps Phi
    (11.5 % of the tolerance); 0.961 (12 %) needs phi0 = 1e3 (final verification), not used here (Y2)."""
    A = 1.3
    for c in chirps():
        t = wf.time_axis(4 * c.T_rep, 1e6) - c.T_rep          # includes negative times (n = -1)
        for model in ("vco", "reset"):
            phi = wf.phase_analytic(t, c, model=model)
            for phi0 in (0.3, -2.0, 10.0):
                d = np.abs(wf.tx_signal(t, c, A=A, model=model, phi0=phi0) - A * np.cos(phi + phi0))
                Phi = np.max(np.abs(phi)) + abs(phi0)
                assert np.max(d) <= A * 8 * EPS * Phi
            # phi0 = pi flips the sign (cos(x + pi) = -cos x), same rounding bound
            d = np.abs(wf.tx_signal(t, c, A=A, model=model, phi0=np.pi) + A * np.cos(phi))
            assert np.max(d) <= A * 8 * EPS * (np.max(np.abs(phi)) + np.pi)


def test_class_api_passes_phi0_and_matches_module_function():
    """LinearFMWaveform.signal (via the base class) must equal tx_signal bit for bit for every phi0 and model."""
    for c in chirps():
        w = wf.make_waveform(c)
        t = wf.time_axis(2 * c.T_rep, 1e6)
        for model in ("vco", "reset"):
            for phi0 in (0.0, 0.7):
                assert np.array_equal(w.signal(t, A=0.9, model=model, phi0=phi0),
                                      wf.tx_signal(t, c, A=0.9, model=model, phi0=phi0))
        assert w.signal(np.array([0.0]), A=2.0, phi0=1.1)[0] == 2.0 * np.cos(1.1)


# --- Q2: sampling guard on the chirp API ---------------------------------------------------------------------
def test_chirp_guard_applies_without_fs():
    """Before 1.6a, fs=None was never checked (1.4 P10 bypass). Scaled sawtooth: f_max = f0 + B = 5 kHz, so the
    largest admissible gap is < 1/(2 f_max) = 100 us. An 8 kHz grid (gap 125 us) must now be refused WITHOUT fs,
    a 10.1 kHz grid (gap ~99.0 us) accepted, and strict=False must return the aliased samples unchanged."""
    c = wf.example_scaled("sawtooth")
    w = wf.make_waveform(c)
    assert c.f_max == 5e3
    t8 = wf.time_axis(c.T_rep, 8e3)
    for call in (lambda: wf.tx_signal(t8, c), lambda: w.signal(t8)):
        with pytest.raises(ValueError, match="largest gap"):
            call()
    assert np.array_equal(wf.tx_signal(t8, c, strict=False), np.cos(wf.phase_analytic(t8, c)))
    wf.tx_signal(wf.time_axis(c.T_rep, 10.1e3), c)
    w.signal(wf.time_axis(c.T_rep, 10.1e3))


def test_chirp_guard_exact_threshold_and_bypass_shapes():
    """Threshold 1/(2 f_max) is refused, the next float below it accepted (same rule as CW/SFCW). Unsorted,
    decreasing, 2-D and NaN-containing arrays are judged on their sorted finite instants (1.4 P1 bypass set)."""
    for c in chirps():
        g = 0.5 / c.f_max
        with pytest.raises(ValueError):
            wf.tx_signal(np.array([0.0, g]), c)
        wf.tx_signal(np.array([0.0, np.nextafter(g, 0.0)]), c)
        bad = wf.time_axis(c.T_rep, 1.5 * c.f_max)            # gap 1/(1.5 f_max) > 1/(2 f_max)
        for arr in (bad[::-1], np.random.default_rng(0).permutation(bad), bad[: 2 * (bad.size // 2)].reshape(2, -1),
                    np.concatenate((bad, [np.nan]))):
            with pytest.raises(ValueError):
                wf.tx_signal(arr, c)
        good = wf.time_axis(c.T_rep, 1e6)
        wf.tx_signal(good[::-1], c)                           # dense but decreasing: accepted
        wf.tx_signal(good[: 2 * (good.size // 2)].reshape(2, -1), c)   # dense 2-D: accepted
        # Non-finite instants are NOT tested for the chirp: unlike CW/SFCW, the chirp phase has no NaN handling
        # (open item recorded in 1.6a; segment_of casts floor(NaN) to int64).


def test_chirp_guard_passed_fs_and_invalid_fs():
    """A passed fs <= 2 f_max is refused (strict); an invalid fs (NaN, inf, 0, < 0) is refused ALWAYS, also with
    strict=False (same as CW/SFCW). A passed fs is never trusted to describe t: a correct fs with a gappy t is
    still refused."""
    c = wf.example_scaled("sawtooth")
    t = wf.time_axis(c.T_rep, 1e6)
    with pytest.raises(ValueError):
        wf.tx_signal(t, c, fs=2 * c.f_max)
    wf.tx_signal(t, c, fs=np.nextafter(2 * c.f_max, np.inf))
    for bad in (np.nan, np.inf, 0.0, -1e6):
        with pytest.raises(ValueError, match="finite positive"):
            wf.tx_signal(t, c, fs=bad, strict=False)
    with pytest.raises(ValueError, match="largest gap"):
        wf.tx_signal(wf.time_axis(c.T_rep, 8e3), c, fs=1e6)


def test_lab_like_chirp_is_analytic_only():
    """EXAMPLE GHz chirp (f_max = 2.6525 GHz): a 1 MHz grid must be refused without fs (accepted silently before
    1.6a); a single instant is evaluated analytically (documented residual of a stateless rule)."""
    lab = wf.example_lab_like()
    with pytest.raises(ValueError):
        wf.tx_signal(np.arange(64) / 1e6, lab)
    with pytest.raises(ValueError):
        wf.make_waveform(lab).signal(np.arange(64) / 1e6)
    assert wf.tx_signal(0.123, lab) == np.cos(wf.phase_analytic(0.123, lab))


# --- Q3: explicit base-class call ----------------------------------------------------------------------------
def test_base_class_call_no_longer_bypasses_cw_sfcw_guard():
    """Waveform.signal(w, t) on a CW/SFCW object used to apply only the passed-fs check (1.5 residual, A6). Since
    1.6a the base class uses sampling_guard, so the explicit call is refused like the override, and on accepted
    inputs it returns the same values as the override (the override and base perform the same operations)."""
    cw, sf = wf.example_cw_scaled(), wf.example_sfcw_scaled()
    for w in (cw, sf):
        t_bad = wf.time_axis(0.02, 1.5 * w.f_max)
        with pytest.raises(ValueError, match="largest gap"):
            wf.Waveform.signal(w, t_bad)
        t_ok = wf.time_axis(0.02, 1e6)
        assert np.array_equal(wf.Waveform.signal(w, t_ok, A=1.2, phi0=0.4), w.signal(t_ok, A=1.2, phi0=0.4))
    for m in ("continuous", "coherent", "reset"):
        t_ok = wf.time_axis(sf.T_rep, 1e5)
        assert np.array_equal(wf.Waveform.signal(sf, t_ok, model=m, phi0=-1.0), sf.signal(t_ok, model=m, phi0=-1.0))


def test_class_api_strict_opt_in_and_exact_threshold():
    """Review 1.6a V3 (surviving mutants K10, K12): the class API must honour strict=False (aliasing demonstration)
    and refuse/accept at exactly the same threshold 1/(2 f_max) as tx_signal."""
    c = wf.example_scaled("sawtooth")
    w = wf.make_waveform(c)
    t8 = wf.time_axis(c.T_rep, 8e3)
    assert np.array_equal(w.signal(t8, strict=False), wf.tx_signal(t8, c, strict=False))
    cw = wf.example_cw_scaled()
    t_bad = wf.time_axis(0.02, 1.5 * cw.f_max)
    assert np.array_equal(wf.Waveform.signal(cw, t_bad, strict=False), cw.signal(t_bad, strict=False))
    for cfg in chirps():
        wc = wf.make_waveform(cfg)
        g = 0.5 / cfg.f_max
        with pytest.raises(ValueError, match="largest gap"):
            wc.signal(np.array([0.0, g]))
        wc.signal(np.array([0.0, np.nextafter(g, 0.0)]))


# --- 1.6a corrective closure (final verification W2, W4) --------------------------------------------------------

def _variants(t):
    """The same dense instant set in other orders and shapes (review 1.6a W4)."""
    m = 2 * (t.size // 2)
    rng = np.random.default_rng(7)
    return {
        "decreasing": t[::-1],
        "permuted": rng.permutation(t),
        "2-D C order": t[:m].reshape(2, -1),
        "2-D column-major view (.T)": t[:m].reshape(2, -1).T,
        "2-D Fortran array": np.asfortranarray(t[:m].reshape(-1, 2)),
        "3-D": t[: 4 * (t.size // 4)].reshape(2, 2, -1),
    }


def test_guard_accepts_dense_grids_in_any_order_and_shape():
    """Q (review 1.6a W4, mutant X9): the guard acts on the SET of finite instants, so a correctly sampled grid
    must be accepted in any order and shape, with or without a consistent explicit fs, and evaluated exactly as
    the unguarded phase gives (elementwise; EXACT). A GHz carrier on a 1 MHz grid stays refused in every
    variant. Paths: tx_signal, the chirp class signal, CW and SFCW signal."""
    sc = wf.example_scaled("sawtooth")
    cw, sf = wf.example_cw_scaled(), wf.example_sfcw_scaled()
    lab = wf.example_lab_like()
    paths = [
        (lambda t, fs: wf.tx_signal(t, sc, A=1.3, phi0=0.4, fs=fs), lambda t: 1.3 * np.cos(wf.phase_analytic(t, sc, phi0=0.4)), sc.f_max),
        (lambda t, fs: wf.make_waveform(sc).signal(t, A=1.3, phi0=0.4, fs=fs), lambda t: 1.3 * np.cos(wf.phase_analytic(t, sc, phi0=0.4)), sc.f_max),
        (lambda t, fs: cw.signal(t, A=1.3, phi0=0.4, fs=fs), lambda t: 1.3 * np.cos(cw.phase(t, phi0=0.4)), cw.f_max),
        (lambda t, fs: sf.signal(t, A=1.3, phi0=0.4, fs=fs), lambda t: 1.3 * np.cos(sf.phase(t, phi0=0.4)), sf.f_max),
    ]
    for sig, ref, fmax in paths:
        fs = 4.0 * fmax                                           # dense: gap 1/fs < 1/(2 f_max)
        t = np.arange(1000) / fs - 1e-3
        for name, tv in _variants(t).items():
            for fs_arg in (None, fs):
                s = sig(tv, fs_arg)
                assert s.shape == tv.shape and np.array_equal(s, ref(tv)), (name, fs_arg)
    t_if = np.arange(1000) / 1e6
    for name, tv in _variants(t_if).items():
        with pytest.raises(ValueError):
            wf.tx_signal(tv, lab)
        with pytest.raises(ValueError):
            wf.make_waveform(lab).signal(tv)
        with pytest.raises(ValueError):
            wf.example_cw_lab_like().signal(tv)
        with pytest.raises(ValueError):
            wf.example_sfcw_band_matched().signal(tv)


def test_phi0_offset_near_zero_in_repetition_minus_one():
    """Q (review 1.6a W2/W3): does phi0 remain a constant offset to rounding just BEFORE t = 0 (repetition
    n = -1), where phi = -P + local is a cancellation of terms of size P >> |phi|?
    Bound (DERIVED; standard rounding model, unit roundoff u = eps/2 per addition, and np.cos accurate to ~1 ulp,
    a property of the math library, closure re-verification Y4a): the tested side computes
    fl(fl(phi0 + nP) + local), the reference fl(fl(nP + local) + phi0) with identical nP and local; each side has
    two roundings of partial sums bounded by M = |phi0| + max(|nP|, |phi|), so |dphi| <= 2 eps M and, with the
    cos and A roundings, |ds| <= A [2 eps (max|phi| + P + |phi0|) + 3 eps]. Valid for every grid and every n,
    because |nP| = |phi - local| <= |phi| + P with 0 <= local <= P (Y4b); the term P covers the cancellation. The test-tolerance formula of
    test_phi0_is_a_constant_phase_offset (8 eps (max|phi| + |phi0|)) does NOT hold on these grids (ratio ~17 for
    the scaled chirps, ~6e6 for the lab-like one, measured). EXACT cases: model 'reset' and samples with n = 0
    perform the same floating-point additions on both sides, so they are bitwise equal."""
    A = 1.3
    cases = [(wf.example_scaled("sawtooth"), 100e-6, 1e6), (wf.example_scaled("triangle"), 100e-6, 1e6),
             (wf.example_lab_like(), 1e-9, 1e11)]
    for c, span, fs in cases:
        t = -span + np.arange(int(round(span * fs))) / fs
        t = t[t < 0.0]
        P = wf.phase_per_repetition(c)
        phi = wf.phase_analytic(t, c, model="vco")
        for phi0 in (0.3, -2.0, 10.0, np.pi):
            d = np.abs(wf.tx_signal(t, c, A=A, model="vco", phi0=phi0) - A * np.cos(phi + phi0))
            assert np.max(d) <= A * (2 * EPS * (np.max(np.abs(phi)) + P + abs(phi0)) + 3 * EPS)
    for c in chirps():
        t = wf.time_axis(3 * c.T_rep, 1e6) - c.T_rep
        n = wf.segment_of(t, c)[0]
        for phi0 in (0.3, -2.0, 10.0):
            assert np.array_equal(wf.tx_signal(t, c, A=A, model="reset", phi0=phi0),
                                  A * np.cos(wf.phase_analytic(t, c, model="reset") + phi0))
            s = wf.tx_signal(t[n == 0], c, A=A, model="vco", phi0=phi0)
            assert np.array_equal(s, A * np.cos(wf.phase_analytic(t[n == 0], c, model="vco") + phi0))
