"""Increment 1.4 — CW reference waveform (SYNTHETIC).

Model under test (fmcwsim.waveform.CWWaveform):
    f(t) = f0,  phi(t) = phi0 + 2 pi f0 t,  s(t) = A cos(phi(t)),  for every real t; no repetitions.
Independent references used here (none calls the implementation's formula):
  * exact rational arithmetic (fractions.Fraction) on DECIMAL parameter values for cycles f0 * t;
  * complex-rotation recursion z[k+1] = z[k] e^{j 2 pi f0 / fs} (a different algorithm);
  * a hand-derived closed form of the chirp-minus-CW phase difference for the B -> 0 comparison.
Tolerance classes: EXACT, ANALYTIC (derived bound), ANALYTIC-ORDER (bound of derived order with a stated
margin). No EMPIRICAL thresholds in this file. Per-test records: docs/reviews/1.4_cw_validation.md.
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest

from fmcwsim import waveform as wf

EPS = np.finfo(float).eps


def _cycles_exact(f0_s, k, fs_s):
    """Exact number of cycles f0 * t at t = k / fs (decimal strings -> exact rationals)."""
    return F(f0_s) * F(int(k)) / F(fs_s)


# --- definition and interface -------------------------------------------------------------
def test_cw_is_its_own_model_not_a_zero_bandwidth_chirp():
    """Q: is CW a distinct model with the documented observables? Expected (EXACT): Waveform subclass, not a
    LinearFMWaveform; bandwidth 0; T_rep infinite; f_min = f_max = f0. A chirp cannot represent B = 0
    (ChirpConfig rejects it), so the CW model is not a degenerate chirp object."""
    cw = wf.CWWaveform(1e3)
    assert isinstance(cw, wf.Waveform) and not isinstance(cw, wf.LinearFMWaveform)
    assert cw.bandwidth == 0.0 and math.isinf(cw.T_rep) and cw.f_min == cw.f_max == cw.f0 == 1e3
    with pytest.raises(ValueError):
        wf.ChirpConfig(f0=1e3, B=0.0, Tc=10e-3)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_cw_rejects_non_physical_frequency(bad):
    with pytest.raises(ValueError):
        wf.CWWaveform(bad)


def test_cw_frequency_is_constant_for_every_instant():
    """Q: is f(t) = f0 everywhere, including t < 0, t = 0, huge t and instants that are chirp boundaries?
    Expected: EXACT equality (no arithmetic involved)."""
    cw = wf.CWWaveform(2.1475e9)
    sc = wf.example_scaled("sawtooth")
    t = np.concatenate([[-5.0, -1e-9, 0.0, 1e-12, 1e4],
                        np.arange(1, 6) * sc.T_rep, np.arange(0, 6) * sc.T_rep + sc.Tc,
                        np.random.default_rng(0).uniform(-100, 100, 1000)])
    assert np.all(cw.inst_frequency(t) == 2.1475e9)
    n, tau, seg = cw.segment(t)
    assert np.all(n == 0) and np.all(seg == 0) and np.array_equal(tau, t)


# --- phase: linear, initial phase, continuity ---------------------------------------------
@pytest.mark.parametrize("f0_s,fs_s,kmax", [("1000", "8000", 10**6), ("1000", "1000000", 10**9),
                                             ("2147500000", "1000000", 10**6)])
def test_cw_phase_matches_exact_rational_cycles(f0_s, fs_s, kmax):
    """Q: is phi(t) = 2 pi f0 t (phi0 = 0) on k/fs grids, up to t = 1 s (GHz example) and t = 1000 s?
    Reference: exact cycles C = f0 k / fs (Fraction). Compared quantity: phi / TWO_PI (the float constant
    cancels). ANALYTIC-ORDER tolerance: roundings of k/fs, f0*t, x TWO_PI, / TWO_PI (each <= eps/2 relative),
    so <= 2 eps |C|. Checked against 4 eps |C| + 1e-15 (x2 margin)."""
    cw = wf.CWWaveform(float(f0_s))
    k = np.unique(np.concatenate([np.arange(0, 50), np.linspace(0, kmax, 200).astype(np.int64)]))
    t = k / float(fs_s)
    cyc = cw.phase(t) / wf.TWO_PI
    ref = np.array([float(_cycles_exact(f0_s, kk, fs_s)) for kk in k])
    assert np.all(np.abs(cyc - ref) <= 4 * EPS * np.abs(ref) + 1e-15)


def test_cw_initial_phase_convention():
    """Q: what does phi0 mean? Expected: phi(0) = phi0 EXACTLY; s(0) = A cos(phi0) EXACTLY; phi0 shifts phi by
    a constant (ANALYTIC: |difference - phi0| <= 2 eps |phi|, one rounding per term); f unaffected."""
    cw = wf.CWWaveform(1e3)
    for phi0 in (0.0, 0.3, -2.0, np.pi):
        assert cw.phase(0.0, phi0=phi0) == phi0
        assert cw.signal(np.array([0.0]), A=2.5, phi0=phi0)[0] == 2.5 * np.cos(phi0)
    t = wf.time_axis(0.05, 8e3)
    d = cw.phase(t, phi0=0.7) - cw.phase(t)
    assert np.all(np.abs(d - 0.7) <= 2 * EPS * (np.abs(cw.phase(t)) + 0.7))
    assert np.all(cw.inst_frequency(t) == 1e3)


def test_cw_phase_is_continuous_with_constant_increment_everywhere():
    """Q: is the phase continuous and linear, including at instants that would be chirp boundaries?
    Expected (ANALYTIC): every step on a k/fs grid equals 2 pi f0 / fs; the one-sided difference across ANY
    instant b equals 2 pi f0 * 2e. Tolerance: rounding of two phases of size |phi| (2 x 2 eps |phi|) plus
    time rounding (eps |b| each side) x 2 pi f0. Second difference of a linear function = 0 within rounding."""
    f0, fs = 1e3, 8e3
    cw = wf.CWWaveform(f0)
    t = wf.time_axis(5.0, fs)
    phi = cw.phase(t)
    steps = np.diff(phi)
    tol = 4 * EPS * np.abs(phi[1:]) + 1e-15
    assert np.all(np.abs(steps - wf.TWO_PI * f0 / fs) <= tol)
    sc = wf.example_scaled("sawtooth")
    e = 1e-9
    for b in [n * sc.T_rep for n in range(1, 6)] + [n * sc.T_rep + sc.Tc for n in range(5)] + [0.0, 1.0, 123.456]:
        jump = cw.phase(b + e) - cw.phase(b - e)
        tol = 4 * EPS * abs(cw.phase(b)) + wf.TWO_PI * f0 * 2 * EPS * max(abs(b), e) + 1e-15
        assert abs(jump - wf.TWO_PI * f0 * 2 * e) <= tol
    # trapezoid integration of the constant frequency reproduces the closed form (trapezoid is EXACT for a
    # linear phase; only cumulative rounding remains: <= N eps |phi| is a safe ANALYTIC bound)
    tn = wf.time_axis(0.1, fs)
    num = wf.phase_numeric(tn, cw.inst_frequency(tn))
    assert np.max(np.abs(num - cw.phase(tn))) <= len(tn) * EPS * np.max(np.abs(cw.phase(tn)))


def test_cw_numerical_edge_cases():
    """Q: how does the model handle non-finite instants, scalars, empty and integer inputs? Expected (EXACT,
    documented convention): NaN or +-inf t gives NaN for BOTH f and phi (never f0 for an undefined instant);
    a scalar t gives a 0-d array; an empty input gives an empty output; integer t equals the same float t.
    Added after a mutation ('NaN t -> f0') went undetected."""
    cw = wf.CWWaveform(1e3)
    bad = np.array([np.nan, np.inf, -np.inf])
    assert np.all(np.isnan(cw.inst_frequency(bad))) and np.all(np.isnan(cw.phase(bad)))
    assert np.all(np.isnan(cw.signal(bad)))
    assert cw.phase(0.5).shape == () and cw.inst_frequency(0.5).shape == ()
    assert cw.phase(np.array([])).shape == (0,) and cw.inst_frequency([]).shape == (0,)
    assert np.array_equal(cw.phase(np.arange(5)), cw.phase(np.arange(5).astype(float)))


def test_cw_rejects_reset_phase_model():
    with pytest.raises(ValueError):
        wf.CWWaveform(1e3).phase(np.array([0.0]), model="reset")


# --- time shift ------------------------------------------------------------------------------
def test_cw_time_shift_is_a_constant_phase_shift():
    """Q: what does a time shift do to a CW signal? Expected (ANALYTIC, exact identity):
    phi(t + D) - phi(t) = 2 pi f0 D for every t; s(t - D; phi0) = s(t; phi0 - 2 pi f0 D); a shift by one period
    1/f0 leaves s unchanged. Tolerance (ANALYTIC-ORDER): BOTH phases and the reference 2 pi f0 D carry
    ~2 eps relative rounding (4 eps used, x2 margin), plus the rounding of t + D (eps |t + D|) x 2 pi f0.
    (The first version of this bound counted only |phi(t + D)| and failed for D < 0 where phi(t + D) ~ 0;
    corrected before commit, recorded in docs/reviews/1.4_cw_validation.md.) This is a waveform-level identity
    only; no propagation or range is modelled here."""
    f0 = 1e3
    cw = wf.CWWaveform(f0)
    t = wf.time_axis(0.2, 8e3)
    for D in (0.25e-3, 1.234e-3, -3e-3, 7.0):
        lhs = cw.phase(t + D) - cw.phase(t)
        tol = (4 * EPS * (np.abs(cw.phase(t + D)) + np.abs(cw.phase(t)) + abs(wf.TWO_PI * f0 * D))
               + wf.TWO_PI * f0 * EPS * np.abs(t + D) + 1e-15)
        assert np.all(np.abs(lhs - wf.TWO_PI * f0 * D) <= tol)
        s1 = cw.signal(t - D, phi0=0.4)
        s2 = cw.signal(t, phi0=0.4 - wf.TWO_PI * f0 * D)
        assert np.max(np.abs(s1 - s2)) <= 8 * EPS * (np.max(np.abs(cw.phase(t))) + abs(wf.TWO_PI * f0 * D) + 1)
    s0, sP = cw.signal(t), cw.signal(t + 1.0 / f0)
    assert np.max(np.abs(s0 - sP)) <= 8 * EPS * (np.max(np.abs(cw.phase(t))) + wf.TWO_PI)


# --- sampling ---------------------------------------------------------------------------------
def test_cw_samples_match_an_independent_recursion_and_exact_reference():
    """Q: are the samples s[k] = A cos(2 pi f0 k/fs + phi0)? Two independent references:
    (1) exact: A cos(2 pi frac(C) + phi0) with C = f0 k/fs as a Fraction (only the final cos is float);
    (2) a different algorithm, z[k+1] = z[k] exp(j 2 pi f0/fs), whose error grows ~ k eps.
    Tolerance (ANALYTIC-ORDER): implementation phase error <= 2.5 eps |phi| (x1.6 margin -> 4 eps |phi|) plus
    cos rounding; recursion error bounded by 4 k eps (generous)."""
    f0_s, fs_s, A, phi0 = "1000", "7000", 1.7, 0.45
    cw = wf.CWWaveform(float(f0_s))
    k = np.arange(0, 20000)
    t = k / float(fs_s)
    s = cw.signal(t, A=A, fs=float(fs_s), phi0=phi0)
    ref = np.array([A * math.cos(2 * math.pi * float(_cycles_exact(f0_s, kk, fs_s) % 1) + phi0) for kk in k])
    phi = np.abs(cw.phase(t, phi0=phi0))
    assert np.all(np.abs(s - ref) <= A * (4 * EPS * phi + 4 * EPS))
    w = np.exp(1j * 2 * np.pi * float(f0_s) / float(fs_s))
    z = A * np.exp(1j * phi0) * np.cumprod(np.concatenate([[1.0 + 0j], np.full(len(k) - 1, w)]))
    assert np.all(np.abs(s - z.real) <= A * (4 * EPS * (k + 1) + 4 * EPS * phi))


def test_cw_sampling_guard_and_no_direct_sampling_of_ghz_carrier():
    """Q: is the low-pass Nyquist guard fs > 2 f0 enforced, and is a GHz carrier refused at IF-like rates?
    Expected (EXACT behaviour): fs = 2 f0 raises; fs just above passes; the EXAMPLE 2.1475 GHz CW cannot be
    sampled at 1 MHz or 1 GHz through CWWaveform.signal. (Scope, 1.4 P1/P10: a single instant, phase() and the
    chirp API with fs None are not guarded; this test does not claim that no code path can digitize a carrier.)
    Since 1.5 the irregular-instant case is REFUSED (largest-gap rule) and only evaluated with strict=False."""
    cw = wf.example_cw_scaled()
    t = wf.time_axis(0.01, 4e3)
    with pytest.raises(ValueError):
        cw.signal(t, fs=2e3)
    cw.signal(t, fs=np.nextafter(2e3, np.inf))
    ghz = wf.example_cw_lab_like()
    assert ghz.f0 == 2.1475e9 and wf.example_cw_scaled().f0 == wf.example_scaled().f0   # review 1.4 S11
    assert ghz.f0 == wf.example_lab_like().f0                                         # 1.4 P8: lower sweep edge
    for fs in (1e6, 1e9, 4.295e9):
        with pytest.raises(ValueError):
            ghz.signal(np.arange(4) / fs, fs=fs)
        with pytest.raises(ValueError):                    # review 1.4 S6: fs inferred from a uniform grid
            ghz.signal(np.arange(6) / fs)
    for bad in (float("nan"), float("inf"), 0.0, -1e6):  # review 1.4 S10: invalid fs always rejected
        with pytest.raises(ValueError):
            cw.signal(t, fs=bad, strict=False)
    cw.signal(t)                                           # 4 kHz uniform grid > 2 f0 = 2 kHz: accepted
    tu = wf.time_axis(0.01, 1.6e3)
    with pytest.raises(ValueError):
        cw.signal(tu)                                      # 1.6 kHz uniform grid inferred: refused
    cw.signal(tu, strict=False)                            # explicit opt-in to show aliasing
    with pytest.raises(ValueError):                        # irregular instants with large gaps: refused (1.5)
        ghz.signal(np.array([0.0, 1e-3, 1.7e-3]))
    ghz.signal(np.array([0.0, 1e-3, 1.7e-3]), strict=False)  # explicit opt-in
    ghz.signal(0.123)                                      # one instant: analytic evaluation


_T1 = np.arange(64) / 1e6
_BYPASSES = {                                                # the inputs of 1.4 P1 (post-resolution verification) + an integer array
    "wrong_fs_passed": (_T1, 1e10), "decreasing": (_T1[::-1], None),
    "unsorted": (np.random.default_rng(3).permutation(_T1), None), "column_N_by_1": (_T1.reshape(-1, 1), None),
    "matrix_8_by_8": (_T1.reshape(8, 8), None), "jittered": (_T1 + np.random.default_rng(4).uniform(0, 1e-9, 64), None),
    "duplicated_instant": (np.r_[_T1[:10], _T1[9], _T1[10:]], None), "one_nan": (np.r_[_T1[:5], np.nan, _T1[5:]], None),
    "offset_1e4_s": (1e4 + _T1, None), "two_chunks": (np.r_[_T1, 1.0 + _T1], None),
    "sparse_irregular": (np.array([0.0, 3.3e-7, 1.1e-6, 4.0e-6]), None), "integer_array": (np.arange(64), None),
}


@pytest.mark.parametrize("name", sorted(_BYPASSES))
def test_ghz_cw_guard_has_no_known_array_bypass(name):
    """Q: can any of the bypass inputs found by the 1.4 post-resolution verification still return samples of the
    2.1475 GHz carrier? Expected (EXACT behaviour): ValueError for each (largest gap >= 1/(2 f0) somewhere)."""
    t, fs = _BYPASSES[name]
    with pytest.raises(ValueError):
        wf.example_cw_lab_like().signal(t, fs=fs)



@pytest.mark.parametrize("fs", [1.6e3, 1.2e3, 0.7e3, 1.9e3])
def test_cw_undersampled_samples_equal_the_folded_alias_exactly(fs):
    """Q: what does an undersampled CW look like (strict=False)? Expected (ANALYTIC identity): with
    m = round(f0/fs) and d = f0 - m fs, s[k] = A cos(2 pi d k/fs + phi0) for every k, so the samples equal those
    of a CW at the folded frequency |d| (with phase -phi0 if d < 0). Tolerance: the two arguments differ by
    2 pi m k (whole cycles) computed in float, ANALYTIC-ORDER 4 eps (|phi| + |2 pi d t|) + 4 eps."""
    f0, A, phi0 = 1e3, 1.0, 0.3
    cw = wf.CWWaveform(f0)
    k = np.arange(0, 5000)
    t = k / fs
    s = cw.signal(t, A=A, fs=fs, strict=False, phi0=phi0)
    m = round(f0 / fs)
    d = f0 - m * fs
    alias = A * np.cos(wf.TWO_PI * d * t + phi0)
    assert abs(d) <= fs / 2
    tol = 4 * EPS * (np.abs(cw.phase(t, phi0=phi0)) + np.abs(wf.TWO_PI * d * t)) + 4 * EPS
    assert np.all(np.abs(s - alias) <= A * tol)


# --- B -> 0 limit of the existing chirp ---------------------------------------------------
def _chirp_minus_cw_cycles(t, cfg):
    """Hand-derived exact difference (cycles) phi_vco_chirp(t) - 2 pi f0 t, written independently of the code:
    sawtooth: (B Tc/2) [n + g], g = (tau/Tc)^2 on the ramp, 1 in the idle;
    triangle: B Tc n + (B tau^2/(2 Tc) on the up-ramp | B Tc/2 + B u - B u^2/(2 Tc), u = tau - Tc, down)."""
    Tr, Tc, B = cfg.T_rep, cfg.Tc, cfg.B
    n = np.floor(t / Tr + 1e-12)
    tau = np.clip(t - n * Tr, 0.0, None)
    if cfg.waveform == "sawtooth":
        g = np.where(tau < Tc, (tau / Tc) ** 2, 1.0)
        return 0.5 * B * Tc * (n + g)
    u = tau - Tc
    loc = np.where(tau < Tc, B * tau**2 / (2 * Tc), 0.5 * B * Tc + B * u - B * u**2 / (2 * Tc))
    return B * Tc * n + loc


@pytest.mark.parametrize("shape", ["sawtooth", "triangle"])
def test_chirp_converges_pointwise_to_cw_as_B_goes_to_zero(shape):
    """Q: does the existing VCO-model chirp tend to CW when B -> 0, and how?
    Expected (ANALYTIC): 0 <= f_chirp - f0 <= B; phi_chirp - phi_cw = 2 pi (B-linear closed form above), so
    (phi_chirp - phi_cw)/B is INDEPENDENT of B and the difference is O(B) at fixed t (pointwise convergence).
    Tolerance: cancellation of two phases of size |phi| (ANALYTIC-ORDER 8 eps |phi|), plus a 1e-12 floor for
    the floor() guard in the hand formula, which is used away from boundaries only."""
    base = wf.example_scaled(shape)
    cw = wf.CWWaveform(base.f0)
    fs = 1e6
    t = wf.time_axis(3 * base.T_rep, fs)
    off = np.ones_like(t, bool)                                   # exclude +-2 samples around boundaries
    for b in np.concatenate([np.arange(4) * base.T_rep, np.arange(3) * base.T_rep + base.Tc]):
        off &= np.abs(t - b) > 2.5 / fs
    # Peak of the hand formula over 3 repetitions (ANALYTIC): sawtooth 2 pi (B Tc/2)*3 = 3 pi B Tc;
    # triangle 2 pi (B Tc * 2 + B Tc) = 6 pi B Tc. Checked on the IMPLEMENTATION's dphi (review 1.4 S5).
    K = (3 if shape == "sawtooth" else 6) * np.pi * base.Tc
    for B in (1.0, 1e-2, 1e-4):
        c = wf.ChirpConfig(f0=base.f0, B=B, Tc=base.Tc, T_idle=base.T_idle, waveform=shape, K_v=base.K_v)
        df = wf.inst_frequency(t, c) - cw.inst_frequency(t)
        assert np.all(df >= -4 * EPS * c.f_max) and np.all(df <= B + 4 * EPS * c.f_max)
        dphi = wf.phase_analytic(t, c) - cw.phase(t)
        pred = wf.TWO_PI * _chirp_minus_cw_cycles(t, c)
        tol = 8 * EPS * np.abs(cw.phase(t)) + 1e-12
        assert np.all(np.abs(dphi[off] - pred[off]) <= tol[off])
        # max |dphi|/B is the same constant K for every B: the difference is exactly linear in B. The 1/fs
        # term: the peak sits at a boundary hidden by the excluded window (<= 3.5 samples away); the slope of
        # the formula is |d dphi/dt| = 2 pi |f_chirp - f0| <= 2 pi B, so the visible peak is under K by at most
        # 2 pi * 3.5/fs per unit B (ANALYTIC).
        peak = np.max(np.abs(dphi[off])) / B
        slack = 2 * np.pi * 3.5 / fs + np.max(tol[off]) / B
        assert K - slack <= peak <= K + np.max(tol[off]) / B


def test_b_to_zero_limit_is_not_uniform_in_time():
    """Q: is the B -> 0 convergence uniform over an unbounded record? Expected (ANALYTIC): no. The sawtooth
    difference grows like pi B Tc n, so for any fixed B > 0 it exceeds any bound for large enough n.
    Check: at tau = 1 us into repetitions 1 and 1000 the ratio is (1000 + g)/(1 + g), g = (tau/Tc)^2 = 1e-8
    (ANALYTIC; review 1.4 S4: the 1e-8 departure from 1000 is this g term, not rounding). Asserted to rel 1e-9;
    the cancellation rounding of two phases of ~1e5 rad is ~1e-11 rad on a ~3e-2 rad difference (~5e-10 rel)."""
    base = wf.example_scaled("sawtooth")
    c = wf.ChirpConfig(f0=base.f0, B=1e-3, Tc=base.Tc, T_idle=base.T_idle, K_v=base.K_v)
    cw = wf.CWWaveform(base.f0)
    tau = 1e-6
    t1, t1000 = c.T_rep * 1 + tau, c.T_rep * 1000 + tau
    d1 = wf.phase_analytic(t1, c) - cw.phase(t1)
    d1000 = wf.phase_analytic(t1000, c) - cw.phase(t1000)
    g = (tau / c.Tc) ** 2
    assert d1000 / d1 == pytest.approx((1000 + g) / (1 + g), rel=1e-9)


@pytest.mark.parametrize("shape", ["sawtooth", "triangle"])
def test_reset_chirp_converges_to_cw_only_where_n_f0_Trep_is_an_integer(shape):
    """Q: does the 'reset' phase convention survive the B -> 0 limit? (review 1.4 S1: the earlier claim 'it does
    not converge' was too general.) Expected (ANALYTIC): as B -> 0 the reset model restarts the phase at every
    repetition, so in repetition n it equals CW shifted by theta_n = -2 pi n f0 T_rep (mod 2 pi), and
    max_t |s_reset - s_cw| -> 2 |sin(pi frac(n f0 T_rep))|. It converges in repetition n iff n f0 T_rep is an
    integer. Scaled sawtooth: f0 T_rep = 12.25 -> 0, sqrt2, 2, sqrt2, 0 for n = 0..4. Scaled triangle: 20 -> 0.
    Tolerance (ANALYTIC): the chirp's own in-repetition phase excursion E (sawtooth pi B Tc, triangle 2 pi B Tc)
    moves the difference by at most E (x2 margin), plus grid sampling of the maximum
    2|sin|(1 - cos(pi f0/fs)), plus 1e-9."""
    base = wf.example_scaled(shape)
    cw = wf.CWWaveform(base.f0)
    fs = 1e6
    E = (1.0 if shape == "sawtooth" else 2.0) * np.pi
    cyc = F(str(base.f0)) * F(str(base.T_rep))                    # f0 T_rep as an exact rational
    for B in (1e-2, 1e-6):
        c = wf.ChirpConfig(f0=base.f0, B=B, Tc=base.Tc, T_idle=base.T_idle, waveform=shape, K_v=base.K_v)
        for n in range(5):
            t = n * base.T_rep + wf.time_axis(base.T_rep, fs)
            d = np.max(np.abs(wf.tx_signal(t, c, model="reset") - cw.signal(t)))
            pred = 2 * abs(math.sin(math.pi * float((n * cyc) % 1)))
            tol = 2 * E * B * base.Tc + pred * (1 - np.cos(np.pi * base.f0 / fs)) + 1e-9
            assert abs(d - pred) <= tol, (shape, B, n, d, pred)


@pytest.mark.parametrize("shape,T_idle", [("sawtooth", 2e-3), ("triangle", 0.0)])
def test_reset_signal_converges_uniformly_when_f0_Trep_is_an_integer(shape, T_idle):
    """Q (1.4 post-resolution P3): with f0 T_rep an integer (12 and 20 cycles), is the reset-signal convergence
    uniform in t? Expected (ANALYTIC): |s_reset - s_cw| <= pi B Tc (sawtooth) / 2 pi B Tc (triangle) in EVERY
    repetition (the in-repetition chirp excursion), independent of n; contrast the VCO difference ~ n. Tolerance:
    + 4 eps |phi| cosine/phase rounding (|phi| ~ 7.6e4 rad at n = 999)."""
    B = 1e-3
    c = wf.ChirpConfig(f0=1e3, B=B, Tc=10e-3, T_idle=T_idle, waveform=shape, K_v=1e3)
    cw = wf.CWWaveform(1e3)
    bound = (1.0 if shape == "sawtooth" else 2.0) * np.pi * B * c.Tc
    for n in (0, 1, 7, 100, 999):
        t = n * c.T_rep + wf.time_axis(c.T_rep, 1e5)
        d = np.max(np.abs(wf.tx_signal(t, c, model="reset") - cw.signal(t)))
        assert d <= bound + 4 * EPS * np.max(np.abs(cw.phase(t)))
    t = 999 * c.T_rep + wf.time_axis(c.T_rep, 1e5)
    assert np.max(np.abs(wf.tx_signal(t, c, model="vco") - cw.signal(t))) > 100 * bound   # VCO is not uniform


def test_reset_differs_from_cw_in_repetition_1_while_vco_converges():
    """Q: in the scaled sawtooth (f0 T_rep = 12.25 cycles, non-integer), repetition 1, how do the two phase
    conventions compare with CW as B -> 0? Expected (ANALYTIC): the reset model is offset by 90 deg, so
    max |s_reset - s_cw| -> sqrt(2) independent of B (this specific n; the general rule is in the test above);
    the VCO model converges, with |phase difference| <= 2 pi (B Tc/2)(n + 1) = 2 pi B Tc for the sawtooth at n = 1.
    Tolerance: grid sampling of the maximum sqrt(2)(1 - cos(pi f0/fs)); 2 pi B Tc, a safe (x2) allowance for the
    chirp's in-repetition excursion pi B Tc (review 1.4 S7 corrected the stated reason); plus 1e-6. The VCO bound is
    attained at the end of the ramp; its 1e-9 floor absorbs cosine rounding (measured excess 2.0e-14 V at B = 1e-6,
    i.e. ~eps |phi| at |phi| ~ 150 rad; an earlier "~2e-15" was mis-read, 1.4 P7)."""
    base = wf.example_scaled("sawtooth")
    cw = wf.CWWaveform(base.f0)
    fs = 1e6
    t = base.T_rep + wf.time_axis(base.T_rep, fs)                # repetition n = 1 only
    for B in (1e-2, 1e-6):
        c = wf.ChirpConfig(f0=base.f0, B=B, Tc=base.Tc, T_idle=base.T_idle, K_v=base.K_v)
        d_reset = np.max(np.abs(wf.tx_signal(t, c, model="reset") - cw.signal(t)))
        assert d_reset == pytest.approx(np.sqrt(2), abs=np.sqrt(2) * (1 - np.cos(np.pi * base.f0 / fs)) + 1e-6 + 2 * np.pi * B * base.Tc)
        d_vco = np.max(np.abs(wf.tx_signal(t, c, model="vco") - cw.signal(t)))
        assert d_vco <= 2 * np.pi * B * base.Tc + 1e-9               # |phase diff| <= 2 pi (B Tc/2)(n+1), n = 1
