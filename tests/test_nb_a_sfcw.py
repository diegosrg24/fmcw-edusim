"""Increment 1.5 — continuous stepped-frequency waveform (SFCW) (SYNTHETIC).

Model under test (fmcwsim.waveform.SteppedFrequencyWaveform): f_k = f0 + k df, dwell T_step, N steps, periodic
sweep T_rep = N T_step, left-closed dwells, three phase conventions ('continuous', 'coherent', 'reset').
Independent references (none calls the implementation's closed form):
  * exact integer/rational arithmetic for step membership j = floor(t / T_step) with t = i / fs;
  * explicit step-by-step summation of cycles in fractions.Fraction (a different algorithm from the closed form);
  * cumulative trapezoid integration of f (analytic error bound per frequency jump);
  * the CW model of increment 1.4 (N = 1 limit).
Tolerance classes: EXACT, ANALYTIC, ANALYTIC-ORDER. Per-test records: docs/reviews/1.5_sfcw_validation.md.
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest

from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
MODELS = ("continuous", "coherent", "reset")


def _sf(f0="1000", df="500", N=8, T="0.0025"):
    return wf.SteppedFrequencyWaveform(float(f0), float(df), N, float(T)), (F(f0), F(df), N, F(T))


def _exact_cycles(i, fs, p, model):
    """Exact cycles at t = i/fs (Fractions) by EXPLICIT SUMMATION over completed dwells (continuous) or the
    defining expressions (coherent, reset). p = (f0, df, N, T) as Fractions."""
    f0, df, N, T = p
    t = F(i) / fs
    j = math.floor(t / T)
    k = j % N
    u = t - j * T
    fk = f0 + k * df
    if model == "coherent":
        return fk * t
    if model == "reset":
        return fk * u
    if j >= 0:
        done = sum((f0 + (m % N) * df) * T for m in range(j))
    else:
        done = -sum((f0 + (m % N) * df) * T for m in range(j, 0))
    return done + fk * u


# --- definition and interface ------------------------------------------------------------------
def test_sfcw_is_its_own_model():
    """Q: is SFCW a separate Waveform with the documented observables? EXACT."""
    w, _ = _sf()
    assert isinstance(w, wf.Waveform)
    assert not isinstance(w, (wf.LinearFMWaveform, wf.CWWaveform))
    assert w.T_rep == 8 * 2.5e-3 and w.f_min == 1000.0 and w.f_max == 4500.0
    assert w.bandwidth == 3500.0 and w.synthetic_bandwidth == 4000.0
    assert np.array_equal(w.step_frequencies(), 1000.0 + 500.0 * np.arange(8))
    s = wf.example_sfcw_scaled()                               # review 1.5 Q14: the notebook relies on these
    assert (s.f0, s.df, s.N, s.T_step) == (1e3, 500.0, 8, 2.5e-3)
    assert s.df * s.T_step == 1.25 and s.f0 * s.T_step == 2.5


@pytest.mark.parametrize("args", [(0, 500, 8, 1e-3), (1e3, 0, 8, 1e-3), (1e3, -5, 8, 1e-3), (1e3, 500, 0, 1e-3),
                                  (1e3, 500, 2.5, 1e-3), (1e3, 500, True, 1e-3), (1e3, 500, 8, 0.0),
                                  (np.nan, 500, 8, 1e-3), (1e3, np.inf, 8, 1e-3), (1e3, 500, 8, np.nan)])
def test_sfcw_rejects_invalid_parameters(args):
    with pytest.raises(ValueError):
        wf.SteppedFrequencyWaveform(*args)


# --- boundary membership (revisits 1.3) ---------------------------------------------------------
@pytest.mark.parametrize("fs_s,T_s", [("100000", "0.0025"), ("100003", "0.0025"), ("12345.6", "0.002"),
                                      ("8000", "0.0025")])
def test_step_membership_matches_exact_integer_oracle(fs_s, T_s):
    """Q: does every sample t_i = i/fs fall in the dwell given by EXACT arithmetic, including samples exactly
    on a step boundary (integer and non-integer M = fs T_step)? Oracle: j = floor(i / (fs T)) with fs, T as exact
    rationals of their decimal strings (integer arithmetic). Expected: EXACT equality of n, k and of per-dwell
    sample counts ceil((j+1)M) - ceil(jM), over 600 dwells; u in [0, T_step)."""
    w, (f0, df, N, T) = _sf(T=T_s)
    fs = F(fs_s)
    M = fs * T
    n_steps = 600
    i = np.arange(int(math.ceil(n_steps * M)))
    num, den = (M.numerator, M.denominator)
    j_exact = (i * den) // num                                   # floor(i / M), exact integers
    n, u, k = w.segment(i / float(fs))
    assert np.array_equal(n * N + k, j_exact)
    assert np.array_equal(n, j_exact // N) and np.array_equal(k, j_exact % N)
    assert np.all((u >= 0.0) & (u < w.T_step))
    counts = np.bincount(n * N + k, minlength=n_steps)[:n_steps - 1]
    pred = [math.ceil((jj + 1) * M) - math.ceil(jj * M) for jj in range(n_steps - 1)]
    assert np.array_equal(counts, pred)


def test_step_membership_at_far_boundaries_and_negative_times():
    """Q: is classification still exact for samples one before/on/after boundaries at very large step indices
    (|t| fs up to 2.5e9) and for t < 0 (periodic extension)? Integer M = 250. Oracle: exact integer floor.
    1.3 analysis: for decimal (small-denominator) M near-coincidence errors need |t| fs ~ 1e13."""
    w, _ = _sf()
    fs = 1e5                                                     # M = fs T = 250
    jb = np.array([1, 7, 8, 9, 1000, 123457, 10**6 + 3, 10**7 - 1])
    i = np.concatenate([jb * 250 + d for d in (-1, 0, 1)])
    i = np.concatenate([i, -i])
    n, u, k = w.segment(i / fs)
    j_exact = np.floor_divide(i, 250)
    assert np.array_equal(n * 8 + k, j_exact)
    on = (i % 250) == 0
    assert np.all(u[on] == 0.0)


def test_snapping_tolerance_is_pinned_at_the_T_step_scale():
    """Q (review 1.5 Q4): is the coincidence tolerance tol0 = 16 eps max(|b|, T_step) (factor bracketed, not exact;
    see test_snapping_tolerance_bracket_on_both_sides_of_any_boundary, acceptance review A3)? Instants b - c tol0
    just BEFORE a boundary b: c = 0.5 must snap onto b (new step, u = 0); c = 4 must stay in the previous step.
    Pins tol from both sides (x10 or /16 fails) and its scale: at b = T_step (small t) a T_rep-scaled tolerance
    (N = 8 times larger) would snap c = 4. EXACT behaviour."""
    w, _ = _sf()
    for jj in (1, 3, 1000, 123457):
        b = jj * w.T_step
        tol0 = 16 * EPS * max(abs(b), w.T_step)
        n, u, k = w.segment(np.array([b - 0.5 * tol0, b - 4 * tol0]))
        assert n[0] * 8 + k[0] == jj and u[0] == 0.0
        assert n[1] * 8 + k[1] == jj - 1 and u[1] > 0.9 * w.T_step


_SNAP_JJ = (0, 1, 3, 1000, 123457, -1, -3, -1000, -123457)


@pytest.mark.parametrize("jj", _SNAP_JJ)
def test_snapping_tolerance_bracket_on_both_sides_of_any_boundary(jj):
    """Q (acceptance review A3/A5): around boundary b = jj T_step, including b = 0 and negative boundaries, which
    instants snap onto b? Oracle (independent of the implementation): the EXACT rational distance
    d = |Fraction(t) - jj * 1/400| (decimal T_step = 2.5 ms; it differs from the float T_step by < 1 ulp, i.e. by
    at most ~1.5 % of tol0 at jj = 123457) against tol0 = 16 eps max(|t|, T_step).
    * d <= 0.8 tol0 -> step jj, u == 0;
    * d >= 1.2 tol0 -> no snap: step jj - 1 (t < b, u close to T_step) or step jj (t > b, u = t - b > 0).
    The band (0.8, 1.2) is left undecided as a conservative margin; the implementation's actual rounding budget is a
    few per cent of tol0 (acceptance re-verification B4). With the probe set below the factor 16 is pinned to
    roughly (0.75, 1.25)x (x0.78 ... x1.22 are not detected), not exactly. Also checks inst_frequency == f0 + (step mod N) df from the ORACLE step, so f
    cannot disagree with the snapped index. EXACT behaviour."""
    w, (_, _, N, T) = _sf()
    b = jj * w.T_step
    tol0 = 16 * EPS * max(abs(b), w.T_step)
    seen = {"snap": 0, "below": 0, "above": 0}
    for c in (0.25, 0.5, 0.75, 1.25, 1.5, 4.0, 8.0):
        for sgn in (-1.0, 1.0):
            t = b + sgn * c * tol0
            d = abs(F(t) - jj * T)
            ratio = d / F(16 * EPS * max(abs(t), w.T_step))
            if F(4, 5) < ratio < F(6, 5):
                continue                                   # inside the rounding band: not decided by the oracle
            n, u, k = w.segment(np.array([t]))
            j = int(n[0]) * N + int(k[0])
            if ratio <= F(4, 5):
                exp_j = jj
                assert j == jj and u[0] == 0.0, (jj, c, sgn)
                seen["snap"] += 1
            elif F(t) < jj * T:
                exp_j = jj - 1
                assert j == jj - 1 and u[0] > 0.999 * w.T_step, (jj, c, sgn)
                seen["below"] += 1
            else:
                exp_j = jj
                assert j == jj and 0.0 < u[0] < 1e-6 * w.T_step + 16 * tol0, (jj, c, sgn)
                seen["above"] += 1
            assert w.inst_frequency(t) == w.f0 + (exp_j % N) * w.df, (jj, c, sgn)
    assert all(v >= 2 for v in seen.values()), seen        # non-vacuity: every outcome exercised


def test_instants_at_and_just_below_zero():
    """Q (review A3): t = 0, -0.0, subnormal and 1e-18 s on either side of the first boundary b = 0 (tol0 =
    16 eps T_step = 8.9e-18 s) belong to step 0 (f0 = 1000 Hz, u = 0); -1e-15 s is outside tol0 and belongs to the
    last step of repetition -1 (f_{N-1} = 4500 Hz). EXACT."""
    w, _ = _sf()
    for t in (0.0, -0.0, 5e-324, -5e-324, 1e-18, -1e-18, -4e-18):
        n, u, k = w.segment(np.array([t]))
        assert (n[0], k[0], u[0]) == (0, 0, 0.0) and w.inst_frequency(t) == 1000.0, t
    n, u, k = w.segment(np.array([-1e-15]))
    assert (n[0], k[0]) == (-1, 7) and w.inst_frequency(-1e-15) == 4500.0
    assert abs(u[0] - (w.T_step - 1e-15)) <= 4 * EPS * w.T_step


def test_frequency_is_constant_within_each_dwell_and_right_continuous():
    """Q: is f exactly f_k inside a dwell, f_k at its left boundary, f_{k-1} just before it, f_{N-1} just
    before a repetition boundary and before t = 0? EXACT (decimal parameters give exact floats f0 + k df)."""
    w, (f0, df, N, T) = _sf()
    t = wf.time_axis(3 * w.T_rep, 1e5)
    f = w.inst_frequency(t)
    n, _, k = w.segment(t)
    j = n * N + k
    for jj in np.unique(j):
        fj = f[j == jj]
        assert np.all(fj == fj[0]) and fj[0] == float(f0 + (jj % N) * df)
    e = 1e-9
    for jj in range(1, 17):
        b = jj * w.T_step
        assert w.inst_frequency(b) == float(f0 + (jj % N) * df)
        assert w.inst_frequency(b - e) == float(f0 + ((jj - 1) % N) * df)
    assert w.inst_frequency(-e) == float(f0 + (N - 1) * df) and w.inst_frequency(0.0) == float(f0)


# --- phase ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("model", MODELS)
def test_phase_matches_exact_cycles_by_explicit_summation(model):
    """Q: is the closed-form phase of each convention equal to the exact cycles (explicit dwell-by-dwell sum for
    'continuous'; definitions for the others)? Grids: integer and non-integer M, t over 3 sweeps, plus t < 0.
    ANALYTIC-ORDER tolerance: each of the summed terms (|n| C_rep, C_k, f_k u) is rounded (<= ~4 eps of its own
    magnitude, so the scale is the SUM OF TERM MAGNITUDES, not |C|: near t < 0 they cancel, e.g. -55 + 43.75 + 11.2
    = -0.045 cycles), plus the local-time rounding (~eps |t|) times f_max; x2 margin:
    8 eps (|n| C_rep + C_k + f_max T + |C| + f_max |t|) + 1e-15 cycles. (The first version used |C| alone and failed
    at t = -10 us by x1.09; corrected before commit, recorded in docs/reviews/1.5_sfcw_validation.md.)"""
    w, p = _sf()
    C_rep = 55.0
    for fs_s in ("100000", "100003"):
        fs = F(fs_s)
        i = np.unique(np.concatenate([np.linspace(0, 6000, 301).astype(int), [499, 500, 501, 1999, 2000, 2001],
                                      -np.arange(1, 600, 37)]))
        t = i / float(fs)
        cyc = w.phase(t, model=model) / wf.TWO_PI
        ref = np.array([float(_exact_cycles(int(ii), fs, p, model)) for ii in i])
        n, _, k = w.segment(t)
        terms = np.abs(n) * C_rep + (k * 2.5 + 1.25 * k * (k - 1) / 2) + w.f_max * w.T_step
        tol = 8 * EPS * (terms + np.abs(ref) + w.f_max * np.abs(t)) + 1e-15
        assert np.all(np.abs(cyc - ref) <= tol), (fs_s, np.max(np.abs(cyc - ref) / tol))


@pytest.mark.parametrize("model", MODELS)
def test_initial_phase_convention(model):
    """phi(0) = phi0 EXACTLY in every convention; phi0 only adds a constant. EXACT / ANALYTIC (2 eps |phi|)."""
    w, _ = _sf()
    for phi0 in (0.0, 0.4, -2.0):
        assert w.phase(0.0, model=model, phi0=phi0) == phi0
        assert w.signal(np.array([0.0]), A=2.5, model=model, phi0=phi0)[0] == 2.5 * np.cos(phi0)   # review 1.5 Q5
    t = wf.time_axis(w.T_rep, 1e5)
    d = w.phase(t, model=model, phi0=0.7) - w.phase(t, model=model)
    assert np.all(np.abs(d - 0.7) <= 2 * EPS * (np.abs(w.phase(t, model=model)) + 0.7))


def test_phase_transitions_at_step_boundaries_follow_each_convention():
    """Q: what happens to the phase across a step boundary b (incl. the end-of-sequence wrap and b = 0)?
    Expected (ANALYTIC), one-sided difference over b +- e:
      continuous: 2 pi (f_k + f_prev) e          (continuous phase, kink only)
      coherent  : 2 pi [(f_k - f_prev) b + (f_k + f_prev) e]
      reset     : 2 pi [f_k e - f_prev (T_step - e)]
    Tolerance: rounding of two phases (4 eps |phi| each) plus the rounding of b +- e (eps |b|) times 2 pi f_max."""
    w, (f0, df, N, T) = _sf()
    e = 1e-9
    for jj in list(range(0, 18)) + [-1, -8, 123]:
        b = jj * w.T_step
        fk, fp = float(f0 + (jj % N) * df), float(f0 + ((jj - 1) % N) * df)
        pred = {"continuous": (fk + fp) * e, "coherent": (fk - fp) * b + (fk + fp) * e,
                "reset": fk * e - fp * (w.T_step - e)}
        for model in MODELS:
            jump = (w.phase(b + e, model=model) - w.phase(b - e, model=model)) / wf.TWO_PI
            scale = abs(w.phase(b, model=model)) / wf.TWO_PI + w.f_max * abs(b) + abs(pred[model])
            assert abs(jump - pred[model]) <= 8 * EPS * scale + 2 * w.f_max * EPS * abs(b) + 1e-15, (jj, model)


def test_continuous_phase_equals_trapezoid_integral_within_the_jump_bound():
    """Q: is the 'continuous' phase the integral of f? Reference: cumulative trapezoid of sampled f (independent).
    ANALYTIC bound: the trapezoid is exact on constant f; each jump of size |dF| inside or at the edge of one
    interval dt contributes at most pi |dF| dt. Bound(t) = pi dt sum of |jumps| up to t, plus rounding N eps |phi|."""
    w, _ = _sf()
    for fs in (1e5, 100003.0):
        t = wf.time_axis(3 * w.T_rep, fs)
        f = w.inst_frequency(t)
        num = wf.phase_numeric(t, f)
        exact = w.phase(t) - w.phase(t[0])
        jumps = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(f)))])
        bound = np.pi * jumps / fs + len(t) * EPS * np.abs(exact) + 1e-12
        assert np.all(np.abs(num - exact) <= bound)
        assert np.max(np.abs(num - exact)) > 0.1 * np.max(bound[len(t) // 2:])   # the bound is not vacuous


def test_end_of_sequence_is_periodic():
    """Q: what happens after the last step? Expected (ANALYTIC): f(t + T_rep) = f(t) EXACTLY; the continuous phase
    advances by exactly C_rep = N f0 T + df T N(N-1)/2 cycles per sweep (here 8*2.5 + 1.25*28 = 55 cycles);
    reset phase is T_rep-periodic. ANALYTIC-ORDER tolerances as above."""
    w, _ = _sf()
    t = wf.time_axis(w.T_rep, 1e5) + 0.3e-5                       # off-boundary instants
    assert np.array_equal(w.inst_frequency(t + w.T_rep), w.inst_frequency(t))
    d = (w.phase(t + w.T_rep) - w.phase(t)) / wf.TWO_PI
    assert np.all(np.abs(d - 55.0) <= 8 * EPS * (np.abs(w.phase(t + w.T_rep)) / wf.TWO_PI + w.f_max * w.T_rep * 2))
    dr = w.phase(t + w.T_rep, model="reset") - w.phase(t, model="reset")
    assert np.all(np.abs(dr) <= 8 * EPS * (np.abs(w.phase(t, model="reset")) + wf.TWO_PI * w.f_max * w.T_rep * 2))


def test_signal_periodicity_depends_on_whole_cycles_per_sweep():
    """Q (review 1.5 Q13): is the SIGNAL T_rep-periodic? Expected (ANALYTIC): 'continuous' iff C_rep in Z;
    'coherent' iff N T f_k in Z for all k; 'reset' always. T_step = 2.5 ms: C_rep = 55, N T f_k = 20 + 10 k (both
    periodic). T_step = 2.1 ms: C_rep = 8*2.1 + 1.05*28 = 46.2 and N T f0 = 16.8 (neither). Tolerance: rounding
    8 eps |phi| on the cosine argument."""
    for T_s, periodic in (("0.0025", True), ("0.0021", False)):
        w, _ = _sf(T=T_s)
        t = wf.time_axis(w.T_rep, 1e5) + 0.37e-5
        for m in MODELS:
            d = np.max(np.abs(w.signal(t + w.T_rep, model=m) - w.signal(t, model=m)))
            if periodic or m == "reset":
                assert d <= 8 * EPS * np.max(np.abs(w.phase(t + w.T_rep, model=m))) + 1e-12
            else:
                assert d > 0.5


# --- conventions -----------------------------------------------------------------------------------
@pytest.mark.parametrize("T_s", ["0.0025", "0.002", "0.0021"])
def test_continuous_vs_coherent_offset_and_equivalence_condition(T_s):
    """Q: how do phase-continuous and coherent synthesis differ? Expected (ANALYTIC):
    continuous - coherent = df T [n (N(N-1)/2 - k N) - k(k+1)/2] cycles (independent of f0); the signals are equal
    iff df T is an integer (T = 2 ms: df T = 1). Checked on unwrapped phases (offset exact to rounding) and signals."""
    w, (f0, df, N, T) = _sf(T=T_s)
    t = wf.time_axis(3 * w.T_rep, 1e5) + 0.37e-5
    n, _, k = w.segment(t)
    d = (w.phase(t) - w.phase(t, "coherent")) / wf.TWO_PI
    pred = float(df * T) * (n * (N * (N - 1) / 2 - k * N) - k * (k + 1) / 2)
    assert np.all(np.abs(d - pred) <= 8 * EPS * (np.abs(w.phase(t)) / wf.TWO_PI + w.f_max * np.abs(t)) + 1e-12)
    ds = np.max(np.abs(w.signal(t) - w.signal(t, model="coherent")))
    if (df * T).denominator == 1:
        assert ds <= 1e-10
    else:
        assert ds > 0.5


def test_reset_vs_coherent_offset_and_sufficient_condition():
    """Q: how do coherent and reset differ? Expected (ANALYTIC): coherent - reset = f_k j T cycles (j = global
    step index); with f0 T and df T integers (T = 2 ms) all three conventions give the same signal."""
    for T_s in ("0.0025", "0.002"):
        w, (f0, df, N, T) = _sf(T=T_s)
        t = wf.time_axis(3 * w.T_rep, 1e5) + 0.37e-5
        n, _, k = w.segment(t)
        d = (w.phase(t, "coherent") - w.phase(t, "reset")) / wf.TWO_PI
        pred = (float(f0) + k * float(df)) * (n * N + k) * float(T)
        assert np.all(np.abs(d - pred) <= 8 * EPS * (np.abs(w.phase(t, "coherent")) / wf.TWO_PI + 1) + 1e-12)
        if T_s == "0.002":
            for a, b in (("continuous", "coherent"), ("coherent", "reset")):
                assert np.max(np.abs(w.signal(t, model=a) - w.signal(t, model=b))) <= 1e-10


def test_single_step_reduces_to_cw():
    """Q: N = 1 limit. Expected (ANALYTIC): 'continuous' and 'coherent' equal the CW phase 2 pi f0 t (1.4 model);
    'reset' restarts every T_step and equals CW only where f0 T_step is an integer (cf. the 1.4 reset result)."""
    w = wf.SteppedFrequencyWaveform(1e3, 500.0, 1, 2.5e-3)
    cw = wf.CWWaveform(1e3)
    t = wf.time_axis(0.05, 1e5) + 0.37e-5
    for model in ("continuous", "coherent"):
        assert np.all(np.abs(w.phase(t, model) - cw.phase(t)) <= 8 * EPS * (np.abs(cw.phase(t)) + 1))
    assert np.all(w.inst_frequency(t) == 1e3) and w.bandwidth == 0.0
    assert np.max(np.abs(w.signal(t, model="reset") - cw.signal(t))) > 1.0       # f0 T = 2.5: half-cycle offsets
    w2 = wf.SteppedFrequencyWaveform(1e3, 500.0, 1, 2e-3)                      # f0 T = 2
    assert np.max(np.abs(w2.signal(t, model="reset") - cw.signal(t))) <= 1e-10


# --- numerics and the sampling guard ------------------------------------------------------------------
def test_numerical_edge_cases_and_models():
    w, _ = _sf()
    bad = np.array([np.nan, np.inf, -np.inf])
    assert np.all(np.isnan(w.inst_frequency(bad)))
    for model in MODELS:
        assert np.all(np.isnan(w.phase(bad, model=model)))
    n, u, k = w.segment(bad)
    assert np.all(np.isnan(u)) and np.all(n == 0) and np.all(k == 0)
    assert w.phase(0.5).shape == () and w.inst_frequency(np.array([])).shape == (0,)
    assert np.array_equal(w.phase(np.arange(3)), w.phase(np.arange(3.0)))
    t = wf.time_axis(w.T_rep, 1e5)
    assert np.array_equal(w.phase(t, model="vco"), w.phase(t))
    with pytest.raises(ValueError):
        w.phase(t, model="pulsed")


def test_sampling_guard_never_samples_a_ghz_carrier():
    """Q: can a GHz SFCW be represented as sampled at an IF-like rate? Expected (EXACT behaviour): refused with
    fs passed, and without fs for uniform, jittered, reversed, unsorted and 2-D instant arrays (largest gap >=
    1/(2 f_max)); invalid fs always refused; a single instant is analytic evaluation; the scaled SFCW is accepted
    at fs > 2 f_max = 9 kHz and refused at 9 kHz."""
    g = wf.example_sfcw_band_matched()
    assert g.f0 == 2.1475e9 and g.df == 5.05e6 and g.N == 100 and g.synthetic_bandwidth == pytest.approx(505e6)
    assert g.T_step == 0.2e-3 and g.T_rep == pytest.approx(20e-3, rel=1e-15)     # review A9: example fully pinned
    t = np.arange(64) / 1e6
    rng = np.random.default_rng(1)
    for arr in (t, t + rng.uniform(0, 1e-8, t.size), t[::-1], rng.permutation(t), t.reshape(8, 8)):
        with pytest.raises(ValueError):
            g.signal(arr)
    for fs in (1e6, 1e9, 2 * g.f_max):
        with pytest.raises(ValueError):
            g.signal(t, fs=fs)
    for bad in (np.nan, np.inf, 0.0, -1.0):
        with pytest.raises(ValueError):
            g.signal(t, fs=bad, strict=False)
    g.signal(0.123)                                             # one instant: analytic evaluation
    w, _ = _sf()
    tw = wf.time_axis(w.T_rep, 9e3)
    with pytest.raises(ValueError):
        w.signal(tw, fs=9e3)
    with pytest.raises(ValueError):
        w.signal(tw)
    w.signal(wf.time_axis(w.T_rep, 9.1e3))
    w.signal(tw, strict=False)                                  # explicit opt-in to show aliasing
    with pytest.raises(ValueError):                             # gap exactly 1/(2 f_max): fs = 2 f_max, refused
        w.signal(np.array([0.0, 0.5 / w.f_max]))
    w.signal(np.array([0.0, np.nextafter(0.5 / w.f_max, 0.0)]))  # just under: accepted


def test_staircase_lies_under_the_sawtooth_of_equal_synthetic_bandwidth():
    """SFCW vs sawtooth of the same f0, period T_rep and slope df/T_step (B = N df), ANALYTIC: the difference
    f_saw - f_sfcw = df * u / T_step with u the dwell time, i.e. in [0, df), 0 at each dwell start, mean df/2."""
    sf, _ = _sf()
    saw = wf.SawtoothFMCW(sf.f0, sf.synthetic_bandwidth, sf.T_rep)
    fs = 200e3                                         # M = fs T_step = 500 samples per dwell (exact)
    t = np.arange(0, 2 * 8 * 500) / fs
    d = saw.inst_frequency(t) - sf.inst_frequency(t)
    i = np.arange(t.size)
    expected = sf.df * (i % 500) / 500.0               # exact dwell index from integers
    tol = 64 * EPS * sf.f_max
    assert np.max(np.abs(d - expected)) <= tol
    assert np.all(np.abs(d[i % 500 == 0]) <= tol)       # staircase touches the ramp at each dwell start
    assert d.max() < sf.df
    assert abs(d.mean() - sf.df * 499 / 1000) <= tol     # discrete mean of df*m/500, m = 0..499
