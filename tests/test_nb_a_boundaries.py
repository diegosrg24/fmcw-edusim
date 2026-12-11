"""Increment 1.3 — deterministic sample classification at chirp boundaries (SYNTHETIC).

Convention under test (fmcwsim/waveform.py, "discrete-time boundary convention"): segments are half-open
[start, end); an instant within tol = 16 eps max(|t|, T_rep) of a boundary is ON it; T_rep is never changed.

Independent oracle: exact rational arithmetic (fractions.Fraction) on the DECIMAL parameter values, i.e. the
instants a human means by "fs = 1 MHz, T_c = 10 ms". Measured numbers are recorded in
docs/reviews/1.3_boundary_validation.md.
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest

from fmcwsim import waveform as wf

# (label, fs, Tc, T_idle, shape) as DECIMAL STRINGS -> exact oracle; floats -> implementation
CASES = [
    ("saw_int", "1000000", "0.01", "0.00225", "sawtooth"),       # M = fs T_rep = 12250
    ("saw_nonint", "1000000", "0.01", "0.0022503", "sawtooth"),  # M = 12250.3 (n M integer every 10 reps)
    ("tri_int", "1000000", "0.01", "0", "triangle"),             # M = 20000
    ("tri_nonint", "1000000", "0.0100001", "0", "triangle"),     # M = 20000.2 (integer every 5 reps)
    ("saw_int_200k", "200000", "0.01", "0.00225", "sawtooth"),   # M = 2450
]


def _setup(fs_s, Tc_s, Ti_s, shape):
    Tr = F(Tc_s) + F(Ti_s) if shape == "sawtooth" else 2 * F(Tc_s)
    cfg = wf.ChirpConfig(f0=1e3, B=4e3, Tc=float(Tc_s), T_idle=float(Ti_s), waveform=shape, K_v=1e3)
    return cfg, F(fs_s), Tr, F(Tc_s)


def _ceil(x: F) -> int:
    return -((-x.numerator) // x.denominator)


def _boundary_neighbourhood(fs, Tr, Tc, n_list):
    """k of the first sample at/after each boundary, and its two neighbours."""
    ks = set()
    for n in n_list:
        for b in (n * Tr * fs, (n * Tr + Tc) * fs):
            kc = _ceil(b)
            ks.update((kc - 1, kc, kc + 1))
    return np.array(sorted(k for k in ks if k >= 0), dtype=np.int64)


def _float_bound(t, cfg):
    """ANALYTIC float64 bound for a sampled frequency at absolute time t: tau carries ~4 eps |t| of
    absolute error (times slope S) plus relative rounding of f itself (4 eps f_max)."""
    eps = np.finfo(float).eps
    return cfg.slope * 4 * eps * max(t, cfg.T_rep) + 4 * eps * cfg.f_max


def _oracle(k, fs, Tr, Tc):
    t = F(int(k)) / fs
    n = t // Tr
    tau = t - n * Tr
    return int(n), tau, int(tau >= Tc)


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("label,fs_s,Tc_s,Ti_s,shape", CASES)
def test_boundary_classification_matches_exact_rational_oracle(label, fs_s, Tc_s, Ti_s, shape):
    """Q: is every sample at, just before, and just after a ramp/idle/turning/repetition boundary put in
    the segment the exact (decimal) arithmetic assigns, for integer AND non-integer fs*T_rep?
    Expected: identical (n, seg) for 100 % of samples; |tau - tau_exact| <= tol.
    Domain: fs 0.2-1 MHz, M = 2450-20000.2, repetitions n = 0..99 999 (t up to ~2000 s, k up to 2e9).
    Proves: deterministic, round-off-independent classification in this domain (before 1.3: 16936 of
    85715 samples wrong for saw_int). Does NOT prove: correctness for GENERIC (non-decimal) fs*T_rep at
    |t| fs >~ sqrt(M/(16 eps)) ~ 2e9, where genuine sub-tol near-coincidences start (review 1.3 R3), nor for
    decimal parameters at |t| fs >~ 1e13. tau tolerance is INDEPENDENT of the implementation's tol (review
    1.3 R4): ANALYTIC float error of t - n T_rep, <= ~2.5 eps max(|t|, T_rep), checked against 4 eps."""
    cfg, fs, Tr, Tc = _setup(fs_s, Tc_s, Ti_s, shape)
    ks = _boundary_neighbourhood(fs, Tr, Tc, list(range(0, 100_000, 97)) + [1, 2, 9, 10, 99_999])
    t = ks / float(fs)
    n_i, tau_i, seg_i = wf.segment_of(t, cfg)
    tau_bound = 4 * np.finfo(float).eps * np.maximum(t, cfg.T_rep)
    for j, k in enumerate(ks):
        n_o, tau_o, seg_o = _oracle(k, fs, Tr, Tc)
        assert (n_i[j], seg_i[j]) == (n_o, seg_o), f"{label}: k={k}"
        assert abs(tau_i[j] - float(tau_o)) <= tau_bound[j], f"{label}: k={k}"


def test_exact_boundary_samples_take_values_of_the_new_segment():
    """Q: what are f, v and phase AT a sawtooth boundary sample and at its neighbours?
    Expected (right-continuous convention, M = 12250, M_c = 10000 integer):
      k = nM        : tau = 0 exactly, seg 0, f = f0, v = V0, reset phase = phi0, vco phase = n Phi_rep
      k = nM + Mc   : tau = T_c exactly, seg 1 (idle), f = f0, v = V0
      k = nM + Mc-1 : last ramp sample, f = f0 + S (T_c - 1/fs) = f0 + B - S/fs
      k = nM - 1    : idle, f = f0.
    Proves: boundary values follow the documented convention. Does NOT prove: that the convention is the
    physically 'right' value at a discontinuity (a measure-zero choice; only phase is physical there)."""
    cfg = wf.example_scaled("sawtooth")
    fs, M, Mc = 1e6, 12250, 10000
    S = cfg.slope
    Phi = wf.phase_per_repetition(cfg)
    for n in (0, 1, 7, 1000, 99_999):
        k0 = np.array([n * M]); kc = np.array([n * M + Mc])
        _, tau, seg = wf.segment_of(k0 / fs, cfg)
        assert tau[0] == 0.0 and seg[0] == 0
        assert wf.inst_frequency(k0 / fs, cfg)[0] == cfg.f0
        assert wf.control_voltage(k0 / fs, cfg)[0] == cfg.V0
        assert wf.phase_analytic(k0 / fs, cfg, model="reset", phi0=0.3)[0] == 0.3
        assert wf.phase_analytic(k0 / fs, cfg)[0] == pytest.approx(n * Phi, rel=1e-13, abs=1e-12)
        _, tau, seg = wf.segment_of(kc / fs, cfg)
        assert tau[0] == cfg.Tc and seg[0] == 1
        assert wf.inst_frequency(kc / fs, cfg)[0] == cfg.f0
        f_last = wf.inst_frequency((kc - 1) / fs, cfg)[0]
        # ANALYTIC tolerance: tau = t - n T_rep carries an absolute float64 error of a few eps*|t|
        # (t ~ 1225 s at n = 99 999 -> ~3e-13 s), so f inherits S * 4 eps |t| (~1e-7 Hz), plus eps*f.
        t_last = (kc[0] - 1) / fs
        bound = S * 4 * np.finfo(float).eps * max(t_last, cfg.T_rep) + 4 * np.finfo(float).eps * cfg.f_max
        assert abs(f_last - (cfg.f0 + cfg.B - S / fs)) <= bound
        if n >= 1:
            assert wf.inst_frequency((k0 - 1) / fs, cfg)[0] == cfg.f0


def test_triangle_turning_points_are_symmetric_and_continuous():
    """Q: at the triangle apex (tau = T_c) and valley (tau = 0), is the sampled frequency continuous and
    symmetric?  Expected (M_c = 10000): apex sample f = f0 + B, seg 1 (down-ramp starts); both neighbours
    f0 + B - S/fs; valley sample f = f0, seg 0; both neighbours f0 + S/fs.
    Proves: no artificial jump/asymmetry at turning points. Does NOT prove anything about off-grid apexes
    (covered by the oracle test, tri_nonint)."""
    cfg = wf.example_scaled("triangle")
    fs, Mc = 1e6, 10000
    S = cfg.slope
    for n in (0, 3, 50_000):
        apex, valley = 2 * n * Mc + Mc, 2 * n * Mc
        k = np.array([apex - 1, apex, apex + 1]); f = wf.inst_frequency(k / fs, cfg)
        assert wf.segment_of(k / fs, cfg)[2].tolist() == [0, 1, 1]
        b = _float_bound(apex / fs, cfg)
        assert abs(f[1] - (cfg.f0 + cfg.B)) <= b
        assert abs(f[0] - (cfg.f0 + cfg.B - S / fs)) <= b
        assert abs(f[2] - (cfg.f0 + cfg.B - S / fs)) <= b
        if n >= 1:
            k = np.array([valley - 1, valley, valley + 1]); f = wf.inst_frequency(k / fs, cfg)
            assert wf.segment_of(k / fs, cfg)[2].tolist() == [1, 0, 0]
            b = _float_bound(valley / fs, cfg)
            assert abs(f[1] - cfg.f0) <= b
            assert abs(f[0] - (cfg.f0 + S / fs)) <= b
            assert abs(f[2] - (cfg.f0 + S / fs)) <= b


@pytest.mark.parametrize("label,fs_s,Tc_s,Ti_s,shape", CASES)
def test_samples_per_repetition_and_grid_offset(label, fs_s, Tc_s, Ti_s, shape):
    """Q: how many samples fall in each repetition, and where does the first one sit?
    Expected: N_n = ceil((n+1)M) - ceil(nM) (= M for integer M; floor(M) or ceil(M) otherwise, with
    ceil(M) occurring a fraction frac(M) of the time); first-sample offset delta_n = (ceil(nM) - nM)/fs
    (0 for integer M; slides in [0, 1/fs) otherwise). T_rep itself is unchanged.
    Proves: the grid is NOT forced to an integer number of samples per repetition, and the slide is the
    exact analytic one. Does NOT prove: anything about later processing that assumes equal-length chirps."""
    cfg, fs, Tr, Tc = _setup(fs_s, Tc_s, Ti_s, shape)
    # T_rep is the float sum of the given durations and is not altered by sampling calls (review 1.3 R6)
    T_rep_before = cfg.T_rep
    assert T_rep_before == (cfg.Tc + cfg.T_idle if shape == "sawtooth" else 2.0 * cfg.Tc)
    n_reps = 40
    M = fs * Tr
    counts = wf.repetition_sample_counts(float(fs), cfg, n_reps)
    assert cfg.T_rep == T_rep_before
    expected = [_ceil((n + 1) * M) - _ceil(n * M) for n in range(n_reps)]
    assert counts.tolist() == expected
    if M.denominator == 1:
        assert set(counts.tolist()) == {int(M)}
    else:
        assert set(counts.tolist()) <= {math.floor(M), math.ceil(M)}
        frac = M - math.floor(M)
        assert sum(c == math.ceil(M) for c in counts) == round(float(frac) * n_reps)  # n_reps multiple of period
    for n in range(n_reps):
        k_first = _ceil(n * M)
        _, tau, _ = wf.segment_of(np.array([k_first / float(fs)]), cfg)
        # ANALYTIC-ORDER tolerance (review 1.3b V5): tau = t - n T_rep carries ~2 eps |t| (4.4e-16 t) of float64
        # error plus an absolute floor of 1e-15 s; measured max 0.50 of this tolerance.
        assert tau[0] == pytest.approx(float((k_first - n * M) / fs), abs=1e-15 + 4e-16 * k_first / float(fs))


def test_classification_does_not_depend_on_how_the_instant_was_computed():
    """Q: the same instant reached by different float paths (k/fs, n T_rep + r/fs, n*T_rep + T_c) must be
    classified identically. Expected: identical (n, seg); tau spread <= 8 eps max(|t|, T_rep) (ANALYTIC: each
    path carries <= ~4 eps of float error; independent of the implementation's tol, review 1.3 R4).
    Proves: determinism w.r.t. round-off path (the core 1.3 requirement). Does NOT prove: anything for
    paths with error > tol (e.g. accumulated sums t += dt over 1e9 steps — not used anywhere)."""
    cfg = wf.example_scaled("sawtooth")
    fs, M, Mc = 1e6, 12250, 10000
    for n in (1, 3, 77, 12_345, 99_999):
        for r in (0, 1, Mc - 1, Mc, Mc + 1, M - 1):
            paths = np.array([(n * M + r) / fs, n * cfg.T_rep + r / fs, (n * M + r) * (1 / fs)])
            if r == Mc:
                paths = np.append(paths, n * cfg.T_rep + cfg.Tc)
            nn, tau, seg = wf.segment_of(paths, cfg)
            assert len(set(nn.tolist())) == 1 and len(set(seg.tolist())) == 1, (n, r, nn, seg)
            assert np.ptp(tau) <= 8 * np.finfo(float).eps * max(paths.max(), cfg.T_rep)


@pytest.mark.parametrize("which", ["scaled_saw", "scaled_tri", "lab_like"])
def test_coincidence_tolerance_size_is_pinned(which):
    """Review 1.3 R4 (the suite previously passed with a tolerance 12 500x too large). Q: which instants are
    treated as ON a boundary? Expected (design tol = 16 eps max(|t|, T_rep), i.e. ~8-32 ulp of t):
    b +- 4 ulp(b) IS snapped (tau = exact boundary value, segment that starts at b);
    b +- 128 ulp(b) is NOT snapped (b - 128 ulp stays in the previous segment, b + 128 ulp has tau > boundary).
    Thresholds are expressed in ulp, independently of wf.boundary_tolerance. Proves: tol lies within
    (4, 128) ulp, i.e. a mutation of BOUNDARY_TOL_EPS by >~ 8x either way fails. Does NOT prove that 16 is
    optimal."""
    cfg = {"scaled_saw": wf.example_scaled("sawtooth"), "scaled_tri": wf.example_scaled("triangle"),
           "lab_like": wf.example_lab_like()}[which]
    bounds = []
    for n in (1, 10, 1000):
        bounds.append((n * cfg.T_rep, 0.0, n, 0))                       # repetition boundary
        if cfg.Tc < cfg.T_rep:
            bounds.append((n * cfg.T_rep + cfg.Tc, cfg.Tc, n, 1))      # interior boundary (idle / apex)
    for b, tau_b, n_b, seg_b in bounds:
        u = np.spacing(b)
        for k in (4, -4):
            n, tau, seg = wf.segment_of(np.array([b + k * u]), cfg)
            assert (n[0], tau[0], seg[0]) == (n_b, tau_b, seg_b), (which, b, k)
        n, tau, seg = wf.segment_of(np.array([b - 128 * u]), cfg)
        assert (n[0], seg[0]) != (n_b, seg_b) or tau[0] != tau_b, (which, b, "-128 ulp snapped")
        assert not (n[0] == n_b and seg[0] == seg_b), (which, b, "-128 ulp classified into the new segment")
        n, tau, seg = wf.segment_of(np.array([b + 128 * u]), cfg)
        assert (n[0], seg[0]) == (n_b, seg_b) and tau[0] > tau_b, (which, b, "+128 ulp")


def _legacy_local_time(t, cfg):
    """Pre-1.3 implementation, kept here ONLY as a regression reference."""
    t = np.asarray(t, dtype=float)
    n = np.floor(t / cfg.T_rep)
    tau = t - n * cfg.T_rep
    wrap = tau >= cfg.T_rep
    return np.where(wrap, n + 1, n), np.where(wrap, tau - cfg.T_rep, tau)


@pytest.mark.parametrize("label,fs_s,Tc_s,Ti_s,shape", CASES)
def test_off_boundary_samples_are_bit_identical_to_pre_1_3(label, fs_s, Tc_s, Ti_s, shape):
    """Q: did the refactor change the physical model? Expected: for every sample farther than tol from every
    boundary, (n, tau) are BIT-IDENTICAL to the pre-1.3 computation (so f, v, phase are unchanged); for the
    remaining (on-boundary) samples tau moves by <= tol.
    Proves: the only change is boundary determinism, not physics. Does NOT prove: the legacy model was
    right (that is covered by the 29 pre-existing tests, which pass unchanged)."""
    cfg, fs, Tr, Tc = _setup(fs_s, Tc_s, Ti_s, shape)
    t = np.arange(int(3.2 * float(Tr * fs))) / float(fs)
    n_new, tau_new, _ = wf.segment_of(t, cfg)
    n_old, tau_old = _legacy_local_time(t, cfg)
    tol = wf.boundary_tolerance(t, cfg.T_rep)
    dist = np.minimum(np.abs(tau_old), np.abs(tau_old - cfg.T_rep))
    if cfg.Tc < cfg.T_rep:
        dist = np.minimum(dist, np.abs(tau_old - cfg.Tc))
    off = dist > tol
    assert off.sum() > 0.99 * len(t)
    assert np.array_equal(n_new[off], n_old[off].astype(np.int64))
    assert np.array_equal(tau_new[off], tau_old[off])
    t_new = n_new * cfg.T_rep + tau_new
    t_old = n_old * cfg.T_rep + tau_old
    assert np.all(np.abs(t_new[~off] - t_old[~off]) <= 2 * tol[~off])   # same instant, re-labelled at most


@pytest.mark.parametrize("label,fs_s,Tc_s,Ti_s,shape", CASES)
def test_reset_model_differs_from_vco_by_exactly_n_phi_rep(label, fs_s, Tc_s, Ti_s, shape):
    """Q: on any sample grid (integer or sliding), how do the phase-continuous and phase-reset models relate?
    Expected: phi_vco(t) - phi_reset(t) = n(t) * Phi_rep for EVERY sample, n = repetition index.
    So within one repetition the two differ by a constant (relevant to the homodyne prediction F2, same
    chirp); across a boundary the constant changes by Phi_rep (cross-boundary case).
    CONSTRUCTION CHECK, NOT EVIDENCE (review 1.3 R6): in the code the two models differ by exactly
    n * phase_per_repetition, and this test predicts with the same n and the same function, so a wrong Phi_rep
    or a wrong n shared by both would pass. It guards the code structure across refactors only; the physics
    (VCO continuity, Phi_rep value) is tested by the one-sided-limit, offset-grid and hand-computed tests.
    Does NOT prove: the homodyne cancellation itself (needs the mixer, Stage 5)."""
    cfg, fs, Tr, Tc = _setup(fs_s, Tc_s, Ti_s, shape)
    t = np.arange(int(6.5 * float(Tr * fs))) / float(fs)
    n, _, _ = wf.segment_of(t, cfg)
    d = wf.phase_analytic(t, cfg, "vco") - wf.phase_analytic(t, cfg, "reset")
    pred = n * wf.phase_per_repetition(cfg)
    # CONSTRUCTION-check tolerance, SEMI-EMPIRICAL (review 1.3b V5): 1e-13 relative ~ 450 eps; measured <= 0.84 eps.
    assert np.max(np.abs(d - pred)) <= 1e-13 * np.max(np.abs(wf.phase_analytic(t, cfg)))


def test_waveform_interface_is_behaviour_preserving():
    """Q: does the class interface (SawtoothFMCW, TriangleFMCW, make_waveform) return exactly what the
    reference functions return? Expected: bit-identical arrays. Proves: the refactor adds an interface
    without changing numbers. Does NOT prove: anything about future CW/SFCW classes."""
    for cfg in (wf.example_scaled("sawtooth"), wf.example_scaled("triangle"), wf.example_lab_like()):
        w = wf.make_waveform(cfg)
        assert isinstance(w, wf.Waveform) and w.cfg == cfg
        assert (w.T_rep, w.bandwidth, w.f_min, w.f_max) == (cfg.T_rep, cfg.B, cfg.f0, cfg.f_max)
        t = np.arange(int(2.3 * cfg.T_rep * 2e5)) / 2e5
        assert np.array_equal(w.inst_frequency(t), wf.inst_frequency(t, cfg))
        assert np.array_equal(w.phase(t), wf.phase_analytic(t, cfg))
        assert np.array_equal(w.phase(t, "reset", 0.2), wf.phase_analytic(t, cfg, "reset", 0.2))
        assert np.array_equal(w.control_voltage(t), wf.control_voltage(t, cfg))
        for a, b in zip(w.segment(t), wf.segment_of(t, cfg)):
            assert np.array_equal(a, b)
    c = wf.example_scaled("sawtooth"); fs = 1e6; t = wf.time_axis(c.T_rep, fs)
    assert np.array_equal(wf.make_waveform(c).signal(t, A=2.0, fs=fs), wf.tx_signal(t, c, A=2.0, fs=fs))
    with pytest.raises(ValueError):
        wf.make_waveform(c).signal(t, fs=2 * c.f_max)
