"""Increment 1.7 — supported input domain of the NB-A waveform API (1.6a final verification W7, W10). SYNTHETIC.

Specification: docs/reviews/1.7_input_domain_spec.md (written and committed before the behaviour change, db4bfad).
  T1 t real (int/float dtypes); complex, bool, str -> TypeError.
  T2 non-finite t -> NaN f, phi, v, s; labels n = 0, seg/k = 0; local time NaN; no RuntimeWarning.
  T3 chirp and SFCW: finite |t| < t_lim = L_min / (32 eps) = 2**47 L_min, else ValueError for the whole call
     (L_min = shortest segment: min(T_c, T_idle) sawtooth with idle, T_c sawtooth without idle and triangle,
     T_step SFCW). Reason: beyond t_lim the coincidence tolerance 16 eps |t| exceeds L_min / 2, so the
     segment/repetition labels are no longer determined by t (invalid indices); t_lim also keeps |t/T| < 2**47,
     far from the int64 overflow at 2**63 found in W7. CW: no index, no limit.
  T4 bit-identity inside the domain: checked by a one-off script against 771284b (docs/reviews/1.7_implementation.md).
  P1 phi0 a real scalar (int/float, numpy integer/floating scalar or 0-d array); bool, complex, str, None, lists,
     arrays with ndim >= 1 -> TypeError.  P2 non-finite phi0 -> ValueError.
  P3 phi(0) = float(phi0) bitwise, every waveform and model.  P4 no magnitude limit; offset to rounding.
The reference t_lim is computed here from the parameters (independent of the implementation's attribute).
"""
import warnings

import numpy as np
import pytest

from fmcwsim import waveform as wf

EPS = np.finfo(float).eps


def _chirps():
    return [("saw_idle", wf.example_scaled("sawtooth"), 2.25e-3),
            ("saw_noidle", wf.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, T_idle=0.0), 10e-3),
            ("triangle", wf.example_scaled("triangle"), 10e-3),
            ("lab_like", wf.example_lab_like(), wf.example_lab_like().Tc)]


def _chirp_calls(c):
    """Every public chirp path that takes t, as (name, callable(t))."""
    w = wf.make_waveform(c)
    return [("segment_of", lambda t: wf.segment_of(t, c)[1]),
            ("control_voltage", lambda t: wf.control_voltage(t, c)),
            ("inst_frequency", lambda t: wf.inst_frequency(t, c)),
            ("phase vco", lambda t: wf.phase_analytic(t, c)),
            ("phase reset", lambda t: wf.phase_analytic(t, c, model="reset")),
            ("tx_signal", lambda t: wf.tx_signal(t, c, strict=False)),
            ("class phase", lambda t: w.phase(t)),
            ("class signal", lambda t: w.signal(t, strict=False)),
            ("class segment", lambda t: w.segment(t)[1])]


def _sfcw_calls(s):
    return [("segment", lambda t: s.segment(t)[1]), ("inst_frequency", lambda t: s.inst_frequency(t))] + \
        [(f"phase {m}", (lambda m: lambda t: s.phase(t, model=m))(m)) for m in s.MODELS] + \
        [("signal", lambda t: s.signal(t, strict=False))]


def test_t2_nonfinite_instants_give_nan_and_zero_labels_without_warning():
    """T2 for chirps (W7) and, unchanged, SFCW and CW: NaN outputs, labels 0, local time NaN, no warning.
    Finite instants of a mixed array are bit-identical to computing them alone."""
    bad = np.array([np.nan, np.inf, -np.inf])
    mixed = np.array([1.3e-3, np.nan, 7.7e-3, np.inf, -4.1e-3, -np.inf])
    fin = np.isfinite(mixed)
    sf, cw = wf.example_sfcw_scaled(), wf.example_cw_scaled()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name, c, _ in _chirps():
            n, tau, seg = wf.segment_of(bad, c)
            assert np.all(n == 0) and np.all(seg == 0) and np.all(np.isnan(tau)), name
            assert n.dtype == np.int64 and seg.dtype == np.int8
            for label, fn in _chirp_calls(c):
                assert np.all(np.isnan(fn(bad))), (name, label)
                out = fn(mixed)
                assert np.all(np.isnan(out[~fin])), (name, label)
                assert np.array_equal(out[fin], fn(mixed[fin])), (name, label)
        for label, fn in _sfcw_calls(sf):
            assert np.all(np.isnan(fn(bad))), label
        assert np.all(np.isnan(cw.phase(bad))) and np.all(np.isnan(cw.signal(bad, strict=False)))


def test_t3_time_limit_is_l_min_over_32_eps_for_chirps():
    """T3 at the exact boundary: |t| = nextafter(t_lim, 0) accepted, |t| = t_lim refused, both signs, every chirp
    path; one bad instant refuses the whole array; the W7 overflow cases (2**63 T_rep, 1e300) are refused. The
    implementation exposes the limit as wf.time_limit(cfg) and Waveform.t_lim, which must equal the reference."""
    for name, c, lmin in _chirps():
        t_lim = lmin / (32 * EPS)
        assert t_lim == lmin * 2.0 ** 47
        assert wf.time_limit(c) == t_lim and wf.make_waveform(c).t_lim == t_lim, name
        ok = np.array([np.nextafter(t_lim, 0.0), -np.nextafter(t_lim, 0.0)])
        for label, fn in _chirp_calls(c):
            assert np.all(np.isfinite(fn(ok))), (name, label)
            for t in (np.array([t_lim]), np.array([-t_lim]), np.array([1e-3, 2 * t_lim]),
                      np.array([2.0 ** 63 * c.T_rep]), np.array([-1e300])):
                with pytest.raises(ValueError, match="t_lim"):
                    fn(t)


def test_t3_degenerate_configuration_has_no_supported_instant():
    """T3 refinement (spec, recorded during implementation): the tolerance is 16 eps max(|t|, T), so a shortest
    segment L_min <= 32 eps T_rep is unresolvable at every t: t_lim = 0, every finite instant refused, non-finite
    instants still NaN. Just above the threshold the limit is L_min / (32 eps) as usual."""
    T_rep_like = 10e-3
    tiny = wf.ChirpConfig(f0=1e3, B=4e3, Tc=T_rep_like, T_idle=1e-18)
    assert wf.time_limit(tiny) == 0.0
    for _, fn in _chirp_calls(tiny):
        with pytest.raises(ValueError, match="t_lim"):
            fn(np.array([0.0]))
        assert np.all(np.isnan(fn(np.array([np.nan]))))
    lmin = 64 * EPS * (T_rep_like + 64 * EPS * T_rep_like)      # > 32 eps T_rep
    ok = wf.ChirpConfig(f0=1e3, B=4e3, Tc=T_rep_like, T_idle=lmin)
    assert ok.T_idle > 32 * EPS * ok.T_rep and wf.time_limit(ok) == ok.T_idle / (32 * EPS)


def test_t3_time_limit_for_sfcw_and_no_limit_for_cw():
    """T3 for SFCW (L_min = T_step), same boundary rules; CW has no repetition index and no limit (T3): a finite
    phase at |t| = 1e300 (meaningless modulo 2 pi, documented, not refused)."""
    sf = wf.example_sfcw_scaled()
    t_lim = sf.T_step / (32 * EPS)
    assert sf.t_lim == t_lim
    ok = np.array([np.nextafter(t_lim, 0.0), -np.nextafter(t_lim, 0.0)])
    for label, fn in _sfcw_calls(sf):
        assert np.all(np.isfinite(fn(ok))), label
        for t in (np.array([t_lim]), np.array([-t_lim]), np.array([0.0, 3 * t_lim]), np.array([2.0 ** 63 * sf.T_step])):
            with pytest.raises(ValueError, match="t_lim"):
                fn(t)
    cw = wf.example_cw_scaled()
    assert cw.t_lim == np.inf
    assert np.isfinite(cw.phase(np.array([1e300]))[0])


def test_t1_time_must_be_real():
    """T1: complex (array or scalar), bool and string instants are refused with TypeError on every path (before:
    complex arrays silently lost their imaginary part, bool/str were converted). Integer instants are accepted and
    equal the float result."""
    sf, cw = wf.example_sfcw_scaled(), wf.example_cw_scaled()
    c = wf.example_scaled("sawtooth")
    paths = [fn for _, fn in _chirp_calls(c)] + [fn for _, fn in _sfcw_calls(sf)] + \
        [lambda t: cw.phase(t), lambda t: cw.inst_frequency(t), lambda t: cw.signal(t, strict=False),
         lambda t: cw.segment(t)[1], lambda t: wf.sampling_guard(t, None, 1e3, strict=False),
         lambda t: wf.sampling_guard(t, None, 1e3)]
    # The last path (strict guard) is checked for TypeError only: [0, 1, -2] is correctly refused as gappy.
    strict_guard = paths.pop()
    for bad in (np.array([1e-3 + 1e-4j]), 1e-3 + 0j, np.array([True, False]), True, False, np.array(["0.001"])):
        with pytest.raises(TypeError):
            strict_guard(bad)
    for fn in paths:
        for bad in (np.array([1e-3 + 1e-4j]), 1e-3 + 0j, np.array([True, False]), True, False, np.array(["0.001"])):
            with pytest.raises(TypeError):
                fn(bad)
        assert np.array_equal(fn(np.array([0, 1, -2])), fn(np.array([0.0, 1.0, -2.0])))


def _phi0_paths():
    c, tri = wf.example_scaled("sawtooth"), wf.example_scaled("triangle")
    sf, cw = wf.example_sfcw_scaled(), wf.example_cw_scaled()
    t = np.array([0.0])
    out = []
    for cc in (c, tri):
        for m in ("vco", "reset"):
            out.append((lambda p, cc=cc, m=m: wf.phase_analytic(t, cc, model=m, phi0=p)[0], "phase"))
            out.append((lambda p, cc=cc, m=m: wf.tx_signal(t, cc, model=m, phi0=p, strict=False)[0], "signal"))
            out.append((lambda p, cc=cc, m=m: wf.make_waveform(cc).signal(t, model=m, phi0=p, strict=False)[0],
                        "signal"))
    for m in sf.MODELS:
        out.append((lambda p, m=m: sf.phase(t, model=m, phi0=p)[0], "phase"))
        out.append((lambda p, m=m: sf.signal(t, model=m, phi0=p, strict=False)[0], "signal"))
    out.append((lambda p: cw.phase(t, phi0=p)[0], "phase"))
    out.append((lambda p: cw.signal(t, phi0=p, strict=False)[0], "signal"))
    return out


def test_p1_p2_phi0_must_be_a_finite_real_scalar():
    """P1: bool, numpy bool, complex, str, None, list, 1-element and 2-element arrays -> TypeError; P2: NaN, +-inf
    -> ValueError; every waveform, model and public path (phase, tx_signal, class signal)."""
    for fn, _ in _phi0_paths():
        for bad in (True, np.bool_(False), 1 + 0j, np.complex128(0.5), "0.5", None, [0.1], np.array([0.1]),
                    np.array([0.1, 0.2])):
            # match: the module's own rule, not NumPy's float() refusal (mutant D10 of 1.7 was equivalent on
            # NumPy 2.5.4 without it, because float() of a 1-element array now raises TypeError by itself)
            with pytest.raises(TypeError, match="phi0 must be a real scalar"):
                fn(bad)
        for bad in (np.nan, np.inf, -np.inf, np.float32("nan")):
            with pytest.raises(ValueError, match="phi0 must be finite"):
                fn(bad)


def test_p3_p4_accepted_phi0_forms_and_magnitudes():
    """P3: phi(0) = float(phi0) bitwise and s(0) = cos(float(phi0)) bitwise (array path on both sides) for python
    float/int, numpy float64/float32/int64 scalars and 0-d arrays, |phi0| up to 1e6 rad. P4: on a grid, phi(t; phi0)
    - phi(t; 0) = phi0 within 8 eps (max|phi| + |phi0|) (rounding of one addition on each side, factor-2 margin;
    the 1.6a bound for this test grid)."""
    vals = [0.7, -2.0, 3, np.float64(0.7), np.float32(0.7), np.int64(-5), np.array(1.25), 1e6, -1e6]
    for fn, kind in _phi0_paths():
        for v in vals:
            ref = float(v)
            r = fn(v)
            if kind == "phase":
                assert r == ref, (v, r)
            else:
                assert r == np.cos(np.array([ref]))[0], (v, r)
    c = wf.example_scaled("sawtooth")
    sf, cw = wf.example_sfcw_scaled(), wf.example_cw_scaled()
    t = wf.time_axis(0.05, 1e5)
    for p0 in (0.7, 1e3, 1e6):
        for ph, ph0 in ((lambda p: wf.phase_analytic(t, c, phi0=p), None), (lambda p: sf.phase(t, phi0=p), None),
                        (lambda p: cw.phase(t, phi0=p), None)):
            d = ph(p0) - ph(0.0)
            assert np.max(np.abs(d - p0)) <= 8 * EPS * (np.max(np.abs(ph(0.0))) + abs(p0))


# ---- additions after the independent verification of 1.7 (docs/reviews/1.7_independent_verification.md) ----
def test_t3_degenerate_short_ramp_and_object_dtype_review_v3():
    """V3 (surviving mutants R2, R8): a tiny RAMP (T_c = 1e-18 s, T_idle = 10 ms) is degenerate too (L_min = T_c <=
    32 eps T_rep), so t_lim = 0 (a threshold on T_c instead of T_rep would give 1.4e-4 s); object-dtype instants
    are refused (spec T1)."""
    tiny_ramp = wf.ChirpConfig(f0=1e3, B=4e3, Tc=1e-18, T_idle=10e-3)
    assert wf.time_limit(tiny_ramp) == 0.0
    with pytest.raises(ValueError, match="t_lim"):
        wf.segment_of(np.array([1e-3]), tiny_ramp)
    c = wf.example_scaled("sawtooth")
    for fn in (lambda t: wf.segment_of(t, c), lambda t: wf.example_cw_scaled().phase(t),
               lambda t: wf.example_sfcw_scaled().phase(t), lambda t: wf.sampling_guard(t, None, 1e3, strict=False)):
        with pytest.raises(TypeError):
            fn(np.array([1e-3], dtype=object))


def test_python_int_scalars_of_any_magnitude_review_v4():
    """V4: a Python int scalar beyond int64 is converted with float() (it was refused as an object array). CW has no
    time limit, so cw.phase(2**64) is finite; the chirp refuses it by t_lim (ValueError, not TypeError); phi0 = 2**70
    is accepted (P4, no magnitude limit) and phi(0) = float(2**70). An int too large for float64 -> ValueError."""
    cw, c = wf.example_cw_scaled(), wf.example_scaled("sawtooth")
    assert np.isfinite(cw.phase(2 ** 64)) and cw.phase(2 ** 64) == cw.phase(float(2 ** 64))
    with pytest.raises(ValueError, match="t_lim"):
        wf.segment_of(2 ** 64, c)
    assert wf.phase_analytic(np.array([0.0]), c, phi0=2 ** 70)[0] == float(2 ** 70)
    for bad in (lambda: cw.phase(2 ** 1100), lambda: cw.phase(0.0, phi0=2 ** 1100)):
        with pytest.raises(ValueError, match="too large for float64"):
            bad()


def test_chirp_config_parameters_must_be_finite_review_v10():
    """V10: non-finite ChirpConfig parameters are refused (before 1.7 they were accepted; T_idle = NaN gave t_lim = 0
    and a misleading refusal, f0 = inf a RuntimeWarning in tx_signal)."""
    base = dict(f0=1e3, B=4e3, Tc=10e-3, T_idle=2.25e-3, K_v=1e3, V0=0.0)
    for k in base:
        for v in (np.nan, np.inf):
            with pytest.raises(ValueError, match="finite"):
                wf.ChirpConfig(**{**base, k: v})


GOLDEN_SHA256 = "5ad8a4847354d1d037d87f9e064775a915f3aad6b78e5b0cef7a6f4af51a185e"


def test_t4_golden_output_is_bit_identical_to_the_pre_1p7_implementation_review_v3():
    """V3 (surviving mutant R3: a re-associated phase sum changes outputs bitwise and no test saw it). Golden pin of the
    raw bytes of labels, local times, control voltages and phases (no transcendental function is involved, only IEEE
    +, -, *, /, floor, round, so the bytes are platform independent unless the compiler contracts to FMA) on fixed
    inputs, for sawtooth, triangle, lab-like, SFCW (3 models) and CW. The hash was computed with BOTH the pre-1.7
    module (771284b, loaded outside the repository) and the 1.7 module: identical (docs/reviews/1.7_resolution.md)."""
    import hashlib
    rng = np.random.default_rng(17)
    t = np.concatenate([rng.uniform(-50, 50, 4000), np.arange(-3000, 3000) / 99999.7, np.arange(-500, 500) * 12.25e-3])
    h = hashlib.sha256()
    for c in (wf.example_scaled("sawtooth"), wf.example_scaled("triangle"), wf.example_lab_like()):
        for a in wf.segment_of(t, c):
            h.update(np.ascontiguousarray(a).tobytes())
        for m in ("vco", "reset"):
            h.update(wf.phase_analytic(t, c, model=m, phi0=0.7).tobytes())
        h.update(wf.control_voltage(t, c).tobytes())
    sf = wf.example_sfcw_scaled()
    for a in sf.segment(t):
        h.update(np.ascontiguousarray(a).tobytes())
    for m in sf.MODELS:
        h.update(sf.phase(t, model=m, phi0=-1.3).tobytes())
    h.update(wf.example_cw_scaled().phase(t, phi0=0.25).tobytes())
    assert h.hexdigest() == GOLDEN_SHA256


def test_decimal_grid_labels_at_interior_boundaries_both_signs_reverification_n3():
    """Re-verification N3 (2026-11-10): the boundary-coincidence convention (1.3) at INTERIOR boundaries and for
    NEGATIVE t was not pinned (mutant O5, tolerance 16 eps |t| without the T_rep floor, survived the suite).
    Oracle (exact integers, independent of the implementation): on the grid t = k / 8 kHz every parameter of the
    scaled examples is an integer number of samples (T_c = 80, T_idle = 18, T_rep = 98 or 80 or 160, T_step = 20),
    so the intended labels are n = floor(k / M), r = k mod M, seg = (r >= M_c) [chirp], step = (r // 20) mod N
    [SFCW], and the local time is r / 8 kHz to rounding. k covers +/- 3 repetitions, both signs, every boundary."""
    fs = 8e3
    cases = [(wf.example_scaled("sawtooth"), 98, 80), (wf.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, T_idle=0.0), 80, 80),
             (wf.example_scaled("triangle"), 160, 80)]
    for cfg, M, Mc in cases:
        k = np.arange(-3 * M, 3 * M + 1)
        n, tau, seg = wf.segment_of(k / fs, cfg)
        assert np.array_equal(n, k // M)
        assert np.array_equal(seg, ((k % M) >= Mc).astype(np.int8))
        assert np.max(np.abs(tau - (k % M) / fs)) <= 64 * EPS * 3 * M / fs
    sf = wf.example_sfcw_scaled()
    Ms = int(round(sf.T_step * fs))
    assert Ms == 20 and abs(sf.T_step * fs - Ms) < 1e-12
    Mr = Ms * sf.N
    k = np.arange(-3 * Mr, 3 * Mr + 1)
    n, u, step = sf.segment(k / fs)
    assert np.array_equal(n, k // Mr)
    assert np.array_equal(step, (k // Ms) % sf.N)
    assert np.max(np.abs(u - (k % Ms) / fs)) <= 64 * EPS * 3 * Mr / fs
    # Instants a few ulps from a boundary at |t| <= T_rep: the tolerance is floored at 16 eps T_rep (1.3 convention),
    # far above 8 ulp(t), so they must snap onto the boundary (exact tau and labels). Without the floor
    # (mutant O5) the snapping fails near t = 0 and at the interior boundary t = -T_idle.
    for cfg in (wf.example_scaled("sawtooth"), wf.example_scaled("triangle")):
        Tr, Tc = cfg.T_rep, cfg.Tc
        for b, n_exp, seg_exp in ((0.0, 0, 0), (Tc - Tr, -1, 1), (Tc, 0, 1), (-Tr, -1, 0)):
            j = np.arange(-8, 9)
            t = b + j * np.spacing(max(abs(b), 1e-300)) if b != 0.0 else j * 5e-324
            n, tau, seg = wf.segment_of(t, cfg)
            tau_exp = 0.0 if seg_exp == 0 else Tc
            assert np.all(n == n_exp) and np.all(seg == seg_exp) and np.all(tau == tau_exp), (b, n, tau, seg)
