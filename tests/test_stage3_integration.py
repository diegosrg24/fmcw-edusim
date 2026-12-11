"""Stage 3, increment 3.6 — integrated interface Generator -> TX -> target scene (fmcwsim.stage3). SYNTHETIC.

Predictions I1-I11 (committed before the first run): docs/reviews/3.6_stage3_integration_validation.md section 5.
Oracles: the exact-rational oracles of tests/test_nb_b2_moving_scene.py (3.5, reviewed) and the component objects of
3.3/3.4/3.5 (for bitwise pass-through checks). The interface under test is not used to build any reference.
"""
import cmath
import itertools
import math
from fractions import Fraction as F

import numpy as np
import pytest

import test_nb_b2_moving_scene as M5
import test_nb_b2_moving_target as M3
from fmcwsim import moving_scene as ms
from fmcwsim import moving_target as mv
from fmcwsim import multi_target as mt
from fmcwsim import provenance as pv
from fmcwsim import stage3 as s3
from fmcwsim import target as tg
from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
C0 = 299_792_458.0
SAW, TRI, SFCW, CW = M3.SAW, M3.TRI, M3.SFCW, M3.CW
WAVES = M5.WAVES
X_IN = M5.X_IN
TS = s3.TargetSpec


def _cfg(w, targets=(), **kw):
    return s3.Stage3Config(w, M3.TXC, M3.ANT, M3.A_IN, tuple(targets), **kw)


def _three(t_ref=0.0):
    return [TS(1.5, 0.5, 1.0, 1.0, t_ref), TS(1.62, -0.3, 0.7 * cmath.exp(1j), 2.0, t_ref),
            TS(2.31, 0.0, 0.4 * cmath.exp(-2j), 0.5, t_ref)]


def _pairs(specs):
    return [(mv.MovingPointTarget(s.range_m, s.velocity_mps, s.reflection, s.t_ref_s), s.rcs_ref_m2) for s in specs]


def _tq(w, t0, xs):
    if w is not CW:
        t0 = math.floor(t0 / w.T_rep) * w.T_rep
    return t0, np.array([t0 + x for x in xs])


# --------------------------------------------------------------------------- I1
@pytest.mark.parametrize("w", [CW, SAW, TRI, SFCW])
def test_i1_zero_targets(w):
    t = np.array([0.0, 0.0031, 0.0123, 1.0e5 + 0.0077])
    r = s3.simulate(_cfg(w), t)
    for f in ("delays_s", "reflection_ranges_m", "frequency_offsets_hz", "amplitudes", "power_densities",
              "phase_lags_rad"):
        assert getattr(r, f).shape == (0, 4), f
    assert np.all(r.phasor == 0) and np.all(r.coherent_power_density == 0) and np.all(r.incoherent_power_density == 0)
    assert np.all(r.interference_term == 0) and not np.any(r.uncertain) and np.all(r.error_bound == 0)
    chain = _cfg(w).build_chain()
    assert r.eirp_w == chain.budget().eirp and abs(r.eirp_w - 1.4366) < 5e-5
    assert np.array_equal(r.tx_frequency_hz, w.inst_frequency(t))


# --------------------------------------------------------------------------- I2
@pytest.mark.parametrize("dm", ["exact", "first_order", "stop_and_hop"])
@pytest.mark.parametrize("w,model", WAVES)
def test_i2_one_target_passes_component_outputs_bitwise(w, model, dm):
    if dm == "stop_and_hop" and w is CW:
        return
    spec = TS(1.5, -0.4, 0.6 * cmath.exp(0.4j), 2.5, 0.002)
    r = s3.simulate(_cfg(w, [spec], delay_model=dm, phase_model=model), np.array(X_IN[M5._key(w)]))
    t = r.t_s
    chain = _cfg(w).build_chain()
    p = mv.MovingPointTarget(1.5, -0.4, 0.6 * cmath.exp(0.4j), 0.002)
    mre = mv.MovingRadarEquation(chain, p, 2.5, delay_model=dm)
    e = mre.echo
    sc = ms.MovingScene(chain, [(p, 2.5)], delay_model=dm)
    kw = {"model": model}
    assert np.array_equal(r.delays_s[0], e.delay(t)) and np.array_equal(r.reflection_ranges_m[0], e.range_at_reflection(t))
    assert np.array_equal(r.frequency_offsets_hz[0], e.frequency_offset(t))
    assert np.array_equal(r.amplitudes[0], mre.wave_amplitude_at_radar(t))
    assert np.array_equal(r.power_densities[0], mre.power_density_at_radar(t))
    assert np.array_equal(r.phase_lags_rad[0], e.phase_lag(t, **kw))
    assert np.array_equal(r.phasor, sc.phasor(t, **kw)) and np.array_equal(r.error_bound, sc.error_bound(t, **kw))
    assert np.array_equal(r.coherent_power_density, sc.coherent_power_density(t, **kw))


# --------------------------------------------------------------------------- I3
@pytest.mark.parametrize("w,model", WAVES)
def test_i3_three_targets_against_exact_rationals(w, model):
    for t0 in (0.0, 1.0e4, 1.0e6):
        t0, t = _tq(w, t0, X_IN[M5._key(w)])
        specs = _three(t0)
        r = s3.simulate(_cfg(w, specs, phase_model=model), t)
        chain = _cfg(w).build_chain()
        for k, tk in enumerate(t):
            ex = M5._z(chain, _pairs(specs), float(tk), model)
            assert abs(complex(r.phasor[k]) - ex) <= r.error_bound[k], (t0, tk)
            for i, (p, s_) in enumerate(_pairs(specs)):
                Li = M5._L(w, p, float(tk), model)
                d = abs((float(r.phase_lags_rad[i, k]) - Li + math.pi) % (2 * math.pi) - math.pi)
                assert d <= r.error_bound[k] / r.amplitudes[i, k]


# --------------------------------------------------------------------------- I4
@pytest.mark.parametrize("w,model", WAVES)
def test_i4_zero_velocity_equals_stationary_scene(w, model):
    specs = [TS(1.5, 0.0, 1.0, 1.0), TS(1.62, 0.0, 0.7 * cmath.exp(1j), 2.0), TS(2.31, 0.0, 0.4 * cmath.exp(-2j), 0.5)]
    _, t = _tq(w, 1.0e4, X_IN[M5._key(w)])
    r = s3.simulate(_cfg(w, specs, phase_model=model), t)
    st = mt.StationaryScene(_cfg(w).build_chain(), [(tg.PointTarget(s.range_m, s.reflection), s.rcs_ref_m2) for s in specs])
    assert np.array_equal(r.phase_lags_rad, st.phase_lags(t, model=model))
    assert np.max(np.abs(r.phasor - st.phasor(t, model=model))) <= 16 * EPS * float(np.sum(st.amplitudes))


# --------------------------------------------------------------------------- I5
@pytest.mark.parametrize("w,model", [(CW, "vco"), (SAW, "vco"), (SFCW, "coherent")])
def test_i5_coherent_addition_and_cancellation(w, model):
    g = 0.6 * cmath.exp(0.4j)
    for t0 in (0.0, 1.0e5):
        t0, t = _tq(w, t0, X_IN[M5._key(w)])
        one = s3.simulate(_cfg(w, [TS(1.5, 0.5, g, 1.0, t0)], phase_model=model), t)
        two = s3.simulate(_cfg(w, [TS(1.5, 0.5, g, 1.0, t0)] * 2, phase_model=model), t)
        canc = s3.simulate(_cfg(w, [TS(1.5, 0.5, g, 1.0, t0), TS(1.5, 0.5, -g, 1.0, t0)], phase_model=model), t)
        a = one.amplitudes[0]
        assert np.all(np.abs(np.abs(two.phasor) / (2 * a) - 1) <= 64 * EPS)
        assert np.all(np.abs(two.coherent_power_density / (4 * one.power_densities[0]) - 1) <= 64 * EPS)
        assert np.all(np.abs(canc.phasor) <= canc.error_bound)


# --------------------------------------------------------------------------- I6
def test_i6_power_and_phase_consistency():
    r1 = s3.simulate(_cfg(SAW, [TS(1.5)]), np.array([0.0031, 0.0123]))
    q = r1.eirp_w / ((4 * math.pi) ** 2 * 1.5 ** 4)                  # EIRP sigma / ((4 pi)^2 R^4), sigma = 1 m^2
    assert np.all(np.abs(r1.power_densities[0] / q - 1) <= 64 * EPS) and abs(q - 1.7970e-3) < 5e-8
    assert np.all(np.abs(r1.amplitudes[0] ** 2 / (2 * r1.power_densities[0]) - 1) <= 8 * EPS)
    for w, model in WAVES:
        r = s3.simulate(_cfg(w, _three(), phase_model=model), np.linspace(1e-4, 0.3, 301))
        ok = ~r.uncertain
        A = np.sum(r.amplitudes, axis=0)
        assert np.array_equal(r.incoherent_power_density, np.sum(r.power_densities, axis=0))
        assert np.all(np.abs((r.coherent_power_density - r.incoherent_power_density - r.interference_term)[ok])
                      <= 8 * EPS * A[ok] ** 2)
        assert np.all(r.coherent_power_density[ok] >= 0) and np.all(r.coherent_power_density[ok] <= A[ok] ** 2 / 2 * (1 + 8 * EPS))


# --------------------------------------------------------------------------- I7
def test_i7_input_order_and_duplicates():
    t = np.array([0.0031, 0.0123])
    specs = _three() + [TS(1.5, 0.5, 1.0, 1.0)]                      # a duplicate of the first target
    ref = s3.simulate(_cfg(SAW, specs), t)
    for perm in itertools.permutations(range(4)):
        r = s3.simulate(_cfg(SAW, [specs[i] for i in perm]), t)
        for f in ("delays_s", "amplitudes", "phase_lags_rad", "frequency_offsets_hz", "power_densities"):
            assert np.array_equal(getattr(r, f), getattr(ref, f)[list(perm)]), f
        for f in ("phasor", "coherent_power_density", "interference_term", "error_bound", "uncertain"):
            assert np.array_equal(getattr(r, f), getattr(ref, f)), f
    for i, s in enumerate(specs):
        assert np.array_equal(ref.delays_s[i], mv.MovingEcho(_cfg(SAW).build_chain(), mv.MovingPointTarget(
            s.range_m, s.velocity_mps, s.reflection, s.t_ref_s)).delay(t))


# --------------------------------------------------------------------------- I8
def test_i8_corrected_bound_and_mask_through_the_interface():
    rng = np.random.default_rng(368)
    for w, model, v in ((SAW, "vco", -15.8), (SAW, "reset", -15.8)):
        for t0 in (1e8, 1e10):
            t0 = math.floor(t0 / w.T_rep) * w.T_rep
            spec = TS(1.5, v, 1.0, 1.0, t0)
            t = t0 + rng.uniform(1e-4, 0.0199, 40)
            r = s3.simulate(_cfg(w, [spec], phase_model=model), t)
            chain = _cfg(w).build_chain()
            n = 0
            for k in np.nonzero(~r.uncertain)[0]:
                n += 1
                assert abs(complex(r.phasor[k]) - M5._z(chain, _pairs([spec]), float(t[k]), model)) <= r.error_bound[k]
            assert n >= 30
    p = mv.MovingPointTarget(1.5, 0.5, 1.0, 1.0e4)
    spec = TS(1.5, 0.5, 1.0, 1.0, 1.0e4)
    n0 = math.floor(F(1.0e4) / F(M5.SAW_NI.T_rep))
    ts = np.array([M3._first_float_after(M5._crossing(p, n0 + m, F(M5.SAW_NI.T_rep), F(0))) for m in range(30)])
    r = s3.simulate(_cfg(M5.SAW_NI, [spec], phase_model="reset"), ts)
    assert np.all(r.uncertain) and np.all(np.isnan(r.error_bound))
    for f in r.masked_outputs:
        assert np.all(np.isnan(getattr(r, f))), f
    r2 = s3.simulate(_cfg(M5.SAW_NI, [spec], phase_model="reset"), ts, exclude_uncertain=False)
    assert np.array_equal(r2.uncertain, r.uncertain)
    for f in r.masked_outputs:
        assert np.all(np.isfinite(getattr(r2, f))), f


# --------------------------------------------------------------------------- I9
def test_i9_numerical_and_domain_boundaries():
    r = s3.simulate(_cfg(SAW, _three()), np.array([np.nan, 0.0031, np.inf, -np.inf]))
    assert np.isnan(r.phasor[0]) and np.isfinite(r.phasor[1]) and np.isnan(r.phasor[2]) and np.isnan(r.phasor[3])
    assert not np.any(r.uncertain[[0, 2, 3]])
    with pytest.raises(ValueError):
        s3.simulate(_cfg(SAW, [TS(1.5, -1.0)]), 2.0)                       # the target reached the radar at 1.5 s
    with pytest.raises(ValueError):
        s3.simulate(_cfg(SAW, [TS(1.5, C0)]), 0.0031)
    with pytest.raises(ValueError):
        s3.simulate(_cfg(CW, [TS(1.5, 0.1)], delay_model="stop_and_hop"), 0.0031)
    with pytest.raises(ValueError):
        s3.simulate(_cfg(SAW, [TS(1.5, 0.1)], delay_model="nonsense"), 0.0031)
    with pytest.raises(ValueError):
        s3.simulate(_cfg(SAW, [TS(1.5, 0.1)], phase_model="nonsense"), 0.0031)
    with pytest.raises(ValueError):
        s3.simulate(_cfg(SAW, [TS(1.5, 0.1)]), 2.0 * SAW.t_lim)
    with pytest.raises(TypeError):
        _cfg(SAW, [(tg.PointTarget(1.5), 1.0)])
    with pytest.raises(TypeError):
        s3.Stage3Config("sawtooth")
    with pytest.raises(TypeError):
        s3.simulate("config", 0.0)


# --------------------------------------------------------------------------- I10
def test_i10_metadata_units_provenance_read_only():
    r = s3.simulate(_cfg(SFCW, _three(), phase_model="coherent"), np.array([0.0031, 0.0123]))
    arrays = [f.name for f in s3.dataclasses.fields(r) if isinstance(getattr(r, f.name), np.ndarray)]
    assert set(arrays) <= set(r.units) and "eirp_w" in r.units
    assert r.provenance["fingerprint"] == pv.source_fingerprint() and r.label == "SYNTHETIC"
    assert "NOT a received voltage" in r.scope
    for f in arrays:
        with pytest.raises(ValueError):
            getattr(r, f)[...] = 0


# ------------------------------------------- added after the first mutation run (record 3.6 section 6.3), not pre-registered
def test_i12_phi0_and_propagation_speed_reach_the_components():
    """Survivors S6, S8: phi0 enters the bound (4 eps |phi0|, 3.4 T-01) and is validated; c reaches the delays."""
    t = np.array([0.0031, 0.0123])
    r0 = s3.simulate(_cfg(SAW, _three()), t)
    r1 = s3.simulate(_cfg(SAW, _three(), phi0=1.0e6), t)
    sc = s3.build_scene(_cfg(SAW, _three()))
    assert np.array_equal(r1.error_bound, sc.error_bound(t, phi0=1.0e6)) and np.all(r1.error_bound > r0.error_bound)
    with pytest.raises(ValueError):
        s3.simulate(_cfg(SAW, _three(), phi0=float("nan")), t)
    rc = s3.simulate(_cfg(SAW, [TS(12.0, 0.01)], c=343.0), t)
    e = mv.MovingEcho(_cfg(SAW).build_chain(), mv.MovingPointTarget(12.0, 0.01), c=343.0)
    assert np.array_equal(rc.delays_s[0], e.delay(t)) and rc.delays_s[0][0] > SAW.T_rep


# ------------------------------------------------- after the independent review 3.6 (docs/reviews/3.6_resolution.md)
def test_review_r01_triangle_opposite_ramp_window_corrected():
    """Review 3.6 R-01, CORRECTED in 3.6c (record docs/reviews/3.6c_r01_bound_correction.md). This test replaces
    `test_review_r01_triangle_opposite_ramp_window_is_open` (commit 4f05a90), which kept the violation visible.
    Triangle, R = 1500 m, |t| ~ 6e8 s, float instants next to valley + tau/2 (x and x - tau on ramps of opposite
    slope). Through the interface, |z - z_exact| <= error_bound at every unmasked instant. The pre-correction
    bound (error_bound - a Delta b) is still exceeded at the reviewer's instant (historical evidence: 1.61x for
    v = -15.8 m/s, 1.09x for v = 0). Review 3.6c V-01: that historical assertion uses the test's own Delta b, so it
    also trips for a smaller but still valid term; containment (d <= eb) is the correctness check."""
    tri = wf.TriangleFMCW(2.1475e9, 505e6, 20e-3)
    t0 = 600002816.8000051                                        # reviewer r01b worst instant (valley + tau/2)
    ts = [t0]
    lo = hi = t0
    for _ in range(6):
        lo, hi = float(np.nextafter(lo, -np.inf)), float(np.nextafter(hi, np.inf))
        ts += [lo, hi]
    ts = np.array(sorted(ts))
    t_ref = float(math.floor(F(t0) / F(tri.T_rep)) * F(tri.T_rep))
    for v, old_min in ((-15.8, 1.5), (0.0, 1.05)):
        r = s3.simulate(_cfg(tri, [TS(1500.0, v, 1.0, 1.0, t_ref)], phase_model="vco"), ts)
        worst_old = 0.0
        n = 0
        for k, t in enumerate(ts):
            if r.uncertain[k]:
                assert np.isnan(r.error_bound[k]) and np.isnan(r.phasor[k])
                continue
            lag, _, _, tau, _ = M3._oracle(tri, float(t), 1500.0, v, t_ref, model="vco")
            a = float(r.amplitudes[0, k])
            d = abs(complex(r.phasor[k]) - a * complex(math.cos(lag), -math.sin(lag)))
            eb = float(r.error_bound[k])
            assert d <= eb, (v, t, d, eb)
            worst_old = max(worst_old, d / (eb - a * M3._delta_b(tri, float(t), tau)))
            n += 1
        assert n >= 7
        assert worst_old > old_min, (v, worst_old)                  # historical failure, still reproduced


def test_review_r03_stop_and_hop_masks_the_label_dependent_fields():
    """Review 3.6 R-03: under 'stop_and_hop' the delay, the range of reflection, amplitudes and power densities
    depend on the repetition label, which Stage 1 may move at uncertain instants: they are masked there too and
    listed in masked_outputs. Other delay models: unchanged (they are not label-dependent)."""
    t0, _ = _tq(SAW, 1.0e8, [0.0])
    tr = np.array([t0])
    for _ in range(40):
        tr = np.append(tr, float(np.nextafter(tr[-1], -np.inf)))
    tr = np.append(tr, [t0 - 0.0051, t0 + 0.0037])                 # clear of every boundary: not uncertain
    cfg = _cfg(SAW, [TS(1.5, 15.8, 1.0, 1.0, t0 - 1.0)], delay_model="stop_and_hop")
    r = s3.simulate(cfg, tr)
    extra = ("delays_s", "reflection_ranges_m", "amplitudes", "power_densities", "incoherent_power_density")
    assert set(extra) <= set(r.masked_outputs) and set(s3.MASKED) <= set(r.masked_outputs)
    assert r.uncertain.any() and (~r.uncertain).any()
    for f in r.masked_outputs:
        a = getattr(r, f)
        assert np.all(np.isnan(a[..., r.uncertain])), f
        assert np.all(np.isfinite(a[..., ~r.uncertain])), f
    r2 = s3.simulate(cfg, tr, exclude_uncertain=False)
    assert r.exclude_uncertain is True and r2.exclude_uncertain is False        # review 3.6 R-04 (mutant R2)
    for f in extra:
        assert np.all(np.isfinite(getattr(r2, f))), f
    r3 = s3.simulate(_cfg(SAW, [TS(1.5, 15.8, 1.0, 1.0, t0 - 1.0)]), tr)
    assert r3.masked_outputs == s3.MASKED
    for f in extra:
        assert np.all(np.isfinite(getattr(r3, f))), f


def test_review_r04_order_of_every_per_target_field_negative_t_and_defaults():
    """Review 3.6 R-04: every per-target field (including reflection_ranges_m) follows the input order; scene
    fields and tx_frequency_hz are permutation-invariant; negative instants; TargetSpec defaults."""
    specs = _three()
    t = np.array([-0.0137, -0.0031, 0.0031, 0.0123])
    a = s3.simulate(_cfg(SAW, specs, phase_model="vco"), t)
    perm = [2, 0, 1]
    b = s3.simulate(_cfg(SAW, [specs[i] for i in perm], phase_model="vco"), t)
    for f in ("delays_s", "reflection_ranges_m", "frequency_offsets_hz", "amplitudes", "power_densities",
              "phase_lags_rad"):
        assert np.array_equal(getattr(b, f), getattr(a, f)[perm], equal_nan=True), f
    for f in ("tx_frequency_hz", "phasor", "coherent_power_density", "incoherent_power_density", "error_bound"):
        assert np.array_equal(getattr(b, f), getattr(a, f), equal_nan=True), f
    gen = _cfg(SAW, specs).build_chain()
    assert np.array_equal(a.tx_frequency_hz, np.asarray(gen.inst_frequency(t), dtype=float))
    assert a.tx_frequency_hz[0] != a.tx_frequency_hz[3]
    for k, sp in enumerate(specs):                                 # reflection range: R(s) at the reflection instant
        s_ = t - a.delays_s[k] / 2
        assert np.allclose(a.reflection_ranges_m[k], sp.range_m + sp.velocity_mps * (s_ - sp.t_ref_s), rtol=0, atol=1e-12)
    d = TS(1.5)
    assert (d.velocity_mps, d.reflection, d.rcs_ref_m2, d.t_ref_s) == (0.0, 1.0, 1.0, 0.0)
