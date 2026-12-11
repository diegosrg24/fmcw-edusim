"""Increment 3.6c — correction of review 3.6 R-01: rounding of the repetition-local time when the two local instants
lie on segments of different slope (triangle apex/valley windows; sawtooth ramp/idle). SYNTHETIC.

Predictions C1-C9: docs/reviews/3.6c_r01_bound_correction.md (committed before the change).
Corrected term per target: Delta b = 2 pi ds (D 2 eps |t| + D^2 / 2), ds = |slope(x) - slope(x - tau)|,
D = eps max(|t|, T_rep).
Oracles: exact rationals of the float inputs.
  * Phase laws, frequencies and delays: tests/test_nb_b2_moving_target.py (_cyc, _freq, _kin, _oracle, _bounds_36).
  * Amplitudes and phasors: tests/test_nb_b2_moving_scene.py (_a, _L, _z).
  * Slopes and the term itself: written here from the waveform definitions.
The code under test is not used to build any reference."""
import cmath
import math
from fractions import Fraction as F

import numpy as np
import pytest

import test_nb_b2_moving_scene as M5
import test_nb_b2_moving_target as M3
from fmcwsim import moving_scene as ms
from fmcwsim import moving_target as mv
from fmcwsim import multi_target as mt
from fmcwsim import stage3 as s3
from fmcwsim import target as tg
from fmcwsim import waveform as wf

EPS, TWO_PI, C0 = M3.EPS, M3.TWO_PI, M3.C0
TRI, SAW, SAW_IDLE, SFCW, CW = M3.TRI, M3.SAW, M3.SAW_IDLE, M3.SFCW, M3.CW
MP = mv.MovingPointTarget


# ------------------------------------------------------------------ exact helpers (single definition in M3)
_slope, _ds, _D, _delta_b = M3._slope, M3._ds, M3._D, M3._delta_b


def _window(w, t_mag, R, v, where, fracs=(0.25, 0.5, 0.75), k=4):
    """(t_ref, float instants) in the different-slope window after an apex ('apex') or valley ('valley') of the
    repetition at about t_mag (sign kept): base + frac * tau, plus k float neighbours on each side. The target is
    at R at t_ref = start of that repetition."""
    Tr = F(w.T_rep)
    n = math.floor(F(t_mag) / Tr)
    t_ref = float(n * Tr)
    base = F(w.cfg.Tc) if where == "apex" else F(0)
    tau0 = M3._kin(R, v, t_ref, C0, float(n * Tr + base))
    ts = []
    for fr in fracs:
        t = float(n * Tr + base + F(fr) * tau0)
        lo = hi = t
        ts.append(t)
        for _ in range(k):
            lo, hi = float(np.nextafter(lo, -np.inf)), float(np.nextafter(hi, np.inf))
            ts += [lo, hi]
    return t_ref, np.array(sorted(ts))


def _scene_check(w, targets, ts, model="vco", stationary=False):
    """Returns (unmasked n, violations of the corrected bound, violations of the pre-correction bound, worst
    |dz| / corrected bound). The pre-correction bound = corrected - sum a_i Delta b_i (exact ds)."""
    chain = M3._chain(w)
    if stationary:
        s = mt.StationaryScene(chain, [(tg.PointTarget(p.range_ref_m, p.reflection), sr) for p, sr in targets])
    else:
        s = ms.MovingScene(chain, targets)
    unc = np.asarray(s.uncertain(ts))
    z = np.asarray(s.phasor(ts, model=model))
    eb = np.asarray(s.error_bound(ts, model=model), dtype=float)
    assert np.all(np.isnan(z[unc])) and np.all(np.isnan(eb[unc]))
    n = viol = viol_old = 0
    worst = 0.0
    for k, t in enumerate(ts):
        if unc[k]:
            continue
        t = float(t)
        zex = M5._z(chain, targets, t, model)
        d = abs(complex(z[k]) - zex)
        db = sum(M5._a(chain, p, sr, t) * _delta_b(w, t, float(M5._tau(p, t))) for p, sr in targets)
        n += 1
        viol += d > eb[k]
        viol_old += d > eb[k] - db
        worst = max(worst, d / eb[k])
    return n, viol, viol_old, worst


# ------------------------------------------------------------------ C1, C2: corrected bound, sweep
SWEEP = [(R, v, tm) for R in (1.5, 150.0, 1500.0, 15000.0) for v in (0.0, 15.8, -15.8)
         for tm in (1.0e4, -1.0e4, 1.0e6, -1.0e6, 6.0e8, -6.0e8)] + [(15000.0, 0.0, 6.0e9), (15000.0, -15.8, 6.0e9)]


@pytest.mark.parametrize("R,v,tm", SWEEP)
def test_c2_triangle_both_transitions_ranges_speeds_times(R, v, tm):
    """C1/C2: corrected error_bound holds at every unmasked instant of both different-slope windows (apex: up ->
    down; valley: down -> up), moving scene; stationary scene for v = 0."""
    tot = [0, 0]
    for where in ("apex", "valley"):
        t_ref, ts = _window(TRI, tm, R, v, where)
        tg_ = [(MP(R, v, 1.0, t_ref), 1.0)]
        n, viol, viol_old, worst = _scene_check(TRI, tg_, ts)
        assert viol == 0, (R, v, tm, where, worst)
        tot = [tot[0] + n, tot[1] + viol_old]
        if v == 0.0:
            n2, viol2, _, worst2 = _scene_check(TRI, tg_, ts, stationary=True)
            assert viol2 == 0, (R, tm, where, worst2)
    m = 2 * (16 * EPS * max(abs(tm), float(TRI.T_rep)) + EPS * abs(tm))      # 3.4 mask half-width (approx.)
    if 2 * R / C0 > 8 * m:                       # the window is wider than the mask: it must contain tested instants
        assert tot[0] > 0, "no unmasked instant: the case tests nothing"


def test_c2_pre_correction_bound_is_exceeded_in_the_sweep():
    """C2 (historical evidence kept executable): the pre-correction bound fails at >= 1 instant of the large-time
    km-range part of the sweep (reviewer R-01), the corrected one at none."""
    viol_old = 0
    for R, v, tm, where in ((1500.0, -15.8, 600002816.8000051, "valley"), (1500.0, 0.0, 600002816.8000051, "valley"),
                            (15000.0, 0.0, 6000026814.420051, "apex")):       # reviewer r01b worst instants
        if True:
            t_ref, ts = _window(TRI, tm, R, v, where, fracs=(0.5,), k=6)
            n, viol, vo, _ = _scene_check(TRI, [(MP(R, v, 1.0, t_ref), 1.0)], ts)
            assert viol == 0
            viol_old += vo
    assert viol_old >= 1


def test_c1_reviewer_instant_through_stage3_simulate():
    """C1: the reviewer's worst instant (R = 1.5 km, v = -15.8 m/s, valley, |t| ~ 6e8 s; 1.61x before) and its
    neighbours, through the integrated interface: |z - z_exact| <= error_bound; the pre-correction bound fails.
    Note (review 3.6c V-01): 'old' = error_bound - a Delta b_test, so the 'worst_old > 1' assertion is historical
    evidence; it also trips for a smaller but still valid term (it pins the term's size, like J20/K16)."""
    t0 = 600002816.8000051
    t_ref = float(math.floor(F(t0) / F(TRI.T_rep)) * F(TRI.T_rep))
    ts = [t0]
    lo = hi = t0
    for _ in range(6):
        lo, hi = float(np.nextafter(lo, -np.inf)), float(np.nextafter(hi, np.inf))
        ts += [lo, hi]
    ts = np.array(sorted(ts))
    for v in (-15.8, 0.0):
        r = s3.simulate(s3.Stage3Config(TRI, M3.TXC, M3.ANT, M3.A_IN, (s3.TargetSpec(1500.0, v, 1.0, 1.0, t_ref),),
                                        phase_model="vco"), ts)
        chain = M3._chain(TRI)
        p = MP(1500.0, v, 1.0, t_ref)
        worst_old = 0.0
        for k, t in enumerate(ts):
            if r.uncertain[k]:
                continue
            d = abs(complex(r.phasor[k]) - M5._z(chain, [(p, 1.0)], float(t), "vco"))
            eb = float(r.error_bound[k])
            assert d <= eb, (v, t, d, eb)
            old = eb - M5._a(chain, p, 1.0, float(t)) * _delta_b(TRI, float(t), float(M5._tau(p, float(t))))
            worst_old = max(worst_old, d / old)
        assert worst_old > 1.0, (v, worst_old)


# ------------------------------------------------------------------ C3: contributions separately
@pytest.mark.parametrize("where", ["apex", "valley"])
@pytest.mark.parametrize("tm", [6.0e8, -6.0e8, 6.0e9])
def test_c3_contributions_frequency_error_and_second_order_term(where, tm):
    """C3 (exact rationals, through MovingEcho on the code's tau):
    (a) |df_code - df_ref| <= ds |delta| + 8 eps f_max, with delta = x_code - x_exact (actual) and ds = 2 S;
    (b) the delta-residual of psi after removing 2 pi df_ref delta equals pi (s1 - s2) delta^2 within the
        arithmetic term, and |pi (s1 - s2) delta^2| <= pi ds D^2;
    (c) the second-order term is present (larger than the arithmetic term) at >= 1 instant."""
    w = TRI
    R = 15000.0 if abs(tm) > 1e9 else 1500.0
    t_ref, ts = _window(w, tm, R, 0.0, where)
    e = mv.MovingEcho(M3._tx(w), MP(R, 0.0, 1.0, t_ref))
    sc = ms.MovingScene(M3._chain(w), [(MP(R, 0.0, 1.0, t_ref), 1.0)])
    ts = ts[~np.asarray(sc.uncertain(ts))]          # the derivation holds outside the mask only (record 1 (4))
    assert ts.size > 0
    Tr = F(w.T_rep)
    arith = 16 * EPS * TWO_PI * w.f_max * (float(w.T_rep) + 2 * R / C0) + 4 * EPS * abs(M3.TXC.phase_rad)
    seen = 0
    for t in ts:
        t = float(t)
        tau_c = F(float(e.delay(t)))                           # the code's tau, exactly
        tF = F(t)
        n = math.floor(tF / Tr)
        x_ex = tF - n * Tr
        x_c = F(float(e._labels(t)[2]))
        delta = x_c - x_ex
        assert abs(float(delta)) <= _D(w, t)
        s1, s2 = _slope(w, x_ex), _slope(w, x_ex - tau_c)
        ds = abs(float(s1 - s2))
        assert ds == pytest.approx(2 * w.cfg.B / w.cfg.Tc, rel=1e-15)
        f_now, f_then = (float(v_) for v_ in e._f_pair(t))
        df_ref = M3._freq(w, x_ex) - M3._freq(w, x_ex - tau_c)
        assert abs((f_now - f_then) - float(df_ref)) <= ds * abs(float(delta)) + 8 * EPS * w.f_max          # (a)
        psi_c = float(e.delay_phase(t, model="vco"))
        psi_ref = TWO_PI * float(M3._cyc(w, x_ex, "vco") - M3._cyc(w, x_ex - tau_c, "vco"))
        resid = psi_c - psi_ref - TWO_PI * float(df_ref * delta)
        second = math.pi * float((s1 - s2) * delta * delta)
        assert abs(resid - second) <= arith, (t, resid, second, arith)                                     # (b)
        assert abs(second) <= math.pi * ds * _D(w, t) ** 2
        seen += abs(second) > arith
    assert seen >= 1                                                                                        # (c)


def test_c3_slope_mismatch_from_the_code_labels():
    """C3 (c): the code's per-target ds equals the exact one on and off the window, every chirp kind; 0 for CW/SFCW."""
    cases = [(TRI, 1500.0, 6.0e8), (TRI, 1.5, 1.0e4), (SAW, 1500.0, 6.0e8), (SAW_IDLE, 1500.0, 1.0e6)]
    for w, R, tm in cases:
        for where in ("apex", "valley"):
            t_ref, ts = _window(w, tm, R, 0.0, where)
            ts = np.concatenate([ts, ts + 0.003])
            e = mv.MovingEcho(M3._tx(w), MP(R, 0.0, 1.0, t_ref))
            got = mt._slope_mismatch(e, ts)
            for k, t in enumerate(ts):
                assert float(got[k]) == _ds(w, float(t), float(e.delay(float(t)))), (type(w).__name__, where, t)
    # moving target, reference instant 50 s earlier: ds must use the delay model's tau(t), not R_ref
    # (added after mutation C-10 survived the first 3.6c mutation run; record 3.6c section 4)
    for v in (-15.8, 15.8):
        for where in ("apex", "valley"):
            t_ref, ts = _window(TRI, 6.0e8, 1500.0, v, where)
            e = mv.MovingEcho(M3._tx(TRI), MP(1500.0 - v * 50.0, v, 1.0, t_ref - 50.0))
            got = mt._slope_mismatch(e, ts)
            for k, t in enumerate(ts):
                assert float(got[k]) == _ds(TRI, float(t), float(e.delay(float(t)))), (v, where, t)
            assert np.any(got > 0)
    for w in (CW, SFCW):
        e = mv.MovingEcho(M3._tx(w), MP(1500.0, 0.0))
        assert np.all(mt._slope_mismatch(e, np.array([0.0031, 6.0e8 + 0.0031])) == 0.0)


# ------------------------------------------------------------------ C4: the 3.3 documented B'
def test_c4_documented_33_bound_with_the_second_order_term():
    """C4: 3.3 B' (exact frequencies, record 3.6) + pi ds D^2 holds at the reviewer's 15 km / 6e9 s valley instants
    where B' alone fails (reviewer: 4.9x)."""
    w = TRI
    viol_old = 0
    for where in ("valley", "apex"):
        t_ref, ts = _window(w, 6000026814.40005, 15000.0, 0.0, where, fracs=(0.5,), k=6)   # reviewer r01b instant
        e = mv.MovingEcho(M3._tx(w), MP(15000.0, 0.0, 1.0, t_ref))
        s = ms.MovingScene(M3._chain(w), [(MP(15000.0, 0.0, 1.0, t_ref), 1.0)])
        for t in ts:
            t = float(t)
            if bool(s.uncertain(t)):
                continue
            lag, old, new = M3._bounds_36(w, t, 15000.0, 0.0, t_ref, "vco", "exact")
            err = M3._wrapdiff(float(e.delay_phase(t, model="vco")), lag)
            tau = float(e.delay(t))
            corr = new + math.pi * _ds(w, t, tau) * _D(w, t) ** 2
            assert err <= corr, (where, t, err, corr)
            viol_old += err > new
    assert viol_old >= 1


# ------------------------------------------------------------------ C5, C6: other waveforms
@pytest.mark.parametrize("w,model", [(SAW, "vco"), (SAW, "reset"), (CW, "vco"), (SFCW, "continuous"),
                                     (SFCW, "reset"), (SFCW, "coherent")])
def test_c5_no_change_where_the_slopes_are_equal(w, model):
    """C5: sawtooth without idle, CW, SFCW: Delta b = 0 exactly, so error_bound is the pre-correction formula
    (J20 recomputation without the term) at small and large times; the bound still holds."""
    for t0 in (1.0e5, 6.0e8, -6.0e8):
        if w is not CW:
            t0 = math.floor(t0 / w.T_rep) * w.T_rep
        xs = M5.X_IN[M5._key(w)]
        ts = [t0 + x for x in xs]
        s = ms.MovingScene(M3._chain(w), [(MP(150.0, -15.8, 1.0, t0), 1.0)])
        for t in ts:
            if bool(s.uncertain(t)):
                continue
            e = s.echoes[0]
            assert float(mt._slope_mismatch(e, np.array([t]))[0]) == 0.0
            assert math.isclose(float(s.error_bound(t, model=model)), M5._bound_formula(s, t, model), rel_tol=1e-12)
            d = abs(complex(s.phasor(t, model=model)) - M5._z(s.chain, s.targets, t, model))
            assert d <= float(s.error_bound(t, model=model)), (type(w).__name__, model, t)


@pytest.mark.parametrize("tm", [1.0e6, 6.0e8, -6.0e8])
def test_c6_sawtooth_with_idle_ramp_idle_transitions(tm):
    """C6: sawtooth with idle (slope S on the ramp, 0 on the idle): ramp -> idle ('apex' = end of ramp T_c) and
    idle -> ramp ('valley' = start of repetition): the corrected bound holds; the pre-correction violations are
    counted and recorded (record 3.6c section 4), not asserted."""
    for R in (150.0, 1500.0):
        for where in ("apex", "valley"):
            t_ref, ts = _window(SAW_IDLE, tm, R, 0.0, where)
            n, viol, _, worst = _scene_check(SAW_IDLE, [(MP(R, 0.0, 1.0, t_ref), 1.0)], ts)
            assert viol == 0, (R, where, worst)
            n2, viol2, _, worst2 = _scene_check(SAW_IDLE, [(MP(R, 0.0, 1.0, t_ref), 1.0)], ts, stationary=True)
            assert viol2 == 0, (R, where, worst2)


# ------------------------------------------------------------------ C7: masking and deep null
def test_c7_mask_unchanged_and_deep_null():
    """C7: two co-located targets with Gamma and -Gamma (triangle, 1.5 km, both windows, +-6e8 s): |z| <=
    error_bound at unmasked instants, NaN at uncertain ones; the mask does not depend on the new term."""
    for tm in (6.0e8, -6.0e8):
        for where in ("apex", "valley"):
            t_ref, ts = _window(TRI, tm, 1500.0, 0.0, where)
            tg_ = [(MP(1500.0, 0.0, 1.0, t_ref), 1.0), (MP(1500.0, 0.0, -1.0, t_ref), 1.0)]
            s = ms.MovingScene(M3._chain(TRI), tg_)
            unc = np.asarray(s.uncertain(ts))
            z = np.asarray(s.phasor(ts, model="vco"))
            eb = np.asarray(s.error_bound(ts, model="vco"))
            assert np.all(np.isnan(z[unc]))
            assert np.all(np.abs(z[~unc]) <= eb[~unc])
            assert (~unc).any()
            one = ms.MovingScene(M3._chain(TRI), tg_[:1])
            assert np.array_equal(np.asarray(one.uncertain(ts)), unc)


def test_c2_stationary_scene_instants_where_the_pre_correction_bound_fails():
    """C2, 3.4 StationaryScene (added after mutation C-2 was killed only by the transcription test K16; record
    3.6c section 4): instants found by docs/reviews/scripts_3.6c/sweep_stats.py-style search (R = 1.5 km, v = 0,
    valley window, |t| ~ 6e8 s) where the pre-correction bound fails (1.28x) against the exact oracle; the
    corrected bound holds."""
    viol_old = 0
    for t0 in (600003179.4400051, 600000636.4400051, 600003961.320005):
        t_ref, ts = _window(TRI, t0, 1500.0, 0.0, "valley", fracs=(0.5,), k=0)
        ts = np.array([t0])
        n, viol, vo, worst = _scene_check(TRI, [(MP(1500.0, 0.0, 1.0, t_ref), 1.0)], ts, stationary=True)
        assert n == 1 and viol == 0, (t0, worst)
        viol_old += vo
    assert viol_old >= 2


# ------------------------------------------------------------------ review 3.6c V-02, V-03, V-07 (added in the resolution)
def test_v02_negative_time_instants_where_the_pre_correction_bound_fails():
    """Review 3.6c V-02: t < 0 (the negative half of the declared domain), moving and stationary scene, triangle
    EXAMPLE, R = 1.5 km, valley window. Instants from docs/reviews/scripts_3.6c_review/v_find_instants_out.txt
    (reviewer's exact oracle: pre-correction 1.43x / 1.44x). Exact-oracle containment of the corrected bound;
    kills the mutant 'term only for t >= 0' (V-M9)."""
    viol_old = 0
    for v, t_ref, t, stat in ((-15.8, -600002690.92, -600002690.919995, False),
                              (0.0, -600002709.6800001, -600002709.6799951, True),
                              (0.0, -600002709.6800001, -600002709.6799951, False)):
        n, viol, vo, worst = _scene_check(TRI, [(MP(1500.0, v, 1.0, t_ref), 1.0)], np.array([t]), stationary=stat)
        assert n == 1 and viol == 0, (v, t, stat, worst)
        viol_old += vo
    assert viol_old >= 2                                   # historical evidence (uses the test's own exact Delta b)


@pytest.mark.parametrize("stationary,t_ref,t", [(False, 600003369.8000001, 600003369.8000051),
                                                (True, -600000124.8000001, -600000124.7999951),
                                                (True, -600000991.5600001, -600000991.559995)])
def test_v02_two_targets_the_term_is_applied_per_target(stationary, t_ref, t):
    """Review 3.6c V-02: two targets with different slope mismatch (15 m first, ds = 0 there; 1.5 km second, ds =
    2S), rcs 1e-14 and 1, so a_near / a_far ~ 1e-3. Exact-oracle containment; kills 'target 0's term used for every
    target' in MovingScene (V-M6) and StationaryScene (V-M7). Instants from v_find_instants_out.txt."""
    tg_ = [(MP(15.0, 0.0, 1.0, t_ref), 1.0e-14), (MP(1500.0, 0.0, 1.0, t_ref), 1.0)]
    e0 = mv.MovingEcho(M3._tx(TRI), tg_[0][0])
    e1 = mv.MovingEcho(M3._tx(TRI), tg_[1][0])
    assert float(mt._slope_mismatch(e0, np.array([t]))[0]) == 0.0
    assert float(mt._slope_mismatch(e1, np.array([t]))[0]) > 0.0
    n, viol, vo, worst = _scene_check(TRI, tg_, np.array([t]), stationary=stationary)
    assert n == 1 and viol == 0, (t, worst)
    assert vo == 1                                         # historical evidence (uses the test's own exact Delta b)


# sawtooth with idle and a generic (non-dyadic) period: n T_rep is rounded, so the local-time shift is not 0
_TC_G = 2.0 ** -6
SAW_IDLE_G = wf.SawtoothFMCW(2.1475e9, 505e6, _TC_G, (_TC_G + 0.004) - _TC_G)


@pytest.mark.parametrize("tm", [6.0e8, -6.0e8, 6.0e9])
def test_v03_sawtooth_with_idle_generic_period(tm):
    """Review 3.6c V-03: SAW_IDLE (T_rep = 5 2^-8 s) has delta = 0 identically, so test_c6 cannot exercise the
    mechanism. Here T_rep = fl(T_c + 0.004) is generic: the actual local-time shift |delta| is nonzero at
    some tested instant (asserted), and the corrected bound holds in both ramp/idle windows, moving and
    stationary. Pre-correction violations are not asserted (none expected: review V-09)."""
    w = SAW_IDLE_G
    Tr = F(w.T_rep)
    seen = 0
    for R in (1500.0, 15000.0):
        for where in ("apex", "valley"):
            t_ref, ts = _window(w, tm, R, 0.0, where)
            tg_ = [(MP(R, 0.0, 1.0, t_ref), 1.0)]
            n, viol, _, worst = _scene_check(w, tg_, ts)
            assert viol == 0, (R, where, worst)
            n2, viol2, _, worst2 = _scene_check(w, tg_, ts, stationary=True)
            assert viol2 == 0, (R, where, worst2)
            e = mv.MovingEcho(M3._tx(w), tg_[0][0])
            for t in ts:
                tF = F(float(t))
                x_ex = tF - math.floor(tF / Tr) * Tr
                seen += F(float(e._labels(float(t))[2])) != x_ex
    assert seen > 0, "delta = 0 at every instant: the test does not exercise the local-time rounding"


def test_v07_deep_null_with_distinct_ranges():
    """Review 3.6c V-07: C7's co-located Gamma, -Gamma null is satisfied identically (both lags computed the same
    way). Here: 1500 m and 1500.3 m, equal amplitudes (rcs scaled by (R2/R1)^4), Gamma_2 = 0.5 exp(j(L2 - L1 + pi))
    so the exact z nearly cancels at t0 (triangle, valley/apex window, +-6e8 s). Exact-oracle containment."""
    R1, R2 = 1500.0, 1500.3
    tested = 0
    for tm in (6.0e8 + 2.0, -6.0e8 - 7.0):
        for where in ("apex", "valley"):
            t_ref, ts = _window(TRI, tm, R1, 0.0, where, fracs=(0.5,), k=3)
            t0 = float(ts[len(ts) // 2])
            L1 = M3._oracle(TRI, t0, R1, 0.0, t_ref, model="vco")[0]
            L2 = M3._oracle(TRI, t0, R2, 0.0, t_ref, model="vco")[0]
            g2 = cmath.rect(0.5, L2 - L1 + math.pi)
            tg_ = [(MP(R1, 0.0, 0.5, t_ref), 1.0), (MP(R2, 0.0, g2, t_ref), (R2 / R1) ** 4)]
            chain = M3._chain(TRI)
            a1 = M5._a(chain, tg_[0][0], 1.0, t0)
            assert abs(M5._z(chain, tg_, t0, "vco")) <= 1.0e-6 * a1          # it is a deep null
            n, viol, _, worst = _scene_check(TRI, tg_, ts)
            assert viol == 0, (tm, where, worst)
            tested += n
    assert tested > 0
