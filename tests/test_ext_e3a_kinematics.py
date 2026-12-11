"""E3a -- trajectories, refusals, retarded-time solver (existence, uniqueness, convergence, residual), kappa. SYNTHETIC.

Oracles independent of fmcwsim.motion_target: closed forms, exact rationals (fractions), 60-digit mpmath roots
(tests/test_ext_e3a_oracle_lib.py), the Banach fixed-point iteration written here, and the accepted Stage 3.3 module.
Every tolerance is DERIVED (justification next to it) or labelled EMPIRICAL (none is).

Derived budget used throughout (module docstring): |delta - delta_exact| <= 32 eps range_scale / (c - vmax).
Origin: the evaluation of R(t - delta) = R_mean + x_r sin(.) has an absolute error <= eps R_scale (sum) plus
x_r x (error of the reduced phase, <= 2 pi 3 eps ~ 19 eps + 1/2 eps of sin) <= 21 eps R_scale; the stopping step adds
<= 8 eps max(delta, R_scale / c); division by F' >= c - vmax converts a force error into a delay error.
"""
import math
from fractions import Fraction as F

import mpmath as mp
import numpy as np
import pytest

from fmcwsim import moving_target as mv
from fmcwsim import motion_target as mt
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf
from test_ext_e3a_oracle_lib import osc_kappa_by_difference, osc_state

EPS = float(np.finfo(float).eps)
C0 = tg.C0
LAB = dict(R_mean=1.5, x_r=3.0e-3, f_m=0.2, phi=0.7, t_ref=0.3)
SCALED = dict(R_mean=400.0, x_r=286.0, f_m=0.5, phi=0.4, t_ref=0.0)       # c = 1000 m/s: |v|max = 0.8985 c
SCALED_C = 1000.0


def _traj(p):
    return mt.SinusoidalTrajectory(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"])


def _budget(p, c):
    vmax = 2 * math.pi * p["f_m"] * p["x_r"]
    return 32 * EPS * (p["R_mean"] + p["x_r"]) / (c - vmax)


# --------------------------------------------------------------------------- trajectories
def test_sinusoid_analytic_derivatives_against_mpmath_differentiation():
    # velocity = dR/dt and acceleration = dv/dt: 60-digit numerical differentiation of the DEFINING formula
    tr = _traj(LAB)
    ts = np.array([0.0, 0.31, 1.7, 4.99, 123.456, 9999.5])
    with mp.workdps(60):
        w = 2 * mp.pi * mp.mpf(LAB["f_m"])

        def R(t):
            return mp.mpf(LAB["R_mean"]) + mp.mpf(LAB["x_r"]) * mp.sin(w * (t - mp.mpf(LAB["t_ref"])) + mp.mpf(LAB["phi"]))

        v_ref = [float(mp.diff(R, mp.mpf(float(t)))) for t in ts]
        a_ref = [float(mp.diff(R, mp.mpf(float(t)), 2)) for t in ts]
        R_ref = [float(R(mp.mpf(float(t)))) for t in ts]
    # tolerance: the reduced phase has an error <= 2 pi 3 eps rad, so v, a, d have relative-to-amplitude errors
    # <= 20 eps; amplitude of v is 2 pi f x_r, of a (2 pi f)^2 x_r, of R the range scale
    vm, am = tr.max_speed, tr.max_acceleration
    np.testing.assert_allclose(tr.velocity(ts), v_ref, rtol=0, atol=24 * EPS * vm)
    np.testing.assert_allclose(tr.acceleration(ts), a_ref, rtol=0, atol=24 * EPS * am)
    np.testing.assert_allclose(tr.range(ts), R_ref, rtol=0, atol=24 * EPS * tr.range_scale)
    np.testing.assert_allclose(tr.displacement(ts), np.array(R_ref) - LAB["R_mean"], rtol=0,
                               atol=24 * EPS * tr.range_scale)
    assert tr.max_speed == 2 * math.pi * 0.2 * 3e-3 and tr.period_s == 5.0


def test_phase_reduction_error_does_not_grow_with_t():
    # the error-free reduction: displacement at |t| = 1e6 s is as accurate as at 1 s (60-digit reference)
    tr = _traj(LAB)
    for t in (1.0, 1e3, 1e6, -1e6, 3.0e8 + 0.125):
        with mp.workdps(60):
            w = 2 * mp.pi * mp.mpf(LAB["f_m"])
            ref = float(mp.mpf(LAB["x_r"]) * mp.sin(w * (mp.mpf(t) - mp.mpf(LAB["t_ref"])) + mp.mpf(LAB["phi"])))
        assert abs(float(tr.displacement(t)) - ref) <= 24 * EPS * LAB["x_r"], t


def test_constant_velocity_and_static_match_stage33_range_bitwise():
    t = np.array([-3.0, 0.0, 0.1, 17.25, 1e4])
    cv = mt.ConstantVelocityTrajectory(1.5e3, -0.7, 2.0)
    ref = mv.MovingPointTarget(1.5e3, -0.7, 1.0, 2.0)
    np.testing.assert_array_equal(cv.range(t), ref.range_at(t))
    np.testing.assert_array_equal(cv.velocity(t), np.full(t.shape, -0.7))
    np.testing.assert_array_equal(cv.acceleration(t), np.zeros(t.shape))
    np.testing.assert_allclose(cv.displacement(t), cv.range(t) - 1.5e3, rtol=0, atol=2 * EPS * 1.5e3)
    st = mt.StaticTrajectory(1.5)
    np.testing.assert_array_equal(st.range(t), np.full(t.shape, 1.5))
    np.testing.assert_array_equal(st.displacement(t), np.zeros(t.shape))
    assert st.max_speed == 0.0 and st.max_acceleration == 0.0 and cv.max_speed == 0.7


def test_nonfinite_instants_give_nan_not_values():
    t = np.array([0.5, np.nan, np.inf, -np.inf, 1.0])
    for tr in (mt.StaticTrajectory(1.0), mt.ConstantVelocityTrajectory(5.0, 0.3), _traj(LAB)):
        for f in (tr.range, tr.displacement, tr.velocity, tr.acceleration):
            r = f(t)
            assert np.isfinite(r[[0, 4]]).all() and np.isnan(r[[1, 2, 3]]).all()
    s = mt.solve_retarded_time(_traj(LAB), t)
    assert np.isfinite(s.delay_s[[0, 4]]).all() and np.isnan(s.delay_s[[1, 2, 3]]).all()
    assert np.isnan(s.kappa[[1, 2, 3]]).all() and np.isnan(s.residual_s[[1, 2, 3]]).all()


# --------------------------------------------------------------------------- refusals (named parameter)
@pytest.mark.parametrize("ctor,args,param", [
    (mt.StaticTrajectory, (-1.0,), "range_m"),
    (mt.StaticTrajectory, (float("nan"),), "range_m"),
    (mt.StaticTrajectory, (True,), "range_m"),
    (mt.StaticTrajectory, ("1.0",), "range_m"),
    (mt.ConstantVelocityTrajectory, (-1.0, 0.0), "range_ref_m"),
    (mt.ConstantVelocityTrajectory, (1.0, float("inf")), "velocity_mps"),
    (mt.ConstantVelocityTrajectory, (1.0, 0.0, float("nan")), "t_ref_s"),
    (mt.SinusoidalTrajectory, (1.0, 0.1, 0.0), "frequency_hz"),              # f_m = 0 with x_r > 0
    (mt.SinusoidalTrajectory, (1.0, 0.1, -0.2), "frequency_hz"),             # f_m < 0
    (mt.SinusoidalTrajectory, (1.0, -0.1, 0.2), "amplitude_m"),
    (mt.SinusoidalTrajectory, (1.0, 1.1, 0.2), "range_mean_m"),              # R would become negative
    (mt.SinusoidalTrajectory, (float("inf"), 0.1, 0.2), "range_mean_m"),
    (mt.SinusoidalTrajectory, (1.0, float("nan"), 0.2), "amplitude_m"),
    (mt.SinusoidalTrajectory, (1.0, 0.1, float("nan")), "frequency_hz"),
    (mt.SinusoidalTrajectory, (1.0, 0.1, 0.2, float("inf")), "phase_rad"),
    (mt.SinusoidalTrajectory, (1.0, 0.1, 0.2, 2.0 ** 50 * 1.0000001), "phase_rad"),       # beyond the exact-reduction domain
    (mt.SinusoidalTrajectory, (1.0, 0.1, 0.2, -2.0 ** 51), "phase_rad"),
    (mt.SinusoidalTrajectory, (1.0, 0.1, 0.2, 0.0, float("nan")), "t_ref_s"),
    (mt.SinusoidalTrajectory, (1.0, 0.1, True), "frequency_hz"),
])
def test_trajectory_refusals_name_the_parameter(ctor, args, param):
    with pytest.raises(mt.MotionRefusal) as e:
        ctor(*args)
    assert e.value.parameter == param and isinstance(e.value, ValueError)


def test_more_than_2_pow_50_mechanical_cycles_from_t_ref_are_refused_not_evaluated():
    # E3-04. |t - t_ref| f_m > 2**50: the fractional cycle count is not representable -> MotionRefusal('t_s') from every entry point.
    tr = _traj(LAB)                                                          # f_m = 0.2, t_ref = 0.3
    t_lim = 2.0 ** 50 / LAB["f_m"]                                           # 5.63e15 s
    for bad in (1.01 * t_lim, -1.01 * t_lim, 1.01 * t_lim + LAB["t_ref"]):
        for fn in (tr.range, tr.displacement, tr.velocity, tr.acceleration,
                   lambda x: mt.solve_retarded_time(tr, x), lambda x: tr.validate(C0, t=x)):
            with pytest.raises(mt.MotionRefusal) as e:
                fn(np.array([0.0, bad]))                                     # one admissible instant does not hide it
            assert e.value.parameter == "t_s"
    # NaN / inf instants do not trigger it (they give NaN) and 0.99 of the limit is evaluated (finite, within [-x_r, x_r])
    assert np.isnan(tr.displacement(np.array([np.nan, np.inf]))).all()
    d = tr.displacement(np.array([0.99 * t_lim, -0.99 * t_lim]))
    assert np.all(np.isfinite(d)) and np.all(np.abs(d) <= LAB["x_r"] * (1 + 24 * EPS))
    # the other guard of the same family: the initial phase must be exactly reducible (|phase_rad| <= 2**50), and 2**50 itself is allowed
    assert mt.SinusoidalTrajectory(1.0, 0.1, 0.2, 2.0 ** 50).phase_rad == 2.0 ** 50


def test_oscillation_with_zero_amplitude_and_zero_frequency_is_allowed_and_static():
    tr = mt.SinusoidalTrajectory(2.0, 0.0, 0.0)
    t = np.array([0.0, 5.0])
    np.testing.assert_array_equal(tr.range(t), [2.0, 2.0])
    np.testing.assert_array_equal(tr.velocity(t), [0.0, 0.0])


def test_speed_at_or_above_c_is_refused_at_validation_and_solve():
    c = 1000.0
    fast = mt.SinusoidalTrajectory(400.0, 160.0, 1.0)           # 2 pi * 160 = 1005.3 m/s > c
    for fn in (lambda: fast.validate(c), lambda: mt.solve_retarded_time(fast, [0.0], c),
               lambda: mt.MotionEcho(tx.Transmitter(wf.CWWaveform(1e9)), mt.MotionTargetSpec(fast), c)):
        with pytest.raises(mt.MotionRefusal) as e:
            fn()
        assert e.value.parameter == "velocity"
    exact_c = mt.ConstantVelocityTrajectory(1.0, 1000.0)
    with pytest.raises(mt.MotionRefusal) as e:
        exact_c.validate(1000.0)                                  # |v| = c is refused (strict inequality)
    assert e.value.parameter == "velocity"
    with pytest.raises(mt.MotionRefusal) as e:
        mt.solve_retarded_time(mt.StaticTrajectory(1.0), [0.0], c=-3.0)
    assert e.value.parameter == "c"


def test_negative_range_instants_refused_for_constant_velocity():
    cv = mt.ConstantVelocityTrajectory(1.0, -1.0)               # reaches the radar at t = 1 s
    mt.solve_retarded_time(cv, [0.0, 0.5, 0.999])
    with pytest.raises(mt.MotionRefusal) as e:
        mt.solve_retarded_time(cv, [0.5, 1.5])
    assert e.value.parameter == "t_s"
    with pytest.raises(mt.MotionRefusal) as e:
        cv.validate(C0, t=[2.0])
    assert e.value.parameter == "t_s"


@pytest.mark.parametrize("bad", [1 + 2j, "1.0", [1.0, "a"], None])
def test_non_real_instants_are_refused(bad):
    with pytest.raises((mt.MotionRefusal, TypeError, ValueError)):
        mt.solve_retarded_time(_traj(LAB), bad)


def test_spec_validation_and_unknown_inputs():
    tr = _traj(LAB)
    with pytest.raises(mt.MotionRefusal) as e:
        mt.MotionTargetSpec("not a trajectory")
    assert e.value.parameter == "trajectory"
    with pytest.raises(mt.MotionRefusal) as e:
        mt.MotionTargetSpec(tr, reflection=1.5)
    assert e.value.parameter == "reflection"
    with pytest.raises(mt.MotionRefusal) as e:
        mt.MotionTargetSpec(tr, rcs_ref_m2=-1.0)
    assert e.value.parameter == "rcs_ref_m2"
    with pytest.raises(mt.MotionRefusal) as e:
        mt.solve_retarded_time(object(), [0.0])
    assert e.value.parameter == "trajectory"
    with pytest.raises(mt.MotionRefusal) as e:
        mt.solve_retarded_time(tr, [0.0], max_iter=0)
    assert e.value.parameter == "max_iter"
    with pytest.raises(mt.MotionRefusal) as e:
        mt.MotionEcho(tx.Transmitter(wf.CWWaveform(1e9)), mt.MotionTargetSpec(tr), delay_model="first_order")
    assert e.value.parameter == "delay_model"
    with pytest.raises(TypeError):
        mt.MotionEcho(object(), mt.MotionTargetSpec(tr))
    # the spec keeps Gamma exactly as Stage 3.1 validates it, and an oscillation has no Stage 3.3 equivalent
    s = mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(2.0, 0.5, 1.0), -1.0)
    assert s.reflection_phase == tg.PointTarget(0.0, -1.0).reflection_phase == math.pi
    assert s.as_moving_point_target() == mv.MovingPointTarget(2.0, 0.5, -1.0, 1.0)
    with pytest.raises(mt.MotionRefusal) as e:
        mt.MotionTargetSpec(tr).as_moving_point_target()
    assert e.value.parameter == "trajectory"


def test_nonconvergence_is_refused_not_returned():
    # the extreme scaled scene needs several Newton iterations; one is not enough -> refusal, never a value
    tr = _traj(SCALED)
    ok = mt.solve_retarded_time(tr, [1.3], SCALED_C)
    assert int(ok.iterations[0]) >= 2
    with pytest.raises(mt.MotionRefusal) as e:
        mt.solve_retarded_time(tr, [1.3], SCALED_C, max_iter=1)
    assert e.value.parameter == "solver"


# --------------------------------------------------------------------------- existence, uniqueness, contraction
def _g(tr, s, c):
    """g(s) = s + R(s) / c of the proof (independent evaluation through the trajectory's public range)."""
    return s + tr.range(s) / c


def test_g_is_strictly_increasing_with_slope_at_least_one_minus_beta_in_the_extreme_scene():
    tr = _traj(SCALED)
    beta = tr.max_speed / SCALED_C
    assert 0.89 < beta < 0.90
    s = np.linspace(-3.0, 3.0, 20001)
    g = _g(tr, s, SCALED_C)
    slope = np.diff(g) / np.diff(s)
    # mean value theorem on each cell: slope in [1 - beta, 1 + beta]; the 1e-6 slack covers the finite-difference
    # rounding eps |g| / ds ~ 2e-16 * 400 / 3e-4 = 3e-10 (derived), plus nothing else
    assert slope.min() >= (1 - beta) - 1e-6 and slope.max() <= (1 + beta) + 1e-6
    assert (np.diff(g) > 0).all()


def test_unique_root_by_sign_scan_and_agreement_with_solver():
    tr = _traj(SCALED)
    for t in (0.0, 0.77, 1.9):
        sol = mt.solve_retarded_time(tr, [t], SCALED_C)
        d = float(sol.delay_one_way_s[0])
        grid = np.linspace(0.0, float(sol.range_m[0]) / (SCALED_C - tr.max_speed), 40001)
        Fv = SCALED_C * grid - tr.range(t - grid)
        assert (np.diff(Fv) > 0).all()                               # F strictly increasing
        sign_changes = np.nonzero(np.diff(np.sign(Fv)))[0]
        assert sign_changes.size == 1                                # exactly one root in the bracket
        step = grid[1] - grid[0]
        assert grid[sign_changes[0]] - step <= d <= grid[sign_changes[0] + 1] + step
        assert float(sol.delay_one_way_s[0]) <= float(sol.range_m[0]) / (SCALED_C - tr.max_speed)   # bracket claim


def test_banach_fixed_point_iteration_converges_to_the_solver_root_with_the_a_priori_bound():
    # s_{k+1} = t - R(s_k) / c is a contraction of constant beta = vmax / c (beta = 0.4 here)
    p = dict(R_mean=300.0, x_r=63.0, f_m=1.0, phi=0.9, t_ref=0.0)
    c = 1000.0
    tr = _traj(p)
    beta = tr.max_speed / c
    assert 0.39 < beta < 0.40
    t = 2.345
    s_star = t - float(mt.solve_retarded_time(tr, [t], c).delay_one_way_s[0])
    s0 = t
    s1 = t - float(tr.range(s0)) / c
    s = s0
    for k in range(1, 60):
        s = t - float(tr.range(s)) / c
        bound = beta ** k * abs(s1 - s0) / (1 - beta)
        assert abs(s - s_star) <= bound + 8 * EPS * abs(t), k       # a priori Banach bound + float rounding of s
    assert abs(s - s_star) <= 8 * EPS * abs(t)


# --------------------------------------------------------------------------- solver accuracy, residual, kappa
@pytest.mark.parametrize("p,c", [(LAB, C0), (SCALED, SCALED_C)])
def test_delay_residual_and_closed_loop_consistency(p, c):
    tr = _traj(p)
    rng = np.random.default_rng(20261127)
    t = np.concatenate([rng.uniform(-50, 50, 200), rng.uniform(-1e6, 1e6, 100)])
    sol = mt.solve_retarded_time(tr, t, c)
    budget = _budget(p, c)
    # (accuracy against the exact root is tested in test_ext_e3a_oracles; re-evaluating R at the ABSOLUTE instant
    # t - delta would be limited by eps |t| v / c and is deliberately not used as an oracle)
    # the REPORTED residual is the one achieved, and it is below the stopping-rule budget derived above
    assert np.all(sol.residual_s <= 2 * budget + 1e-300)
    assert np.all(sol.iterations >= 1) and sol.method == "newton_bisection"
    np.testing.assert_array_equal(sol.delay_s, 2.0 * sol.delay_one_way_s)
    np.testing.assert_array_equal(sol.reflection_range_m, c * sol.delay_one_way_s)
    np.testing.assert_array_equal(sol.reflection_lag_s, sol.delay_one_way_s)
    # t_tx = t - tau and t_r = t - delta as stated (rounded absolute instants)
    np.testing.assert_array_equal(sol.transmit_time_s, t - sol.delay_s)
    np.testing.assert_array_equal(sol.reflection_time_s, t - sol.delay_one_way_s)
    assert np.all(sol.tolerance_s >= 2 * 8 * EPS * sol.delay_one_way_s)


S99 = dict(R_mean=400.0, x_r=315.0, f_m=0.5, phi=1.9, t_ref=3.25)       # beta_max = 0.9896 (c = 1000 m/s)


@pytest.mark.parametrize("p,c,max_iter_seen", [(LAB, C0, 1), (SCALED, SCALED_C, 12), (S99, SCALED_C, 16)])
def test_stopping_rule_is_honoured_and_convergence_is_newton_not_bisection(p, c, max_iter_seen):
    tr = _traj(p)
    rng = np.random.default_rng(5)
    t = np.concatenate([rng.uniform(-40, 40, 300), [0.0, 1.0]])
    sol = mt.solve_retarded_time(tr, t, c)
    # DERIVED: the accepted iterate satisfies |F / F'| <= tol_eps eps max(delta, floor), so 2 |step| <= tolerance_s
    assert np.all(sol.last_step_s <= sol.tolerance_s)
    # DERIVED: after the final Newton update the residual is rounding noise of F (<= ~3 eps R_scale / c in delay units)
    # which is below the tolerance 16 eps max(delta, R_scale / c) in tau units
    assert np.all(sol.residual_s <= sol.tolerance_s)
    # DERIVED separation of Newton from bisection: halving the bracket down to the tolerance needs
    # log2(bracket / (8 eps delta)) >= 40 iterations; quadratic convergence needs a handful. Bound 20.
    assert sol.iterations.max() <= 20
    # EMPIRICAL (observed with the seeds above: lab 1, beta = 0.90 -> 8, beta = 0.99 -> 11): efficiency indicator
    assert sol.iterations.max() <= max_iter_seen
    if p is LAB:                                    # DERIVED: the initial guess R / (c + v) has error ~ a delta^2 / c << eps delta
        assert np.all(sol.iterations == 1)


def test_loose_tolerance_stops_early_and_says_so():
    # a deliberately huge tol_eps (relative step 2e-4) stops earlier; the reported residual and last step are then NOT within
    # the default tolerance: the indicators tell the truth about what was achieved
    tr = _traj(SCALED)
    t = np.linspace(0.0, 2.0, 15)
    loose = mt.solve_retarded_time(tr, t, SCALED_C, tol_eps=1e12)
    tight = mt.solve_retarded_time(tr, t, SCALED_C)
    assert loose.iterations.sum() < tight.iterations.sum()
    assert np.all(loose.last_step_s <= loose.tolerance_s)
    assert np.max(loose.last_step_s) > np.max(tight.tolerance_s)
    assert np.max(loose.residual_s) > np.max(tight.residual_s)


def test_kappa_and_delay_rate_against_60_digit_difference_of_t_tx():
    # kappa = d t_tx / dt measured by a Richardson central difference of the 60-digit t_tx(t) in the extreme scene
    tr = _traj(SCALED)
    beta = tr.max_speed / SCALED_C
    # d kappa / d beta = -2 / (1 + beta)^2, |.| <= 2 / (1 - beta)^2; the error of beta_r is <= beta_max (2 pi 3 eps
    # (phase) + eps) + (omega x_r / c) * (delta error) ~ 24 eps beta_max: tolerance 48 eps beta_max 2 / (1-beta)^2
    tol = 48 * EPS * beta * 2 / (1 - beta) ** 2
    for t in (0.0, 0.3, 1.25, 2.9, 17.0):
        sol = mt.solve_retarded_time(tr, [t], SCALED_C)
        k_ref = float(osc_kappa_by_difference(*(SCALED[k] for k in ("R_mean", "x_r", "f_m", "phi", "t_ref")), t, SCALED_C))
        assert abs(float(sol.kappa[0]) - k_ref) <= tol
        # delay_rate = 1 - kappa without cancellation
        assert abs(float(sol.delay_rate[0]) - (1.0 - k_ref)) <= tol


def test_kappa_formula_exact_for_constant_velocity():
    for v in (-250.0, -3.0, 0.0, 3.0, 250.0):
        s = mt.solve_retarded_time(mt.ConstantVelocityTrajectory(1.0e3, v), [0.0, 1.0], C0)
        assert np.allclose(s.kappa, (C0 - v) / (C0 + v), rtol=4 * EPS, atol=0)
        assert np.allclose(s.delay_rate, 2 * v / (C0 + v), rtol=4 * EPS, atol=1e-300)


def test_estimate_inputs_are_instants_only_and_results_are_read_only_frozen_labelled():
    sol = mt.solve_retarded_time(_traj(LAB), np.linspace(0, 5, 11))
    assert sol.label == "SYNTHETIC" and "retarded" in sol.conventions and "T_obs" in sol.validity_note
    # ground-truth separation: every result is tagged as the SIMULATION side; this module contains no estimator, so there is
    # nothing that could consume it (estimators of later extensions take digitalized signals only)
    assert sol.role.startswith("SIMULATION") and "digitalized" in sol.role
    echo_ev = mt.laboratory_oscillation_case().echo().evaluate([0.0, 1.0])
    assert echo_ev.role == sol.role and mt.laboratory_oscillation_case().role == sol.role
    for name in sol.units:
        if name in ("range_scale_m",):
            continue
        a = getattr(sol, name)
        assert isinstance(a, np.ndarray) and not a.flags.writeable, name
        assert name in sol.kinds
    allowed = {"deterministic_value", "bound", "estimate", "indicator", "parameter", "coordinate", "representation",
               "realization", "model_prediction"}
    assert set(sol.kinds.values()) <= allowed
    with pytest.raises(Exception):
        sol.c = 1.0
    with pytest.raises(ValueError):
        sol.delay_s[0] = 0.0
    # scalar instants give 0-d arrays; shapes are preserved for N-d input
    assert mt.solve_retarded_time(_traj(LAB), 1.0).delay_s.shape == ()
    assert mt.solve_retarded_time(_traj(LAB), np.zeros((2, 3))).delay_s.shape == (2, 3)
