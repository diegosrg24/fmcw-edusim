"""E3a -- oracles (a) constant velocity vs Stage 3.3, (b) static vs Stage 3.1, (c) oscillation vs a 60-digit independent
root, (g) retarded time vs the quasi-static approximation. SYNTHETIC.

References: the ACCEPTED Stage 3.1 / 3.3 modules for the limiting cases (instruction), exact rationals, mpmath
(tests/test_ext_e3a_oracle_lib.py; Illinois root finding on a bracket, no code shared with fmcwsim.motion_target).
Every tolerance is derived next to its use.
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest

from fmcwsim import motion_target as mt
from fmcwsim import moving_target as mv
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf
from test_ext_e3a_oracle_lib import cv_delay_exact, osc_state

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
C0 = tg.C0

SAW = wf.make_waveform(wf.example_lab_like())                      # sawtooth 2.1475 GHz + 505 MHz in 20 ms (EXAMPLE)
SAW_IDLE = wf.SawtoothFMCW(2.1475e9, 505e6, 2.0 ** -6, 2.0 ** -8)
TRI = wf.TriangleFMCW(2.1475e9, 505e6, 20e-3)
SFCW = wf.example_sfcw_band_matched()
CW = wf.example_cw_lab_like()
WAVES = {"saw": SAW, "saw_idle": SAW_IDLE, "tri": TRI, "sfcw": SFCW, "cw": CW}
INSTANTS = np.array([0.0123, 0.5, 3.7, 123.4, 4.0e3, -2.5])      # inside every waveform's t_lim; includes t < 0


def _fmax(w):
    return float(w.f_max)


# --------------------------------------------------------------------------- (a) constant velocity vs MovingEcho
@pytest.mark.parametrize("name", list(WAVES))
@pytest.mark.parametrize("v", [-12.0, -0.3, 0.0, 0.3, 12.0, 250.0])
def test_a_constant_velocity_reproduces_stage33_exact_model(name, v):
    w = WAVES[name]
    T = tx.Transmitter(w)
    spec = mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(2.0e6, v, 0.5), 0.6 + 0.3j)
    ref = mv.MovingEcho(T, spec.as_moving_point_target(), delay_model="exact")
    ours = mt.MotionEcho(T, spec)
    t = INSTANTS if v > -100 else INSTANTS
    # delay: same operations (2 R / (c + v)) -> bitwise
    np.testing.assert_array_equal(ours.delay(t), ref.delay(t))
    np.testing.assert_array_equal(ours.kinematics(t).reflection_range_m, ref.range_at_reflection(t))
    # delay phase: same repetition-local formulation and the same Stage 1 calls on the same arguments -> bitwise
    np.testing.assert_array_equal(ours.delay_phase(t), ref.delay_phase(t))
    np.testing.assert_array_equal(ours.phase_lag(t), ref.phase_lag(t))
    # frequency quantities: kappa = (1 - beta)/(1 + beta) and delay_rate = 2 beta/(1 + beta) are formed with beta = v/c,
    # Stage 3.3 forms (c - v)/(c + v) and 2 v/(c + v): each is a quotient of 2-3 correctly rounded operations ->
    # relative difference <= 8 eps (derived: 3 roundings of relative size eps/2 on each side).
    f_then = ref._f_pair(t)[1]
    tol_rate = 8 * EPS * abs(ref.doppler_factor) * _fmax(w)
    np.testing.assert_allclose(ours.doppler_shift(t), ref.doppler_shift(t), rtol=0, atol=tol_rate + 1e-300)
    np.testing.assert_allclose(ours.frequency_offset(t), ref.frequency_offset(t), rtol=0, atol=tol_rate + 1e-300)
    np.testing.assert_allclose(ours.inst_frequency(t), ref.inst_frequency(t), rtol=8 * EPS, atol=0)
    sol = ours.kinematics(t)
    np.testing.assert_allclose(sol.kappa, ref.time_scale, rtol=8 * EPS, atol=0)
    np.testing.assert_allclose(sol.delay_rate, ref.doppler_factor, rtol=8 * EPS, atol=1e-300)
    # echo phase = phi_TX - psi + arg Gamma, same formula
    np.testing.assert_array_equal(ours.phase(t), ref.phase(t))
    # evaluate() is the same numbers as the individual methods
    ev = ours.evaluate(t)
    np.testing.assert_array_equal(ev.delay_phase_rad, ours.delay_phase(t))
    np.testing.assert_array_equal(ev.relative_echo_phase_rad, ours.relative_echo_phase(t))
    np.testing.assert_array_equal(ev.doppler_hz, ours.doppler_shift(t))
    np.testing.assert_array_equal(ev.frequency_offset_hz, ours.frequency_offset(t))
    assert f_then.shape == t.shape


@pytest.mark.parametrize("name", ["saw", "tri", "sfcw", "cw"])
def test_a_quasi_static_delay_and_phase_equal_stage33_first_order_model(name):
    w = WAVES[name]
    T = tx.Transmitter(w)
    spec = mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(2.0e6, 7.0))
    ref = mv.MovingEcho(T, spec.as_moving_point_target(), delay_model="first_order")
    ours = mt.MotionEcho(T, spec)
    np.testing.assert_array_equal(ours.kinematics(INSTANTS).delay_quasi_static_s, ref.delay(INSTANTS))
    np.testing.assert_array_equal(ours.delay_phase_quasi_static(INSTANTS), ref.delay_phase(INSTANTS))


def test_a_constant_velocity_delay_equals_exact_rational_solution():
    # the closed form against exact rational arithmetic: relative error <= 2 eps (one division, two operations)
    for (R, v, tref, c, t) in [(1.5e3, 12.0, 0.0, C0, 3.0), (1.0e6, -40.0, 5.0, C0, 1e4), (300.0, 0.0, 0.0, C0, 1.0),
                               (400.0, 900.0, 1.0, 1000.0, 7.5), (400.0, -900.0, 1.0, 1000.0, -2.25)]:
        sol = mt.solve_retarded_time(mt.ConstantVelocityTrajectory(R, v, tref), [t], c)
        exact = cv_delay_exact(R, v, tref, c, t)
        err = abs(F(float(sol.delay_one_way_s[0])) - exact)
        # R(t) = R_ref + v (t - t_ref) is formed in floats (3 roundings, abs error <= 2 eps (|R_ref| + |v (t - t_ref)|))
        scale = abs(R) + abs(v * (t - tref))
        assert err <= F(4 * EPS * scale / (c + v)) + abs(exact) * F(2 * EPS), (R, v, t)


# --------------------------------------------------------------------------- (b) static vs Stage 3.1
@pytest.mark.parametrize("R", [0.0, 0.75, 1.5, 150.0])
def test_b_static_delay_is_round_trip_delay_bitwise(R):
    sol = mt.solve_retarded_time(mt.StaticTrajectory(R), INSTANTS, C0)
    expected = tg.round_trip_delay(R, C0)
    np.testing.assert_array_equal(sol.delay_s, np.full(INSTANTS.shape, expected))
    np.testing.assert_array_equal(sol.kappa, np.ones(INSTANTS.shape))
    np.testing.assert_array_equal(sol.delay_rate, np.zeros(INSTANTS.shape))
    # an oscillation of zero amplitude is the same static target
    sol0 = mt.solve_retarded_time(mt.SinusoidalTrajectory(R, 0.0, 0.2, 0.3, 1.0), INSTANTS, C0)
    np.testing.assert_array_equal(sol0.delay_s, sol.delay_s)


@pytest.mark.parametrize("name", ["cw", "saw", "tri", "sfcw"])
def test_b_static_phase_against_stage31_echo_and_exact_cw(name):
    w = WAVES[name]
    T = tx.Transmitter(w)
    R = 1.5
    ours = mt.MotionEcho(T, mt.MotionTargetSpec(mt.StaticTrajectory(R)))
    ref = tg.Echo(T, tg.PointTarget(R))
    t = np.array([1e-4, 3.3e-3, 0.0123])
    tau = tg.round_trip_delay(R)
    # Stage 3.1 forms the lag from two ABSOLUTE phases: each carries eps (|phi| + 2 pi f_max |t|) (3.1 budget), so the
    # difference carries about twice that; ours is repetition-local: 16 eps 2 pi f_max (T_rep + tau) (3.3 budget)
    phi = np.abs(T.phase(t)) + np.abs(T.phase(t - tau))
    tol = 4 * EPS * (phi + TWO_PI * _fmax(w) * np.abs(t)) + 16 * EPS * TWO_PI * _fmax(w) * (
        (float(w.T_rep) if math.isfinite(float(w.T_rep)) else 0.0) + tau)
    np.testing.assert_allclose(ours.delay_phase(t), ref.phase_lag(t), rtol=0, atol=float(np.max(tol)))
    np.testing.assert_array_equal(ours.kinematics(t).delay_s, np.full(t.shape, tau))
    if name == "cw":
        # exact rational oracle: psi = 2 pi f0 tau; relative error 4 eps (3.3 CW bound)
        exact = TWO_PI * float(F(w.f0) * F(tau))
        np.testing.assert_allclose(ours.delay_phase(t), exact, rtol=4 * EPS * 2, atol=0)
        assert np.all(ours.doppler_shift(t) == 0.0)


# --------------------------------------------------------------------------- (c) oscillation vs 60-digit root
def _cases():
    lab = dict(R_mean=1.5, x_r=3.0e-3, f_m=0.2, phi=0.7, t_ref=0.3)
    big = dict(R_mean=1.5, x_r=1.2e-2, f_m=0.2, phi=-2.0, t_ref=-17.5)
    s50 = dict(R_mean=300.0, x_r=63.0, f_m=1.0, phi=0.9, t_ref=0.0)           # beta_max = 0.396 (c = 1000)
    s90 = dict(R_mean=400.0, x_r=286.0, f_m=0.5, phi=0.4, t_ref=0.0)          # beta_max = 0.8985
    s99 = dict(R_mean=400.0, x_r=315.0, f_m=0.5, phi=1.9, t_ref=3.25)         # beta_max = 0.9896 (c = 1000)
    near0 = dict(R_mean=5.0, x_r=5.0, f_m=0.5, phi=0.0, t_ref=0.0)            # R touches 0 at the minimum
    return [("lab", lab, C0), ("big", big, C0), ("s50", s50, 1000.0), ("s90", s90, 1000.0), ("s99", s99, 1000.0),
            ("near0", near0, 1000.0)]


def _instants(rng, n=120):
    small = rng.uniform(-60.0, 60.0, n // 3)
    mid = rng.uniform(-5e3, 5e3, n // 3)
    large = np.concatenate([rng.uniform(-1e6, 1e6, n // 3 - 2), [1.0e6 + 0.0625, 9.0e7 + 0.5]])
    return np.concatenate([small, mid, large, [0.0, 2.5, 5.0]])


@pytest.mark.parametrize("label,p,c", _cases(), ids=[x[0] for x in _cases()])
def test_c_oscillation_delay_against_60_digit_root(label, p, c):
    tr = mt.SinusoidalTrajectory(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"])
    vmax = TWO_PI * p["f_m"] * p["x_r"]
    rng = np.random.default_rng(1127 + len(label))
    t = _instants(rng)
    sol = mt.solve_retarded_time(tr, t, c)
    # DERIVED budget (see test_ext_e3a_kinematics header): |delta - delta_exact| <= 32 eps (R_mean + x_r) / (c - vmax)
    tol_delta = 32 * EPS * (p["R_mean"] + p["x_r"]) / (c - vmax)
    worst = 0.0
    for i, ti in enumerate(t):
        s = osc_state(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"], float(ti), c)
        err = abs(F(float(sol.delay_one_way_s[i])) - s["delta"])
        worst = max(worst, float(err) / tol_delta)
        assert err <= F(tol_delta), (label, float(ti), float(err), tol_delta)
        # reflection quantities: R(t_r) = c delta (same number), displacement and velocity at the reflection instant.
        # The mechanical phase error is <= 2 pi 3 eps + omega * (delta error): amplitude-relative 24 eps.
        w = TWO_PI * p["f_m"]
        assert abs(F(float(sol.reflection_displacement_m[i])) - s["d_r"]) <= F(24 * EPS * p["x_r"]) + F(w * tol_delta * p["x_r"])
        assert abs(F(float(sol.reflection_velocity_mps[i])) - s["v_r"]) <= F(24 * EPS * vmax) + F(w * tol_delta * vmax)
        assert abs(F(float(sol.range_m[i])) - s["R_t"]) <= F(24 * EPS * (p["R_mean"] + p["x_r"]))
        assert abs(F(float(sol.velocity_mps[i])) - s["v_t"]) <= F(24 * EPS * vmax)
    assert worst <= 1.0
    assert np.all(sol.residual_s <= 2 * tol_delta)
    # kappa from the exact root: beta error <= (24 eps + omega delta error) beta_max, slope of kappa <= 2/(1-beta)^2
    beta_m = vmax / c
    kerr = max(abs(float(sol.kappa[i]) - float(osc_state(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"],
                                                          float(t[i]), c)["kappa"])) for i in range(0, t.size, 7))
    # plus the rounding of the quotient (1 - beta)/(1 + beta) itself: two operands near 1 (eps/2 each) and the division (eps/2): <= 2 eps\r
    assert kerr <= 2 / (1 - beta_m) ** 2 * beta_m * (24 * EPS + TWO_PI * p["f_m"] * tol_delta) + 2 * EPS


def test_c_error_does_not_grow_with_the_instant_magnitude():
    # same parameters, instants of size 1 ... 1e8: the error of the delay stays below the same budget (the unknown is
    # delta, not t_r, and the phase is reduced exactly); a naive omega * t phase would grow ~ eps omega |t| = 1e-8 rad
    p = dict(R_mean=1.5, x_r=3.0e-3, f_m=0.2, phi=0.7, t_ref=0.3)
    tr = mt.SinusoidalTrajectory(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"])
    tol = 32 * EPS * (p["R_mean"] + p["x_r"]) / (C0 - tr.max_speed)
    for scale in (1.0, 1e2, 1e4, 1e6, 1e8):
        t = scale * np.array([0.1234567, 0.7654321, 0.5])
        sol = mt.solve_retarded_time(tr, t, C0)
        for i, ti in enumerate(t):
            s = osc_state(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"], float(ti), C0)
            assert abs(F(float(sol.delay_one_way_s[i])) - s["delta"]) <= F(tol), (scale, float(ti))


PHASES = (0.3, -2.0, 3.2, 50.0, 1.0e3, -1.0e3, 1.0e6, 1.0e9, -1.0e9, 1.0e12, 2.0 ** 50)


def test_c_two_term_two_pi_constant_is_the_residual_of_the_float_two_pi():
    import mpmath as mp
    with mp.workdps(60):
        assert float(2 * mp.pi - mp.mpf(TWO_PI)) == mt._TWO_PI_LO


@pytest.mark.parametrize("phi", PHASES)
def test_c_initial_phase_is_reduced_modulo_two_pi_without_loss(phi):
    # E3-03. cycles = phi / 2 pi - k with the multiple of 2 pi removed exactly: the 60-digit reference is taken at the exact binary phi.
    # DERIVED tolerance (module docstring of _reduced_phase_cycles): the two subtractions each round by <= (eps/2) pi (|r| <= pi + small),
    # the quotient by (eps/2) 0.5, the float 2 pi differs from the true one by 3.9e-17 relative: <= 1 eps in cycles; 2 eps allows for
    # the product k * _TWO_PI_LO and the neglected third term of 2 pi (<= 3e-17 rad for |k| <= 2**50).
    import mpmath as mp
    got = mt._reduced_phase_cycles(phi)
    assert -0.5 - 2 * EPS <= got <= 0.5 + 2 * EPS
    with mp.workdps(60):
        exact = mp.mpf(phi) / (2 * mp.pi)
        diff = got - exact
        diff = diff - mp.nint(diff)                                      # distance to the nearest integer number of cycles
        assert abs(diff) <= 2 * EPS, (phi, float(diff) / EPS)
    if abs(phi) < math.pi:
        assert got == phi / TWO_PI                                       # k = 0: bit-identical to the unreduced quotient


@pytest.mark.parametrize("phi", PHASES)
@pytest.mark.parametrize("t_ref", [0.0, 1.0e5])
def test_c_large_initial_phase_keeps_the_delay_budget_and_the_displacement(phi, t_ref):
    # E3-03. The delay budget 32 eps range_scale / (c - vmax) holds for every |phase_rad| <= 2**50 (before the fix the error grew like
    # eps phi: 14 x the budget at phi = 1e6, 1.6e4 x at 1e9). Displacement: amplitude-relative 24 eps (as the other phase tests).
    p = dict(R_mean=1.5, x_r=3.0e-3, f_m=0.2, phi=phi, t_ref=t_ref)
    tr = mt.SinusoidalTrajectory(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"])
    t = np.array([0.4, 2.2, 13.7, 1.0e3 + 0.3, t_ref + 0.25])
    sol = mt.solve_retarded_time(tr, t, C0)
    tol = 32 * EPS * (p["R_mean"] + p["x_r"]) / (C0 - tr.max_speed)
    for i, ti in enumerate(t):
        s = osc_state(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"], float(ti), C0)
        assert abs(F(float(sol.delay_one_way_s[i])) - s["delta"]) <= F(tol), (phi, t_ref, float(ti))
        assert abs(F(float(sol.displacement_m[i])) - s["d_t"]) <= F(24 * EPS * p["x_r"]), (phi, t_ref, float(ti))
        assert abs(F(float(sol.velocity_mps[i])) - s["v_t"]) <= F(24 * EPS * tr.max_speed), (phi, t_ref, float(ti))


def test_c_oracle_instants_with_the_target_at_range_zero():
    # R(t) = 0 at the minimum of the oscillation (the target touches the radar): F(0) = -R(t) = 0 so delta = 0 is the
    # (unique) root; one instant later R > 0 and delta > 0. Both against the 60-digit oracle.
    p = dict(R_mean=5.0, x_r=5.0, f_m=0.5, phi=0.0, t_ref=0.0)
    tr = mt.SinusoidalTrajectory(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"])
    t = np.array([1.5, 1.5 + 2.0 ** -9])                          # sin(2 pi 0.5 1.5) = sin(1.5 pi) = -1 -> R = 0
    sol = mt.solve_retarded_time(tr, t, 1000.0)
    for i in range(2):
        s = osc_state(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"], float(t[i]), 1000.0)
        assert abs(F(float(sol.delay_one_way_s[i])) - s["delta"]) <= F(32 * EPS * 10.0 / (1000.0 - tr.max_speed))
    assert float(sol.range_m[0]) < 1e-14 and float(sol.delay_one_way_s[0]) < 1e-16
    assert float(sol.delay_one_way_s[1]) > 0.0


@pytest.mark.parametrize("name", ["saw", "tri", "sfcw", "cw"])
def test_c_oscillation_phase_plumbing_with_every_waveform_against_stage1_at_the_exact_delay(name):
    # psi(t) = P(x) - P(x - tau) with the 60-digit tau: the Stage 1 phase is the accepted reference for P (the
    # independent part is the delay). rounding of tau to float is eps tau; psi' <= 2 pi f_max (1 + ...) -> eps tau 2 pi f_max
    # per phase; plus the Stage 3.3 repetition-local budget 16 eps 2 pi f_max (T_rep + tau).
    w = WAVES[name]
    T = tx.Transmitter(w)
    p = dict(R_mean=1.5, x_r=3.0e-3, f_m=0.2, phi=0.7, t_ref=0.3)
    spec = mt.MotionTargetSpec(mt.SinusoidalTrajectory(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"]))
    echo = mt.MotionEcho(T, spec)
    t = np.array([0.0123, 0.5, 3.7, 123.4, 4.0e3])
    psi = echo.delay_phase(t)
    n_x = [w.segment(float(ti)) for ti in t]
    for i, ti in enumerate(t):
        s = osc_state(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"], float(ti), C0)
        tau = 2.0 * float(s["delta"])
        if isinstance(w, wf.CWWaveform):
            x = 0.0
        elif isinstance(w, wf.SteppedFrequencyWaveform):
            n, u, k = w.segment(float(ti))
            x = float(k) * w.T_step + float(u)
        else:
            x = float(w.segment(float(ti))[1])
        ref = float(T.phase(x) - T.phase(x - tau))
        T_rep = float(w.T_rep) if math.isfinite(float(w.T_rep)) else 0.0
        tol = 16 * EPS * TWO_PI * _fmax(w) * (T_rep + tau) + 2 * EPS * tau * TWO_PI * _fmax(w) + 2 * TWO_PI * _fmax(w) * 2 * EPS * abs(ti)
        assert abs(float(psi[i]) - ref) <= tol, (name, float(ti))


# --------------------------------------------------------------------------- (g) retarded time vs quasi-static
def test_g_difference_is_minus_two_v_delta_over_c_to_second_order():
    for label, p, c in _cases():
        tr = mt.SinusoidalTrajectory(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"])
        rng = np.random.default_rng(99)
        t = np.concatenate([rng.uniform(-60, 60, 40), [0.0, 1.0]])
        echo = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(2.4e9)), mt.MotionTargetSpec(tr), c)
        q = echo.quasi_static_comparison(t)
        for i, ti in enumerate(t):
            s = osc_state(p["R_mean"], p["x_r"], p["f_m"], p["phi"], p["t_ref"], float(ti), c)
            diff_exact = 2 * s["delta"] - 2 * s["R_t"] / F(c)               # tau - tau_qs from the exact root
            first = -2 * s["v_t"] * s["delta"] / F(c)
            # exact identity: tau - tau_qs = (2/c)(R(t_r) - R(t)) and the Taylor-Lagrange bounds of the docstring
            assert abs(diff_exact - 2 * (s["R_r"] - s["R_t"]) / F(c)) <= F(1, 10 ** 40)
            assert abs(diff_exact - first) <= F(tr.max_acceleration) * s["delta"] ** 2 / F(c) * (1 + F(1, 10 ** 9)) + F(1, 10 ** 40)
            assert abs(diff_exact) <= F(2 * tr.max_speed) * s["delta"] / F(c) * (1 + F(1, 10 ** 9)) + F(1, 10 ** 40)
            # the module's float values agree with the exact ones to the rounding of two delays of size tau:
            # |float - exact| <= 2 * (2 * 32 eps R_scale / (c - vmax)) (the difference of two quantities of error budget)
            tol = 2 * 2 * 32 * EPS * (p["R_mean"] + p["x_r"]) / (c - tr.max_speed)
            assert abs(F(float(q.delay_difference_s[i])) - diff_exact) <= F(tol)
            assert abs(F(float(q.first_order_s[i])) - first) <= F(tol) + F(1, 10 ** 30) + abs(first) * F(1, 10 ** 6) * 0
        # the module's bounds hold for its own numbers
        assert np.all(np.abs(q.delay_difference_s) <= q.difference_bound_s * (1 + 1e-9) + 4 * EPS * q.delay_s)
        assert np.all(np.abs(q.delay_difference_s - q.first_order_s) <= q.second_order_bound_s * (1 + 1e-9)
                      + 8 * EPS * q.delay_s)


def test_g_size_of_the_difference_for_the_laboratory_case():
    # tau - tau_qs ~ -tau beta_t with beta_t = v(t)/c <= 2.0e-11 for 0.2 Hz and 3 mm: |difference| <= 2.1e-19 s,
    # the phase difference 2 pi f0 (tau - tau_qs) <= 3e-9 rad: negligible against 4 pi x_r / lambda = 0.30 rad
    case = mt.laboratory_oscillation_case()
    echo = case.echo()
    t = np.linspace(0.0, 5.0, 201)
    q = echo.quasi_static_comparison(t)
    beta_v = case.peak_velocity_mps / C0
    assert beta_v < 1.3e-11
    assert np.max(np.abs(q.delay_difference_s)) <= 2 * beta_v * float(np.max(q.delay_s)) * (1 + 1e-6)
    assert np.max(np.abs(q.delay_difference_s)) > 0.5 * 2 * beta_v * float(np.min(q.delay_s)) * 0.5   # it IS present
    assert np.max(np.abs(q.phase_difference_rad)) <= TWO_PI * 2.4e9 * 2 * beta_v * float(np.max(q.delay_s)) * 1.001 + 1e-12
    assert np.max(np.abs(q.phase_difference_rad)) < 1e-8 < case.phase_excursion_rad
    # constant velocity: tau - tau_qs = -tau_qs beta / (1 + beta) exactly (module docstring)
    v = 1.0e3
    ce = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(2.4e9)),
                       mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(3.0e4, v)))
    qc = ce.quasi_static_comparison([0.0, 2.0])
    beta = v / C0
    np.testing.assert_allclose(qc.delay_difference_s, -qc.delay_quasi_static_s * beta / (1 + beta),
                               rtol=1e-6, atol=0)           # difference of two ~1e-4 s floats: 2 eps / 3e-8 rel ~ 1e-8
    # for constant v the second-order bound is exactly zero and the first-order formula is exact
    np.testing.assert_array_equal(qc.second_order_bound_s, np.zeros(2))
    np.testing.assert_allclose(qc.first_order_s, qc.delay_difference_s, rtol=1e-6, atol=0)


@pytest.mark.parametrize("name,model", [("saw", "vco"), ("saw", "reset"), ("saw_idle", "reset"), ("tri", "vco"),
                                        ("tri", "reset"), ("sfcw", "continuous"), ("sfcw", "reset"),
                                        ("sfcw", "coherent")])
def test_a_every_phase_convention_matches_stage33_bitwise(name, model):
    # the Stage 1 phase conventions go through the same repetition-local formulation (incl. the SFCW 'coherent' term)
    T = tx.Transmitter(WAVES[name])
    spec = mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(2.0e6, -9.0, 0.5), 0.3j)
    ref = mv.MovingEcho(T, spec.as_moving_point_target())
    ours = mt.MotionEcho(T, spec)
    t = np.array([0.0123, 0.5, 3.7, 123.4, 4.0e3])
    np.testing.assert_array_equal(ours.delay_phase(t, model=model, phi0=0.4), ref.delay_phase(t, model=model, phi0=0.4))
    np.testing.assert_array_equal(ours.phase(t, model=model), ref.phase(t, model=model))
    ev = ours.evaluate(t, model=model)
    assert ev.phase_model == model
    np.testing.assert_array_equal(ev.delay_phase_rad, ref.delay_phase(t, model=model))


def test_a_transmit_chain_source_and_unsupported_waveform_and_shapes():
    from fmcwsim import tx_chain as ch
    chain = ch.TransmitChain(SAW, None, None, A_in=0.3)
    spec = mt.MotionTargetSpec(mt.SinusoidalTrajectory(1.5, 3e-3, 0.2, 0.1))
    e = mt.MotionEcho(chain, spec)
    assert e.transmitter is chain.transmitter and e.c == C0 and e.delay_model == "exact"
    t = np.array([[0.0123, 0.5, 3.7], [4.0e3, 12.5, -2.5]])
    ev = e.evaluate(t)
    assert ev.delay_phase_rad.shape == ev.doppler_hz.shape == ev.kinematics.delay_s.shape == (2, 3)
    np.testing.assert_array_equal(e.delay_phase(t[1, 2]), ev.delay_phase_rad[1, 2])

    class Dummy(wf.Waveform):                       # a Stage 1 Waveform the repetition-local formulation does not cover
        T_rep = property(lambda self: 1.0)
        bandwidth = property(lambda self: 0.0)
        f_min = property(lambda self: 1.0e9)
        inst_frequency = lambda self, t: np.asarray(t) * 0 + 1.0e9
        phase = lambda self, t, model="vco", phi0=0.0: 2 * math.pi * 1.0e9 * np.asarray(t)
        segment = lambda self, t: (np.zeros(np.shape(t), np.int64), np.asarray(t), np.zeros(np.shape(t), np.int8))
    with pytest.raises(mt.MotionRefusal) as err:
        mt.MotionEcho(tx.Transmitter(Dummy()), spec)
    assert err.value.parameter == "waveform"
    with pytest.raises(TypeError):
        mt.MotionEcho(tx.Transmitter(SAW), "spec")
    # an instant beyond the Stage 1 time limit is refused by Stage 1 (not replaced by a value)
    with pytest.raises(ValueError):
        e.delay_phase(1e300)
