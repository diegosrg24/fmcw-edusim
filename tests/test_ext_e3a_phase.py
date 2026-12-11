"""E3a -- (d) limiting cases, (e) d(echo phase)/dt = Doppler, (f) Jacobi-Anger lines of the 0.2 Hz case, laboratory case
figures and the unwrapping condition. SYNTHETIC.

Oracles: scipy.special.jv / scipy.fft (Jacobi-Anger), central finite differences with a DERIVED step and tolerance,
the 60-digit root of tests/test_ext_e3a_oracle_lib.py, closed-form Taylor bounds. Every tolerance is derived next to its use.

Finite difference rule used in (e): D(h) = (psi(t + h) - psi(t - h)) / (2 h) has truncation error <= h^2 M3 / 6 (M3 =
sup |psi'''|) and rounding error <= 2 e_psi / (2 h) per evaluation pair = e_psi / h, where e_psi bounds the ABSOLUTE
error of psi. The step h = (3 e_psi / M3)^(1/3) minimises the sum; the test asserts the sum with the actual h.
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest
import scipy.fft
import scipy.special

from fmcwsim import motion_target as mt
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf
from test_ext_e3a_oracle_lib import osc_state

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
C0 = tg.C0


def _cw_echo(case_or_traj, f0, c=C0, gamma=1.0):
    tr = case_or_traj
    return mt.MotionEcho(tx.Transmitter(wf.CWWaveform(f0)), mt.MotionTargetSpec(tr, gamma), c)


# --------------------------------------------------------------------------- (d1) x_r -> 0
def test_d_zero_amplitude_limit_is_the_static_case_and_tiny_amplitude_is_a_bounded_perturbation():
    f0 = 2.4e9
    stat = _cw_echo(mt.StaticTrajectory(1.5), f0)
    t = np.linspace(0.0, 5.0, 11)
    z = _cw_echo(mt.SinusoidalTrajectory(1.5, 0.0, 0.2, 0.3), f0)
    np.testing.assert_array_equal(z.delay(t), stat.delay(t))
    np.testing.assert_array_equal(z.delay_phase(t), stat.delay_phase(t))
    for xr in (1e-12, 1e-9, 1e-6):
        tr = mt.SinusoidalTrajectory(1.5, xr, 0.2, 0.3)
        e = _cw_echo(tr, f0)
        # |delta - R_mean/c| <= x_r / (c - vmax) (sensitivity 1/(c - vmax) of the root to R, |R - R_mean| <= x_r) and the
        # solver budget 32 eps R_scale / (c - vmax); the delay (tau = 2 delta) and psi = 2 pi f0 tau scale by 2 and 4 pi f0
        dtau = np.abs(e.delay(t) - stat.delay(t))
        bound = 2 * (xr + 32 * EPS * (1.5 + xr)) / (C0 - tr.max_speed)
        assert np.all(dtau <= bound)
        dpsi = np.abs(e.delay_phase(t) - stat.delay_phase(t))
        # + rounding of psi itself: 4 eps psi (3.3 CW budget) on each of the two phases
        assert np.all(dpsi <= TWO_PI * f0 * bound + 8 * EPS * float(stat.delay_phase(0.0)))


# --------------------------------------------------------------------------- (d2) small x_r / lambda
@pytest.mark.parametrize("xr", [1e-5, 1e-4, 1e-3, 3e-3, 1.2e-2])
def test_d_first_order_phase_and_second_order_error(xr):
    f0 = 2.4e9
    p = dict(R_mean=1.5, x_r=xr, f_m=0.2, phi=0.7, t_ref=0.3)
    tr = mt.SinusoidalTrajectory(p["R_mean"], xr, p["f_m"], p["phi"], p["t_ref"])
    echo = _cw_echo(tr, f0, gamma=1.0)
    stat = _cw_echo(mt.StaticTrajectory(1.5), f0)
    t = np.linspace(0.0, 10.0, 401)
    lam = C0 / f0
    k = 4 * math.pi / lam
    dpsi = echo.delay_phase(t) - stat.delay_phase(t)             # psi - psi_static
    vmax = tr.max_speed
    tol_delta = 32 * EPS * (1.5 + xr) / (C0 - vmax)
    e_psi = 8 * EPS * float(stat.delay_phase(0.0)) + TWO_PI * f0 * 2 * tol_delta * 2   # 2 phases + 2 tau errors
    # EXACT for CW: psi - psi_static = (4 pi / lambda) d(t_r)  (oracle: displacement at the 60-digit reflection instant)
    d_r = np.array([float(osc_state(1.5, xr, p["f_m"], p["phi"], p["t_ref"], float(ti), C0)["d_r"]) for ti in t])
    d_t = np.array([float(osc_state(1.5, xr, p["f_m"], p["phi"], p["t_ref"], float(ti), C0)["d_t"]) for ti in t])
    v_t = np.array([float(osc_state(1.5, xr, p["f_m"], p["phi"], p["t_ref"], float(ti), C0)["v_t"]) for ti in t])
    delta = float(stat.delay(0.0)) / 2
    assert np.max(np.abs(dpsi - k * d_r)) <= e_psi + k * 24 * EPS * xr
    # the first-order phase uses the displacement at RECEPTION: difference (4 pi/lambda)(d(t_r) - d(t)), bounded by
    # (4 pi/lambda) vmax delta_max (mean value theorem); with Taylor-Lagrange it is (4 pi/lambda)(-v delta + a(xi) delta^2/2)
    dmax = delta + tol_delta + xr / C0 / (1 - vmax / C0)
    first_order_gap = dpsi - k * d_t
    assert np.max(np.abs(first_order_gap)) <= k * vmax * dmax + e_psi + k * 24 * EPS * xr
    resid2 = first_order_gap - k * (-v_t * delta)
    # the Taylor expansion is about the TRUE delta = R(t_r)/c, which differs from the static delta_s = R_mean/c by at most
    # x_r / (c - vmax): the term -v delta_s used above adds k vmax x_r / (c - vmax) (second order in the small quantities)
    assert np.max(np.abs(resid2)) <= (k * tr.max_acceleration * dmax ** 2 / 2 + e_psi + k * 24 * EPS * xr + k * vmax * 2 * tol_delta
                                      + k * vmax * xr / (C0 - vmax))
    # the echo phasor relative to TX: exp(j (argGamma - psi)); first order in beta = 4 pi x_r / lambda:
    # |exp(-j dpsi) - (1 - j dpsi)| <= dpsi^2 / 2 (Taylor remainder of exp(jx)) for every instant
    ph = np.exp(-1j * dpsi)
    lin = 1.0 - 1j * dpsi
    beta = k * xr
    assert np.max(np.abs(ph - lin)) <= beta ** 2 / 2 * (1 + 1e-9) + 1e-15
    # and the error really is second order: it is within a factor 2 of beta^2/2 at the phase extremum
    if beta > 1e-3:
        assert np.max(np.abs(ph - lin)) >= 0.4 * beta ** 2 / 2


# --------------------------------------------------------------------------- (d3) f_m -> 0
@pytest.mark.parametrize("fm", [1e-9, 1e-15, 1e-30])
def test_d_zero_frequency_limit_is_constant_range(fm):
    f0 = 2.4e9
    phi, xr = 0.7, 3e-3
    tr = mt.SinusoidalTrajectory(1.5, xr, fm, phi, 0.0)
    t = np.linspace(-10.0, 10.0, 41)
    R_const = 1.5 + xr * math.sin(phi)
    stat = _cw_echo(mt.StaticTrajectory(R_const), f0)
    e = _cw_echo(tr, f0)
    # |R(t) - R_const| <= x_r omega |t - t_ref| (|sin a - sin b| <= |a - b|), + the rounding of sin(phi) in R_const
    dR = xr * TWO_PI * fm * 10.0 + 4 * EPS * 1.6
    bound = 2 * (dR + 32 * EPS * 1.6) / (C0 - tr.max_speed)
    assert np.all(np.abs(e.delay(t) - stat.delay(t)) <= bound)
    assert np.all(np.abs(e.delay_phase(t) - stat.delay_phase(t)) <= TWO_PI * f0 * bound + 8 * EPS * float(stat.delay_phase(0.0)))
    assert np.max(np.abs(tr.velocity(t))) <= tr.max_speed and tr.max_speed == TWO_PI * fm * xr
    assert np.all(np.abs(e.doppler_shift(t)) <= 2 * f0 * tr.max_speed / (C0 - tr.max_speed) + 1e-300)


# --------------------------------------------------------------------------- (e) d(echo phase)/dt = Doppler
def _fd_check(echo, t, h, M3, e_psi, w_off=None):
    """Central difference of the delay phase against 2 pi * frequency_offset; returns (max error, tolerance)."""
    tp, tm = t + h, t - h
    D = (echo.delay_phase(tp) - echo.delay_phase(tm)) / (tp - tm)
    ref = TWO_PI * echo.frequency_offset(t)
    tol = h * h * M3 / 6 + 2 * e_psi / (2 * h) * 2          # truncation + rounding of 4 phases (two differences)
    return np.max(np.abs(D - ref)), tol, D, ref


def test_e_echo_phase_derivative_equals_doppler_laboratory_cw():
    f0 = 2.4e9
    tr = mt.SinusoidalTrajectory(1.5, 3e-3, 0.2, 0.7, 0.3)
    echo = _cw_echo(tr, f0)
    t = np.linspace(0.1, 9.9, 49)
    w, xr, lam = tr.omega_rad_s, tr.amplitude_m, C0 / f0
    # psi = (4 pi / lambda) R(t_r); psi''' <= K (4 pi / lambda) x_r w^3 with K = 2 (valid for beta_max <= 0.01: the
    # time-warp factors u' = 1 / (1 + beta_r) <= 1.0102 and the O(beta) correction terms stay below a factor 2)
    M3 = 2 * (4 * math.pi / lam) * xr * w ** 3
    tol_delta = 32 * EPS * 1.503 / (C0 - tr.max_speed)
    psi_max = float(echo.delay_phase(0.0)) * (1 + 1e-6)
    e_psi = (4 * EPS * psi_max) + TWO_PI * f0 * 2 * tol_delta
    h = (3 * e_psi / M3) ** (1 / 3)
    err, tol, D, ref = _fd_check(echo, t, h, M3, e_psi)
    assert err <= tol
    assert tol < 0.01 * np.max(np.abs(ref))                        # the check is informative: < 1 % of the peak rate
    # f_D = f_echo - f(t_tx) = -(d psi / dt) / (2 pi) for CW, and sign: receding (v(t_r) > 0) -> negative Doppler
    ev = echo.evaluate(t)
    np.testing.assert_allclose(ev.doppler_hz, -ev.frequency_offset_hz, rtol=0, atol=1e-300)
    np.testing.assert_allclose(ev.doppler_hz, -D / TWO_PI, rtol=0, atol=tol / TWO_PI)
    assert np.all(np.sign(ev.doppler_hz) == -np.sign(ev.kinematics.reflection_velocity_mps))
    np.testing.assert_allclose(ev.echo_frequency_hz - f0, ev.doppler_hz, rtol=0, atol=8 * EPS * f0)
    # first-order relation: |f_D + 2 v_r f / c| = 2 beta_r^2 f / (1 + beta_r)
    b = ev.kinematics.reflection_velocity_mps / C0
    gap = ev.doppler_hz - ev.doppler_first_order_hz                 # = -2 beta f/(1+beta) + 2 beta f = 2 beta^2 f/(1+beta)
    np.testing.assert_allclose(gap, 2 * b * b * f0 / (1 + b), rtol=0, atol=16 * EPS * np.max(np.abs(ev.doppler_hz)))


def test_e_echo_phase_derivative_equals_doppler_scaled_cw_with_non_negligible_beta():
    # scaled scene c = 1000 m/s, v_max = 5 m/s (beta_max = 0.005): the O(beta) factors of the time warp are visible
    c, f0 = 1000.0, 5.0e4
    xr, fm = 1.59, 0.5
    tr = mt.SinusoidalTrajectory(20.0, xr, fm, 0.3, 0.0)
    assert 0.0049 < tr.max_speed / c < 0.0051
    echo = _cw_echo(tr, f0, c)
    t = np.linspace(0.2, 3.8, 37)
    w, lam = tr.omega_rad_s, c / f0
    M3 = 2 * (4 * math.pi / lam) * xr * w ** 3
    tol_delta = 32 * EPS * (20.0 + xr) / (c - tr.max_speed)
    psi_max = float(echo.delay_phase(0.0)) * (1 + 0.2)
    e_psi = 4 * EPS * psi_max + TWO_PI * f0 * 2 * tol_delta
    h = (3 * e_psi / M3) ** (1 / 3)
    err, tol, D, ref = _fd_check(echo, t, h, M3, e_psi)
    assert err <= tol and tol < 1e-3 * np.max(np.abs(ref))
    # a wrong factor (e.g. 2 beta instead of 2 beta / (1 + beta), a relative 0.5 % of the Doppler term) would be seen:
    beta_r = echo.kinematics(t).reflection_velocity_mps / c
    wrong = TWO_PI * f0 * 2 * beta_r - ref
    assert np.max(np.abs(wrong)) > 20 * tol


def test_e_echo_phase_derivative_equals_doppler_for_a_sawtooth_in_a_scaled_scene():
    # delay term (S tau) + Doppler term, scaled scene c = 1000 m/s, sawtooth 1 kHz + 4 kHz in 10 ms (+ 2.25 ms idle)
    c = 1000.0
    w = wf.SawtoothFMCW(1.0e3, 4.0e3, 10e-3, 2.25e-3)
    T = tx.Transmitter(w)
    tr = mt.SinusoidalTrajectory(1.5, 0.1, 2.0, 0.4, 0.0)           # beta_max = 1.26e-3
    echo = mt.MotionEcho(T, mt.MotionTargetSpec(tr), c)
    t = np.arange(40) * w.T_rep + 6e-3                              # inside the ramp, tau (3 ms) < x < Tc - h
    om, S = tr.omega_rad_s, w.slope
    K = 2.0
    tau_k = lambda k: 2 * K * 0.1 * om ** k / c                      # bound of |tau^(k)| (derived as for psi)
    tau1 = 2 * (tr.max_speed / c) / (1 - tr.max_speed / c)
    tau_max = 2 * (1.5 + 0.1) / (c - tr.max_speed)
    M3 = TWO_PI * (w.f_max * tau_k(3) + S * (3 * tau_k(2) + w.T_rep * tau_k(3) + 3 * tau1 * tau_k(2) + tau_max * tau_k(3)))
    tol_delta = 32 * EPS * 1.6 / (c - tr.max_speed)
    # Stage 3.3 budget of the repetition-local phase plus the delay error through d psi / d tau = 2 pi (f + S x) <= 2 pi f_max
    e_psi = 16 * EPS * TWO_PI * w.f_max * (w.T_rep + tau_max) + TWO_PI * w.f_max * 2 * tol_delta
    h = max((3 * e_psi / M3) ** (1 / 3), 1e-7)
    assert h < 1e-3 - 0.2e-3
    err, tol, D, ref = _fd_check(echo, t, h, M3, e_psi)
    assert err <= tol
    assert tol < 0.05 * np.max(np.abs(ref))                          # informative: below 5 % of the total rate
    # the Doppler part alone: f_offset - (f(t) - f(t_tx)) = (d tau/dt) f(t_tx) with an independent f(x) = f0 + S x
    ev = echo.evaluate(t)
    x = t - t // w.T_rep * w.T_rep
    f_tx = 1.0e3 + S * (x - ev.kinematics.delay_s)
    np.testing.assert_allclose(ev.tx_frequency_at_transmit_hz, f_tx, rtol=0, atol=8 * EPS * 5e3 * 4)
    np.testing.assert_allclose(ev.frequency_offset_hz,
                               S * ev.kinematics.delay_s + ev.kinematics.delay_rate * f_tx, rtol=0,
                               atol=16 * EPS * 5e3 + 4 * EPS * S * 0.01)
    # echo frequency = kappa f(t_tx): the cross-check of the three frequency outputs
    np.testing.assert_allclose(ev.echo_frequency_hz, ev.kinematics.kappa * ev.tx_frequency_at_transmit_hz, rtol=4 * EPS, atol=0)
    np.testing.assert_allclose(ev.tx_frequency_hz - ev.echo_frequency_hz, ev.frequency_offset_hz, rtol=0, atol=16 * EPS * 5e3)


# --------------------------------------------------------------------------- (f) Jacobi-Anger lines
@pytest.mark.parametrize("amp", [3.0e-3, 1.2e-2])
def test_f_jacobi_anger_lines_of_the_0p2_hz_phase_history(amp):
    phi_m, t_ref = 0.7, 0.3
    gamma = 0.8 * complex(math.cos(0.9), math.sin(0.9))
    case = mt.laboratory_oscillation_case(amplitude_m=amp, phase_rad=phi_m, t_ref_s=t_ref, reflection=gamma)
    echo = case.echo()
    fs, N = 16.0, 800                                              # T_obs = 50 s = exactly 10 periods of 5 s
    t = np.arange(N) / fs
    assert abs(case.frequency_hz * N / fs - 10.0) < 1e-12
    rel = echo.relative_echo_phase(t)                              # arg Gamma - psi(t)
    X = scipy.fft.fft(np.exp(1j * rel)) / N
    beta = 4 * math.pi * amp / case.wavelength_m
    assert abs(beta - case.phase_excursion_rad) < 1e-15
    f0, c = case.carrier_hz, case.c
    psi_s = TWO_PI * float(F(f0) * F(2 * case.range_mean_m / c))    # static delay phase (exact rational product)
    w = TWO_PI * case.frequency_hz
    delta_s = case.range_mean_m / c
    # exp(-j beta sin(theta)) = sum_n J_n(beta) exp(-j n theta), theta = w (t - t_ref) + phi_m - w delta_s:
    # line at -n f_m (bin -10 n mod N) with coefficient exp(j (argGamma - psi_s)) J_n(beta) exp(-j n (phi_m - w t_ref - w delta_s))
    lead = np.exp(1j * (math.atan2(gamma.imag, gamma.real) - psi_s))
    beta_v = case.peak_velocity_mps / c
    # tolerance: |exp(jx) - exp(jy)| <= |x - y|; the exact phase differs from the ideal sinusoid by at most
    # (4 pi f0 / c) x_r omega x_r / c = beta beta_v (derivation in the module docstring / this file's header);
    # + arithmetic of psi: 4 eps psi (3.3 CW) + 4 pi f0 * solver budget; + FFT rounding 16 eps log2(N)
    tol_delta = 32 * EPS * (case.range_mean_m + amp) / (c - case.peak_velocity_mps)
    tol = beta * beta_v / (1 - beta_v) + 8 * EPS * psi_s + 4 * math.pi * f0 * tol_delta + 16 * EPS * math.log2(N)
    assert tol < 1e-9
    harmonic = np.zeros(N, dtype=bool)
    for n in range(-40, 40):
        k = (-10 * n) % N
        expect = lead * scipy.special.jv(n, beta) * np.exp(-1j * n * (phi_m - w * t_ref - w * delta_s))
        assert abs(X[k] - expect) <= tol, (n, abs(X[k] - expect), tol)
        harmonic[k] = True
    assert not harmonic.all()
    assert np.max(np.abs(X[~harmonic])) <= tol                      # no energy between the harmonics (whole periods)
    assert abs(np.sum(np.abs(X) ** 2) - 1.0) <= 1e-12   # |z| = 1: Parseval
    # the lines are informative: the strongest sideband is far above the tolerance
    assert abs(scipy.special.jv(1, beta)) > 1e4 * tol


def test_f_phase_history_without_the_mean_is_a_pure_sinusoid_of_amplitude_beta_to_second_order_in_beta_v():
    case = mt.laboratory_oscillation_case(amplitude_m=3e-3)
    echo = case.echo()
    t = np.arange(800) / 16.0
    psi = echo.delay_phase(t)
    beta = case.phase_excursion_rad
    fund = 2 * np.sum((psi - psi.mean()) * np.exp(-1j * TWO_PI * 0.2 * t)) / t.size
    beta_v = case.peak_velocity_mps / C0
    assert abs(abs(fund) - beta) <= beta * beta_v + 8 * EPS * float(psi.max()) + 4 * math.pi * 2.4e9 * 1e-22 * 32
    # the exact series: psi - mean is a sinusoid plus harmonics of relative size beta_v only (no harmonics from the sine
    # itself): its second harmonic is bounded by beta beta_v
    h2 = 2 * np.sum((psi - psi.mean()) * np.exp(-1j * TWO_PI * 0.4 * t)) / t.size
    assert abs(h2) <= beta * beta_v + 1e-11


# --------------------------------------------------------------------------- laboratory case
def test_laboratory_case_figures_and_refusals():
    laboratory = mt.laboratory_oscillation_case()
    lam = C0 / 2.4e9
    assert laboratory.frequency_hz == 0.2 and laboratory.period_s == 5.0
    assert abs(laboratory.wavelength_m - lam) < 1e-18
    assert laboratory.peak_velocity_mps == TWO_PI * 0.2 * 3e-3
    assert abs(laboratory.peak_acceleration_mps2 - (TWO_PI * 0.2) ** 2 * 3e-3) < 1e-18
    assert abs(laboratory.peak_doppler_hz - 2 * laboratory.peak_velocity_mps / lam) < 1e-15
    assert abs(laboratory.phase_excursion_rad - 4 * math.pi * 3e-3 / lam) < 1e-15
    assert abs(laboratory.max_slow_time_period_s - lam / (4 * laboratory.peak_velocity_mps)) < 1e-12
    assert 0.12 < lam < 0.13 and 0.30 < laboratory.phase_excursion_rad < 0.31 and 0.060 < laboratory.peak_doppler_hz < 0.0605
    assert laboratory.label == "SYNTHETIC" and "EXAMPLE" in laboratory.validity_note and "T_obs" in laboratory.validity_note
    d = laboratory.derived()
    assert set(d) == set(laboratory.units) == set(laboratory.kinds)
    assert laboratory.frequency_resolution_hz(50.0) == 0.02
    assert isinstance(laboratory.cw_waveform(), wf.CWWaveform) and laboratory.cw_waveform().f0 == 2.4e9
    with pytest.raises(mt.MotionRefusal) as e:
        laboratory.frequency_resolution_hz(0.0)
    assert e.value.parameter == "t_obs_s"
    for kw, par in [(dict(amplitude_m=2.0), "range_mean_m"), (dict(carrier_hz=-1.0), "carrier_hz"),
                    (dict(frequency_hz=0.0), "frequency_hz"), (dict(phase_rad=float("nan")), "phase_rad"),
                    (dict(c=-3.0), "c"), (dict(reflection=2.0), "reflection")]:
        with pytest.raises(mt.MotionRefusal) as e:
            mt.laboratory_oscillation_case(**kw)
        assert e.value.parameter == par, kw
    with pytest.raises(mt.MotionRefusal) as e:                          # speed above c in a scaled propagation speed
        mt.laboratory_oscillation_case(c=0.001)
    assert e.value.parameter in ("velocity", "carrier_hz", "c")
    # phi_m is configurable: the displacement at t_ref is x_r sin(phi_m)
    for phi in (0.0, 1.0, -2.5):
        cs = mt.laboratory_oscillation_case(phase_rad=phi, t_ref_s=0.0)
        assert abs(float(cs.trajectory.displacement(0.0)) - 3e-3 * math.sin(phi)) <= 4 * EPS * 3e-3


def test_laboratory_peak_doppler_and_excursion_are_attained_by_the_produced_signals():
    case = mt.laboratory_oscillation_case()
    echo = case.echo()
    t = np.linspace(0.0, 5.0, 20001)
    ev = echo.evaluate(t)
    # peak |f_D|: 2 v_peak / lambda up to the relative 2 beta_v of the exact factor and the grid (cos(dtheta) ~ 1 - 5e-8)
    assert abs(np.max(np.abs(ev.doppler_hz)) / case.peak_doppler_hz - 1.0) <= 1e-6
    rel = ev.relative_echo_phase_rad
    half_range = 0.5 * (rel.max() - rel.min())
    assert abs(half_range / case.phase_excursion_rad - 1.0) <= 1e-6
    assert np.all(np.sign(ev.doppler_hz[np.abs(ev.kinematics.reflection_velocity_mps) > 1e-6])
                  == -np.sign(ev.kinematics.reflection_velocity_mps[np.abs(ev.kinematics.reflection_velocity_mps) > 1e-6]))


def test_unwrapping_condition_lambda_over_4_vmax():
    # |v|max T_s < lambda/4  <=>  phase increment 4 pi |v| T_s / lambda < pi. Needs an excursion above pi to matter:
    # x_r = 0.25 m (about 2 lambda): beta = 25 rad. np.unwrap is a TEST tool here, not an estimator of the module.
    case = mt.laboratory_oscillation_case(amplitude_m=0.25, range_mean_m=1.5)
    echo = case.echo()
    Tmax = case.max_slow_time_period_s
    assert abs(Tmax - case.wavelength_m / (4 * case.peak_velocity_mps)) < 1e-15

    def unwrap_error(Ts):
        t = np.arange(0, int(10.0 / Ts)) * Ts
        truth = echo.relative_echo_phase(t)
        wrapped = np.angle(np.exp(1j * truth))
        diff = np.unwrap(wrapped) - truth
        return np.max(np.abs(diff - diff[0]))

    assert unwrap_error(0.9 * Tmax) < 1e-6                              # below the limit: exact recovery
    assert unwrap_error(3.0 * Tmax) > 1.0                               # above it: unwrapping fails (this grid)
