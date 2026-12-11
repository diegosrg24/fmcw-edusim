"""A1b - the equations, derivations and announced numbers of scopes 4-6 (fmcwsim/lab_text_b.py) evaluated numerically against fmcwsim.

Every Equation label and every Derivation title of the three scopes has a registered check below (a completeness test fails when a new equation has none). The oracles are INDEPENDENT of the code under test:
closed forms, mpmath roots of the retarded-time equation (40 digits), scipy.special Bessel functions, direct numpy arithmetic, or fmcwsim objects built with the identical configuration. Every tolerance is
DERIVED (the comment says from what) or labelled EMPIRICAL. SYNTHETIC."""
import cmath
import math
import re

import mpmath
import numpy as np
import pytest
from scipy import special as sp
from scipy.optimize import brentq

from test_lab_ui_common import L, U  # noqa: F401  (puts the repository on sys.path)
from fmcwsim import antenna as an
from fmcwsim import antenna_pattern as ap
from fmcwsim import ext_mixer as em
from fmcwsim import iq as iqm
from fmcwsim import lab_text_b as T
from fmcwsim import mixer as mx
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import radar_equation as rq
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import rx_noise as rn
from fmcwsim import rx_noise_time as rnt
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf
from test_lab_text_b_common import all_text as _all_text

EPS = float(np.finfo(float).eps)
C0 = 299792458.0
KB = 1.380649e-23
TWO_PI = 2.0 * math.pi
mpmath.mp.dps = 40
EQ, DER, EXP = {}, {}, {}


def eq(label):
    def deco(fn):
        assert label not in EQ
        EQ[label] = fn
        return fn
    return deco


def der(title):
    def deco(fn):
        assert title not in DER
        DER[title] = fn
        return fn
    return deco


def exp(exp_id):
    def deco(fn):
        assert exp_id not in EXP
        EXP[exp_id] = fn
        return fn
    return deco


# ---------------------------------------------------------------------------------------------------- shared fixtures
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
LAB_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0), rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
XFMR_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0), rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                           rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))


def lab_noise(bw=1000.0, nf_db=3.0, ta=290.0, fc=2.4e9, chain_names=("LNA", "cable", "phase stage")):
    items = [rn.StageNoise.active_nf("LNA", nf_db), rn.StageNoise.passive("cable", 290.0)]
    if "1:4 transformer" in chain_names:
        items.append(rn.StageNoise.passive("1:4 transformer", 290.0))
    items.append(rn.StageNoise.passive("phase stage", 290.0))
    return rn.NoiseConfig(bw, ta, tuple(items), passband_center_hz=fc)


def lab_chain_with(lna_db=20.0, cable_db=-3.0):
    return rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", lna_db), rc.RxStage.from_db("cable", cable_db), rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))


def rx_ant(f_ref=2.4e9, gain=10.0, **kw):
    return rx.ReceiveAntennaConfig(gain, f_ref, aperture_size_m=0.22, **kw)


def scene_cw(specs, f0=2.4e9, c=C0, a_in=0.3):
    return ms.MotionSceneConfig(wf.CWWaveform(f0), TXC, ANT, a_in, tuple(specs), c=c)


def mp_delta(R, t, c):
    """One-way return time delta of the retarded-time equation c delta = R(t - delta), 40-digit root (R: callable of mpf)."""
    t = mpmath.mpf(float(t))
    c = mpmath.mpf(float(c))
    return mpmath.findroot(lambda d: c * d - R(t - d), R(t) / c)


def R_sin(Rm, xr, fm, ph, tref=0.0):
    Rm, xr, fm, ph, tref = (mpmath.mpf(float(v)) for v in (Rm, xr, fm, ph, tref))
    return lambda s: Rm + xr * mpmath.sin(2 * mpmath.pi * fm * (s - tref) + ph)


def v_sin(Rm, xr, fm, ph, tref=0.0):
    Rm, xr, fm, ph, tref = (mpmath.mpf(float(v)) for v in (Rm, xr, fm, ph, tref))
    return lambda s: 2 * mpmath.pi * fm * xr * mpmath.cos(2 * mpmath.pi * fm * (s - tref) + ph)


# scaled educational oscillation with a LARGE v/c (c = 1000 m/s): beta_max = 0.25, so every retarded-time effect is far above rounding
SC = dict(Rm=500.0, xr=20.0, fm=2.0, ph=0.9, c=1000.0)
SC_T = np.array([0.3, 1.1, 2.7, 4.9])


def sc_traj():
    return mt.SinusoidalTrajectory(SC["Rm"], SC["xr"], SC["fm"], SC["ph"])


def sc_vmax():
    return TWO_PI * SC["fm"] * SC["xr"]


def sc_budget_delta():
    """DERIVED budget of the one-way delay (motion_target docstring): 32 eps range_scale / (c - vmax) [s]."""
    return 32.0 * EPS * (SC["Rm"] + SC["xr"]) / (SC["c"] - sc_vmax())


def sc_roots():
    R = R_sin(SC["Rm"], SC["xr"], SC["fm"], SC["ph"])
    return [mp_delta(R, t, SC["c"]) for t in SC_T]


# ====================================================================================================== SCOPE 4 equations
@eq("Trajectories (v > 0 means RECEDING)")
def _():
    t = np.linspace(-3.0, 9.0, 41)
    Rm, xr, fm, ph, tref = 1.5, 3e-3, 0.2, 0.8, 0.3
    traj = mt.SinusoidalTrajectory(Rm, xr, fm, ph, tref)
    arg = 2 * math.pi * fm * (t - tref) + ph
    # the engine reduces the mechanical phase exactly; the direct numpy sin rounds eps |arg| in the argument: |error| <= x_r (eps |arg| + eps) + eps R_m
    tol = xr * EPS * (np.abs(arg) + 4.0) * 2.0 + 4 * EPS * Rm
    assert np.max(np.abs(traj.range(t) - (Rm + xr * np.sin(arg)))) <= np.max(tol)
    cv = mt.ConstantVelocityTrajectory(10.0, 0.5, tref)
    assert np.max(np.abs(cv.range(t) - (10.0 + 0.5 * (t - tref)))) <= 8 * EPS * 20.0
    assert np.all(np.diff(cv.range(t)) > 0.0)                                         # v > 0 is RECEDING: the range grows
    assert np.all(mt.StaticTrajectory(7.0, tref).range(t) == 7.0)
    assert np.all(np.diff(mt.ConstantVelocityTrajectory(10.0, -0.5).range(t)) < 0.0)   # v < 0 approaches


@eq("Velocity and acceleration of the oscillation")
def _():
    Rm, xr, fm, ph = 1.5, 3e-3, 0.2, 0.8
    traj = mt.SinusoidalTrajectory(Rm, xr, fm, ph)
    t = np.linspace(0.0, 10.0, 33)
    arg = TWO_PI * fm * t + ph
    w = TWO_PI * fm
    assert np.max(np.abs(traj.velocity(t) - w * xr * np.cos(arg))) <= 8 * EPS * w * xr * (np.max(np.abs(arg)) + 4)
    assert np.max(np.abs(traj.acceleration(t) + w * w * xr * np.sin(arg))) <= 8 * EPS * w * w * xr * (np.max(np.abs(arg)) + 4)
    # the velocity is the derivative of the range: central difference, error <= h^2 max|R'''| / 6 + rounding eps R / h (DERIVED)
    h = 1.0e-3
    fd = (traj.range(t + h) - traj.range(t - h)) / (2 * h)
    bound = h * h * w ** 3 * xr / 6.0 + 4 * EPS * (Rm + xr) / h
    assert np.max(np.abs(fd - traj.velocity(t))) <= bound
    assert traj.max_speed == pytest.approx(w * xr, rel=4 * EPS) and traj.max_acceleration == pytest.approx(w * w * xr, rel=4 * EPS)


@eq("Retarded time (exact)")
def _():
    sol = mt.solve_retarded_time(sc_traj(), SC_T, SC["c"])
    for t, d_mp, d, tau, tr in zip(SC_T, sc_roots(), sol.delay_one_way_s, sol.delay_s, sol.reflection_time_s):
        assert abs(float(d_mp) - d) <= sc_budget_delta()                               # the documented DERIVED budget
        assert abs(tau - 2.0 * d) <= 4 * EPS * tau                                     # tau = 2 (t - t_r)
        assert abs(float(t - d_mp) - tr) <= 4 * EPS * abs(t)                           # t_r = t - delta (rounded to the spacing of t)
    # the defining relation c (t - t_r) = R(t_r) holds for the mp root to the precision of the root finder
    R = R_sin(SC["Rm"], SC["xr"], SC["fm"], SC["ph"])
    for t, d in zip(SC_T, sc_roots()):
        assert abs(SC["c"] * d - R(mpmath.mpf(float(t)) - d)) < mpmath.mpf(10) ** -30


@eq("Delay of a constant-velocity target")
def _():
    R0, v = 1000.0, 300.0
    traj = mt.ConstantVelocityTrajectory(R0, v)
    t = np.array([0.0, 0.5, 1.0, 7.5])
    sol = mt.solve_retarded_time(traj, t, C0)
    Rcv = lambda s: mpmath.mpf(R0) + mpmath.mpf(v) * s
    for ti, tau in zip(t, sol.delay_s):
        d_mp = mp_delta(Rcv, ti, C0)
        assert abs(float(2 * d_mp) - 2.0 * (R0 + v * ti) / (C0 + v)) <= 4 * EPS * tau            # the closed form is the root of the equation
        assert abs(tau - float(2 * d_mp)) <= 8 * EPS * tau                                       # and the engine returns it (a few operations)


@eq("Echo-frequency factor")
def _():
    R = R_sin(SC["Rm"], SC["xr"], SC["fm"], SC["ph"])
    v = v_sin(SC["Rm"], SC["xr"], SC["fm"], SC["ph"])
    c = SC["c"]
    echo = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(1000.0)), mt.MotionTargetSpec(sc_traj(), 1.0, 1.0), c)
    kap = echo.evaluate(SC_T).kinematics.kappa
    # DERIVED tolerance: kappa = (1 - b)/(1 + b), dkappa = 2 db / (1 + b)^2, db = dv_r / c with dv_r <= a_max dt_r + 4 eps v_max and dt_r the delay budget; x4 safety
    a_max = (TWO_PI * SC["fm"]) ** 2 * SC["xr"]
    tol = 4.0 * 2.0 / (1.0 - sc_vmax() / c) ** 0 * (a_max * sc_budget_delta() + 4 * EPS * sc_vmax()) / c
    for t, d, k in zip(SC_T, sc_roots(), kap):
        b = v(mpmath.mpf(float(t)) - d) / c
        assert abs(float((1 - b) / (1 + b)) - k) <= tol
    cv = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(2.4e9)), mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(1000.0, 300.0), 1.0, 1.0), C0)
    k2 = cv.evaluate(np.array([0.1, 0.9])).kinematics.kappa
    assert np.max(np.abs(k2 - (C0 - 300.0) / (C0 + 300.0))) <= 8 * EPS                           # closed form for a constant velocity


@eq("Instantaneous Doppler shift")
def _():
    R = R_sin(SC["Rm"], SC["xr"], SC["fm"], SC["ph"])
    v = v_sin(SC["Rm"], SC["xr"], SC["fm"], SC["ph"])
    c, f0 = SC["c"], 1000.0
    echo = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(f0)), mt.MotionTargetSpec(sc_traj(), 1.0, 1.0), c)
    ev = echo.evaluate(SC_T)
    a_max = (TWO_PI * SC["fm"]) ** 2 * SC["xr"]
    tol = f0 * 8.0 * (a_max * sc_budget_delta() + 4 * EPS * sc_vmax()) / c + 8 * EPS * f0
    for t, d, fd in zip(SC_T, sc_roots(), ev.doppler_hz):
        b = v(mpmath.mpf(float(t)) - d) / c
        assert abs(float(-2 * b / (1 + b) * f0) - fd) <= tol
        # the first-order value -2 v f / c differs by 2 b^2 f / (1 + b) EXACTLY (algebraic identity)
        first = float(-2 * b * f0)
        assert abs((fd - first) - float(2 * b * b * f0 / (1 + b))) <= tol
    # the sign: a RECEDING target (v > 0) has a NEGATIVE Doppler shift
    rec = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(2.4e9)), mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(100.0, 5.0), 1.0, 1.0), C0)
    app = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(2.4e9)), mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(100.0, -5.0), 1.0, 1.0), C0)
    assert rec.doppler_shift(np.array([0.1]))[0] < 0.0 < app.doppler_shift(np.array([0.1]))[0]
    assert rec.doppler_shift(np.array([0.1]))[0] == pytest.approx(-2.0 * 5.0 * 2.4e9 / (C0 + 5.0), rel=8 * EPS)


@eq("Echo phase of a CW signal")
def _():
    Rm, xr, fm, ph = 1.5, 3e-3, 0.2, 0.8
    gam = 0.7 * cmath.exp(0.9j)
    f0 = 2.4e9
    echo = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(f0)), mt.MotionTargetSpec(mt.SinusoidalTrajectory(Rm, xr, fm, ph), gam, 1.0), C0)
    t = np.linspace(0.3, 12.0, 7)
    rel = echo.relative_echo_phase(t)
    R = R_sin(Rm, xr, fm, ph)
    # DERIVED tolerance: 2 pi f0 x (tau budget 64 eps range_scale / (c - vmax)) + rounding of the evaluation of 2 pi f0 tau (16 eps x its size)
    vmax = TWO_PI * fm * xr
    tol = TWO_PI * f0 * 64 * EPS * (Rm + xr) / (C0 - vmax) + 16 * EPS * (TWO_PI * f0 * 2 * (Rm + xr) / C0 + 1.0)
    for ti, r in zip(t, rel):
        d = mp_delta(R, ti, C0)
        want = cmath.phase(gam) - 4 * mpmath.pi * R(mpmath.mpf(float(ti)) - d) * mpmath.mpf(f0) / mpmath.mpf(C0)
        diff = float(mpmath.nint((r - want) / (2 * mpmath.pi)))
        assert abs(float(r - want) - TWO_PI * diff) <= tol


@eq("Peak figures of the oscillation")
def _():
    case = mt.laboratory_oscillation_case()                                            # f_m = 0.2 Hz, x_r = 3 mm, R_m = 1.5 m, 2.4 GHz
    lam = C0 / 2.4e9
    assert case.peak_velocity_mps == pytest.approx(TWO_PI * 0.2 * 3e-3, rel=4 * EPS)
    assert case.phase_excursion_rad == pytest.approx(4 * math.pi * 3e-3 / lam, rel=4 * EPS)
    assert case.peak_doppler_hz == pytest.approx(2 * case.peak_velocity_mps / lam, rel=4 * EPS)
    assert case.peak_doppler_hz == pytest.approx(case.phase_excursion_rad * 0.2, rel=8 * EPS)      # f_D,pk = beta f_m: two different quantities
    # the exact Doppler at the instant of peak speed: -2 b / (1 + b) f0 with b = v_pk / c (t_r = the peak instant, delay R_m / c)
    echo = case.echo()
    t_star = (TWO_PI - case.phase_rad) / (TWO_PI * 0.2)                                    # theta = 2 pi: cos = 1, sin = 0, so R(t_r) = R_m
    t_rx = t_star + 1.5 / C0
    b = case.peak_velocity_mps / C0
    assert echo.doppler_shift(np.array([t_rx]))[0] == pytest.approx(-2 * b / (1 + b) * 2.4e9, rel=16 * EPS)
    assert abs(echo.doppler_shift(np.array([t_rx]))[0]) == pytest.approx(case.peak_doppler_hz, rel=2 * b)   # the first-order peak, within 2 b (DERIVED: relative size of the correction)


@eq("Delay excursion of the oscillation")
def _():
    Rm, xr, fm, ph = 1.5, 3e-3, 0.2, 0.8
    traj = mt.SinusoidalTrajectory(Rm, xr, fm, ph)
    t_pk = (TWO_PI * 1 + math.pi / 2 - ph) / (TWO_PI * fm)                            # theta = pi/2 + 2 pi: R = R_m + x_r
    t = np.array([t_pk + (Rm + xr) / C0])                                               # reception instant of the wave reflected at t_pk
    tau_max = mt.solve_retarded_time(traj, t, C0).delay_s[0]
    assert tau_max - 2 * Rm / C0 == pytest.approx(2 * xr / C0, rel=1e-6)               # tolerance: the engine budget 64 eps R / c is ~1e-14 of 2 x_r / c; 1e-6 is generous
    assert 2 * xr / C0 == pytest.approx(2.0e-11, rel=1e-3)                              # 20 ps for 3 mm
    # no instant exceeds it: sweep one period (the grid cannot exceed the analytic maximum by more than the engine budget)
    tt = 3.0 + np.linspace(0.0, 5.0, 2001)
    tau = mt.solve_retarded_time(traj, tt, C0).delay_s
    assert np.max(tau) - 2 * Rm / C0 <= 2 * xr / C0 * (1 + 1e-9) and np.min(tau) - 2 * Rm / C0 >= -2 * xr / C0 * (1 + 1e-9)


@eq("Lines of a phase-modulated echo")
def _():
    Rm, xr, fm, ph = 1.5, 3e-3, 0.2, 0.8
    f0 = 2.4e9
    echo = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(f0)), mt.MotionTargetSpec(mt.SinusoidalTrajectory(Rm, xr, fm, ph), 1.0, 1.0), C0)
    beta = 4 * math.pi * xr / (C0 / f0)
    n_per, n_periods = 64, 4
    t = np.arange(n_per * n_periods) * (1.0 / fm) / n_per + 1.0
    z = np.exp(1j * echo.relative_echo_phase(t))
    spec = np.fft.fft(z) / z.size
    # DERIVED tolerance: the retarded time shifts the sinusoid by 2 pi f_m delta <= 6.5e-9 rad (a pure phase of the harmonics: no change of the magnitudes) and modulates delta by +-x_r / c
    # (2 pi f_m x 1e-11 s ~ 1e-11 rad); aliasing J_k(beta) with k >= 64 - 2 is < 1e-60. 2e-10 covers both with a factor 10
    for k in range(0, 4):
        want = abs(sp.jv(k, beta))
        got = abs(spec[k * n_periods])
        assert abs(got - want) <= 2e-10, (k, got, want)
        if k:
            assert abs(abs(spec[-k * n_periods]) - want) <= 2e-10
    assert 20 * math.log10(abs(sp.jv(1, beta) / sp.jv(0, beta))) == pytest.approx(-16.33, abs=0.01)    # the number of the text: first sidebands 16.3 dB below the carrier
    assert beta == pytest.approx(0.302, abs=5e-4)


@eq("Echo amplitude at the radar")
def _():
    Rm, xr, fm, ph = 1.5, 3e-3, 0.2, 0.8
    gam = 0.7 * cmath.exp(0.9j)
    sigma_ref = 2.0
    scene = scene_cw([mt.MotionTargetSpec(mt.SinusoidalTrajectory(Rm, xr, fm, ph), gam, sigma_ref)])
    t = np.linspace(0.3, 12.0, 7)
    res = ms.simulate(scene, t)
    eirp = scene.build_chain().budget().eirp
    R = R_sin(Rm, xr, fm, ph)
    sigma = abs(gam) ** 2 * sigma_ref
    for ti, a in zip(t, res.stage3.amplitudes[0]):
        d = mp_delta(R, ti, C0)
        Rr = float(R(mpmath.mpf(float(ti)) - d))
        want = math.sqrt(2.0 * sigma * eirp / ((4 * math.pi) ** 2 * Rr ** 4))
        # DERIVED: ~8 floating operations (<= 8 eps) + the range error 2 dR / R with dR <= c (delay budget) ~ 32 eps R_scale: rtol 80 eps
        assert a == pytest.approx(want, rel=80 * EPS)
    # doubling the range divides the amplitude by 4 and the power by 16 (-12.04 dB both): two static targets
    s1 = ms.simulate(scene_cw([mt.MotionTargetSpec(mt.StaticTrajectory(3.0), 1.0, 1.0)]), np.array([0.01]))
    s2 = ms.simulate(scene_cw([mt.MotionTargetSpec(mt.StaticTrajectory(6.0), 1.0, 1.0)]), np.array([0.01]))
    ratio = s2.stage3.amplitudes[0, 0] / s1.stage3.amplitudes[0, 0]
    assert ratio == pytest.approx(0.25, rel=16 * EPS) and 20 * math.log10(ratio) == pytest.approx(-12.04, abs=0.005)
    assert 10 * math.log10(s2.stage3.power_densities[0, 0] / s1.stage3.power_densities[0, 0]) == pytest.approx(-12.04, abs=0.005)


@eq("Direction and effective reflection")
def _():
    az, el, R = math.radians(20.0), math.radians(10.0), 1.5
    u = ap.direction_from_angles(az, el)
    assert np.linalg.norm(u) == pytest.approx(1.0, abs=4 * EPS)
    assert np.allclose(u, [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], atol=4 * EPS)
    geo = ap.target_direction(R * u)
    assert geo.range_m == pytest.approx(R, rel=4 * EPS)                                  # |R u| = R whatever the angles
    assert np.allclose(geo.direction, u, atol=8 * EPS)
    lam = C0 / 2.4e9
    pat = ap.RectangularAperturePattern(0.22, 0.22, lam)
    gam = 0.7 * cmath.exp(0.9j)
    for plf in (1.0, 0.5):
        e = ap.effective_target_reflection(gam, pat, pat, u, plf)
        f = float(pat.power_pattern(u))
        assert abs(e.gamma_eff) == pytest.approx(abs(gam) * math.sqrt(f * f * plf), rel=16 * EPS)
        assert cmath.phase(e.gamma_eff) == pytest.approx(cmath.phase(gam), abs=8 * EPS)           # the phase of Gamma is kept
    assert 0.0 < float(pat.power_pattern(u)) < 1.0 and float(pat.power_pattern(np.array([1.0, 0.0, 0.0]))) == pytest.approx(1.0, abs=1e-12)


@eq("Coherent sum of echoes")
def _():
    specs = [mt.MotionTargetSpec(mt.StaticTrajectory(4.0), 0.8, 1.0), mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(4.4, 0.6), 0.5 * cmath.exp(1j), 2.0),
             mt.MotionTargetSpec(mt.SinusoidalTrajectory(5.0, 0.01, 0.5, 0.3), 0.6 * cmath.exp(-0.4j), 1.0)]
    res = ms.simulate(scene_cw(specs), np.linspace(0.01, 0.2, 9)).stage3
    a, Lg = res.amplitudes, res.phase_lags_rad
    z = np.sum(a * np.exp(-1j * Lg), axis=0)
    mag = np.sum(a * a, axis=0)
    tol = 16 * EPS * mag
    assert np.max(np.abs(z - res.phasor) - tol) <= 0.0
    assert np.max(np.abs(0.5 * np.abs(z) ** 2 - res.coherent_power_density) - tol) <= 0.0
    assert np.max(np.abs(0.5 * np.sum(a * a, axis=0) - res.incoherent_power_density) - tol) <= 0.0
    cross = sum(a[i] * a[j] * np.cos(Lg[i] - Lg[j]) for i in range(3) for j in range(i + 1, 3))
    assert np.max(np.abs(cross - res.interference_term) - 2 * tol) <= 0.0
    assert np.max(np.abs(res.coherent_power_density - res.incoherent_power_density - res.interference_term) - 4 * tol) <= 0.0


# ====================================================================================================== SCOPE 4 derivations
@der("Retarded time, echo-frequency factor and Doppler shift")
def _():
    R = R_sin(SC["Rm"], SC["xr"], SC["fm"], SC["ph"])
    v = v_sin(SC["Rm"], SC["xr"], SC["fm"], SC["ph"])
    c = SC["c"]
    h = mpmath.mpf(10) ** -6
    for t in SC_T:
        t = mpmath.mpf(float(t))
        tr = lambda s: s - mp_delta(R, s, c)
        ttx = lambda s: tr(s) - R(tr(s)) / c
        b = v(tr(t)) / c
        dtr = (tr(t + h) - tr(t - h)) / (2 * h)
        dtx = (ttx(t + h) - ttx(t - h)) / (2 * h)
        # central difference: the error is h^2 f'''/6 ~ 1e-12 x (2 pi f_m)^2 ~ 1e-10; tolerance 1e-8 (DERIVED order of magnitude, checked against the value)
        assert abs(dtr - 1 / (1 + b)) < 1e-8                                              # Step 1: d t_r / d t = 1 / (1 + beta_r)
        assert abs(dtx - (1 - b) / (1 + b)) < 1e-8                                        # Step 2: kappa = (1 - beta_r) / (1 + beta_r)
    # uniqueness: s -> t - R(s) / c is a contraction with constant beta_max < 1: the plain iteration converges at least as fast as beta_max
    t, Rn = 1.1, (lambda s: SC["Rm"] + SC["xr"] * math.sin(TWO_PI * SC["fm"] * s + SC["ph"]))
    root = float(mpmath.mpf(t) - sc_roots()[1])
    s, errs = t, []
    for _ in range(12):
        s = t - Rn(s) / SC["c"]
        errs.append(abs(s - root))
    ratios = [errs[i + 1] / errs[i] for i in range(4)]
    assert max(ratios) <= sc_vmax() / SC["c"] * (1 + 1e-6)


@der("Delay of a constant-velocity target")
def _():
    R0, v = 1000.0, 300.0
    beta = v / C0
    t = np.array([0.5, 2.0])
    sol = mt.solve_retarded_time(mt.ConstantVelocityTrajectory(R0, v), t, C0)
    tau_qs = sol.delay_quasi_static_s
    # tau - tau_qs = -tau_qs b / (1 + b): algebra of closed forms; tolerance: the difference of two numbers equal to 1e-7 relative loses 7 digits -> 64 eps tau_qs
    assert np.max(np.abs(sol.delay_s - tau_qs + tau_qs * beta / (1 + beta))) <= 64 * EPS * np.max(tau_qs)
    assert np.all(sol.delay_s < tau_qs)                                                 # a receding target: the echo is delayed LESS than the quasi-static value
    # vibration: |tau - tau_qs| <= 2 v_max delta / c
    echo = mt.MotionEcho(tx.Transmitter(wf.CWWaveform(1000.0)), mt.MotionTargetSpec(sc_traj(), 1.0, 1.0), SC["c"])
    qs = echo.quasi_static_comparison(SC_T)
    assert np.all(np.abs(qs.delay_difference_s) <= qs.difference_bound_s * (1 + 1e-12))
    # first order: tau - tau_qs ~ -2 v(t) delta / c, with the second-order remainder bounded by a_max delta^2 / c (Taylor-Lagrange, DERIVED)
    assert np.all(np.abs(qs.delay_difference_s - qs.first_order_s) <= qs.second_order_bound_s * (1 + 1e-9))
    v_t = sc_traj().velocity(SC_T)
    assert np.max(np.abs(qs.first_order_s + 2.0 * v_t * 0.5 / SC["c"])) <= 0.1 * np.max(np.abs(qs.first_order_s))      # with delta ~ R_m / c = 0.5 s (10 % because delta varies by +-x_r/c)


@der("Mechanical frequency versus Doppler frequency")
def _():
    case = mt.laboratory_oscillation_case()
    echo = case.echo()
    fm, lam = 0.2, C0 / 2.4e9
    t = np.arange(256) / 256.0 * (4 / fm) + 1.0                                         # 4 whole periods
    fd = echo.doppler_shift(t)
    spec = np.fft.fft(fd) / fd.size
    k = np.argmax(np.abs(spec[1:128])) + 1
    assert k == 4                                                                      # the Doppler shift is a sinusoid AT the mechanical frequency, 4 cycles in the record
    assert 2 * abs(spec[4]) == pytest.approx(case.peak_doppler_hz, rel=1e-6)           # DERIVED: the exact peak differs from the first-order one by the relative 2 beta_pk ~ 2.5e-11
    assert abs(spec[0]) < 1e-9 * case.peak_doppler_hz * 1e0 + 1e-12                    # no constant Doppler offset: it swings about zero
    beta = case.phase_excursion_rad
    assert sp.jv(1, beta) / sp.jv(0, beta) == pytest.approx(beta / 2.0, rel=beta ** 2 / 8.0 * 1.2)     # J1/J0 ~ beta/2: series (beta/2)(1 + beta^2/8 + ...), 20 % margin on the first term
    assert case.peak_velocity_mps * 1e3 == pytest.approx(3.77, abs=5e-3) and case.peak_doppler_hz == pytest.approx(0.0604, abs=5e-5) and beta == pytest.approx(0.302, abs=5e-4)
    assert lam == pytest.approx(0.1249, abs=5e-5)


@der("From power density to wave amplitude")
def _():
    chain = scene_cw([mt.MotionTargetSpec(mt.StaticTrajectory(3.0), 0.9, 1.0)]).build_chain()
    eirp = chain.budget().eirp
    for R in (3.0, 6.0):
        e = rq.RadarEquation(chain, __import__("fmcwsim.target", fromlist=["x"]).PointTarget(R, 0.9), 1.5, C0)
        qt = eirp / (4 * math.pi * R * R)
        qb = (0.81 * 1.5) * qt / (4 * math.pi * R * R)
        assert e.power_density_at_target == pytest.approx(qt, rel=16 * EPS) and e.power_density_at_radar == pytest.approx(qb, rel=16 * EPS)
        assert e.wave_amplitude_at_radar == pytest.approx(math.sqrt(2 * qb), rel=16 * EPS)
    e1 = rq.RadarEquation(chain, __import__("fmcwsim.target", fromlist=["x"]).PointTarget(3.0, 0.9), 1.5, C0)
    e2 = rq.RadarEquation(chain, __import__("fmcwsim.target", fromlist=["x"]).PointTarget(6.0, 0.9), 1.5, C0)
    assert e2.wave_amplitude_at_radar / e1.wave_amplitude_at_radar == pytest.approx(0.25, rel=16 * EPS)
    assert e2.power_density_at_radar / e1.power_density_at_radar == pytest.approx(1 / 16, rel=16 * EPS)
    assert e1.wave_amplitude_at_target / e2.wave_amplitude_at_target == pytest.approx(2.0, rel=16 * EPS)      # the incident wave falls as 1/R


@der("Two echoes: interference")
def _():
    f0 = 2.4e9
    lam = C0 / f0
    for dR, expect in ((lam / 4, "null"), (lam / 2, "peak")):
        specs = [mt.MotionTargetSpec(mt.StaticTrajectory(4.0), 1.0, 1.0), mt.MotionTargetSpec(mt.StaticTrajectory(4.0 + dR), 1.0, 1.0)]
        res = ms.simulate(scene_cw(specs, f0=f0), np.array([0.01])).stage3
        coh, inc = res.coherent_power_density[0], res.incoherent_power_density[0]
        a1, a2 = res.amplitudes[:, 0]
        if expect == "null":
            assert coh / inc == pytest.approx((a1 - a2) ** 2 / (a1 ** 2 + a2 ** 2), rel=1e-6, abs=1e-12)       # L1 - L2 = pi exactly; the residue is the 1.5 % amplitude difference
            assert coh / inc < 2e-4
        else:
            assert coh / inc == pytest.approx((a1 + a2) ** 2 / (a1 ** 2 + a2 ** 2), rel=1e-6)                   # L1 - L2 = 2 pi; ~ 2 for equal amplitudes
            assert coh / inc == pytest.approx(2.0, rel=2e-2)
    # the algebra of the text: (1/2)|a1 e^{-jL1} + a2 e^{-jL2}|^2 = Q1 + Q2 + 2 sqrt(Q1 Q2) cos(L1 - L2)
    rng = np.random.default_rng(3)
    a1, a2, L1, L2 = rng.uniform(0.1, 2, 4)
    lhs = 0.5 * abs(a1 * cmath.exp(-1j * L1) + a2 * cmath.exp(-1j * L2)) ** 2
    q1, q2 = a1 * a1 / 2, a2 * a2 / 2
    assert lhs == pytest.approx(q1 + q2 + 2 * math.sqrt(q1 * q2) * math.cos(L1 - L2), rel=16 * EPS)


@der("Geometry and the antenna factor")
def _():
    for az, el in ((0.0, 0.0), (35.0, -10.0), (-60.0, 20.0)):
        u = ap.direction_from_angles(math.radians(az), math.radians(el))
        for R in (0.3, 1.5, 40.0):
            g = ap.target_direction(R * u)
            assert g.range_m == pytest.approx(R, rel=8 * EPS)
            assert math.degrees(g.azimuth_rad) == pytest.approx(az, abs=1e-10) and math.degrees(g.elevation_rad) == pytest.approx(el, abs=1e-10)
    # with a pattern 'none' the laboratory never builds an effective reflection: the hash of B4 does not read the angles (claim of the control text), with a pattern it does
    st = L.default_state()
    moved = L.set_field(st, "targets[t1].azimuth_deg", 30.0)
    assert L.changed_blocks(st, moved) == ()
    st_p = L.set_field(st, "rx.pattern", "rectangular_aperture")
    assert "B4" in L.changed_blocks(st_p, L.set_field(st_p, "targets[t1].azimuth_deg", 30.0))


# ====================================================================================================== SCOPE 5 equations
F0 = 2.4e9
LAM0 = C0 / F0
STATIC4 = mt.MotionTargetSpec(mt.StaticTrajectory(4.0), 0.8, 2.0)
T_PORT = np.array([0.001, 0.002, 0.0035])


def static_q_b(R, gamma_mag, sigma_ref, scene):
    return gamma_mag ** 2 * sigma_ref * scene.build_chain().budget().eirp / ((4 * math.pi) ** 2 * R ** 4)


@eq("Effective aperture and the two frequency laws")
def _():
    f = np.array([2.1475e9, 2.4e9, 2.6525e9])
    cg, ca = rx.ReceiveAntennaConfig(10.0, F0, "constant_gain"), rx.ReceiveAntennaConfig(10.0, F0, "constant_aperture")
    assert np.max(np.abs(cg.effective_aperture(f) / ((C0 / f) ** 2 * 10.0 / (4 * math.pi)) - 1.0)) <= 8 * EPS
    assert np.max(np.abs(ca.effective_aperture(f) / (LAM0 ** 2 * 10.0 / (4 * math.pi)) - 1.0)) <= 8 * EPS              # fixed aperture: no frequency dependence
    assert np.max(np.abs(ca.gain_at(f) / (10.0 * (f / F0) ** 2) - 1.0)) <= 8 * EPS
    assert np.all(cg.gain_at(f) == 10.0)
    drop = 10 * math.log10(cg.effective_aperture(f[2]) / cg.effective_aperture(f[0]))
    assert drop == pytest.approx(20 * math.log10(f[0] / f[2]), abs=1e-12) and drop == pytest.approx(-1.83, abs=0.005)    # P ~ f^-2: 1.83 dB over the default sweep


@eq("Available and delivered power")
def _():
    scene = scene_cw([STATIC4])
    ant = rx.ReceiveAntennaConfig(10.0, F0, mismatch=0.8, polarization=0.5, aperture_size_m=0.22)
    r4 = em.build_stage4(scene, T_PORT, ant, LAB_CHAIN)
    qb = static_q_b(4.0, 0.8, 2.0, scene)
    lam = C0 / r4.echo_frequency_hz[0]
    ae0 = lam ** 2 * 10.0 / (4 * math.pi)
    assert np.max(np.abs(r4.incident_power_density_w_m2[0] / qb - 1.0)) <= 32 * EPS
    assert np.max(np.abs(r4.available_power_w[0] / (qb * 0.5 * ae0) - 1.0)) <= 32 * EPS                      # P_av = Q_b q_p A_e0
    assert np.max(np.abs(r4.delivered_power_w[0] / (0.8 * r4.available_power_w[0]) - 1.0)) <= 8 * EPS          # P_del = q_m P_av


def two_plus_one():
    return [mt.MotionTargetSpec(mt.StaticTrajectory(4.0), 0.8, 1.0), mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(4.4, 0.6), 0.5 * cmath.exp(1j), 2.0),
            mt.MotionTargetSpec(mt.SinusoidalTrajectory(5.0, 0.01, 0.5, 0.3), 0.6 * cmath.exp(-0.4j), 1.0)]


T_SCENE = np.linspace(0.01, 0.2, 9)


@eq("Port phasor and power")
def _():
    scene = scene_cw(two_plus_one())
    sr = ms.simulate(scene, T_SCENE)
    ant = rx.ReceiveAntennaConfig(10.0, F0, polarization=0.5, aperture_size_m=0.22)
    p = ms.receive(sr, ant, LAB_CHAIN).port
    s3 = sr.stage3
    f_echo = s3.tx_frequency_hz[None, :] - s3.frequency_offsets_hz
    k = (C0 / f_echo) * math.sqrt(0.5 * 10.0 / (4 * math.pi))                              # sqrt(q_p A_e0) = lambda sqrt(q_p G / 4 pi)
    b = np.sum(k * s3.amplitudes * np.exp(-1j * s3.phase_lags_rad), axis=0)
    scale = np.sum(k * s3.amplitudes, axis=0)
    assert np.max(np.abs(p.available_phasor - b) - 16 * EPS * scale) <= 0.0                  # DERIVED: ~10 operations per term, relative to the sum of the magnitudes
    assert np.max(np.abs(p.coherent_available_power_w - 0.5 * np.abs(b) ** 2) - 32 * EPS * 0.5 * scale ** 2) <= 0.0


@eq("Port voltage")
def _():
    scene = scene_cw(two_plus_one())
    sr = ms.simulate(scene, T_SCENE)
    ant = rx.ReceiveAntennaConfig(10.0, F0, mismatch=0.8, aperture_size_m=0.22)
    rcv = ms.receive(sr, ant, LAB_CHAIN)
    p, cr = rcv.port, rcv.chain_result
    assert np.max(np.abs(cr.port_voltage_phasor_v - math.sqrt(50.0) * math.sqrt(0.8) * p.available_phasor)) <= 16 * EPS * np.max(np.abs(cr.port_voltage_phasor_v))     # v = sqrt(R_ref) sqrt(q_m) b_av
    vpk = np.sqrt(2.0 * p.coherent_delivered_power_w * 50.0)                                                                                                    # V_pk = sqrt(2 P R)
    assert np.max(np.abs(cr.port_voltage_peak_v / vpk - 1.0)) <= 16 * EPS
    assert np.max(np.abs(cr.port_voltage_rms_v * math.sqrt(2.0) / cr.port_voltage_peak_v - 1.0)) <= 8 * EPS


@eq("One ideal stage and the cascade")
def _():
    scene = scene_cw(two_plus_one())
    sr = ms.simulate(scene, T_SCENE)
    ant = rx_ant()
    cr = ms.receive(sr, ant, XFMR_CHAIN).chain_result
    imp = XFMR_CHAIN.impedances_ohm                                                         # (50, 50, 50, 200, 200)
    assert imp == (50.0, 50.0, 50.0, 200.0, 200.0)
    mag = 1.0
    phase = 0.0
    for k, s in enumerate(XFMR_CHAIN.stages):
        mag *= math.sqrt(s.gain * imp[k + 1] / imp[k])
        phase += s.insertion_phase_rad
    ratio = cr.output_voltage_phasor_v / cr.port_voltage_phasor_v
    assert np.max(np.abs(ratio - mag * cmath.exp(-1j * phase))) <= 32 * EPS * mag
    g_db = 20.0 - 3.0
    assert XFMR_CHAIN.total_gain_db == pytest.approx(g_db, abs=1e-12) and 10 ** (g_db / 10) == pytest.approx(50.119, abs=5e-4) and 10 ** (g_db / 20) == pytest.approx(7.0795, abs=5e-5)
    # the 1:4 stage doubles the voltage and leaves the power unchanged: the same scene through the chain with and without it
    c_no = ms.receive(sr, ant, LAB_CHAIN).chain_result
    assert np.max(np.abs(np.abs(cr.output_voltage_phasor_v) / np.abs(c_no.output_voltage_phasor_v) - 2.0)) <= 16 * EPS
    assert np.max(np.abs(cr.output_power_w / c_no.output_power_w - 1.0)) <= 16 * EPS
    assert np.max(np.abs(c_no.output_power_w / c_no.port_power_w - 10 ** (g_db / 10))) <= 16 * EPS * 50.2


@eq("Noise temperature of a stage")
def _():
    assert rn.noise_temperature_from_db(3.0) == pytest.approx(290.0 * (10 ** 0.3 - 1.0), rel=16 * EPS)       # the oracle loses 2 eps to the cancellation 10^0.3 - 1
    assert rn.noise_temperature_from_db(3.0) == pytest.approx(288.6, abs=0.05) and rn.noise_temperature_from_db(1.0) == pytest.approx(75.1, abs=0.05)
    for g in (0.5, 0.1, 10 ** -0.3):
        assert rn.passive_noise_temperature(g, 290.0) == pytest.approx((1.0 / g - 1.0) * 290.0, rel=16 * EPS)
    assert rn.noise_factor_from_db(3.0) == pytest.approx(10 ** 0.3, rel=8 * EPS)


def te_total(gains, tes):
    out, prod = 0.0, 1.0
    for g, t in zip(gains, tes):
        out += t / prod
        prod *= g
    return out


@eq("Cascade and system temperature")
def _():
    nb = rn.noise_budget(XFMR_CHAIN, lab_noise(chain_names=("LNA", "cable", "1:4 transformer", "phase stage")))
    g = [10 ** 2.0, 10 ** -0.3, 1.0, 1.0]
    tes = [290.0 * (10 ** 0.3 - 1.0), (10 ** 0.3 - 1.0) * 290.0, 0.0, 0.0]
    assert nb.receiver_noise_temperature_k == pytest.approx(te_total(g, tes), rel=64 * EPS)
    assert nb.system_noise_temperature_k == pytest.approx(290.0 + te_total(g, tes), rel=64 * EPS)
    # the ORDER matters: the lossy cable in front of the amplifier
    swapped = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("cable", -3.0), rc.RxStage.from_db("LNA", 20.0), rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
    ns = rn.NoiseConfig(1000.0, 290.0, (rn.StageNoise.passive("cable", 290.0), rn.StageNoise.active_nf("LNA", 3.0), rn.StageNoise.passive("phase stage", 290.0)), passband_center_hz=F0)
    nb2 = rn.noise_budget(swapped, ns)
    assert nb2.receiver_noise_temperature_k == pytest.approx(te_total([10 ** -0.3, 100.0, 1.0], [(10 ** 0.3 - 1.0) * 290.0, 290.0 * (10 ** 0.3 - 1.0), 0.0]), rel=64 * EPS)
    assert nb2.receiver_noise_temperature_k > 1.9 * nb.receiver_noise_temperature_k
    assert nb.system_noise_temperature_k == pytest.approx(581.5, abs=0.05)


@eq("Noise power and RF SNR")
def _():
    scene = scene_cw([STATIC4])
    noise = lab_noise()
    r4 = em.build_stage4(scene, T_PORT, rx_ant(), LAB_CHAIN, noise)
    tsys = 290.0 + te_total([100.0, 10 ** -0.3, 1.0], [290.0 * (10 ** 0.3 - 1.0), (10 ** 0.3 - 1.0) * 290.0, 0.0])
    n_in = KB * tsys * 1000.0
    assert r4.input_noise_power_w == pytest.approx(n_in, rel=64 * EPS)
    assert r4.output_noise_power_w == pytest.approx(n_in * LAB_CHAIN.total_gain, rel=64 * EPS)
    snr_db = 10 * math.log10(r4.available_power_w[0, 0] / n_in)
    assert r4.snr_rf_coherent_db[0] == pytest.approx(snr_db, abs=1e-12)                      # a ratio of two powers computed in ~20 operations: 1e-12 dB covers 64 eps
    assert 10 * math.log10(n_in / 1e-3) == pytest.approx(-140.95, abs=0.005)               # the number of the text: about -140.95 dBm in 1 kHz


@eq("Statistics of the noise envelope")
def _():
    nb = rn.noise_budget(XFMR_CHAIN, lab_noise(chain_names=("LNA", "cable", "1:4 transformer", "phase stage")))
    R_M, n_out = XFMR_CHAIN.output_impedance_ohm, nb.output_noise_power_w
    assert R_M == 200.0
    assert nb.output_envelope_mean_square_v2 == pytest.approx(2 * R_M * n_out, rel=8 * EPS)
    assert nb.output_quadrature_variance_v2 == pytest.approx(R_M * n_out, rel=8 * EPS)
    assert nb.output_noise_voltage_rms_v == pytest.approx(math.sqrt(R_M * n_out), rel=8 * EPS)
    assert nb.output_envelope_mean_square_v2 == pytest.approx(2.0 * nb.output_quadrature_variance_v2, rel=4 * EPS)       # I and Q each carry half of E|n|^2


def noise_realizations(sigma2, n=8192, fs=4096.0, B=1000.0, seeds=range(40), R=200.0, fc=F0):
    psd = rnt.FlatBandNoisePSD(sigma2 / B, fc - B / 2, fc + B / 2, R)
    return psd, [rnt.realize_envelope_noise(psd, fs, n, s) for s in seeds]


@eq("Budget versus one realization")
def _():
    nb = rn.noise_budget(XFMR_CHAIN, lab_noise(chain_names=("LNA", "cable", "1:4 transformer", "phase stage")))
    sigma2 = nb.output_quadrature_variance_v2                                               # R_M N_out
    psd, reals = noise_realizations(sigma2)
    r0 = reals[0]
    assert r0.expected_mean_square_v2 == pytest.approx(nb.output_envelope_mean_square_v2, rel=8 * EPS)      # the budget E|n|^2 = 2 R_M N_out is the ensemble value of the draw
    assert r0.n_effective_bins == pytest.approx(1000.0 * 8192 / 4096.0, rel=1e-3)                          # M_eff ~ B_n T_obs (edge bins carry a fraction)
    assert r0.sample_power_relative_se == pytest.approx(1.0 / math.sqrt(r0.n_effective_bins), rel=8 * EPS)
    p = np.array([np.mean(np.abs(r.samples_envelope_v) ** 2) for r in reals]) / (2.0 * sigma2)
    se, K = r0.sample_power_relative_se, len(reals)
    # DERIVED (Parseval: sample mean square = scaled chi-square with 2 M_eff degrees of freedom): each draw within 5 relative standard errors; the mean of K draws within 4 se / sqrt(K)
    assert np.max(np.abs(p - 1.0)) <= 5.0 * se and abs(np.mean(p) - 1.0) <= 4.0 * se / math.sqrt(K)
    assert np.std(p) > 0.0 and len({round(x, 12) for x in p}) == K                       # different seeds give different draws: a draw is not the budget
    # the spread over many seeds is the stated relative standard error: std of a std estimate ~ 1 / sqrt(2 (K - 1)) (EMPIRICAL-FREE: Gaussian approximation, 4 sigma)
    psd2, big = noise_realizations(sigma2, seeds=range(200))
    pb = np.array([np.mean(np.abs(r.samples_envelope_v) ** 2) for r in big]) / (2.0 * sigma2)
    assert abs(np.std(pb, ddof=1) / se - 1.0) <= 4.0 / math.sqrt(2.0 * 199)


@eq("Coherent and incoherent power")
def _():
    scene = scene_cw(two_plus_one())
    sr = ms.simulate(scene, T_SCENE)
    p = ms.receive(sr, rx_ant(), LAB_CHAIN).port
    s3 = sr.stage3
    f_echo = s3.tx_frequency_hz[None, :] - s3.frequency_offsets_hz
    k = (C0 / f_echo) * math.sqrt(10.0 / (4 * math.pi))
    b = k * s3.amplitudes * np.exp(-1j * s3.phase_lags_rad)                                # per-target port phasors (N, t)
    P = 0.5 * np.abs(b) ** 2
    cross = sum(np.abs(b[i]) * np.abs(b[j]) * np.cos(np.angle(b[i]) - np.angle(b[j])) for i in range(3) for j in range(i + 1, 3))
    tol = 64 * EPS * np.sum(P, axis=0)
    assert np.max(np.abs(p.incoherent_available_power_w - np.sum(P, axis=0)) - tol) <= 0.0
    assert np.max(np.abs(p.interference_available_w - cross) - tol) <= 0.0
    assert np.max(np.abs(p.coherent_available_power_w - p.incoherent_available_power_w - p.interference_available_w) - tol) <= 0.0
    assert np.max(np.abs(cross)) > 0.01 * np.max(np.sum(P, axis=0))                         # the interference is not negligible in this scene


@eq("A spectral bin above the noise floor")
def _():
    n, fs, B, R, K = 8192, 4096.0, 1000.0, 200.0, 60
    sigma2 = 1.0e-6                                                                          # V^2 per quadrature (R N_out)
    psd, reals = noise_realizations(sigma2, n=n, fs=fs, B=B, seeds=range(K), R=R)
    df, Tobs = fs / n, n / fs
    f = np.fft.fftfreq(n, 1.0 / fs)
    interior = np.abs(f) <= B / 2 - df                                                      # exclude the two half-covered edge bins
    nb = int(np.count_nonzero(interior))
    pw = np.concatenate([np.abs(np.fft.fft(r.samples_envelope_v)[interior] / n) ** 2 for r in reals])
    s0 = sigma2 / B
    # DERIVED: normalised DFT bin variance E|Z_k|^2 = 2 s0 df (Parseval); each bin power is exponentially distributed (relative std 1), so the mean of nb K bins has relative se 1/sqrt(nb K); 4 se
    assert np.mean(pw) == pytest.approx(2.0 * s0 * df, rel=4.0 / math.sqrt(nb * K))
    A = 3.0e-3
    tone = A * np.exp(2j * np.pi * (100.0 * df) * np.arange(n) / fs)                       # a bin-centred tone
    Zt = np.fft.fft(tone) / n
    assert abs(Zt[100]) ** 2 == pytest.approx(A * A, rel=16 * EPS)
    snr = (A * A / (2 * R)) / (sigma2 / R)                                                   # SNR_RF = P / N
    assert (A * A) / (2.0 * s0 * df) == pytest.approx(snr * B * Tobs, rel=8 * EPS)           # the equation: bin ratio = SNR_RF B_n T_obs (algebra on the engine's own bin variance)
    assert (A * A) / np.mean(pw) == pytest.approx(snr * B * Tobs, rel=4.0 / math.sqrt(nb * K) * 1.01)       # and against the simulated noise floor


# ====================================================================================================== SCOPE 5 derivations
@der("From power density to port power")
def _():
    # echo frequency: a fast receding target makes f_echo differ from f_TX by 4.8 kHz (relative 2e-6); P_av must use f_echo (the difference 4e-6 is 1e9 eps)
    scene = scene_cw([mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(1000.0, 300.0), 1.0, 1.0)])
    sr = ms.simulate(scene, np.array([0.5, 1.0]))
    ant = rx.ReceiveAntennaConfig(10.0, F0, aperture_size_m=0.22)
    p = ms.receive(sr, ant, LAB_CHAIN).port
    f_echo = sr.stage3.tx_frequency_hz - sr.stage3.frequency_offsets_hz[0]
    assert np.max(np.abs(f_echo / F0 - 1.0)) > 1.5e-6
    ae = (C0 / f_echo) ** 2 * 10.0 / (4 * math.pi)
    assert np.max(np.abs(p.available_power_w[0] / (p.incident_power_density_w_m2[0] * ae) - 1.0)) <= 16 * EPS
    ae_tx = (C0 / F0) ** 2 * 10.0 / (4 * math.pi)
    assert np.max(np.abs(p.available_power_w[0] / (p.incident_power_density_w_m2[0] * ae_tx) - 1.0)) > 1e-6          # evaluating at f_TX would be wrong
    cg = rx.ReceiveAntennaConfig(10.0, F0, "constant_gain")
    assert 20 * math.log10(2.1475e9 / 2.6525e9) == pytest.approx(10 * math.log10(cg.effective_aperture(2.6525e9) / cg.effective_aperture(2.1475e9)), abs=1e-12)


@der("Voltage through a matched stage")
def _():
    # equal impedances: power x10^(G/10), voltage x10^(G/20); the engine stage law with a 1:4 stage
    sr = ms.simulate(scene_cw([STATIC4]), T_PORT)
    ant = rx_ant()
    for g_db in (-6.0, 10.0, 17.0):
        ch = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("amp", g_db),))
        cr = ms.receive(sr, ant, ch).chain_result
        assert np.max(np.abs(cr.output_power_w / cr.port_power_w - 10 ** (g_db / 10.0))) <= 16 * EPS * 10 ** (g_db / 10.0)
        assert np.max(np.abs(np.abs(cr.output_voltage_phasor_v) / np.abs(cr.port_voltage_phasor_v) - 10 ** (g_db / 20.0))) <= 16 * EPS * 10 ** (g_db / 20.0)
    ch4 = rc.ReceiverChainConfig(50.0, (rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),))
    cr = ms.receive(sr, ant, ch4).chain_result
    assert np.max(np.abs(np.abs(cr.output_voltage_phasor_v) / np.abs(cr.port_voltage_phasor_v) - 2.0)) <= 8 * EPS
    assert np.max(np.abs(cr.output_power_w / cr.port_power_w - 1.0)) <= 8 * EPS
    assert LAB_CHAIN.total_gain_db == pytest.approx(17.0, abs=1e-12)


@der("Cascade noise temperature (Friis in temperature form)")
def _():
    nb = rn.noise_budget(LAB_CHAIN, lab_noise())
    assert nb.stage_noise_temperature_k[0] == pytest.approx(288.6, abs=0.05)                               # T_e of the 3 dB LNA
    assert nb.system_noise_temperature_k == pytest.approx(290.0 + 288.62607 + 288.62607 / 100.0, rel=1e-8)   # 581.5 K
    assert nb.input_noise_power_w == pytest.approx(8.03e-18, rel=1e-3) and 10 * math.log10(nb.input_noise_power_w / 1e-3) == pytest.approx(-140.95, abs=0.005)
    # a stage contribution referred to the antenna port is divided by the gain before it
    assert nb.stage_contribution_k[1] == pytest.approx(nb.stage_noise_temperature_k[1] / 100.0, rel=16 * EPS)
    # Friis in factor form gives the same system: F = 1 + T_e/T0
    f_friis = 10 ** 0.3 + (1.0 / 10 ** -0.3 - 1.0) / 100.0
    assert nb.noise_factor == pytest.approx(f_friis, rel=64 * EPS)


@der("Coherent sum and the interference term")
def _():
    sA = scene_cw([mt.MotionTargetSpec(mt.StaticTrajectory(4.0), 0.8, 1.0)])
    sB = scene_cw([mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(4.4, 0.6), 0.5 * cmath.exp(1j), 2.0)])
    sAB = scene_cw([mt.MotionTargetSpec(mt.StaticTrajectory(4.0), 0.8, 1.0), mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(4.4, 0.6), 0.5 * cmath.exp(1j), 2.0)])
    t = np.linspace(0.01, 0.2, 9)
    oa, ob, oab = (em.build_stage4(s, t, rx_ant(), XFMR_CHAIN).output_voltage_phasor_v for s in (sA, sB, sAB))
    # linearity: the output phasor of the scene is the sum of the outputs of its targets; the targets are never removed by looking at one of them
    assert np.max(np.abs(oab - oa - ob)) <= 16 * EPS * np.max(np.abs(oa) + np.abs(ob))
    p_ab = em.build_stage4(sAB, t, rx_ant(), XFMR_CHAIN).coherent_available_power_w
    pa, pb = (0.5 * np.abs(x) ** 2 for x in (oa, ob))
    assert not np.allclose(p_ab, pa + pb, rtol=1e-3)                                      # the coherent power is not the sum of the powers (interference)


@der("Budget versus one seeded realization")
def _():
    nb = rn.noise_budget(XFMR_CHAIN, lab_noise(chain_names=("LNA", "cable", "1:4 transformer", "phase stage")))
    sigma2 = nb.output_quadrature_variance_v2
    psd, reals = noise_realizations(sigma2, seeds=range(3))
    r = reals[0]
    assert r.expected_quadrature_variance_v2 == pytest.approx(sigma2, rel=8 * EPS) and r.expected_mean_square_v2 == pytest.approx(2.0 * sigma2, rel=8 * EPS)
    assert psd.variance_v2 == pytest.approx(sigma2, rel=8 * EPS) and psd.available_power_w == pytest.approx(nb.output_noise_power_w, rel=8 * EPS)      # s0 B_n = R_M N_out
    # circular: I and Q carry the same variance and are uncorrelated at equal time (derived: sums of 2000 independent bins; 5 / sqrt(n_eff) tolerance)
    big = [np.concatenate([x.samples_envelope_v for x in noise_realizations(sigma2, seeds=range(s, s + 20))[1]]) for s in (0,)][0]
    vi, vq = np.var(big.real), np.var(big.imag)
    tol = 5.0 / math.sqrt(20 * r.n_effective_bins)
    assert vi == pytest.approx(sigma2, rel=tol) and vq == pytest.approx(sigma2, rel=tol)
    assert abs(np.mean(big.real * big.imag)) <= 5.0 * sigma2 / math.sqrt(20 * r.n_effective_bins)


@der("Why a spectral bin can stand above the noise floor")
def _():
    sigma2 = 2.0e-6
    psd, reals = noise_realizations(sigma2, seeds=range(4))
    for r in reals:
        z = r.samples_envelope_v
        Z = np.fft.fft(z) / z.size
        assert np.sum(np.abs(Z) ** 2) == pytest.approx(np.mean(np.abs(z) ** 2), rel=32 * EPS)             # Parseval for the normalised DFT
    n_b = 1000.0 * 8192 / 4096.0
    snr_db = 10 * math.log10(20.0)                                                                       # a tone 13 dB above the RF noise
    assert 10 * math.log10(10 ** (snr_db / 10) * n_b) == pytest.approx(snr_db + 10 * math.log10(n_b), abs=1e-12)
    snr_below = 10 ** (-10.0 / 10)                                                                       # RF SNR -10 dB: the bin ratio is still 2000 x 0.1 = 200 (23 dB)
    assert snr_below * n_b == pytest.approx(200.0, rel=1e-12) and 10 * math.log10(snr_below * n_b) > 0.0


# ====================================================================================================== SCOPE 6
CHAIN6 = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
MIX6 = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=0.3)
ANT6 = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
GAM6 = 0.9 * cmath.exp(0.4j)
T6 = 0.01 + np.arange(200) / 20000.0


def scene6(spec=None, f0=1.0e3, c=1000.0):
    spec = spec or mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(0.9, 0.5), GAM6, 1.0)
    return ms.MotionSceneConfig(wf.CWWaveform(f0), TXC, ANT, 0.3, (spec,), c=c)


def run6(mixer=MIX6, iq=iqm.IQConfig(), output="difference", t=T6, scene=None, chain=CHAIN6, **kw):
    cfg = em.ExtendedMixerConfig(scene or scene6(), ANT6, mixer, chain=chain, iq=iq, output=output, **kw)
    return em.simulate(cfg, t)


@eq("Product identity")
def _():
    rng = np.random.default_rng(11)
    a, b = rng.uniform(-50.0, 50.0, (2, 1000))
    # DERIVED: the arguments a +- b are rounded to eps |a +- b| and cos is 1-Lipschitz, so each side carries <= eps (|a| + |b|) + a few eps
    assert np.max(np.abs(np.cos(a) * np.cos(b) - 0.5 * (np.cos(a - b) + np.cos(a + b)))) <= 4 * EPS * (2.0 + np.max(np.abs(a) + np.abs(b)))
    assert np.max(np.abs(np.cos(a) * np.cos(b))) <= 1.0


def total_and_difference():
    rt = run6(output="total", iq=None, t=0.01 + np.arange(64) / 20000.0)
    rd = run6(iq=None, t=0.01 + np.arange(64) / 20000.0)
    return rt, rd


@eq("Mixer output")
def _():
    rt, rd = total_and_difference()
    t = 0.01 + np.arange(64) / 20000.0
    ph = rt.stage4.output_voltage_phasor_v                                                   # the receiver output phasor v~ (relative to phi_TX)
    phi = TWO_PI * 1.0e3 * t + TXC.phase_rad                                                 # phi_TX(t) of the CW transmitter: carrier phase plus the transmit-chain insertion phase
    v_rf = (ph * np.exp(1j * phi)).real
    v_lo = 0.5 * np.cos(phi + 0.3)
    prod = 2.0 * v_rf * v_lo                                                                 # v_IF = k_m v_RF v_LO with k_m = 2 1/V, A_LO = 0.5 V
    # DERIVED tolerance: the engine's sum phase carries the estimate e_phi = 8 eps [|phi_TX| + 2 pi f_hi (|t| + ...)] (x3 safety, mixer.py record 6); the oracle's own cos rounds eps |phi|
    e_phi = 8 * EPS * (np.max(np.abs(phi)) + TWO_PI * 1.0e3 * 1.01 * (np.max(t) + 1e-3))
    tol = np.max(np.abs(ph)) * 0.5 * (3 * e_phi + 4 * EPS * np.max(np.abs(phi))) * 2.0
    assert np.max(np.abs(rt.if_v - prod)) <= tol, (np.max(np.abs(rt.if_v - prod)), tol)      # the complete output IS the product
    assert np.max(np.abs(rt.if_v)) > 1.0                                                      # and it is not trivially small


@eq("Difference and sum components")
def _():
    rt, rd = total_and_difference()
    t = 0.01 + np.arange(64) / 20000.0
    ph = rt.stage4.output_voltage_phasor_v
    phi = TWO_PI * 1.0e3 * t + TXC.phase_rad
    g = 0.5
    diff = g * (ph * np.exp(-0.3j)).real
    assert np.max(np.abs(rd.if_v - diff)) <= 8 * EPS * g * np.max(np.abs(ph))                # exact: the difference uses only stable phase lags
    sumc = g * (ph * np.exp(1j * (2 * phi + 0.3))).real
    e_phi = 8 * EPS * (np.max(np.abs(phi)) + TWO_PI * 1.0e3 * 1.01 * (np.max(t) + 1e-3))
    tol = g * np.max(np.abs(ph)) * (3 * e_phi + 4 * EPS * np.max(np.abs(phi))) * 2.0
    assert np.max(np.abs(rt.if_v - rd.if_v - sumc)) <= tol
    assert np.max(np.abs(sumc)) == pytest.approx(g * np.max(np.abs(ph)), rel=0.05)           # the sum has the amplitude g V of the difference (multiplier identity)


@eq("Conversion constant")
def _():
    rd = run6(iq=None)
    assert rd.voltage_conversion == pytest.approx(0.5 * 2.0 * 0.5, rel=4 * EPS)               # g = k_m A_LO / 2
    cg = lambda r_if, g_db=-6.0: mx.MixerConfig("conversion_gain", conversion_gain_db=g_db, if_impedance_ohm=r_if, lo_phase_rad=0.3)
    for r_if in (50.0, 200.0):
        r = run6(mixer=cg(r_if), iq=None)
        assert r.voltage_conversion == pytest.approx(math.sqrt(10 ** -0.6 * r_if / r.stage4.output_impedance_ohm), rel=16 * EPS)     # g = sqrt(G_c R_IF / R_RF)
    assert run6(mixer=cg(200.0), iq=None).voltage_conversion / run6(mixer=cg(50.0), iq=None).voltage_conversion == pytest.approx(2.0, rel=16 * EPS)    # g ~ sqrt(R_IF)
    m50 = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, if_impedance_ohm=50.0, lo_phase_rad=0.3)
    m200 = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, if_impedance_ohm=200.0, lo_phase_rad=0.3)
    assert run6(mixer=m50, iq=None).voltage_conversion == run6(mixer=m200, iq=None).voltage_conversion      # multiplier: the voltage does not depend on R_IF
    r2 = run6(mixer=mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=1.0, lo_phase_rad=0.3), iq=None)
    assert np.max(np.abs(r2.if_v - 2.0 * rd.if_v)) <= 4 * EPS * np.max(np.abs(rd.if_v))          # doubling A_LO doubles g (a power of two: exact) and every IF voltage


def scaled_saw_static(r0=0.9):
    cfg = wf.example_scaled("sawtooth")
    w = wf.make_waveform(cfg)
    spec = mt.MotionTargetSpec(mt.StaticTrajectory(r0), GAM6, 1.0)
    return ms.MotionSceneConfig(w, TXC, ANT, 0.3, (spec,), c=1000.0), cfg


@eq("Frequencies of the mixer")
def _():
    scene, cfg = scaled_saw_static()
    t = np.arange(24, 73) / 8000.0                                                           # 3 ms ... 9 ms: inside the first ramp, later than tau = 1.8 ms
    s3 = ms.simulate(scene, t).stage3
    S, tau = cfg.B / cfg.Tc, 2 * 0.9 / 1000.0
    delta_f = s3.frequency_offsets_hz[0]                                                     # f_TX - f_echo (the Stage 3 sign)
    assert np.max(np.abs(delta_f - S * tau)) <= 64 * EPS * S * tau * 10                       # Delta f = S tau
    f_b = -delta_f
    assert np.all(f_b < 0) and f_b[0] == pytest.approx(-720.0, rel=1e-9)                     # f_b = -S tau = -720 Hz: the project sign
    # the sum frequency f_TX + f_echo = 2 f_TX - S tau lies at the carrier scale (kHz here), never at the beat
    assert np.all(2 * s3.tx_frequency_hz - delta_f > 2000.0) and np.all(np.abs(f_b) < 1000.0)
    # the complex envelope of the mixer turns at f_b: the unwrapped phase of z has the slope 2 pi f_b
    r = run6(scene=scene, t=t)
    slope = np.diff(np.unwrap(np.angle(r.z_v))) * 8000.0 / TWO_PI
    # DERIVED: the phase of z is exactly linear in a ramp; its values reach 2 pi x 720 Hz x 9 ms = 41 rad, so a sample carries <= 4 eps x 41 rad of rounding and the slope
    # (a difference times f_s / 2 pi) <= 2 x 4 eps x 41 x 8000 / 2 pi = 4e-11 Hz; the tolerance is 1e-9 Hz
    assert np.max(np.abs(slope - f_b[1:])) <= 1.0e-9


@eq("Beat of a ramp (first order)")
def _():
    w = wf.make_waveform(wf.example_lab_like())
    S = 505e6 / 20e-3
    R0, v = 1.5, 3.0
    spec = mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(R0, v), 1.0, 1.0)
    scene = ms.MotionSceneConfig(w, TXC, ANT, 0.3, (spec,), c=C0)
    t = np.array([0.005, 0.010, 0.015])
    s3 = ms.simulate(scene, t).stage3
    f_b = -s3.frequency_offsets_hz[0]
    R = R0 + v * t
    f_tx = s3.tx_frequency_hz
    first = -2 * S * R / C0 - 2 * v * f_tx / C0
    beta = v / C0
    # DERIVED tolerance: the neglected terms are S tau beta (delay of the moving echo), 2 beta S tau (f_D at f(t_tx) instead of f(t)) and 2 beta^2 f: 4 beta (S tau + |f_D|) covers them
    # plus the rounding of the frequency offset: it is the difference of two absolute frequencies of 2.4 GHz, whose spacing is 2.4e-7 Hz: 8 eps f_max = 4.7e-6 Hz (DERIVED)
    tol = 4 * beta * (np.abs(2 * S * R / C0) + np.abs(2 * v * f_tx / C0)) + 8 * EPS * 2.7e9
    assert np.max(np.abs(f_b - first) - tol) <= 0.0
    assert np.all(f_b < 0)
    # for the static default target (1.5 m, lab sawtooth) the beat is -2 S R / c = -252.7 Hz ("253 Hz" in the text)
    s0 = ms.simulate(ms.MotionSceneConfig(w, TXC, ANT, 0.3, (mt.MotionTargetSpec(mt.StaticTrajectory(1.5), 1.0, 1.0),), c=C0), np.array([0.01])).stage3
    assert -s0.frequency_offsets_hz[0, 0] == pytest.approx(-2 * S * 1.5 / C0, abs=8 * EPS * 2.7e9) and 2 * S * 1.5 / C0 == pytest.approx(252.67, abs=0.005)


@eq("Beat phase of a CW signal")
def _():
    Rm, xr, fm, ph = 1.5, 3e-3, 0.2, 0.8
    gam = 0.7 * cmath.exp(0.9j)
    spec = mt.MotionTargetSpec(mt.SinusoidalTrajectory(Rm, xr, fm, ph), gam, 1.0)
    scene = ms.MotionSceneConfig(wf.CWWaveform(F0), TXC, ANT, 0.3, (spec,))
    chain = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
    ant = rx.ReceiveAntennaConfig(10.0, F0, aperture_size_m=0.22)
    t = 0.3 + 0.5 * np.arange(24)
    cfg = em.ExtendedMixerConfig(scene, ant, mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=0.3), chain=chain, iq=iqm.IQConfig())
    z = em.simulate(cfg, t).z_v
    R = R_sin(Rm, xr, fm, ph)
    theta_chain, theta_lo = chain.total_insertion_phase_rad, 0.3
    vmax = TWO_PI * fm * xr
    tol = TWO_PI * F0 * 64 * EPS * (Rm + xr) / (C0 - vmax) + 32 * EPS * (4 * math.pi * Rm / LAM0 + 8.0)
    for zi, ti in zip(z, t):
        d = mp_delta(R, ti, C0)
        want = cmath.phase(gam) - 4 * mpmath.pi * R(mpmath.mpf(float(ti)) - d) * mpmath.mpf(F0) / mpmath.mpf(C0) - theta_chain - theta_lo
        diff = float(mpmath.nint((cmath.phase(zi) - want) / (2 * mpmath.pi)))
        assert abs(float(cmath.phase(zi) - want) - TWO_PI * diff) <= tol


@eq("Quadrature pair")
def _():
    z0 = run6().z_v
    for eps_, phi_, g_, k_ in ((0.1, 0.3, 1e-3, -2e-3), (-0.2, -0.5, 0.0, 0.0), (0.0, 0.0, 5e-3, 0.0)):
        zb = run6(iq=iqm.IQConfig(eps_, phi_, g_, k_)).z_v
        a = 0.5 * (1 + (1 + eps_) * cmath.exp(-1j * phi_))
        b = 0.5 * (1 - (1 + eps_) * cmath.exp(1j * phi_))
        want = a * z0 + b * np.conj(z0) + complex(g_, k_)
        assert np.max(np.abs(zb - want)) <= 16 * EPS * np.max(np.abs(z0)) * (1 + abs(a) + abs(b)) + 4 * EPS * abs(complex(g_, k_))
        assert iqm.iq_coefficients(eps_, phi_, g_, k_)[0] == pytest.approx(a, abs=8 * EPS) and iqm.iq_coefficients(eps_, phi_, g_, k_)[1] == pytest.approx(b, abs=8 * EPS)
    assert np.max(np.abs(z0 - 0.5 * run6().stage4.output_voltage_phasor_v * cmath.exp(-0.3j))) <= 8 * EPS * np.max(np.abs(z0))         # ideal quadrature: z = z0 = g v~ exp(-j theta)


def isr_closed(e, p):
    s2 = math.sin(p / 2.0) ** 2
    return (e * e + 4 * (1 + e) * s2) / ((2 + e) ** 2 - 4 * (1 + e) * s2)


@eq("Image ratio")
def _():
    for e, p in ((0.0116, 0.0), (0.0, 0.01745), (0.0116, 0.01745), (0.1, 0.3), (-0.2, 0.5), (0.5, -0.9)):
        assert iqm.image_ratio(e, p).image_to_signal_ratio == pytest.approx(isr_closed(e, p), rel=64 * EPS)             # both are cancellation-free forms: a few eps
    assert 10 * math.log10(isr_closed(iqm.gain_error_from_db(0.1), 0.0)) == pytest.approx(-44.80, abs=0.005)
    assert 10 * math.log10(isr_closed(0.0, math.radians(1.0))) == pytest.approx(-41.18, abs=0.005)
    assert 10 * math.log10(isr_closed(iqm.gain_error_from_db(0.1), math.radians(1.0))) == pytest.approx(-39.61, abs=0.005)
    # the small-error form (e^2 + p^2) / 4: relative error <= 2 |e| + p^2 (series of the exact ratio) <= 3 max(|e|, |p|) for |p| <= 1
    for e in (-0.05, -0.01, 0.0, 0.01, 0.05):
        for p in (-0.05, -0.01, 0.0, 0.01, 0.05):
            if e == p == 0.0:
                continue
            assert abs(isr_closed(e, p) / ((e * e + p * p) / 4.0) - 1.0) <= 3.0 * max(abs(e), abs(p)), (e, p)
    assert -44.75 == pytest.approx(20 * math.log10(iqm.gain_error_from_db(0.1)) - 6.0206, abs=0.01)                    # the rounded approximate value of the printed example


@eq("The I/Q ellipse")
def _():
    n = 20000
    wt = np.linspace(0.0, TWO_PI, n, endpoint=False)
    r = 2.5e-3
    z0 = r * np.exp(1j * wt)
    for e, p in ((0.1, 0.0), (0.0, 0.3), (0.1, 0.3), (0.0, 0.0)):
        a, b, _c = iqm.iq_coefficients(e, p)
        z = a * z0 + b * np.conj(z0)
        mag = np.abs(z)
        # DERIVED: the extremes of |z| are r(|a| +- |b|); the grid step 2 pi / n limits the sampled extreme to (1 - (step/2)^2/2) relative
        step = TWO_PI / n
        assert mag.max() == pytest.approx(r * (abs(a) + abs(b)), rel=step ** 2 / 8 + 8 * EPS) and mag.min() == pytest.approx(r * (abs(a) - abs(b)), rel=step ** 2 / 8 * 10 + 8 * EPS + 1e-9)
        if abs(b) > 0:                                                                       # the orientation of the major axis: (arg a + arg b) / 2 modulo pi
            ang = cmath.phase(z[int(np.argmax(mag))])
            want = 0.5 * (cmath.phase(a) + cmath.phase(b))
            assert abs(((ang - want + math.pi / 2) % math.pi) - math.pi / 2) <= 2 * step
    a, b, _c = iqm.iq_coefficients(0.0, 0.3)
    want = 0.5 * (cmath.phase(a) + cmath.phase(b))                                              # phase error only: the major axis lies on a diagonal (-45 degrees, modulo 180)
    assert abs(((want + math.pi / 4 + math.pi / 2) % math.pi) - math.pi / 2) <= 1e-12
    ar = (abs(a) - abs(b)) / (abs(a) + abs(b))
    assert 0.0 < ar < 1.0


@eq("The real channel")
def _():
    r_iq = run6(iq=iqm.IQConfig())
    r_re = run6(iq=None)
    assert r_re.architecture == "real" and r_iq.architecture == "iq"
    assert np.max(np.abs(r_re.if_v - r_iq.i_v)) <= 8 * EPS * np.max(np.abs(r_iq.i_v))        # the real channel IS the I trace
    assert np.max(np.abs(r_iq.i_v - r_iq.z_v.real)) == 0.0
    f_b, phi0 = 137.0, 0.7
    t = np.arange(400) / 4000.0
    x1 = np.cos(TWO_PI * f_b * t + phi0)
    x2 = np.cos(TWO_PI * (-f_b) * t + (-phi0))
    assert np.max(np.abs(x1 - x2)) <= 4 * EPS * 10                                           # (f_b, phi0) and (-f_b, -phi0) give the same real samples
    s = np.abs(np.fft.fft(x1 * np.hanning(t.size)))
    k = np.argmax(s[: t.size // 2])
    assert s[k] == pytest.approx(s[-k], rel=1e-9)                                            # a real signal: the spectrum is symmetric (lines at +-|f_b|)


# ====================================================================================================== SCOPE 6 derivations
@der("Product to sum: the difference and the sum component")
def _():
    rng = np.random.default_rng(5)
    V, L_, Th, th = rng.uniform(0.1, 3.0), rng.uniform(-3, 3), 1.0471975511965976, 0.3
    phi = rng.uniform(-200.0, 200.0, 500)
    vrf = V * np.cos(phi - L_ - Th)
    vlo = 0.5 * np.cos(phi + th)
    prod = 2.0 * vrf * vlo
    diff = 0.5 * V * np.cos(L_ + Th + th)
    sm = 0.5 * V * np.cos(2 * phi - L_ - Th + th)
    assert np.max(np.abs(prod - (diff + sm))) <= 16 * EPS * V * 2 * 0.5 * 200 * 4          # the identity with phases up to 200 rad: cos rounds eps |phi|
    vt = V * np.exp(-1j * (L_ + Th))
    assert diff == pytest.approx(0.5 * (vt * cmath.exp(-1j * th)).real, rel=16 * EPS)       # g Re{v~ e^{-j theta}} = g V cos(L + Theta + theta)
    rt, rd = total_and_difference()
    assert np.max(np.abs(rt.if_v - rd.if_v)) > 0.5 * np.max(np.abs(rd.if_v))                # the sum component is as large as the difference (same amplitude)


@der("Beat frequency of a ramp")
def _():
    scene, cfg = scaled_saw_static(0.9)
    S = cfg.B / cfg.Tc
    t = np.array([0.004, 0.006, 0.008])
    s3 = ms.simulate(scene, t).stage3
    assert S == pytest.approx(4.0e5) and np.max(np.abs(-s3.frequency_offsets_hz[0] + S * 2 * 0.9 / 1000.0)) <= 640 * EPS * 720.0
    # the real channel shows |Delta f| (both signs give the same samples): see the equation of the real channel; the engine's lab beat
    w = wf.make_waveform(wf.example_lab_like())
    s0 = ms.simulate(ms.MotionSceneConfig(w, TXC, ANT, 0.3, (mt.MotionTargetSpec(mt.StaticTrajectory(1.5), 1.0, 1.0),), c=C0), np.array([0.01])).stage3
    assert round(-s0.frequency_offsets_hz[0, 0]) == -253


@der("From two real branches to the widely-linear form")
def _():
    eps_, phi_ = 0.1, 0.3
    z0 = run6().z_v
    zb = run6(iq=iqm.IQConfig(eps_, phi_)).z_v
    # I branch is Re z0; Q branch is (1 + eps) Im{z0 e^{-j phi}} = (1 + eps)(y cos phi - x sin phi)
    assert np.max(np.abs(zb.real - z0.real)) <= 8 * EPS * np.max(np.abs(z0))
    q_formula = (1 + eps_) * (z0.imag * math.cos(phi_) - z0.real * math.sin(phi_))
    assert np.max(np.abs(zb.imag - q_formula)) <= 16 * EPS * np.max(np.abs(z0)) * 2
    assert np.max(np.abs(zb.imag - (1 + eps_) * (z0 * np.exp(-1j * phi_)).imag)) <= 16 * EPS * np.max(np.abs(z0)) * 2
    zoff = run6(iq=iqm.IQConfig(0.0, 0.0, 1e-3, -2e-3)).z_v
    assert np.max(np.abs(zoff - z0 - complex(1e-3, -2e-3))) <= 8 * EPS * np.max(np.abs(z0))        # the offsets add the constant c = gamma + j kappa
    # x = (z0 + z0*)/2, y = (z0 - z0*)/(2j): the substitution of the text
    x = (z0 + np.conj(z0)) / 2
    y = (z0 - np.conj(z0)) / (2j)
    assert np.max(np.abs(x - z0.real)) <= 4 * EPS * np.max(np.abs(z0)) and np.max(np.abs(y - z0.imag)) <= 4 * EPS * np.max(np.abs(z0))


@der("Image ratio and the shape of the I/Q ellipse")
def _():
    for e, p in ((0.0116, 0.01745), (0.1, 0.3), (-0.2, 0.5)):
        a, b, _c = iqm.iq_coefficients(e, p)
        assert abs(a) ** 2 == pytest.approx(0.25 * (1 + (1 + e) ** 2 + 2 * (1 + e) * math.cos(p)), rel=16 * EPS)
        assert abs(b) ** 2 == pytest.approx(0.25 * (e * e + 4 * (1 + e) * math.sin(p / 2) ** 2), rel=64 * EPS)
        assert abs(a) ** 2 == pytest.approx(0.25 * ((2 + e) ** 2 - 4 * (1 + e) * math.sin(p / 2) ** 2), rel=16 * EPS)
        assert 1 + (1 + e) ** 2 == pytest.approx(e * e + 2 * (1 + e), rel=8 * EPS) and 1 + (1 + e) ** 2 == pytest.approx((2 + e) ** 2 - 2 * (1 + e), rel=8 * EPS)
    assert iqm.gain_error_from_db(0.1) == pytest.approx(0.01158, abs=5e-6)
    ir = iqm.image_ratio(iqm.gain_error_from_db(0.1), math.radians(1.0))
    assert ir.image_to_signal_ratio_db == pytest.approx(-39.61, abs=0.005) and ir.image_rejection_ratio_db == pytest.approx(39.61, abs=0.005)


@der("Why one real channel cannot show the sign of the beat")
def _():
    n = 2000
    for f_b, sign in ((50.0, +1), (-50.0, -1)):
        t = np.arange(n) / 8000.0
        z = np.exp(1j * TWO_PI * f_b * t)
        i, q = z.real, z.imag
        t_i, t_q = t[np.argmax(i[:160])], t[np.argmax(q[:160])]                            # the first full period (20 ms = 160 samples)
        period = 1.0 / abs(f_b)
        lag = (t_q - t_i) % period
        # Q peaks a quarter period AFTER I for f_b > 0 (lag T/4) and a quarter period BEFORE the next peak of I for f_b < 0 (lag 3T/4 = -T/4 modulo T); one sample of margin
        assert lag == pytest.approx(period / 4 if sign > 0 else 3 * period / 4, abs=1.0 / 8000.0)
        orient = np.sum(np.imag(np.conj(z[:-1]) * z[1:]))
        assert (orient > 0) == (sign > 0)                                                 # counter-clockwise for f_b > 0, clockwise for f_b < 0
    # the engine: a static target on a rising ramp has f_b < 0 (clockwise); an approaching CW target has f_D > 0 (counter-clockwise)
    scene, _cfg = scaled_saw_static()
    t = np.arange(24, 73) / 8000.0
    zr = run6(scene=scene, t=t).z_v
    assert np.sum(np.imag(np.conj(zr[:-1]) * zr[1:])) < 0.0
    spec = mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(5.0, -20.0), GAM6, 1.0)
    zc = run6(scene=scene6(spec), t=0.01 + np.arange(400) / 8000.0).z_v
    assert np.sum(np.imag(np.conj(zc[:-1]) * zc[1:])) > 0.0
    r_re = run6(iq=None)
    assert r_re.architecture == "real" and np.max(np.abs(r_re.if_v - run6().i_v)) <= 8 * EPS * np.max(np.abs(r_re.if_v))


# ====================================================================================================== experiments (the numbers announced in the text)
@exp("X4-1")
def _():
    st = L.default_state()
    f1 = T.oscillation_figures(st)["t1"]
    f2 = T.oscillation_figures(L.set_field(st, "targets[t1].osc_frequency_hz", 2.0))["t1"]
    got = {"peak_speed_mm_s": f1["peak_speed_mps"][0] * 1e3, "peak_doppler_hz": f1["peak_doppler_hz"][0], "phase_excursion_rad": f1["phase_excursion_rad"][0],
           "peak_speed_mm_s_2hz": f2["peak_speed_mps"][0] * 1e3, "peak_doppler_hz_2hz": f2["peak_doppler_hz"][0]}
    assert f2["phase_excursion_rad"][0] == f1["phase_excursion_rad"][0]                      # beta does not depend on f_m
    assert f2["peak_doppler_hz"][0] / f1["peak_doppler_hz"][0] == pytest.approx(10.0, rel=8 * EPS)
    return got


@exp("X4-2")
def _():
    w = wf.make_waveform(wf.example_lab_like())
    S = 505e6 / 20e-3
    out = {}
    amp, tau, beat = {}, {}, {}
    for R in (1.5, 3.0):
        scene = ms.MotionSceneConfig(w, TXC, ANT, 0.3, (mt.MotionTargetSpec(mt.StaticTrajectory(R), 1.0, 1.0),), c=C0)
        s3 = ms.simulate(scene, np.array([0.01])).stage3
        amp[R], tau[R], beat[R] = s3.amplitudes[0, 0], s3.delays_s[0, 0], -s3.frequency_offsets_hz[0, 0]
        assert beat[R] == pytest.approx(-S * 2 * R / C0, abs=8 * EPS * 2.7e9)                 # the offset is the difference of two absolute frequencies of 2.4 GHz (spacing 4.8e-7 Hz)
    out["amplitude_change_db"] = 20 * math.log10(amp[3.0] / amp[1.5])
    out["delay_ns_1p5m"], out["delay_ns_3m"] = tau[1.5] * 1e9, tau[3.0] * 1e9
    out["beat_hz_1p5m"], out["beat_hz_3m"] = -beat[1.5], -beat[3.0]
    return out


@exp("X4-3")
def _():
    return {"quarter_wavelength_mm": C0 / 2.4e9 / 4 * 1e3}


@exp("X5-1")
def _():
    sr = ms.simulate(scene_cw([STATIC4]), T_PORT)
    p10 = ms.receive(sr, rx.ReceiveAntennaConfig(10.0, F0, aperture_size_m=0.22), LAB_CHAIN)
    p13 = ms.receive(sr, rx.ReceiveAntennaConfig(10.0 * 10 ** 0.3, F0, aperture_size_m=0.22), LAB_CHAIN)
    ratio = p13.port.available_power_w / p10.port.available_power_w
    assert np.max(np.abs(ratio - 10 ** 0.3)) <= 16 * EPS * 2                                 # exactly +3 dB of power
    assert np.max(np.abs(p13.chain_result.output_power_w / p10.chain_result.output_power_w - 10 ** 0.3)) <= 16 * EPS * 2
    cg = rx.ReceiveAntennaConfig(10.0, F0, "constant_gain")
    return {"gain_step_db": 10 * math.log10(ratio[0, 0]), "amplitude_ratio": math.sqrt(ratio[0, 0]),
            "sweep_power_change_db": -10 * math.log10(cg.effective_aperture(2.6525e9) / cg.effective_aperture(2.1475e9))}


@exp("X5-2")
def _():
    n20 = rn.noise_budget(lab_chain_with(20.0), lab_noise())
    n30 = rn.noise_budget(lab_chain_with(30.0), lab_noise())
    return {"tsys_k_lna20": n20.system_noise_temperature_k, "tsys_k_lna30": n30.system_noise_temperature_k,
            "snr_change_db": 10 * math.log10(n20.system_noise_temperature_k / n30.system_noise_temperature_k),
            "output_change_db": lab_chain_with(30.0).total_gain_db - lab_chain_with(20.0).total_gain_db,
            "noise_dbm_1khz": 10 * math.log10(n20.input_noise_power_w / 1e-3)}


@exp("X5-3")
def _():
    n1 = rn.noise_budget(LAB_CHAIN, lab_noise(bw=1.0e3))
    n10 = rn.noise_budget(LAB_CHAIN, lab_noise(bw=1.0e4))
    assert n10.input_noise_power_w / n1.input_noise_power_w == pytest.approx(10.0, rel=16 * EPS)
    return {"snr_change_db": -10 * math.log10(n10.input_noise_power_w / n1.input_noise_power_w), "rms_ratio": n10.output_noise_voltage_rms_v / n1.output_noise_voltage_rms_v}


@exp("X6-1")
def _():
    r1 = run6()
    r2 = run6(mixer=mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=1.0, lo_phase_rad=0.3))
    ratio = np.abs(r2.z_v) / np.abs(r1.z_v)
    assert np.max(np.abs(ratio - 2.0)) <= 16 * EPS * 2
    assert np.allclose(np.unwrap(np.angle(r1.z_v)), np.unwrap(np.angle(r2.z_v)), rtol=0.0, atol=1e-12)        # the beat (the phase of z) does not move: only the level doubles
    return {"g": r1.voltage_conversion, "lo_doubling_db": 20 * math.log10(float(np.mean(ratio)))}


@exp("X6-2")
def _():
    e = iqm.gain_error_from_db(0.1)
    p = math.radians(1.0)
    return {"isr_db_0p1_db": iqm.image_ratio(e, 0.0).image_to_signal_ratio_db, "isr_db_1_deg": iqm.image_ratio(0.0, p).image_to_signal_ratio_db, "isr_db_both": iqm.image_ratio(e, p).image_to_signal_ratio_db}


@exp("X6-3")
def _():
    z0 = run6().z_v
    zoff = run6(iq=iqm.IQConfig(0.0, 0.0, 1e-3, -2e-3)).z_v
    shift = zoff - z0
    assert np.max(np.abs(shift - complex(1e-3, -2e-3))) <= 8 * EPS * np.max(np.abs(z0))
    return {"offset_magnitude_mv": abs(shift[0]) * 1e3}


@exp("X6-4")
def _():
    r = run6(iq=None)
    assert r.architecture == "real" and np.max(np.abs(r.if_v - run6().i_v)) <= 8 * EPS * np.max(np.abs(r.if_v))
    return {}


# ====================================================================================================== the registry tests
def _labels(block):
    return [e.label for e in T.scope_text(block).equations]


def _titles(block):
    return [d.title for d in T.scope_text(block).derivations]


def test_every_equation_and_derivation_has_a_numerical_check():
    assert set(EQ) == {e for b in ("B4", "B5", "B6") for e in _labels(b)}
    assert set(DER) == {d for b in ("B4", "B5", "B6") for d in _titles(b)}
    assert set(EXP) == {x.exp_id for b in ("B4", "B5", "B6") for x in T.EXPERIMENTS[b]}


@pytest.mark.parametrize("label", sorted(EQ))
def test_equation_against_fmcwsim(label):
    EQ[label]()


@pytest.mark.parametrize("title", sorted(DER))
def test_derivation_against_fmcwsim(title):
    DER[title]()


# ---------------------------------------------------------------------------------------------------- the text states what was checked
EQ_TOKENS = {
    "Trajectories (v > 0 means RECEDING)": [r"R(t)=R_0+v\,(t-t_{\mathrm{ref}})", r"R_m+x_r\sin\!\big(2\pi f_m(t-t_{\mathrm{ref}})+\varphi_m\big)"],
    "Velocity and acceleration of the oscillation": [r"v(t)=2\pi f_mx_r\cos(\cdot)", r"a(t)=-(2\pi f_m)^2x_r\sin(\cdot)"],
    "Retarded time (exact)": [r"c\,(t-t_r)=R(t_r)", r"\tau=2\,(t-t_r)", r"t_{tx}=t-\tau"],
    "Delay of a constant-velocity target": [r"\tau(t)=\frac{2R(t)}{c+v}"],
    "Echo-frequency factor": [r"\kappa=\frac{dt_{tx}}{dt}=\frac{1-\beta_r}{1+\beta_r}", r"\beta_r=\frac{v(t_r)}{c}", r"f_{echo}=\kappa\,f(t_{tx})"],
    "Instantaneous Doppler shift": [r"(\kappa-1)f(t_{tx})", r"-\frac{2\beta_r}{1+\beta_r}f(t_{tx})", r"-\frac{2v}{\lambda}"],
    "Echo phase of a CW signal": [r"\arg\Gamma-\frac{4\pi R(t_r)}{\lambda}"],
    "Peak figures of the oscillation": [r"v_{pk}=2\pi f_mx_r", r"f_{D,pk}\approx\frac{2v_{pk}}{\lambda}=\beta_\varphi f_m", r"\beta_\varphi=\frac{4\pi x_r}{\lambda}"],
    "Delay excursion of the oscillation": [r"\max_t\tau(t)-\frac{2R_m}{c}=\frac{2x_r}{c}"],
    "Lines of a phase-modulated echo": [r"e^{-j\beta_\varphi\sin\theta}=\sum_{k=-\infty}^{\infty}J_k(\beta_\varphi)\,e^{-jk\theta}"],
    "Echo amplitude at the radar": [r"Q_t=\frac{\mathrm{EIRP}}{4\pi R^2}", r"\sigma=|\Gamma|^2\sigma_{ref}", r"Q_b=\frac{\sigma Q_t}{4\pi R^2}", r"a_b=\sqrt{2Q_b}\propto R^{-2}"],
    "Direction and effective reflection": [r"u=(\cos el\cos az,\ \cos el\sin az,\ \sin el)", r"\Gamma_{eff}=\Gamma\sqrt{f_t(u)\,f_r(u)\,\mathrm{PLF}}"],
    "Coherent sum of echoes": [r"z=\sum_ia_ie^{-jL_i}", r"\tfrac12|z|^2=\sum_i\tfrac12a_i^2+\sum_{i\lt j}a_ia_j\cos(L_i-L_j)"],
    "Effective aperture and the two frequency laws": [r"A_{e0}(f)=\frac{\lambda^2\,G_r(f)}{4\pi}", r"A_{e0}\propto f^{-2}"],
    "Available and delivered power": [r"P_{av,i}=Q_{b,i}\,q_p\,A_{e0}(f_{echo,i})", r"P_{del,i}=q_m\,P_{av,i}"],
    "Port phasor and power": [r"b=\sum_i\sqrt{q_pA_{e0,i}}\;a_ie^{-jL_i}", r"P=\tfrac12|b|^2"],
    "Port voltage": [r"v_{port}=\sqrt{R_{ref}}\;b_{del}", r"V_{pk}=\sqrt{2PR}"],
    "One ideal stage and the cascade": [r"v_k=\sqrt{\frac{G_kR_k}{R_{k-1}}}\;e^{-j\theta_k}\,v_{k-1}", r"G_{tot,dB}=\sum_kG_{k,dB}"],
    "Noise temperature of a stage": [r"T_e=(F-1)\,T_0", r"F=10^{NF/10}", r"T_e=(L-1)\,T_p"],
    "Cascade and system temperature": [r"T_{e,tot}=\sum_k\frac{T_{e,k}}{\prod_{j\lt k}G_j}", r"T_{sys}=T_a+T_{e,tot}"],
    "Noise power and RF SNR": [r"N_{in}=k\,T_{sys}\,B_n", r"N_{out}=G_{tot}N_{in}", r"\mathrm{SNR}_{RF}=\frac{P_{av}}{k\,T_{sys}\,B_n}"],
    "Statistics of the noise envelope": [r"E|n|^2=2R_MN_{out}", r"\mathrm{Var}(I)=\mathrm{Var}(Q)=R_MN_{out}", r"V_{rms}=\sqrt{R_MN_{out}}"],
    "Budget versus one realization": [r"\frac{\mathrm{std}(\hat P_n)}{P_n}=\frac1{\sqrt{M_{eff}}}", r"M_{eff}\approx B_n\,T_{obs}"],
    "Coherent and incoherent power": [r"P_{coh}=\tfrac12\Big|\sum_ib_i\Big|^2=\sum_iP_i+\sum_{i\lt j}|b_i||b_j|\cos(\phi_i-\phi_j)", r"P_i=\tfrac12|b_i|^2"],
    "A spectral bin above the noise floor": [r"\frac{P_{bin,signal}}{P_{bin,noise}}=\mathrm{SNR}_{RF}\;B_nT_{obs}"],
    "Product identity": [r"\cos a\,\cos b=\tfrac12\big[\cos(a-b)+\cos(a+b)\big]"],
    "Mixer output": [r"v_{IF}=k_m\,v_{RF}\,v_{LO}=v_{diff}+v_{sum}", r"v_{LO}=A_{LO}\cos(\varphi_{TX}+\theta_{LO})"],
    "Difference and sum components": [r"v_{diff}=g\,\mathrm{Re}\{\tilde v\,e^{-j\theta_{LO}}\}", r"v_{sum}=g\,\mathrm{Re}\{\tilde v\,e^{j(2\varphi_{TX}+\theta_{LO})}\}"],
    "Conversion constant": [r"g=\tfrac12\,k_mA_{LO}", r"g=\sqrt{G_c\,R_{IF}/R_{RF}}"],
    "Frequencies of the mixer": [r"\Delta f=f_{TX}-f_{echo}", r"f_b=-\Delta f=-S\tau+f_D", r"f_{sum}=f_{TX}+f_{echo}"],
    "Beat of a ramp (first order)": [r"f_b=-\frac{2SR}{c}-\frac{2v}{\lambda}", r"S=\frac{B}{T_c}"],
    "Beat phase of a CW signal": [r"\arg z=\arg\Gamma-\frac{4\pi R(t_r)}{\lambda}-\Theta-\theta_{LO}"],
    "Quadrature pair": [r"z=I+jQ=a\,z_0+b\,z_0^{*}+c", r"a=\tfrac12\big[1+(1+\epsilon)e^{-j\varphi_e}\big]", r"b=\tfrac12\big[1-(1+\epsilon)e^{j\varphi_e}\big]", r"c=\gamma+j\kappa"],
    "Image ratio": [r"\frac{|b|^2}{|a|^2}", r"\frac{\epsilon^2+4(1+\epsilon)\sin^2(\varphi_e/2)}{(2+\epsilon)^2-4(1+\epsilon)\sin^2(\varphi_e/2)}", r"\frac{\epsilon^2+\varphi_e^2}{4}"],
    "The I/Q ellipse": [r"z=r\,(a\,e^{j\omega t}+b\,e^{-j\omega t})", r"r(|a|+|b|)", r"r(|a|-|b|)"],
    "The real channel": [r"I=\mathrm{Re}\,z_0=|z_0|\cos(2\pi f_bt+\phi_0)"],
}
DER_TOKENS = {
    "Retarded time, echo-frequency factor and Doppler shift": [r"\dot t_r=1/(1+\beta_r)", r"\kappa=(1-\beta_r)/(1+\beta_r)", r"2\beta_r^2f/(1+\beta_r)", r"|v|<c"],
    "Delay of a constant-velocity target": [r"\delta=R(t)/(c+v)", r"\tau_{qs}=2R(t)/c", r"-\tau_{qs}\,\beta/(1+\beta)", r"2v_{max}\delta/c"],
    "Mechanical frequency versus Doppler frequency": [r"f_D(t)=-\frac{2v(t)}{\lambda}", r"-\beta_\varphi f_m\cos\theta", r"J_1(\beta_\varphi)/J_0(\beta_\varphi)\approx\beta_\varphi/2", r"f_{D,pk}=\beta_\varphi f_m"],
    "From power density to wave amplitude": [r"Q_t=\mathrm{EIRP}/(4\pi R^2)", r"\frac{\sigma\,\mathrm{EIRP}}{(4\pi)^2R^4}", r"a=\sqrt{2Q}", r"a_b=\sqrt{2Q_b}\propto R^{-2}"],
    "Two echoes: interference": [r"Q_1+Q_2+2\sqrt{Q_1Q_2}\cos(L_1-L_2)", r"\Delta R=\lambda/4", r"\Delta R=\lambda/2"],
    "Geometry and the antenna factor": [r"\mathbf p=R\,u", r"\Gamma_{eff}=\Gamma\sqrt{f_tf_r\,\mathrm{PLF}}"],
    "From power density to port power": [r"P=Q\,A_e", r"G=4\pi A_e/\lambda^2", r"P_{av,i}=Q_{b,i}\,q_p\,A_{e0}(f_{echo,i})", r"A_{e0}\propto f^{-2}", r"20\log_{10}(2.6525/2.1475)"],
    "Voltage through a matched stage": [r"P=|v|^2/(2R)", r"|v_{out}|=\sqrt{\frac{G\,R_{out}}{R_{in}}}\;|v_{in}|", r"10^{G/10}", r"10^{G/20}"],
    "Cascade noise temperature (Friis in temperature form)": [r"T_{sys}=T_a+\sum_k\frac{T_{e,k}}{\prod_{j<k}G_j}", r"N_{out}=G_{tot}\,kT_{sys}B_n", r"T_e=(L-1)T_p", r"290+288.6+288.6/100=581.5"],
    "Coherent sum and the interference term": [r"\sum_iP_i+\sum_{i<j}|b_i||b_j|\cos(\phi_i-\phi_j)", r"P_i=\tfrac12|b_i|^2"],
    "Budget versus one seeded realization": [r"\sigma^2=s_0B_n=R_MN_{out}", r"E|z|^2=2\sigma^2", r"\mathrm{Var}(I)=\mathrm{Var}(Q)=\sigma^2", r"1/\sqrt{M_{eff}}"],
    "Why a spectral bin can stand above the noise floor": [r"\sum_k|Z_k|^2=\overline{|z|^2}", r"n_b=B_n/\Delta f=B_nT_{obs}", r"\mathrm{SNR}_{RF}\,B_nT_{obs}"],
    "Product to sum: the difference and the sum component": [r"\cos a\cos b=\frac12[\cos(a-b)+\cos(a+b)]", r"v_{diff}=gV\cos(L+\Theta+\theta_{LO})=g\,\mathrm{Re}\{\tilde ve^{-j\theta_{LO}}\}", r"\tilde v=Ve^{-j(L+\Theta)}"],
    "Beat frequency of a ramp": [r"f_{echo}=f_{TX}-S\tau", r"f_b=f_{echo}-f_{TX}=-S\tau+f_D=-\frac{2SR}{c}-\frac{2v}{\lambda}", r"\Delta f=f_{TX}-f_{echo}=-f_b"],
    "From two real branches to the widely-linear form": [r"Q_{diff}=(1+\epsilon)\,\mathrm{Re}\{z_0e^{-j(\pi/2+\varphi_e)}\}=(1+\epsilon)\,\mathrm{Im}\{z_0e^{-j\varphi_e}\}", r"x=(z_0+z_0^*)/2", r"y=(z_0-z_0^*)/(2j)"],
    "Image ratio and the shape of the I/Q ellipse": [r"1+(1+\epsilon)^2=\epsilon^2+2(1+\epsilon)=", r"(2+\epsilon)^2-2(1+\epsilon)", r"1-\cos\varphi_e=2\sin^2(\varphi_e/2)", r"\mathrm{ISR}\approx(\epsilon^2+\varphi_e^2)/4"],
    "Why one real channel cannot show the sign of the beat": [r"\cos x=\cos(-x)", r"(f_b,\phi_0)", r"(-f_b,-\phi_0)", r"|z_0|e^{j(2\pi f_bt+\phi_0)}"],
}


def test_the_text_of_each_equation_and_derivation_states_what_was_checked():
    """The numerical checks above validate a RELATION; this test ties them to the LaTeX string of the data: the relation the check evaluates must be written in the equation, so an edit of the
    formula in lab_text_b.py (a wrong exponent, a lost factor) is caught here even though the check itself does not parse LaTeX."""
    assert set(EQ_TOKENS) == set(EQ) and set(DER_TOKENS) == set(DER)
    for b in ("B4", "B5", "B6"):
        for e in T.scope_text(b).equations:
            for tok in EQ_TOKENS[e.label]:
                assert tok in e.latex, (e.label, tok)
        for d in T.scope_text(b).derivations:
            for tok in DER_TOKENS[d.title]:
                assert tok in d.body, (d.title, tok)


# ---------------------------------------------------------------------------------------------------- every number with a unit in the texts is verified or a declared input
def _printed_half_unit(token: str) -> float:
    return 0.5 * 10.0 ** (-(len(token.split(".")[1]) if "." in token else 0))


def _verified_numbers():
    st = L.default_state()
    g, t1, rxp, mxp = st.generator, st.targets.targets[0], st.rx, st.mixer
    lam_c = C0 / T.band_centre_hz(st)
    case = T.oscillation_figures(st)["t1"]
    beta = case["phase_excursion_rad"][0]
    dpk = case["peak_doppler_hz"][0]
    S = g.bandwidth_hz / g.chirp_s
    e01 = iqm.gain_error_from_db(0.1)
    ratio_j = abs(sp.jv(1, beta) / sp.jv(0, beta))
    nb20 = rn.noise_budget(lab_chain_with(20.0), lab_noise())
    nb30 = rn.noise_budget(lab_chain_with(30.0), lab_noise())
    amp_diff = 1.0 - (4.0 / (4.0 + lam_c / 4.0)) ** 2
    verified = {
        "12.04 dB": 20 * math.log10(4.0), "-12.04 dB": -20 * math.log10(4.0), "16.3 dB": -20 * math.log10(ratio_j), "-16.3 dB": 20 * math.log10(ratio_j),
        "-140.95 dBm": 10 * math.log10(nb20.input_noise_power_w / 1e-3), "17 dB": LAB_CHAIN.total_gain_db, "0.02 dB": 10 * math.log10(nb20.system_noise_temperature_k / nb30.system_noise_temperature_k),
        "0.06 Hz": dpk, "0.060 Hz": dpk, "0.0604 Hz": dpk, "0.604 Hz": 10 * dpk, "0.30 rad": beta, "0.302 rad": beta, "0.60 rad": 2 * beta, "1.5 %": 100.0 * amp_diff,
        "1.83 dB": 20 * math.log10(2.6525 / 2.1475), "10.0 ns": 2 * 1.5 / C0 * 1e9, "20.0 ns": 2 * 3.0 / C0 * 1e9, "253 Hz": S * 2 * 1.5 / C0, "505 Hz": S * 2 * 3.0 / C0,
        "288.6 K": nb20.stage_noise_temperature_k[0], "75.1 K": rn.noise_temperature_from_db(1.0), "581.5 K": nb20.system_noise_temperature_k, "578.9 K": nb30.system_noise_temperature_k,
        "31.2 mm": lam_c / 4 * 1e3, "3.77 mm/s": case["peak_speed_mps"][0] * 1e3, "37.7 mm/s": 10 * case["peak_speed_mps"][0] * 1e3, "20 ps": 2 * t1.osc_amplitude_m / C0 * 1e12,
        "6.02 dB": 20 * math.log10(2.0), "-41.2 dB": iqm.image_ratio(0.0, math.radians(1.0)).image_to_signal_ratio_db, "41.2 dB": -iqm.image_ratio(0.0, math.radians(1.0)).image_to_signal_ratio_db,
        "-44.8 dB": iqm.image_ratio(e01, 0.0).image_to_signal_ratio_db, "44.8 dB": -iqm.image_ratio(e01, 0.0).image_to_signal_ratio_db,
        "-44.7 dB": 20 * math.log10(e01) - 20 * math.log10(2.0), "39.6 dB": -iqm.image_ratio(e01, math.radians(1.0)).image_to_signal_ratio_db,
        "0.01745 rad": math.radians(1.0), "10 dB": 10.0,
        # numbers added by the fix pass (review findings ped-F02 ... F09): each is evaluated here from the lab fields and fmcwsim values, never typed twice
        "1.01 GHz": 4.0 * (g.bandwidth_hz / 2.0) / 1e9,                                   # default short window: fs = 4 x the envelope bandwidth (max |f - f_c| = B / 2)
        "-252.5 MHz": -g.bandwidth_hz / 2.0 / 1e6,                                        # the instantaneous offset of the ramp start from the band centre (+ S t0 = 505 Hz, far below the printed digits)
        "986 kHz": 1.01e9 / 1024 / 1e3,                                                   # 1 / T_obs of 1024 samples at 1.01 GHz
        "0.054 Hz": 2.0 * case["peak_speed_mps"][0] * g.f0_hz / C0,                       # the exact Doppler peak at the LOWEST carrier of the ramp
        "0.067 Hz": 2.0 * case["peak_speed_mps"][0] * g.f_max_hz / C0,                    # ... and at the highest
        "0.505 Hz": S * 2.0 * t1.osc_amplitude_m / C0,                                    # the delay modulation of the beat: S x the half delay swing 2 x_r / c
        "14.3 mm": brentq(lambda b: sp.jv(0, b) - sp.jv(1, b), 1.0, 2.0) * lam_c / (4.0 * math.pi) * 1e3,   # x_r at which J1 = J0 (beta = 1.435 rad) at the band centre
        "10.5 %": 100.0 * (g.f_max_hz / T.band_centre_hz(st) - 1.0),                      # the carrier variation of the ramp about the band centre
        "82 Hz": 1.0 / L.default_state("scaled_educational").generator.t_rep_s,          # the ramp repetition rate of the scaled opening scene (VAL2 round 2, ped-recheck-F01); 81.6 Hz rounds to 82
        "50 Hz": 1.0 / g.t_rep_s,"-250 Hz": -round(S * 2 * 1.5 / C0 * g.t_rep_s) / g.t_rep_s,   # repetition rate; the comb tooth nearest to -S tau
        "40 ms": 2.0 * g.chirp_s * 1e3, "62.5 mm": lam_c / 2 * 1e3,
        "-9.6 Hz": -2.0 * 0.6 / lam_c,                                                    # f_D of the constant-velocity example of X6-2 / X6-3
        "2.236 mV": math.hypot(1.0, 2.0),                                                 # |1 mV + j(-2 mV)|
    }
    inputs = {                                                                              # configuration values, defaults or limits of the laboratory (not results)
        "2.1475 GHz": g.f0_hz / 1e9, "2.6525 GHz": g.f_max_hz / 1e9, "505 MHz": g.bandwidth_hz / 1e6, "20 ms": g.chirp_s * 1e3, "2.4 GHz": T.band_centre_hz(st) / 1e9,
        "3 mm": t1.osc_amplitude_m * 1e3, "0.2 Hz": t1.osc_frequency_hz,
        "30 mm": L.default_state("scaled_educational").targets.targets[0].osc_amplitude_m * 1e3,       # the SCALED scene's own amplitude (VAL fix ped-VAL-04: the sentence names its scale)
        "1 kHz": rxp.noise_bandwidth_hz / 1e3, "290 K": rxp.antenna_temperature_k, "50 ohm": rxp.reference_impedance_ohm,
        "2 kHz": st.record.fs_hz / 1e3,                                                     # the record sampling rate of the default scene (samples per beat cycle of the I/Q plane, ped-fc-F06r)
        "1000 m/s": L.C_SCALED, "20 dB": rxp.lna_gain_db, "-3 dB": -rxp.cable_loss_db, "3 dB": rxp.lna_noise_figure_db, "40 dB": iqm.GAIN_MISMATCH_DB_MAX,
        "200 ohm": 200.0, "30 dB": 30.0, "2 Hz": 2.0, "1 dB": 1.0, "0.1 dB": 0.1, "6 dB": 6.0, "0 dB": 0.0, "1 degree": 1.0, "90 degrees": 90.0, "0 Hz": 0.0, "1 mV": 1.0, "-2 mV": -2.0, "0.6 m/s": 0.6,
    }
    return verified, inputs


def test_every_number_with_a_unit_in_the_texts_is_verified_or_a_declared_input():
    pat = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s?(dB|dBm|Hz|kHz|MHz|GHz|mm/s|m/s|mm|rad|K|ps|ns|mV|ms|W|ohm|degrees?|%)(?![A-Za-z])")
    verified, inputs = _verified_numbers()
    seen = set()
    for b in ("B4", "B5", "B6"):
        for s in (x for x in _all_text(b)):
            for m in pat.finditer(s):
                tok = m.group(0)
                seen.add(tok)
                assert tok in verified or tok in inputs, f"{b}: the number {tok!r} is neither verified against fmcwsim nor a declared input: {s[:90]}"
    for tok in sorted(seen):
        if tok in verified:
            printed = float(pat.match(tok).group(1))
            assert abs(verified[tok] - printed) <= _printed_half_unit(pat.match(tok).group(1)) * (1 + 1e-9) + 1e-12, (tok, verified[tok])
        else:
            printed = float(pat.match(tok).group(1))
            assert abs(inputs[tok] - printed) <= 1e-9 * max(1.0, abs(printed)), (tok, inputs[tok])
    assert len(seen) >= 55                                                                  # the scan really found the numbers of the texts
    # the other numeric statements of the texts
    allt = " ".join(s for b in ("B4", "B5", "B6") for s in _all_text(b))
    for m in re.finditer(r"\bx(\d+(?:\.\d+)?)\b", allt):
        assert float(m.group(1)) in (50.1, 7.08), m.group(0)                                # power and voltage factors of the 17 dB chain
    assert abs(10 ** 1.7 - 50.1) < 0.05 and abs(10 ** 0.85 - 7.08) < 0.005
    assert "8 DFT bins" in allt and rnt.MIN_BAND_BINS == 8
    assert "1.41" in allt and abs(math.sqrt(2.0) - 1.41) < 0.005                             # +3 dB of power is x1.41 in amplitude


def _half_unit_of_last_digit(printed: float) -> float:
    """The announced numbers are printed to the number of decimals of their literal: the engine value must ROUND to the printed one, i.e. differ by at most half a unit of the last printed digit."""
    s = repr(float(printed))
    assert "e" not in s
    return 0.5 * 10.0 ** (-len(s.split(".")[1]))


@pytest.mark.parametrize("exp_id", sorted(EXP))
def test_experiment_numbers_against_fmcwsim(exp_id):
    got = EXP[exp_id]()
    block = {"X4": "B4", "X5": "B5", "X6": "B6"}[exp_id[:2]]
    x = next(e for e in T.EXPERIMENTS[block] if e.exp_id == exp_id)
    assert set(got) == {n for n, _, _ in x.numbers}, (exp_id, set(got) ^ {n for n, _, _ in x.numbers})
    for name, want, unit in x.numbers:
        assert abs(got[name] - want) <= _half_unit_of_last_digit(want) * (1 + 1e-9), (exp_id, name, got[name], want)


def test_the_rounding_rule_of_the_announced_numbers_is_strict():
    assert _half_unit_of_last_digit(0.0604) == pytest.approx(5e-5) and _half_unit_of_last_digit(581.5) == pytest.approx(0.05) and _half_unit_of_last_digit(-12.04) == pytest.approx(5e-3)
    assert abs(0.0604 - 0.0620) > _half_unit_of_last_digit(0.0604)                              # a wrong announced number would fail

def test_the_units_of_the_unit_tables_are_the_units_of_the_engine():
    from fmcwsim import stage3 as s3
    first = lambda s: s.split(" (")[0]
    want = {
        ("B4", r"a_b"): s3.UNITS["amplitudes"], ("B4", r"\mathrm{EIRP},\ Q_t,\ Q_b"): f"{s3.UNITS['eirp_w']}, {s3.UNITS['power_densities']}", ("B4", r"R(t)"): "m", ("B4", r"v=dR/dt"): mt.SOLUTION_UNITS["velocity_mps"],
        ("B4", r"\kappa"): mt.SOLUTION_UNITS["kappa"], ("B4", r"\tau"): mt.SOLUTION_UNITS["delay_s"], ("B4", r"f_m"): "Hz", ("B4", r"\varphi_m"): "rad", ("B4", r"\beta_\varphi"): "rad",
        ("B5", r"A_{e0}"): rx.UNITS["effective_aperture_m2"], ("B5", r"P_{av},\ P_{del}"): rx.UNITS["available_power_w"], ("B5", r"B_n"): first(rn.UNITS["noise_bandwidth_hz"]),
        ("B5", r"T_e,\ T_{sys}"): rn.UNITS["system_noise_temperature_k"], ("B5", r"N_{in},\ N_{out}"): rn.UNITS["input_noise_power_w"], ("B5", r"b"): first(rx.UNITS["available_phasor"]),
        ("B5", r"k"): "J/K",
        ("B6", r"k_m"): mx.UNITS["k_m_per_v"], ("B6", r"v_{LO},\ A_{LO},\ \theta_{LO}"): "V, V, rad", ("B6", r"\gamma,\ \kappa"): "V", ("B6", r"\epsilon,\ \varphi_e"): "1, rad",
        ("B6", r"G_c,\ R_{IF},\ R_{RF}"): "1, ohm, ohm", ("B6", r"S,\ \tau,\ f_D"): "Hz/s, s, Hz",
    }
    rows = {(b, u.symbol): u.unit for b in ("B4", "B5", "B6") for u in T.scope_text(b).units}
    for key, unit in want.items():
        assert key in rows, key
        assert rows[key] == unit, (key, rows[key], unit)
    # the units of the I/Q symbols are those of iq.UNITS (the first word of the engine string)
    assert first(iqm.UNITS["gain_error"]) == "1" and first(iqm.UNITS["phase_error_rad"]) == "rad" and first(iqm.UNITS["dc_offset_i_v"]).split(" ")[0] == "V"
