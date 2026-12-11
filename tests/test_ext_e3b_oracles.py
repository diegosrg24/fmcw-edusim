"""E3b -- oracles (a) static / constant velocity vs stage3.simulate, (b) oscillation with x_r = 0 vs static, (c) heterogeneous
scene linearity and order, (d) independent 60-digit check of the oscillating-target delay, amplitude, frequency offset and lag
at sample instants (and of the derived bounds), (f) the 0.2 Hz laboratory case over >= 2 periods. SYNTHETIC.

References: the ACCEPTED Stage 3 modules (stage3.simulate; limiting cases), the 60-digit oracle of
tests/test_ext_e3a_oracle_lib.py (Illinois root of the retarded-time equation, mpmath at the exact binary inputs, no code
shared with the modules under test), closed-form chirp / CW phases evaluated in mpmath, cmath. Every tolerance is derived next
to its use (or the comparison is bitwise because the same functions are called on the same arguments).
"""
import cmath
import dataclasses
import math
from fractions import Fraction as F

import mpmath as mp
import numpy as np
import pytest

from fmcwsim import antenna as an
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import stage3 as s3
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf
from test_ext_e3a_oracle_lib import osc_state

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
C0 = tg.C0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)          # EXAMPLE values (NB-B1 chain)
ANT = an.AntennaConfig(20.0, 0.8)
A_IN = 0.3
SAW = wf.make_waveform(wf.example_lab_like())                        # sawtooth 2.1475 GHz + 505 MHz in 20 ms (EXAMPLE)
SAW_IDLE = wf.SawtoothFMCW(2.1475e9, 505e6, 2.0 ** -6, 2.0 ** -8)
TRI = wf.TriangleFMCW(2.1475e9, 505e6, 20e-3)
SFCW = wf.example_sfcw_band_matched()
CW = wf.CWWaveform(2.4e9)
MS = mt.MotionTargetSpec
STATIC, CV, OSC = mt.StaticTrajectory, mt.ConstantVelocityTrajectory, mt.SinusoidalTrajectory

WAVES = [("cw", CW, None), ("saw_vco", SAW, "vco"), ("saw_reset", SAW, "reset"), ("saw_idle", SAW_IDLE, "vco"),
         ("tri", TRI, "vco"), ("sfcw_cont", SFCW, "continuous"), ("sfcw_reset", SFCW, "reset"),
         ("sfcw_coh", SFCW, "coherent")]
BASE_T = {"cw": (0.0031, 0.0123), "saw": (0.0031, 0.0123), "saw_idle": (0.0031, 0.0123), "tri": (0.0123, 0.0231),
          "sfcw": (6.1e-4 + 1.1e-4, 99 * 2e-4 + 1.3e-4)}


def cfg(w, targets, model=None, **kw):
    return ms.MotionSceneConfig(w, TXC, ANT, A_IN, tuple(targets), phase_model=model, **kw)


def instants(name, w):
    key = name.split("_")[0] if name.split("_")[0] in BASE_T else name
    key = "saw_idle" if name == "saw_idle" else key
    t = list(BASE_T[key]) + [0.5071 + (0.0 if key == "cw" else 0.0)]
    if not isinstance(w, wf.CWWaveform):
        P = float(w.T_rep)
        step = float(w.T_step) if isinstance(w, wf.SteppedFrequencyWaveform) else P
        t += [0.0, step, P, 1.0 + 0.0031 if key != "sfcw" else 1.0 + 7.2e-4]   # exact segment boundaries + a later repetition
    return np.array(t)


def same_stage3(a, b, skip=()):
    for f in dataclasses.fields(a):
        if f.name in skip:
            continue
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert x.shape == y.shape and np.array_equal(x, y, equal_nan=True), f.name
        else:
            assert x == y, f.name


def cv_static_specs():
    return [MS(CV(1.5, 0.5), 1.0, 1.0), MS(CV(1.62, -0.3, 0.1), 0.7 * cmath.exp(1j), 2.0),
            MS(STATIC(2.31), 0.4 * cmath.exp(-2j), 0.5), MS(STATIC(1.5, 0.2), 0.9 * cmath.exp(0.3j), 1.0),
            MS(CV(1.5, 0.5), 1.0, 1.0)]                                    # a duplicate of the first target


# --------------------------------------------------------------------------- (a) static / constant velocity vs Stage 3.6
@pytest.mark.parametrize("name,w,model", WAVES)
@pytest.mark.parametrize("exclude", [True, False])
def test_a_static_and_constant_velocity_reproduce_stage36_field_for_field(name, w, model, exclude):
    c = cfg(w, cv_static_specs(), model)
    t = instants(name, w)
    ours = ms.simulate(c, t, exclude_uncertain=exclude)
    ref = s3.simulate(c.stage3_config(), t, exclude_uncertain=exclude)
    # same objects, same operations, same canonical summation order: the tolerance is ZERO (bitwise, NaN positions equal)
    same_stage3(ref, ours.stage3)
    if not isinstance(w, wf.CWWaveform):
        assert ref.uncertain.any(), "the instants must include masked (boundary) instants"
    assert ours.oscillating_indices == () and ours.error_bound_status.startswith("DERIVED")
    assert np.all(np.isfinite(ours.stage3.error_bound[~ours.stage3.uncertain]))
    assert np.all(np.isnan(ours.stage3.error_bound[ours.stage3.uncertain]))


@pytest.mark.parametrize("v", [-12.0, 0.3, 250.0])
def test_a_single_constant_velocity_target_with_large_t_ref_and_t(v):
    c = cfg(SAW, [MS(CV(3.0e5, v, 123.0), 0.6 * cmath.exp(0.7j), 3.0)], "vco")
    t = np.array([0.0031 + 4.0e3, 0.0123 + 50.0, 2.0e4 + 0.0171])
    same_stage3(s3.simulate(c.stage3_config(), t), ms.simulate(c, t).stage3)


def test_a_delay_error_bound_of_static_and_cv_rows_is_the_stage35_margin():
    from fmcwsim import moving_scene as mvs
    from fmcwsim import moving_target as mv
    from fmcwsim import tx_chain as ch
    c = cfg(SAW, cv_static_specs(), "vco")
    t = instants("saw_vco", SAW)
    r = ms.simulate(c, t)
    chain = ch.TransmitChain(SAW, TXC, ANT, A_IN)
    for j, sp in enumerate(c.targets):
        p = sp.as_moving_point_target()
        sc = mvs.MovingScene(chain, [(p, sp.rcs_ref_m2)])
        tau = np.asarray(sc.echoes[0].delay(t))
        np.testing.assert_array_equal(r.delay_error_bound_s[j], sc._dtau(0, t, tau))


# --------------------------------------------------------------------------- (b) x_r = 0 equals static
@pytest.mark.parametrize("name,w,model", WAVES)
def test_b_zero_amplitude_oscillation_equals_the_static_target(name, w, model):
    gam = 0.6 * cmath.exp(0.4j)
    osc = MS(OSC(1.5, 0.0, 0.2, 0.3, 1.0), gam, 2.0)
    stat = MS(STATIC(1.5), gam, 2.0)
    other = MS(CV(2.1, 0.2), 0.5, 1.0)
    t = np.array(BASE_T[name.split("_")[0] if name != "saw_idle" else "saw_idle"] + (0.5071,))
    a = ms.simulate(cfg(w, [osc, other], model), t)
    b = ms.simulate(cfg(w, [stat, other], model), t)
    # same delay (E3a closed form), same operations in the accepted chain: bitwise in every signal field
    same_stage3(a.stage3, b.stage3, skip=("config", "error_bound"))
    assert a.oscillating_indices == (0,) and b.oscillating_indices == ()
    # the oscillating scene reports NaN (NOT_EVALUATED) where the static scene has a derived bound
    assert np.all(np.isnan(a.stage3.error_bound)) and np.all(np.isfinite(b.stage3.error_bound[~b.stage3.uncertain]))
    assert a.error_bound_status.startswith("NOT_EVALUATED") and b.error_bound_status.startswith("DERIVED")
    assert a.stage3.error_bound.shape == t.shape


# --------------------------------------------------------------------------- (c) linearity and order, heterogeneous scene
def hetero():
    return [MS(CV(1.5, 0.5), 1.0, 1.0), MS(OSC(1.62, 0.02, 0.2, 0.4), 0.7 * cmath.exp(1j), 2.0),
            MS(STATIC(2.31), 0.4 * cmath.exp(-2j), 0.5), MS(OSC(1.1, 0.003, 0.2, 1.0, 0.5), 0.9, 1.0),
            MS(CV(3.0, -0.7, 0.3), 0.3 * cmath.exp(2.5j), 4.0)]


@pytest.mark.parametrize("name,w,model", [x for x in WAVES if x[0] in ("cw", "saw_vco", "tri", "sfcw_coh")])
def test_c_coherent_sum_is_the_sum_of_the_single_target_phasors(name, w, model):
    specs = hetero()
    t = np.array(BASE_T[name.split("_")[0] if name != "saw_idle" else "saw_idle"] + (0.5071, 3.3))
    full = ms.simulate(cfg(w, specs, model), t, exclude_uncertain=False)
    singles = [ms.simulate(cfg(w, [s], model), t, exclude_uncertain=False) for s in specs]
    N = len(specs)
    # per-target arrays: row j of the full scene IS the single-target scene (same functions, same arguments): bitwise
    for fld in ("delays_s", "reflection_ranges_m", "frequency_offsets_hz", "amplitudes", "power_densities", "phase_lags_rad"):
        got = getattr(full.stage3, fld)
        for j in range(N):
            np.testing.assert_array_equal(got[j], getattr(singles[j].stage3, fld)[0], err_msg=f"{fld}[{j}]")
    zs = np.array([s.stage3.phasor for s in singles])
    a = np.asarray(full.stage3.amplitudes)
    # the scene phasor is the sum of the per-target phasors; only the ORDER and rounding of the N - 1 complex additions differ:
    # each addition errs by <= eps |partial sum| (|re|, |im| each eps/2 relative), partial sums <= sum a -> (N - 1) eps sum a;
    # factor 2 for safety
    tol = 2.0 * (N - 1) * EPS * np.sum(a, axis=0)
    assert np.all(np.abs(full.stage3.phasor - np.sum(zs, axis=0)) <= tol)
    # independent direct summation (cmath) of a_i exp(-j L_i) from the per-target arrays of the result
    L = full.stage3.phase_lags_rad
    ref = np.array([sum(a[j, k] * cmath.exp(-1j * L[j, k]) for j in range(N)) for k in range(len(t))])
    assert np.all(np.abs(full.stage3.phasor - ref) <= tol + 4 * EPS * np.sum(a, axis=0))
    # power relations: Q_coh = |z|^2 / 2 = Q_inc + interference; Q_inc = sum_i Q_b,i = sum_i a_i^2 / 2
    z = full.stage3.phasor
    S = np.sum(a, axis=0) ** 2 / 2
    np.testing.assert_allclose(full.stage3.coherent_power_density, np.abs(z) ** 2 / 2, rtol=4 * EPS, atol=0)
    np.testing.assert_allclose(full.stage3.incoherent_power_density, np.sum(a ** 2, axis=0) / 2,
                               rtol=(N + 4) * EPS, atol=0)
    # N^2 products with <= 4 eps relative error each and N^2 additions: <= 8 N^2 eps (sum a)^2 / 2
    assert np.all(np.abs(full.stage3.coherent_power_density - full.stage3.incoherent_power_density
                         - full.stage3.interference_term) <= 8 * N * N * EPS * S)


def test_c_amplitude_of_the_oscillating_target_is_the_range_equation_at_the_reflection_range():
    # closed form independent of the scene: a = sqrt(2 sigma EIRP) / (4 pi R_refl^2), R_refl = c delta (60-digit root)
    from fmcwsim import tx_chain as ch
    eirp = ch.TransmitChain(CW, TXC, ANT, A_IN).budget().eirp
    gam, rcs = 0.7 * cmath.exp(1j), 2.0
    sp = MS(OSC(1.5, 0.3, 0.2, 0.4, 0.2), gam, rcs)
    t = np.array([0.0, 0.7, 1.9, 2.6, 4.1, 123.456])
    r = ms.simulate(cfg(CW, [sp]), t)
    tr = sp.trajectory
    sigma = abs(gam) ** 2 * rcs
    for k, tk in enumerate(t):
        st = osc_state(tr.range_mean_m, tr.amplitude_m, tr.frequency_hz, tr.phase_rad, tr.t_ref_s, float(tk), C0)
        with mp.workdps(60):
            Rr = mp.mpf(st["R_r"].numerator) / mp.mpf(st["R_r"].denominator)
            a = mp.sqrt(2 * mp.mpf(sigma) * mp.mpf(eirp)) / (4 * mp.pi * Rr ** 2)
        # relative error of a: 2 dR/R (dR = c * 32 eps range_scale / (c - vmax)) + 12 eps arithmetic (sphere, two
        # divisions, product, 2 *, sqrt, each <= eps/2, a few more for the chain EIRP and the sqrt of a square)
        dR = C0 * 32 * EPS * tr.range_scale / (C0 - tr.max_speed)
        tol = 2 * dR / float(Rr) + 12 * EPS
        assert abs(float(r.stage3.amplitudes[0, k]) / float(a) - 1) <= tol, tk
    # the amplitude is NOT the one at the reception range: the two differ by 2 (R(t) - R(t_r)) / R, which this scene resolves
    # only in a scaled scene (see (f)); here the modulation is below 1e-8 and the test above is the exact one.


# --------------------------------------------------------------------------- (d) 60-digit oracle: delay, offset, lag
def _mp(fr: F):
    return mp.mpf(fr.numerator) / mp.mpf(fr.denominator)


def _wrap(x):
    return x - 2 * mp.pi * mp.nint(x / (2 * mp.pi))


def _state(sp, t, c=C0):
    tr = sp.trajectory
    return osc_state(tr.range_mean_m, tr.amplitude_m, tr.frequency_hz, tr.phase_rad, tr.t_ref_s, float(t), c)


def _psi_cw(f0, st):
    with mp.workdps(60):
        return 4 * mp.pi * mp.mpf(f0) * _mp(st["delta"])               # 2 pi f0 tau, tau = 2 delta


def _psi_saw(w, st, t):
    """psi = P(x) - P(x - tau) = 2 pi [f0 tau + S tau x - S tau^2 / 2] for x - tau in the same ramp; x = t - n T_rep exact."""
    with mp.workdps(60):
        T, B, Tc, f0 = (mp.mpf(float(v)) for v in (w.T_rep, w.cfg.B, w.cfg.Tc, w.cfg.f0))
        S = B / Tc
        tt = mp.mpf(float(t))
        x = tt - mp.floor(tt / T) * T
        tau = 2 * _mp(st["delta"])
        assert x - tau > 0 and x < Tc
        return 2 * mp.pi * (f0 * tau + S * tau * x - S * tau * tau / 2)


def _check_delay_and_lag(res, j, sp, t, psi_fn, phi0=0.0):
    gam = sp.reflection
    arg = cmath.phase(gam)
    delay_bound = res.delay_error_bound_s[j]
    lag_bound = res.phase_lag_error_bound_rad[j]
    tr = sp.trajectory
    worst_lag = 0.0
    for k, tk in enumerate(t):
        st = _state(sp, tk)
        tau_or = 2 * _mp(st["delta"])
        with mp.workdps(60):
            e_tau = abs(mp.mpf(float(res.stage3.delays_s[j, k])) - tau_or)
        # (1) delay within the derived E3a budget AND the reported per-instant bound is that budget
        assert float(e_tau) <= delay_bound[k], (tk, float(e_tau), delay_bound[k])
        assert delay_bound[k] == 64.0 * EPS * tr.range_scale / (C0 - tr.max_speed)
        # (2) reflection range = c delta
        with mp.workdps(60):
            e_R = abs(mp.mpf(float(res.stage3.reflection_ranges_m[j, k])) - mp.mpf(C0) * _mp(st["delta"]))
        assert float(e_R) <= C0 * delay_bound[k] / 2
        # (3) the lag L = psi - arg Gamma: oracle psi, then the final float subtraction adds eps |L| / 2 (-> eps |L|)
        psi = psi_fn(st, tk)
        L = float(res.stage3.phase_lags_rad[j, k])
        with mp.workdps(60):
            e_L = abs(mp.mpf(L) - (psi - mp.mpf(arg)))
        assert math.isfinite(lag_bound[k])
        assert float(e_L) <= lag_bound[k] + EPS * abs(L), (tk, float(e_L), lag_bound[k])
        worst_lag = max(worst_lag, float(e_L) / (lag_bound[k] + EPS * abs(L)))
    return worst_lag


@pytest.mark.parametrize("phi0", [0.0, 0.9])
def test_d_laboratory_cw_lag_delay_and_bounds_against_60_digit_oracle(phi0):
    case = mt.laboratory_oscillation_case(phase_rad=0.7, t_ref_s=0.3)
    sp = MS(case.spec.trajectory, 0.8 * cmath.exp(0.4j), 1.0)
    t = np.array([0.0, 0.37, 1.9, 3.3, 12.5, 1e3 + 0.123, 1e4 + 0.77, 1e5 + 0.3, -17.25])
    res = ms.simulate(cfg(CW, [sp], phi0=phi0), t)
    f0 = 2.4e9
    ratio = _check_delay_and_lag(res, 0, sp, t, lambda st, tk: _psi_cw(f0, st))
    assert ratio <= 1.0
    # the bound is not vacuous against the 0.3 rad signal of the case: < 1e-10 rad
    assert np.nanmax(res.phase_lag_error_bound_rad) < 1e-10
    assert res.bound_status[0].startswith("DERIVED")


def test_d_laboratory_cw_frequency_offset_against_oracle():
    sp = MS(OSC(1.5, 3e-3, 0.2, 0.7, 0.3), 1.0)
    t = np.linspace(0.0, 10.0, 41)
    res = ms.simulate(cfg(CW, [sp]), t)
    tr = sp.trajectory
    f0 = 2.4e9
    for k, tk in enumerate(t):
        st = _state(sp, tk)
        with mp.workdps(60):
            off_or = (1 - _mp(st["kappa"])) * mp.mpf(f0)                    # f(t) - f_echo = (1 - kappa) f0 for CW
        beta = tr.max_speed / C0
        # rounding of (1-b)/(1+b), 2b/(1+b) and the product: <= 8 eps |off|; the reduced mechanical phase 2 pi q (q in [0, 1)\n        # with error <= 2 eps) and cos carry an ABSOLUTE error <= 2 pi 3 eps + eps ~ 24 eps rad, so near a zero of v the offset\n        # errs by up to 24 eps x its peak 2 beta_max f0 (observed ~ 0.02 of this); delay error moves v(t_r) by a_max delta_err:
        # d rate = 2 a_max delta_err / c (derivative of 2b/(1+b) <= 2); times f0
        tol = 8 * EPS * abs(float(off_or)) + 24 * EPS * 2 * f0 * beta + f0 * 2 * tr.max_acceleration * (32 * EPS * tr.range_scale / (C0 - tr.max_speed)) / C0
        assert abs(float(res.stage3.frequency_offsets_hz[0, k]) - float(off_or)) <= tol + 1e-300
        assert abs(float(off_or)) <= 2 * f0 * beta * 1.0001


@pytest.mark.parametrize("model", ["vco", "reset"])
def test_d_sawtooth_lag_against_60_digit_oracle(model):
    sp = MS(OSC(1.5, 0.3, 0.2, 0.4, 0.2), 0.8 * cmath.exp(-0.3j), 1.0)       # large amplitude: delay varies by ~2 ns
    t = np.array([0.0031, 0.0123, 0.0171, 7 * 0.02 + 0.0123, 1.0 + 0.0031, 1000.0 + 0.0123, 50000 * 0.02 + 0.0171])
    res = ms.simulate(cfg(SAW, [sp], model, phi0=0.6), t)
    assert not res.stage3.uncertain.any()
    ratio = _check_delay_and_lag(res, 0, sp, t, lambda st, tk: _psi_saw(SAW, st, tk))
    assert ratio <= 1.0
    # the 3.3 psi budget is deliberately generous (16 eps 2 pi f_max (T_rep + tau)): about 1e-6 rad here; still far below the
    # 2 pi f0 d(tau) = 0.6 rad... signal scale of a 0.3 m excursion at 2.1 GHz is ~ 90 rad
    assert np.nanmax(res.phase_lag_error_bound_rad) < 1e-5


def test_d_bound_status_not_evaluated_where_not_derived():
    specs = [MS(OSC(1.5, 0.01, 0.2)), MS(CV(1.5, 0.3)), MS(STATIC(2.0))]
    t = np.array([0.0123, 0.0231])
    for w in (TRI, SAW_IDLE):
        r = ms.simulate(cfg(w, specs, "vco"), t)
        assert np.all(np.isnan(r.phase_lag_error_bound_rad)) and all(s.startswith("NOT_EVALUATED") for s in r.bound_status)
        assert "slope-mismatch" in r.bound_status[0]
        assert np.all(np.isfinite(r.delay_error_bound_s))               # the delay bound exists for every waveform
    r = ms.simulate(cfg(SAW, specs, "vco"), t)
    assert np.all(np.isfinite(r.phase_lag_error_bound_rad[0])) and np.all(np.isnan(r.phase_lag_error_bound_rad[1:]))
    assert r.bound_status[0].startswith("DERIVED") and r.bound_status[1].startswith("NOT_EVALUATED")
    # SFCW (all models) is evaluated
    for model in ("continuous", "reset", "coherent"):
        r = ms.simulate(cfg(SFCW, specs, model), np.array(BASE_T["sfcw"]))
        assert np.all(np.isfinite(r.phase_lag_error_bound_rad[0]))


def test_d_sfcw_lag_bound_covers_the_sampled_oscillation_against_an_in_step_oracle():
    # SFCW continuous model, instants inside a step with x - tau in the same step: psi = 2 pi f_k tau (constant frequency of
    # step k) EXACTLY, f_k = f0 + k df, tau = 2 delta (60-digit)
    w = SFCW
    sp = MS(OSC(1.5, 0.3, 0.2, 0.4), 1.0)
    ts = np.array([0.0 * 2e-4 + 7.0e-5, 5 * 2e-4 + 1.0e-4, 37 * 2e-4 + 1.3e-4, 99 * 2e-4 + 1.3e-4])
    ks = [0, 5, 37, 99]
    res = ms.simulate(cfg(w, [sp], "continuous"), ts)
    f0, df = float(w.f0), float(w.df)
    for k, (tk, kk) in enumerate(zip(ts, ks)):
        st = _state(sp, tk)
        with mp.workdps(60):
            psi = 2 * mp.pi * (mp.mpf(f0) + kk * mp.mpf(df)) * 2 * _mp(st["delta"])
            e = abs(mp.mpf(float(res.stage3.phase_lags_rad[0, k])) - psi)
        # the continuous model accumulates phase over the steps: psi = P(x) - P(x - tau) with both in step k only gives
        # 2 pi f_k tau; compare within the bound (it also holds the in-step identity)
        assert float(e) <= res.phase_lag_error_bound_rad[0, k] + EPS * abs(float(res.stage3.phase_lags_rad[0, k])), (k, float(e))


# --------------------------------------------------------------------------- (f) 0.2 Hz laboratory case, >= 2 periods
def test_f_laboratory_phasor_phase_is_minus_4pi_R_over_lambda_up_to_the_retarded_time_correction():
    case = mt.laboratory_oscillation_case(phase_rad=0.7, t_ref_s=0.3)
    gam = 0.8 * cmath.exp(0.4j)
    sp = MS(case.spec.trajectory, gam, 1.0)
    c = cfg(case.cw_waveform(), [sp])
    t = np.linspace(0.0, 12.0, 481)                                   # 2.4 periods of 5 s; T_s = 25 ms << lambda/(4 v) = 8.3 s
    assert t[-1] - t[0] >= 2 * case.period_s and (t[1] - t[0]) < case.max_slow_time_period_s
    r = ms.simulate(c, t)
    z = r.stage3.phasor[...]
    ang = np.angle(z)
    f0 = case.carrier_hz
    lam = case.c / f0
    arg = cmath.phase(gam)
    tr = sp.trajectory
    err_max = 0.0
    corr_max = 0.0
    for k, tk in enumerate(t):
        st = _state(sp, tk)
        with mp.workdps(60):
            Rt, Rr = _mp(st["R_t"]), _mp(st["R_r"])
            ref_t = mp.mpf(arg) - 4 * mp.pi * Rt / mp.mpf(lam)                 # arg Gamma - 4 pi R(t) / lambda
            ref_r = mp.mpf(arg) - 4 * mp.pi * Rr / mp.mpf(lam)                 # ... at the reflection instant (exact CW)
            eps_t = _wrap(mp.mpf(float(ang[k])) - ref_t)
            eps_r = _wrap(mp.mpf(float(ang[k])) - ref_r)
            pred = 4 * mp.pi * (Rt - Rr) / mp.mpf(lam)                         # the derived correction
        # lambda = c / f0 of the exact binary inputs; the exact CW relation psi = 4 pi f0 delta -> same as R_r / lambda since
        # R_r = c delta; the two differ only by lambda's own rounding, covered by 4 eps * 151 rad
        tol = r.phase_lag_error_bound_rad[0, k] + 16 * EPS * math.pi + 8 * EPS * 160
        assert abs(float(eps_r)) <= tol, (tk, float(eps_r), tol)
        assert abs(float(eps_t - pred)) <= tol
        err_max = max(err_max, abs(float(eps_t)))
        corr_max = max(corr_max, abs(float(pred)))
    # the derived correction bound 4 pi v_max delta_max / lambda, delta <= R_scale / (c - vmax)
    delta_max = tr.range_scale / (C0 - tr.max_speed)
    bound = 4 * math.pi * tr.max_speed * delta_max / lam
    assert corr_max <= bound * 1.0001 and err_max <= bound * 1.0001 + 1e-11
    # and it is really there: the phase follows R(t_r), not R(t) (correction ~1.9e-9 rad >> the 1.2e-12 rad numerical bound)
    assert corr_max >= 0.5 * bound and bound > 100 * np.nanmax(r.phase_lag_error_bound_rad)
    # unwrapped over the 2.4 periods the phase tracks -4 pi R(t) / lambda to within the correction
    ref_unw = arg - 4 * math.pi * np.asarray([float(_mp(_state(sp, tk)["R_t"])) for tk in t]) / lam
    # reduce the huge common phase (151 rad) in mp-free float form: compare modulo 2 pi through the unwrapped increments
    d = np.unwrap(ang) - np.unwrap(np.angle(np.exp(1j * ref_unw)))
    assert np.max(np.abs(d - d[0])) <= bound * 2.0001 + 1e-10


def test_f_scaled_scene_resolves_the_retarded_time_correction_to_first_and_second_order():
    # c = 1000 m/s, CW 1000 Hz (lambda = 1 m), R_mean = 400 m, x_r = 0.8 m, f_m = 0.2 Hz: delta ~ 0.4 s, the correction is
    # radians. 60-digit oracle for the exact value; Taylor-Lagrange for the orders.
    c_s, f0 = 1000.0, 1000.0
    sp = MS(OSC(400.0, 0.8, 0.2, 0.3), 1.0)
    cf = ms.MotionSceneConfig(wf.CWWaveform(f0), None, None, 1.0, (sp,), c=c_s)
    t = np.linspace(0.0, 12.0, 241)
    r = ms.simulate(cf, t)
    g = ms.ground_truth(cf, t)
    lam = c_s / f0
    tr = sp.trajectory
    ang = np.angle(r.stage3.phasor)
    worst, worst1 = 0.0, 0.0
    for k, tk in enumerate(t):
        st = _state(sp, tk, c_s)
        with mp.workdps(60):
            Rt, Rr = _mp(st["R_t"]), _mp(st["R_r"])
            eps_t = _wrap(mp.mpf(float(ang[k])) - (-4 * mp.pi * Rt / mp.mpf(lam)))
            pred = 4 * mp.pi * (Rt - Rr) / mp.mpf(lam)
        tol = r.phase_lag_error_bound_rad[0, k] + 16 * EPS * math.pi + 8 * EPS * 6000
        assert abs(float(_wrap(eps_t - pred))) <= tol, (tk, float(eps_t), float(pred))
        # first order: R(t) - R(t_r) = v(t) delta - a(xi) delta^2 / 2  (Taylor-Lagrange, xi between t_r and t)
        delta = float(g.delay_s[0, k]) / 2
        first = 4 * math.pi * float(g.radial_velocity_mps[0, k]) * delta / lam
        second = 4 * math.pi * tr.max_acceleration * delta ** 2 / 2 / lam
        d1 = float(_wrap(mp.mpf(float(pred)) - mp.mpf(first)))
        assert abs(d1) <= second * 1.0001 + tol, (tk, d1, second)
        worst = max(worst, abs(float(pred)))
        worst1 = max(worst1, abs(d1) / second)
    assert worst > 1.0                                                      # a visible (radian-size) correction
    assert worst1 > 0.05                                                    # and the second-order term is really exercised




# --------------------------------------------------------------------------- the derived lag bound = its documented formula
def _expected_lag_bound(w, sp, t, model, phi0):
    """The module docstring's formula, re-written here from E3a quantities only (a pin on the transcription, not an oracle of
    the physics: the physics is tested against the 60-digit oracles above)."""
    kw = {"phi0": phi0} if model is None else {"phi0": phi0, "model": model}
    T = tx.Transmitter(w, TXC, A_in=A_IN)
    ev = mt.MotionEcho(T, sp).evaluate(t, **kw)
    tr = sp.trajectory
    tau = ev.kinematics.delay_s
    dtau = 64.0 * EPS * tr.range_scale / (C0 - tr.max_speed)
    at = np.abs(t)
    off0 = 4.0 * EPS * (abs(phi0) + abs(TXC.phase_rad))
    if isinstance(w, wf.CWWaveform):
        return 4.0 * EPS * TWO_PI * w.f0 * tau + TWO_PI * w.f0 * dtau + off0
    fn, fth = ev.tx_frequency_hz, ev.tx_frequency_at_transmit_hz
    b = 16.0 * EPS * TWO_PI * w.f_max * (float(w.T_rep) + tau) + TWO_PI * w.f_max * dtau
    b = b + TWO_PI * np.abs(ev.frequency_offset_hz) * 2.0 * EPS * at + TWO_PI * np.abs(fn - fth) * 2.0 * EPS * at
    if isinstance(w, wf.SteppedFrequencyWaveform) and model == "coherent":
        b = b + np.where(fn != fth, 8.0 * EPS * TWO_PI * w.bandwidth * at, 0.0)
    return b + off0


@pytest.mark.parametrize("name,w,model,t", [
    ("cw", CW, None, np.array([0.37, 12.5, 1e4 + 0.77])),
    ("saw", SAW, "vco", np.array([0.0031, 0.0123, 1000.0 + 0.0123])),
    ("sfcw_cont", SFCW, "continuous", np.array([3 * 2e-4 + 5e-9, 7.2e-4, 1.0 + 7.2e-4])),
    ("sfcw_coh", SFCW, "coherent", np.array([3 * 2e-4 + 5e-9, 7.2e-4, 1.0 + 7.2e-4]))])
def test_d_phase_lag_bound_is_the_documented_formula(name, w, model, t):
    sp = MS(OSC(1.5, 0.05, 0.2, 0.4, 0.1), 0.8)
    res = ms.simulate(cfg(w, [sp], model, phi0=0.6), t)
    exp = _expected_lag_bound(w, sp, t, model, 0.6)
    np.testing.assert_allclose(res.phase_lag_error_bound_rad[0], exp, rtol=1e-12, atol=0.0)
    assert np.all(np.isfinite(res.phase_lag_error_bound_rad[0]))
    if name == "sfcw_coh":                                               # the cross-step term is really active at t[0]
        exp_wo = exp[0] - 8.0 * EPS * TWO_PI * w.bandwidth * abs(t[0])
        assert exp[0] > exp_wo * (1 + 1e-9)
        assert not np.isclose(res.phase_lag_error_bound_rad[0][0], exp_wo, rtol=1e-9, atol=0.0)


def test_d_phase_lag_bound_is_nan_at_masked_and_non_finite_instants():
    sp = MS(OSC(1.5, 0.05, 0.2, 0.4, 0.1), 0.8)
    t = np.array([0.0031, 0.02, np.nan, 0.0123])                            # t = 0.02 is a segment boundary of SAW
    res = ms.simulate(cfg(SAW, [sp], "vco"), t)
    assert list(res.stage3.uncertain) == [False, True, False, False]
    b = res.phase_lag_error_bound_rad[0]
    assert np.isnan(b[1]) and np.isnan(b[2]) and np.isfinite(b[0]) and np.isfinite(b[3])
    assert np.isnan(res.stage3.phasor[1]) and np.isnan(res.stage3.phase_lags_rad[0, 1])
    # exclude_uncertain=False returns the (possibly other-side) value but the bound stays NaN there: no bound exists
    res2 = ms.simulate(cfg(SAW, [sp], "vco"), t, exclude_uncertain=False)
    assert np.isfinite(res2.stage3.phase_lags_rad[0, 1]) and np.isnan(res2.phase_lag_error_bound_rad[0, 1])

