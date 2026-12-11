"""Stage 3, increment 3.1 — stationary point target: round-trip delay and the delayed (lossless) echo. SYNTHETIC.

Predictions T1-T11 (written and committed before the first run): docs/reviews/3.1_stationary_target_validation.md.
Oracles independent of fmcwsim.target: closed forms derived in the record (CW lag 4 pi R / lambda, chirp offset
S tau and its lag, piecewise offsets, step phases), exact rational arithmetic for the delay, and the Stage 1
generator evaluated at instants shifted in the test. Stage 1 and Stage 2 objects are the validated blocks under
the target. No amplitude law, motion, receiver or mixer is involved.
"""
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

from fmcwsim import antenna as an
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import tx_chain as ch
from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
TWO_PI = 2.0 * math.pi
C = 299_792_458.0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)      # EXAMPLE values
A_IN = 0.3
FS = 40e3
T_GRID = np.arange(-int(0.05 * FS), int(0.05 * FS)) / FS + 0.37 / FS     # off the boundary grid
TAU = 1e-3                                # EXAMPLE delay for the kHz-scaled waveforms
R_EX = 0.5 * C * TAU                      # 149 896.229 m


def _gens():
    return [("sawtooth", wf.make_waveform(wf.example_scaled("sawtooth")), ("vco", "reset")),
            ("triangle", wf.make_waveform(wf.example_scaled("triangle")), ("vco", "reset")),
            ("cw", wf.example_cw_scaled(), ("vco",)),
            ("sfcw", wf.example_sfcw_scaled(), ("continuous", "coherent", "reset"))]


def _echo(g, R=R_EX, gamma=1.0, cfg=TXC):
    return tg.Echo(tx.Transmitter(g, cfg, A_in=A_IN), tg.PointTarget(R, gamma))


def test_t1_round_trip_delay_and_anchors():
    """T1: tau = 2 R / c against exact rational arithmetic (one rounding: rel <= eps); inverse; anchors
    1.5 m -> 10.0069 ns, 150 m -> 1.00069 us, 1 ms <-> 149 896.229 m; c is the SI value."""
    assert tg.C0 == 299792458.0
    for R in (0.0, 1.5, 150.0, 149896.229, 3.7e7):
        exact = float(Fraction(2) * Fraction(R) / Fraction(C))
        assert math.isclose(tg.round_trip_delay(R), exact, rel_tol=EPS, abs_tol=0.0) or R == 0.0
        assert math.isclose(tg.range_from_delay(tg.round_trip_delay(R)), R, rel_tol=2 * EPS, abs_tol=0.0) or R == 0.0
        e = _echo(wf.example_cw_scaled(), R)
        assert e.tau == tg.round_trip_delay(R)
    assert tg.round_trip_delay(0.0) == 0.0
    assert abs(tg.round_trip_delay(1.5) * 1e9 - 10.0069) <= 5e-5
    assert abs(tg.round_trip_delay(150.0) * 1e6 - 1.00069) <= 5e-6
    assert abs(tg.range_from_delay(1e-3) - 149896.229) <= 5e-4
    assert math.isclose(tg.round_trip_delay(100.0, c=343.0), 200.0 / 343.0, rel_tol=EPS)     # another medium
    # the Echo uses ITS propagation speed (added after the first mutation run: mutant M3 survived without it)
    g = wf.example_cw_scaled()
    slow = tg.Echo(tx.Transmitter(g, TXC, A_in=A_IN), tg.PointTarget(100.0), c=343.0)
    assert math.isclose(slow.tau, 200.0 / 343.0, rel_tol=EPS) and slow.c == 343.0
    t = np.linspace(1.0, 1.01, 11)
    lag = slow.phase_lag(t)
    assert np.all(np.abs(lag - TWO_PI * g.f0 * 200.0 / 343.0) <= 8 * EPS * (2 * TWO_PI * g.f0 * 1.01 + 4.0) * 4)


def test_t2_t3_echo_is_the_transmitted_waveform_at_the_delayed_instant():
    """T2, T3: f_echo(t) = f(t - tau) and phi_echo(t) = phi_TX(t - tau) + arg(Gamma), with the delayed instants
    formed HERE (bitwise: same float subtraction, the definition), for the four waveforms and every phase model;
    the replica amplitude is |Gamma| A_out."""
    gamma = 0.5 * complex(math.cos(2.0), math.sin(2.0))
    for name, g, models in _gens():
        T = tx.Transmitter(g, TXC, A_in=A_IN)
        e = tg.Echo(T, tg.PointTarget(R_EX, gamma))
        td = T_GRID - 2.0 * R_EX / C
        assert np.array_equal(e.inst_frequency(T_GRID), g.inst_frequency(td)), name
        assert math.isclose(e.A_replica, 0.5 * T.A_out, rel_tol=2 * EPS)
        for m in models:
            ref = T.phase(td, model=m, phi0=-1.3) + math.atan2(gamma.imag, gamma.real)
            assert np.all(np.abs(e.phase(T_GRID, model=m, phi0=-1.3) - ref) <= 2 * EPS * (np.abs(ref) + 4.0)), (name, m)
            s = e.signal(T_GRID, fs=FS, model=m, phi0=-1.3)
            assert np.all(np.abs(s - 0.5 * T.A_out * np.cos(ref)) <= 0.5 * T.A_out * (2 * EPS * (np.abs(ref) + 4.0) + 4 * EPS)), (name, m)


def test_t4_limiting_cases_zero_range_and_reflection_values():
    """T4: R = 0 and Gamma = 1: the replica IS the transmitted signal (bitwise: t - 0 = t, + 0.0, x 1.0).
    Gamma = -1 at R = 0: -s_TX to rounding of cos(phi + pi) (A eps (|phi| + pi) + 4 eps A). Gamma = 0: zero."""
    for name, g, models in _gens():
        T = tx.Transmitter(g, TXC, A_in=A_IN)
        e0 = tg.Echo(T, tg.PointTarget(0.0))
        assert e0.tau == 0.0
        assert np.array_equal(e0.inst_frequency(T_GRID), T.inst_frequency(T_GRID))
        for m in models:
            s = T.signal(T_GRID, fs=FS, model=m)
            assert np.array_equal(e0.signal(T_GRID, fs=FS, model=m), s), (name, m)
            assert np.array_equal(e0.phase(T_GRID, model=m), T.phase(T_GRID, model=m)), (name, m)
            assert np.all(e0.phase_lag(T_GRID, model=m) == 0.0) and np.all(e0.frequency_offset(T_GRID) == 0.0)
            em = tg.Echo(T, tg.PointTarget(0.0, -1.0))
            ph = np.abs(T.phase(T_GRID, model=m))
            assert np.all(np.abs(em.signal(T_GRID, fs=FS, model=m) + s) <= T.A_out * (EPS * (ph + math.pi) + 4 * EPS)), (name, m)
            assert np.all(tg.Echo(T, tg.PointTarget(R_EX, 0.0)).signal(T_GRID, fs=FS, model=m) == 0.0)


def test_t5_cw_phase_lag_is_4_pi_r_over_lambda_and_periodic_in_half_wavelengths():
    """T5: CW: frequency offset 0; phase lag = 2 pi f0 tau - arg(Gamma) = 4 pi R / lambda - arg(Gamma), constant
    in time. Tolerance: the lag is a difference of two phases, each within the Stage 1 budget (CW: about eps |phi|)
    plus the rounding of t - tau (2 pi f0 eps |t| / 2): 8 eps (|phi(t)| + |phi(t - tau)| + 2 pi f0 |t| + 4).
    A range change of lambda / 2 changes the lag by 2 pi and leaves the replica unchanged (to the same budget).
    Lab-like EXAMPLE: lambda = 13.960 cm, R = 1.5 m -> 135.02 rad (21.49 cycles), analytic (no carrier sampling)."""
    for g, t in ((wf.example_cw_scaled(), T_GRID), (wf.example_cw_lab_like(), np.linspace(0.0, 0.02, 4001))):
        lam = C / g.f0
        for R in (1.5, 150.0, R_EX):
            for gamma, arg in ((1.0, 0.0), (-1.0, math.pi), (0.6j, math.pi / 2)):
                e = _echo(g, R, gamma)
                assert np.all(e.frequency_offset(t) == 0.0)
                lag = e.phase_lag(t)
                expected = 4 * math.pi * R / lam - arg
                ph = np.abs(e.transmitter.phase(t)) + np.abs(e.phase(t)) + TWO_PI * g.f0 * np.abs(t) + 4.0
                assert np.all(np.abs(lag - expected) <= 8 * EPS * ph), (g.f0, R, gamma, np.max(np.abs(lag - expected)))
    lab = wf.example_cw_lab_like()
    lam = C / lab.f0
    assert abs(lam * 100 - 13.960) <= 5e-4 and abs(4 * math.pi * 1.5 / lam - 135.02) <= 5e-3
    assert abs(4 * math.pi * 1.5 / lam / TWO_PI - 21.49) <= 5e-3
    g = wf.example_cw_scaled()
    lam = C / g.f0
    a, b = _echo(g, R_EX), _echo(g, R_EX + lam / 2)
    assert abs((b.phase_lag(0.01) - a.phase_lag(0.01)) - TWO_PI) <= 1e-9
    s1, s2 = a.signal(T_GRID, fs=FS), b.signal(T_GRID, fs=FS)
    assert np.max(np.abs(s1 - s2)) <= a.A_replica * 1e-9
    c = _echo(g, R_EX + lam / 4)                               # a quarter wavelength: lag + pi, replica inverted
    assert np.max(np.abs(c.signal(T_GRID, fs=FS) + s1)) <= a.A_replica * 1e-9


def _budget(g, T, e, t, m):
    P = TWO_PI * g.f_max * (g.T_rep if math.isfinite(g.T_rep) else 0.0)
    return np.abs(T.phase(t, model=m)) + np.abs(e.phase(t, model=m)) + P + TWO_PI * g.f_max * (np.abs(t) + e.tau) + 4.0


def test_t6_sawtooth_offset_s_tau_and_phase_lag_inside_a_ramp():
    """T6: with t and t - tau on the same ramp: Delta f = S tau and
    Delta phi = 2 pi [f0 tau + S tau u - S tau^2 / 2] - arg(Gamma), u = local time on the ramp.
    Tolerances: frequency 16 eps (f_max + S (|t| + tau + T_rep)); phase 8 eps x the Stage 1 budget of both phases.
    Scaled EXAMPLE: S tau = 400 Hz. Lab-like EXAMPLE (R = 1.5 m): S tau = 252.67 Hz, analytic instants only."""
    for cfg, R, t in ((wf.example_scaled("sawtooth"), R_EX, T_GRID),
                      (wf.example_lab_like(), 1.5, np.linspace(-0.039, 0.039, 5001) + 1.234e-7)):
        g = wf.make_waveform(cfg)
        S = cfg.B / cfg.Tc
        for gamma, arg in ((1.0, 0.0), (0.5j, math.pi / 2)):
            e = _echo(g, R, gamma)
            T = e.transmitter
            tau = 2.0 * R / C                 # formed HERE, not read from the object under test (review 3.1 S-07)
            n, u, seg = g.segment(t)
            nd, ud, segd = g.segment(t - tau)
            inside = (seg == 0) & (segd == 0) & (n == nd) & (u > tau + 1e-3 * cfg.Tc) & (u < cfg.Tc * (1 - 1e-3))
            assert inside.sum() > 0.5 * t.size
            df = e.frequency_offset(t)
            assert np.all(np.abs(df - 2.0 * S * R / C)[inside] <= 16 * EPS * (g.f_max + S * (np.abs(t) + tau + cfg.T_rep))[inside])
            for m in ("vco", "reset"):
                lag = e.phase_lag(t, model=m)
                expected = TWO_PI * (cfg.f0 * tau + S * tau * u - 0.5 * S * tau * tau) - arg
                assert np.all(np.abs(lag - expected)[inside] <= 8 * EPS * _budget(g, T, e, t, m)[inside]), (cfg.f0, m)
    assert abs(4e5 * TAU - 400.0) < 1e-9
    assert abs(25.25e9 * tg.round_trip_delay(1.5) - 252.67) <= 5e-3


def test_t6_t7_t8_piecewise_frequency_offset_over_a_whole_repetition():
    """T6 (outside the ramp overlap), T7, T8: the TX - echo frequency offset over one repetition, against the
    piecewise laws written here from the predictions (tau = 1 ms):
      sawtooth with idle (T_c 10 ms, T_idle 2.25 ms): u in [0, tau): S u; [tau, T_c): S tau;
          [T_c, T_c + tau): -S (u - tau); [T_c + tau, T_rep): 0.
      triangle (T_c 10 ms): [tau, T_c): +S tau; [T_c, T_c + tau): S (tau - 2 (u - T_c)); [T_c + tau, 2 T_c): -S tau;
          [0, tau): the echo is on the previous down ramp: S (2 u - tau).
      SFCW (dwell 2.5 ms, step 500 Hz, N = 8): first tau of a dwell: +500 Hz (k >= 1) or -(N - 1) 500 Hz (k = 0);
          rest of the dwell: 0.
    Instants within 1e-6 s of an interval edge are excluded (Stage 1 boundary convention)."""
    tau = TAU
    t = (np.arange(0, 4000) + 0.5) * 2.5e-5 + 0.02               # two repetitions, away from t = 0
    edge = 1e-6
    # sawtooth
    cfg = wf.example_scaled("sawtooth")
    g = wf.make_waveform(cfg)
    S, Tc, Tr = cfg.B / cfg.Tc, cfg.Tc, cfg.T_rep
    u = t - np.floor(t / Tr) * Tr
    exp = np.where(u < tau, S * u, np.where(u < Tc, S * tau, np.where(u < Tc + tau, -S * (u - tau), 0.0)))
    ok = np.ones(t.shape, bool)
    for b in (0.0, tau, Tc, Tc + tau, Tr):
        ok &= np.abs(u - b) > edge
    df = _echo(g).frequency_offset(t)
    assert np.all(np.abs(df - exp)[ok] <= 1e-6), np.max(np.abs(df - exp)[ok])
    # triangle
    cfg = wf.example_scaled("triangle")
    g = wf.make_waveform(cfg)
    S, Tc = cfg.B / cfg.Tc, cfg.Tc
    u = t - np.floor(t / (2 * Tc)) * (2 * Tc)
    exp = np.where(u < tau, S * (2 * u - tau), np.where(u < Tc, S * tau,
                   np.where(u < Tc + tau, S * (tau - 2 * (u - Tc)), -S * tau)))
    ok = np.ones(t.shape, bool)
    for b in (0.0, tau, Tc, Tc + tau, 2 * Tc):
        ok &= np.abs(u - b) > edge
    df = _echo(g).frequency_offset(t)
    assert np.all(np.abs(df - exp)[ok] <= 1e-6), np.max(np.abs(df - exp)[ok])
    # SFCW
    g = wf.example_sfcw_scaled()
    Ts, N, dfs = 2.5e-3, 8, 500.0
    k = np.floor(t / Ts).astype(int) % N
    us = t - np.floor(t / Ts) * Ts
    exp = np.where(us < tau, np.where(k == 0, -(N - 1) * dfs, dfs), 0.0)
    ok = (np.abs(us - tau) > edge) & (us > edge) & (Ts - us > edge)
    df = _echo(g).frequency_offset(t)
    assert np.all(np.abs(df - exp)[ok] <= 1e-9), np.max(np.abs(df - exp)[ok])
    assert set(np.unique(np.round(df[ok], 6))) == {0.0, 500.0, -3500.0}


def test_t8_sfcw_step_phase_lag_and_range_periodicity():
    """T8: once the echo is on the same step (u_k in [tau, T_step)): Delta phi = 2 pi f_k tau - arg(Gamma), for the
    three phase conventions. The lag grows by 2 pi df tau = 4 pi df R / c per step, so ranges differing by
    c / (2 df) give the same step-to-step increments modulo 2 pi (kinematic origin of the c / (2 df) periodicity)."""
    g = wf.example_sfcw_scaled()
    Ts, N, dfs, f0 = 2.5e-3, 8, 500.0, 1e3
    t = (np.arange(0, 1600) + 0.5) * 2.5e-5 + 0.02
    k = np.floor(t / Ts).astype(int) % N
    us = t - np.floor(t / Ts) * Ts
    inside = (us > TAU + 1e-5) & (us < Ts - 1e-5)
    for m in ("continuous", "coherent", "reset"):
        e = _echo(g, R_EX, 0.5j)
        lag = e.phase_lag(t, model=m)
        expected = TWO_PI * (f0 + k * dfs) * e.tau - math.pi / 2
        assert np.all(np.abs(lag - expected)[inside] <= 8 * EPS * _budget(g, e.transmitter, e, t, m)[inside]), m
    R_per = C / (2 * dfs)                                   # 299 792.458 m
    Rs = 20000.0                                            # tau = 0.133 ms
    a, b = _echo(g, Rs), _echo(g, Rs + R_per)
    centres = (np.arange(N) + 0.9) * Ts + 0.04              # late in each dwell: both echoes are on the same step
    la, lb = a.phase_lag(centres), b.phase_lag(centres)
    inc_a, inc_b = np.diff(la), np.diff(lb)
    assert np.all(np.abs(inc_a - TWO_PI * dfs * a.tau) <= 1e-9)
    d = (inc_b - inc_a) / TWO_PI
    assert np.all(np.abs(d - np.round(d)) <= 1e-9) and np.all(np.round(d) == 1.0)


def test_t9_repetition_ambiguity_of_a_periodic_waveform():
    """T9: R and R + c T_rep / 2 give the same echo frequency law (tolerance of T6). The replica signals are equal
    under 'reset'; under 'vco' the echo phases differ by the constant Phi_rep: the scaled sawtooth has 32.25 cycles
    per repetition, so the two replicas differ by a quarter cycle; the matched sawtooth of 1.6b (55 cycles) gives
    equal replicas. CW has no repetition period (inf)."""
    cfg = wf.example_scaled("sawtooth")
    g = wf.make_waveform(cfg)
    S = cfg.B / cfg.Tc
    Rp = tg.repetition_range_period(g)
    assert math.isclose(Rp, 0.5 * C * cfg.T_rep, rel_tol=2 * EPS)
    assert tg.repetition_range_period(wf.example_cw_scaled()) == math.inf
    a, b = _echo(g, R_EX), _echo(g, R_EX + Rp)
    assert math.isclose(b.tau - a.tau, cfg.T_rep, rel_tol=1e-12)
    n, u, seg = g.segment(T_GRID - a.tau)
    clear = (np.abs(u - cfg.Tc) > 1e-6) & (u > 1e-6) & (cfg.T_rep - u > 1e-6)
    tol = 16 * EPS * (g.f_max + S * (np.abs(T_GRID) + b.tau + cfg.T_rep))
    assert np.all(np.abs(a.inst_frequency(T_GRID) - b.inst_frequency(T_GRID))[clear] <= tol[clear])
    bud = 8 * EPS * (_budget(g, a.transmitter, a, T_GRID, "reset") + _budget(g, b.transmitter, b, T_GRID, "reset"))
    assert np.all(np.abs(a.phase(T_GRID, model="reset") - b.phase(T_GRID, model="reset"))[clear] <= bud[clear])
    dphi = (a.phase(T_GRID, model="vco") - b.phase(T_GRID, model="vco"))[clear]
    assert np.all(np.abs(dphi - TWO_PI * 32.25) <= 1e-9)                      # one repetition of phase: 32.25 cycles
    m55 = wf.SawtoothFMCW(1e3, 3.5e3, 20e-3, T_idle=0.0)                      # 55 cycles per repetition
    a, b = _echo(m55, R_EX), _echo(m55, R_EX + tg.repetition_range_period(m55))
    sa, sb = a.signal(T_GRID, fs=FS), b.signal(T_GRID, fs=FS)
    n, u, seg = m55.segment(T_GRID - a.tau)
    clear = (u > 1e-6) & (20e-3 - u > 1e-6)
    assert np.max(np.abs(sa - sb)[clear]) <= a.A_replica * 1e-9


def test_t10_delay_rounding_is_bounded_and_grows_with_absolute_time():
    """T10: the delayed instant t - tau is rounded once (<= eps |t| / 2 ... one ulp of |t|): for the lab-like CW and
    R = 1.5 m (tau = 10 ns) the phase lag stays within 8 eps (2 |phi| + 2 pi f0 |t|) of 4 pi R / lambda at t up to
    1e3 s, and its error does grow with |t| (at 1e3 s it exceeds the error at 1e-3 s by orders of magnitude):
    the precision of a small delay degrades with the absolute time at which it is evaluated."""
    g = wf.example_cw_lab_like()
    e = _echo(g, 1.5)
    expected = 4 * math.pi * 1.5 / (C / g.f0)
    errs = []
    for scale in (1e-3, 1.0, 1e3):
        t = np.linspace(0.5 * scale, scale, 2001)
        lag = e.phase_lag(t)
        err = np.abs(lag - expected)
        assert np.all(err <= 8 * EPS * (2 * np.abs(e.transmitter.phase(t)) + TWO_PI * g.f0 * t + 4.0))
        errs.append(float(err.max()))
    assert errs[2] > 1e3 * errs[0] and errs[2] < 0.1


def test_t11_validation_and_inherited_domain():
    g = wf.make_waveform(wf.example_scaled("sawtooth"))
    T = tx.Transmitter(g, TXC, A_in=A_IN)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            tg.PointTarget(bad)
        with pytest.raises(ValueError):
            tg.round_trip_delay(bad)
    for bad in (True, "3", None, np.array([1.0]), 1 + 0j):
        with pytest.raises(TypeError):
            tg.PointTarget(bad)
    for bad in (1.0000001, -1.5, 2j, complex(float("nan"), 0.0), float("inf")):
        with pytest.raises(ValueError):
            tg.PointTarget(1.0, bad)
    for bad in (True, "1", None, [1.0]):
        with pytest.raises(TypeError):
            tg.PointTarget(1.0, bad)
    assert tg.PointTarget(1, 1).reflection == 1 + 0j and tg.PointTarget(np.float32(2.0), np.complex64(0.5j)).range_m == 2.0
    assert tg.PointTarget(1.0, -1.0).reflection_phase == math.pi and tg.PointTarget(1.0, 0.0).reflection_phase == 0.0
    # --- added after the independent review (S-04, S-05, S-06, S-15) ---
    pt = tg.PointTarget(np.float32(2.0), np.complex64(0.5j))
    assert type(pt.range_m) is float and type(pt.reflection) is complex and type(tg.PointTarget(1, 1).range_m) is float
    assert tg.PointTarget(1.0, 1j).reflection == 1j and tg.PointTarget(1.0, complex(0.6, -0.8)).reflection_phase < 0.0
    neg = tg.PointTarget(1.0, -(1 + 0j))                      # stored imaginary part would be -0.0
    assert neg.reflection_phase == math.pi and math.copysign(1.0, neg.reflection.imag) == 1.0
    assert neg == tg.PointTarget(1.0, -1.0)
    with pytest.raises(ValueError):
        tg.round_trip_delay(1e308)                            # 2 R overflows: the delay is not finite
    with pytest.raises(ValueError):
        tg.round_trip_delay(1.0, c=5e-324)
    with pytest.raises(ValueError):
        tg.range_from_delay(1e300, c=1e300)
    with pytest.raises(ValueError):
        tg.repetition_range_period(g, c=5e-324)               # would be 0.0
    with pytest.raises(ValueError):
        tg.Echo(T, tg.PointTarget(1e308))
    with pytest.raises(ValueError):
        tg.Echo(T, tg.PointTarget(1.0), c=5e-324)
    for bad in (0, -1):                                       # invalid speeds given as ints
        with pytest.raises(ValueError):
            tg.Echo(T, tg.PointTarget(1.0), c=bad)
    with pytest.raises(TypeError):
        tg.Echo(T, tg.PointTarget(1.0), c=True)
    ro = tg.Echo(T, tg.PointTarget(1.0))
    for name, val in (("c", -5.0), ("target", tg.PointTarget(2.0)), ("transmitter", T)):
        with pytest.raises(AttributeError):
            setattr(ro, name, val)
    assert math.isclose(tg.range_from_delay(2.0, c=343.0), 343.0, rel_tol=EPS)
    assert math.isclose(tg.repetition_range_period(g, c=343.0), 0.5 * 343.0 * 12.25e-3, rel_tol=2 * EPS)
    for bad in (0.0, -3e8, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            tg.Echo(T, tg.PointTarget(1.0), c=bad)
        with pytest.raises(ValueError):
            tg.round_trip_delay(1.0, c=bad)
    with pytest.raises(ValueError):
        tg.range_from_delay(-1e-9)
    for bad in (g, TXC, None):
        with pytest.raises(TypeError):
            tg.Echo(bad, tg.PointTarget(1.0))
    with pytest.raises(TypeError):
        tg.Echo(T, 150.0)
    with pytest.raises(TypeError):
        tg.repetition_range_period(TXC)
    # a TransmitChain is accepted and gives the same echo as its transmitter
    c = ch.TransmitChain(g, TXC, an.AntennaConfig(20.0, 0.8), A_in=A_IN)
    e1, e2 = tg.Echo(c, tg.PointTarget(R_EX, 0.5j)), tg.Echo(c.transmitter, tg.PointTarget(R_EX, 0.5j))
    assert np.array_equal(e1.signal(T_GRID, fs=FS), e2.signal(T_GRID, fs=FS)) and e1.tau == e2.tau
    # generator rules on the delayed instants: types, non-finite, t_lim, sampling guard
    e = tg.Echo(T, tg.PointTarget(R_EX))
    for bad in (np.array([0.0, 1j]), np.array([True, False]), np.array(["0.1"])):
        with pytest.raises(TypeError):
            e.phase(bad)
        with pytest.raises(TypeError):
            e.inst_frequency(bad)
    t = np.array([0.0, np.nan, 1e-4, np.inf])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = e.signal(t, strict=False)
        f = e.inst_frequency(t)
    assert np.isnan(s[1]) and np.isnan(s[3]) and np.isnan(f[1]) and np.all(np.isfinite(s[[0, 2]]))
    # CORRECTED AFTER THE FIRST RUN (test error, recorded): the first version expected e.phase(t_lim) to be refused.
    # The generator's limit applies to the DELAYED instant (prediction T11): t_lim - tau is inside the domain
    # (tau = 1 ms is far above the spacing of floats at 3e11 s), so the echo phase at t = t_lim is legitimate. It is
    # refused once the delayed instant reaches t_lim, and the comparisons with the TX at t = t_lim are refused.
    assert g.t_lim - e.tau < g.t_lim and np.isfinite(e.phase(np.array([g.t_lim]))[0])
    # lower edge (added after the review, S-08): the echo's own domain is (-t_lim + tau, t_lim + tau)
    assert np.isfinite(e.phase(np.array([-g.t_lim + 2 * e.tau]))[0])
    with pytest.raises(ValueError):
        e.phase(np.array([-g.t_lim + 0.5 * e.tau]))
    with pytest.raises(ValueError):
        e.phase(np.array([g.t_lim + 2 * e.tau]))
    with pytest.raises(ValueError):
        e.phase_lag(np.array([g.t_lim]))
    with pytest.raises(ValueError):
        e.frequency_offset(np.array([g.t_lim]))
    with pytest.raises(ValueError):
        e.signal(np.arange(0, 50) / (1.5 * g.f_max))
    with pytest.raises(ValueError):
        e.signal(T_GRID, fs=1.9 * g.f_max)
    lab = tg.Echo(tx.Transmitter(wf.make_waveform(wf.example_lab_like()), TXC), tg.PointTarget(1.5))
    with pytest.raises(ValueError):
        lab.signal(np.arange(1000) / 1e6)                 # the GHz replica is not sampled either


# ---------------------------------------------------------------------------------------------------------------
# Added after the independent review of 3.1 (docs/reviews/3.1_skeptic_review.md, resolution 3.1_resolution.md).
# No earlier assertion was weakened.
# ---------------------------------------------------------------------------------------------------------------

def test_review_s01_sfcw_range_periodicity_and_its_conditions():
    """S-01, corrected after the focused verification (V-01): tau < T_step with instants u_k >= tau is a SUFFICIENT
    condition for the c / (2 df) periodicity of the step-to-step lag increments in the three phase conventions. It
    is not necessary: the increments of two ranges agree modulo one cycle whenever both echoes are the same number
    of steps behind the transmitter, or when (m2 - m1) df T_step is an integer; for 'continuous' (the lag is the
    integral of f over the last tau seconds) they agree for ANY delay on steps not reached by the sweep wrap.
    Scaled SFCW: c T_step / 2 = 374.7 km, c / (2 df) = 299.8 km, df T_step = 1.25.
    Second alias (tau = 4.133 ms > T_step, echo one step behind), derived here:
      'coherent' (phi = 2 pi f_k t): lag = 2 pi [df t + f_(k-1) tau], increment per step = df T_step + df tau cycles
          -> difference to the base range = 1.25 + 2 = 3.25 cycles (fraction 0.25);
      'reset' (phi = 2 pi f_k u_k): lag = 2 pi [df u - f_(k-1) (T_step - tau)], increment = -df (T_step - tau)
          -> difference = -1.25 + 2 = 0.75 cycle.
    The wrap step (first increment) is excluded. The frequency offset at those instants is not 0 either."""
    g = wf.example_sfcw_scaled()
    Ts, N, dfs = 2.5e-3, 8, 500.0
    R_per = C / (2 * dfs)
    assert 0.5 * C * Ts / R_per == pytest.approx(1.25, rel=1e-12)          # one alias only inside a dwell
    centres = (np.arange(N) + 0.9) * Ts + 0.04
    base = _echo(g, 20000.0)
    for m, frac1, d2 in (("coherent", 1.0, 3.25), ("reset", 1.0, 0.75)):
        la = base.phase_lag(centres, model=m)
        one = _echo(g, 20000.0 + R_per)
        d = (np.diff(one.phase_lag(centres, model=m)) - np.diff(la)) / TWO_PI
        assert np.all(np.abs(d - frac1) <= 1e-9), m                        # first alias: whole cycles
        assert np.all(one.frequency_offset(centres) == 0.0)
        two = _echo(g, 20000.0 + 2 * R_per)
        assert two.tau > Ts
        d = (np.diff(two.phase_lag(centres, model=m)) - np.diff(la)) / TWO_PI
        assert np.all(np.abs(d[1:] - d2) <= 1e-9), (m, d)                  # second alias: NOT whole cycles
        assert np.all(np.abs(d[1:] - np.round(d[1:])) >= 0.2)
        assert set(np.unique(np.round(two.frequency_offset(centres), 6))) == {500.0, -3500.0}
    # 'continuous' (the default): whole cycles for ANY delay, away from the wrap (V-01). Increment per step is
    # df tau cycles for any number m of steps behind, so two ranges n c / (2 df) apart differ by exactly n cycles.
    la = base.phase_lag(centres, model="continuous")
    for n, first in ((1, 0), (2, 1), (3, 2)):                # (aliases apart, first increment clear of the wrap)
        far = _echo(g, 20000.0 + n * R_per)
        d = (np.diff(far.phase_lag(centres, model="continuous")) - np.diff(la)) / TWO_PI
        assert np.all(np.abs(d[first:] - n) <= 1e-9), (n, d)
    # early in the dwell (u = 0.02 T_step < tau) both echoes of 20 km and 20 km + c/(2 df) are one step behind:
    # increments differ by exactly one cycle in the three conventions ("instants later than tau" is not necessary)
    early = (np.arange(N) + 0.02) * Ts + 0.04
    for m in ("continuous", "coherent", "reset"):
        d = (np.diff(_echo(g, 20000.0 + R_per).phase_lag(early, model=m)) - np.diff(base.phase_lag(early, model=m))) / TWO_PI
        assert np.all(np.abs(d[1:] - 1.0) <= 1e-9), (m, d)
    # ADDED AFTER THE REVIEW OF 3.2 (R-11): BETWEEN the two delays (u = 0.4 T_step = 1 ms; delays 0.133 ms and
    # 2.133 ms, both shorter than the dwell) one echo is on the transmitter's step and the other is one step behind:
    # 'coherent' differs by 1 + df T_step = 2.25 cycles, 'reset' by 1 - df T_step = -0.25 cycle, 'continuous' by 1.
    # So "delays shorter than the dwell" is sufficient only at instants later (or earlier) than BOTH delays.
    between = (np.arange(N) + 0.4) * Ts + 0.04
    for m, expected in (("continuous", 1.0), ("coherent", 2.25), ("reset", -0.25)):
        d = (np.diff(_echo(g, 20000.0 + R_per).phase_lag(between, model=m)) - np.diff(base.phase_lag(between, model=m))) / TWO_PI
        assert np.all(np.abs(d[1:] - expected) <= 1e-9), (m, d)


def test_review_s06_reflection_phase_sign_phi0_and_distant_instants():
    """S-06: (a) a NEGATIVE reflection phase: Gamma = -0.5j adds +pi/2 to the lag (arg = -pi/2);
    (b) phase_lag does not depend on phi0 (it cancels), to the T5 budget with the phi0 terms;
    (c) instants far from the origin and negative: CW lag at t in [-5, -4] s and the lab-like chirp offset
        2 S R / c at t = -100 s and +100 s, tolerance of T6 (16 eps (f_max + S (|t| + tau + T_rep)))."""
    g = wf.example_cw_scaled()
    lam = C / g.f0
    e = _echo(g, R_EX, -0.5j)
    lag = e.phase_lag(T_GRID)
    ph = np.abs(e.transmitter.phase(T_GRID)) + np.abs(e.phase(T_GRID)) + TWO_PI * g.f0 * np.abs(T_GRID) + 4.0
    assert np.all(np.abs(lag - (4 * math.pi * R_EX / lam + math.pi / 2)) <= 8 * EPS * ph)
    for name, gg, models in _gens():
        ee = _echo(gg, R_EX, 0.5j)
        for m in models:
            a, b = ee.phase_lag(T_GRID, model=m), ee.phase_lag(T_GRID, model=m, phi0=2.5)
            assert np.all(np.abs(a - b) <= 8 * EPS * (_budget(gg, ee.transmitter, ee, T_GRID, m) + 2.5)), (name, m)
    lab = wf.example_cw_lab_like()
    el = _echo(lab, 1.5)
    t = np.linspace(-5.0, -4.0, 501)
    assert np.all(np.abs(el.phase_lag(t) - 4 * math.pi * 1.5 / (C / lab.f0))
                  <= 8 * EPS * (2 * np.abs(el.transmitter.phase(t)) + TWO_PI * lab.f0 * np.abs(t) + 4.0))
    cfg = wf.example_lab_like()
    gl = wf.make_waveform(cfg)
    S = cfg.B / cfg.Tc
    ec = _echo(gl, 1.5)
    for t0 in (-100.0, 100.0):
        t = t0 + 0.01 + np.linspace(-0.004, 0.004, 9)                     # mid-ramp
        df = ec.frequency_offset(t)
        assert np.all(np.abs(df - 2.0 * S * 1.5 / C) <= 16 * EPS * (gl.f_max + S * (np.abs(t) + 1e-8 + cfg.T_rep)))


def test_review_s03_small_delay_degrades_and_is_lost_at_large_absolute_time():
    """S-03 (documented limit, exposed): the delay is formed from absolute instants. Lab-like chirp, R = 1.5 m
    (tau = 10 ns, 2 S R / c = 252.675 Hz): at t = 1e5 s the offset is still within the T6 bound (about 9 Hz) but
    visibly degraded (error > 1e-3 Hz, against < 1e-6 Hz at t = 0.01 s); at t = 1e9 s (inside t_lim = 2.8e12 s)
    t - tau == t in float64 (tau < half the spacing 1.2e-7 s), so the offset is exactly 0 Hz and the CW lag 0 rad:
    finite, plausible and wrong, without a warning. This is the behaviour stated in the module docstring."""
    cfg = wf.example_lab_like()
    gl = wf.make_waveform(cfg)
    S = cfg.B / cfg.Tc
    ec = _echo(gl, 1.5)
    exact = 2.0 * S * 1.5 / C
    near = abs(float(ec.frequency_offset(0.01)) - exact)
    far = np.abs(ec.frequency_offset(1e5 + 0.01 + np.linspace(-0.004, 0.004, 9)) - exact)
    assert near < 1e-6 and np.all(far > 1e-3) and np.all(far <= 16 * EPS * (gl.f_max + S * (1e5 + 1.0)))
    assert 1e9 < gl.t_lim and (1e9 + 0.01) - ec.tau == 1e9 + 0.01
    assert float(ec.frequency_offset(1e9 + 0.01)) == 0.0
    cw = _echo(wf.example_cw_lab_like(), 1.5)
    assert float(cw.phase_lag(1e9)) == 0.0


def test_review_s08_no_idle_sawtooth_and_delayed_instants_on_boundaries():
    """S-08: (a) sawtooth WITHOUT idle (T6): for u in [0, tau) the echo is at the end of the previous ramp:
    offset = S tau - B = 400 - 4000 = -3600 Hz; afterwards S tau.
    (b) Delayed instants that fall ON segment boundaries by intent: on the decimal grid t = k / fs with tau = 1 ms =
    40 / fs, the float t - tau is within rounding of the boundary and Stage 1 moves it onto it (snapping, T10). The
    echo frequency must then equal the generator at the decimally intended instant (k - 40) / fs. Without the
    snapping the error at a boundary would be of the order of B (kHz); tolerance 1e-6 Hz (rounding of the ramp
    value: about eps (f_max + S |t|) = 1e-11 Hz); the stepped waveform is compared exactly."""
    ni = wf.SawtoothFMCW(1e3, 4e3, 10e-3, T_idle=0.0)
    e = _echo(ni)
    t = 0.02 + np.array([0.2e-3, 0.5e-3, 0.8e-3])
    assert np.all(np.abs(e.frequency_offset(t) - (4e5 * TAU - 4e3)) <= 1e-6)
    assert abs(float(e.frequency_offset(0.025)) - 400.0) <= 1e-6
    k = np.arange(0, 8000)
    for name, g, models in _gens():
        ee = _echo(g)
        d = ee.inst_frequency(k / FS) - g.inst_frequency((k - 40) / FS)
        assert np.max(np.abs(d)) <= (0.0 if name in ("sfcw", "cw") else 1e-6), (name, np.max(np.abs(d)))
def test_focused_verification_v02_v03_v06_gaps():
    """Added after the focused verification of 3.1 (docs/reviews/3.1_focused_verification.md):
    V-02 CW has no repetition range whatever c is (inf, never NaN); V-03 overflow of c T_rep / 2 refused; the lag for
    Gamma = 0 is finite (arg taken as 0, documented); repetition range of the scaled SFCW and triangle
    (T_rep = 20 ms: c x 0.01 s = 2997.92458 km); a negative instant between -1 s and -0.05 s; V-06 the stored range
    is +0.0 for -0.0 and an underflowing delay (tau = 0 for R > 0) is accepted, as documented."""
    cw = wf.example_cw_scaled()
    for c in (5e-324, 1e-323, 343.0, 1e308):
        assert tg.repetition_range_period(cw, c=c) == math.inf
    with pytest.raises(ValueError):
        tg.repetition_range_period(wf.SawtoothFMCW(1e3, 4e3, 20.0, T_idle=0.0), c=1e308)     # 1e309 m: overflow
    for g in (wf.example_sfcw_scaled(), wf.make_waveform(wf.example_scaled("triangle"))):
        assert math.isclose(tg.repetition_range_period(g), 2997924.58, rel_tol=4 * EPS)
    e0 = _echo(cw, R_EX, 0.0)
    lag = e0.phase_lag(T_GRID)
    assert np.all(np.isfinite(lag)) and np.all(np.abs(lag - TWO_PI * cw.f0 * 2.0 * R_EX / C) <= 1e-9)
    assert np.all(e0.signal(T_GRID, fs=FS) == 0.0)
    lab = wf.example_cw_lab_like()
    el = _echo(lab, 1.5)
    t = np.linspace(-0.9, -0.06, 421)
    assert np.all(np.abs(el.phase_lag(t) - 4 * math.pi * 1.5 / (C / lab.f0))
                  <= 8 * EPS * (2 * TWO_PI * lab.f0 * np.abs(t) + TWO_PI * lab.f0 * np.abs(t) + 8.0))
    z = tg.PointTarget(-0.0)
    assert math.copysign(1.0, z.range_m) == 1.0 and z == tg.PointTarget(0.0)
    assert tg.round_trip_delay(5e-324) == 0.0 and _echo(cw, 5e-324).tau == 0.0
