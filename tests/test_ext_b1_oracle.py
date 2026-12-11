"""PB1 -- validation of the independent oracle itself (tests/test_ext_b1_common.py) and of the E5 oscillating-swept input against it. SYNTHETIC.

The oracle is the reference of every other PB1 test, so it is first checked against (a) mpmath at 50 digits (retarded-time roots, forward
boundary roots), (b) the Stage 1 DEFINITIONS (phase = integral of the frequency, scipy.integrate.quad) and the accepted Stage 1 generator
(`Transmitter.phase`) as the reference module, (c) scipy.signal.lsim for the LTI response, (d) the E5 samples (the exact beat input equals the
E5 difference channel of the oscillating row for every waveform and phase model).
"""
import math

import mpmath as mp
import numpy as np
import pytest
import scipy.integrate as spi
import scipy.signal as sps

import test_ext_b1_common as B
import test_ext_e5_common as C5
import test_ext_e6_common as E
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt

EPS = B.EPS
MODELS = [("sawtooth", "vco"), ("sawtooth", "reset"), ("triangle", "vco"), ("triangle", "reset"), ("sfcw", "continuous"), ("sfcw", "coherent"),
          ("sfcw", "reset")]


def mp_delta(osc, t, dps=50):
    """delta = t - t_r by bisection in mpmath (independent of the numpy Newton of the oracle): c delta = R(t - delta)."""
    mp.mp.dps = dps
    c, Rm, xr, w, ph, tr = (mp.mpf(osc.c), mp.mpf(osc.Rm), mp.mpf(osc.xr), 2 * mp.pi * mp.mpf(osc.fm), mp.mpf(osc.ph), mp.mpf(osc.tref))
    t = mp.mpf(float(t))
    R = lambda s: Rm + xr * mp.sin(w * (s - tr) + ph)
    lo, hi = mp.mpf(0), R(t) / (c - w * xr)
    for _ in range(190):
        mid = (lo + hi) / 2
        if c * mid - R(t - mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@pytest.mark.parametrize("R_mean,x_r,f_m,c", [(0.5, 0.01, 0.2, 1000.0), (0.5, 0.4, 120.0, 1000.0), (1.5, 0.003, 0.2, 299792458.0)])
def test_oracle_retarded_root_matches_mpmath_at_50_digits(R_mean, x_r, f_m, c):
    o = B.Osc(R_mean, x_r, f_m, 0.7, 0.0, c)
    t = np.array([0.0, 0.0123, 0.7, 3.14159, 25.0])
    d = o.delta(t)
    for ti, di in zip(t, d):
        ref = float(mp_delta(o, ti))
        # derived: the root of c d = R(t - d) is conditioned by 1 / (c - v_m); R(t - d) carries <= 4 eps (R_mean + x_r) from the evaluation of the
        # sine at the rounded argument, so |d - d_exact| <= 8 eps (R_mean + x_r) / (c - v_m) <~ 16 eps d
        assert abs(di - ref) <= 4.0 * float(o.noise_floor(ti, ref))


def test_beta_and_kappa_of_the_oracle_follow_the_retarded_time_derivative():
    """kappa = d t_tx / d t = (1 - beta) / (1 + beta): central difference of t_tx(t) = t - tau(t) (derived h^2 error of the central difference)."""
    o = B.Osc(0.5, 0.4, 120.0, 0.7, 0.0, 1000.0)
    t = np.linspace(0.001, 0.02, 41)
    h = 1e-7
    ttx = lambda s: s - o.tau(s)
    num = (ttx(t + h) - ttx(t - h)) / (2 * h)
    # t_tx''' ~ (2 pi f)^2 times the second derivative scale: error <= h^2 / 6 sup|t_tx'''|; sup|t_tx'''| <= 4 (2 pi f_m)^2 beta_m (1 + O(beta))
    bound = h * h / 6.0 * 8.0 * o.w ** 2 * o.beta_m + 1e-9
    assert np.max(np.abs(num - o.kappa(t))) <= bound


@pytest.mark.parametrize("kind,model", [("sawtooth", "vco"), ("triangle", "vco"), ("sfcw", "continuous")])
def test_oracle_phase_is_the_integral_of_the_frequency_for_the_continuous_models(kind, model):
    """'vco' / 'continuous': cycles(t) - cycles(t0) = int f ds (Stage 1 definition), checked with scipy quad over the segment breakpoints."""
    if kind == "sfcw":
        w = B.Wave(kind, model, f0=1000.0, df=500.0, N=8, Ts=2.0e-3)
    else:
        w = B.Wave(kind, model, f0=1000.0, B=4000.0, Tc=0.01, Tidle=0.00225 if kind == "sawtooth" else 0.0)
    t0, t1 = 0.0031, 0.0 + 3.7 * w.T
    br = w.boundaries(t0, t1)
    val, err = spi.quad(lambda s: float(w.freq(np.array(s))), t0, t1, points=list(br), limit=400, epsabs=1e-10, epsrel=1e-13)
    assert val == pytest.approx(float(w.cycles(np.array(t1)) - w.cycles(np.array(t0))), rel=1e-11, abs=1e-8)


@pytest.mark.parametrize("kind,model", MODELS)
def test_oracle_phase_equals_the_accepted_stage1_generator(kind, model):
    """The accepted Stage 1 / Stage 2 generator (reference module) gives the same phase differences as the re-derived definitions."""
    cfg, r = B.run_scene(kind, model, n=1500)
    sc = B.scene_of(cfg, r, kind, model)
    T = cfg.scene.build_chain().transmitter
    t = np.asarray(r.t_s)
    D, t_lo, t_tx, fe, Rr, same = sc.parts(t)
    kw = cfg.scene.generator_kwargs()
    ph_ref = np.asarray(T.phase(t_lo, **kw)) - np.asarray(T.phase(t_tx, **kw))        # absolute phases: fine at the scaled scale (|phi| ~ 1e4 rad)
    assert np.max(np.abs(ph_ref - B.TWO_PI * sc.cycles(t))) <= 1e-7                  # EMPIRICAL margin x1e3 over the ~1e-10 observed (rounding of |phi| ~ 1e4 rad)


@pytest.mark.parametrize("kind,model", MODELS)
def test_exact_beat_input_equals_the_e5_difference_channel(kind, model):
    """The independent exact input u(t) = g a(t) cos(Phi(t)) reproduces the E5 samples of the oscillating row (so the E5 composition on
    a swept / stepped carrier is verified, and the oracle input is the physical one). EMPIRICAL tolerance 1e-9 of the peak (observed ~1e-13:
    |Phi| <= 1e5 rad gives a rounding of ~1e-11 rad)."""
    cfg, r = B.run_scene(kind, model)
    sc = B.scene_of(cfg, r, kind, model)
    u5 = np.asarray(r.if_signal_v)
    ok = np.isfinite(u5)
    assert ok.sum() > 0.99 * u5.size and sc.C_spread <= 1e-12                          # amplitude model a = C f^-p R^-2 holds on the record
    assert np.max(np.abs(sc.u(np.asarray(r.t_s))[ok] - u5[ok])) <= 1e-9 * np.max(np.abs(u5[ok]))


def test_amplitude_model_with_the_constant_gain_antenna_has_the_inverse_frequency_factor():
    """'constant_gain' antenna (p = 1): |V| R(t_r)^2 f_echo is constant (a ~ f^-1), the factor the derivation carries in the Lipschitz / curvature rows."""
    from fmcwsim import receiver as rx
    cfg, r = B.run_scene("sawtooth", "vco", ant=rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_gain"))
    sc = B.scene_of(cfg, r, "sawtooth", "vco")
    assert sc.p == 1 and sc.C_spread <= 1e-12
    env = np.abs(np.asarray(r.target_rf_phasor_v[0]))
    D, t_lo, t_tx, fe, Rr, same = sc.parts(np.asarray(r.t_s))
    assert np.ptp(env * Rr ** 2) / np.max(env * Rr ** 2) > 1e-3                          # the f^-1 factor is NOT negligible: p = 0 would be wrong
    assert np.max(np.abs(sc.u(np.asarray(r.t_s)) - np.asarray(r.if_signal_v))) <= 1e-9 * np.max(np.abs(r.if_signal_v))


def test_lti_oracle_equals_scipy_lsim_on_a_smooth_input():
    ch = cas.IFChain(hpf=flt.design("butterworth", 1, 100.0, kind="highpass"), lpf=flt.design("butterworth", 3, 800.0), gain_v=2.0)
    t = np.arange(0, 2000) * 2.0e-5
    u = np.sin(2 * np.pi * 300.0 * t) + 0.3 * np.cos(2 * np.pi * 1700.0 * t)
    y = B.oracle_response(ch, t, u, u, np.arange(t.size))
    b, a = E.scipy_chain_tf(ch)
    _, ys, _ = sps.lsim(sps.lti(b, a), U=u, T=t)
    assert np.max(np.abs(y - ys)) <= 1e-9 * np.max(np.abs(ys))


def test_lti_oracle_handles_an_input_jump_exactly():
    """First-order low-pass, input jumps 0 -> 1 at t_j (inside a cell): y(t) = 1 - exp(-(t - t_j)/tau) exactly; the jump is not smeared."""
    f = flt.design("rc", 1, 100.0)
    ch = cas.IFChain(lpf=f)
    tau = 1.0 / (2 * np.pi * 100.0)
    t = np.array([0.0, 1e-3, 2e-3, 3e-3, 4e-3])
    tj = 1.4e-3
    nodes = np.unique(np.concatenate([t, [tj]]))
    ul = np.where(nodes < tj, 0.0, 1.0)
    ur = np.where(nodes >= tj, 1.0, 0.0)
    ul[nodes == tj] = 0.0
    ur[nodes == tj] = 1.0
    idx = np.searchsorted(nodes, t)
    y = B.oracle_response(ch, nodes, ul, ur, idx)
    ref = np.where(t > tj, 1.0 - np.exp(-(t - tj) / tau), 0.0)
    assert np.max(np.abs(y - ref)) <= 1e-12


@pytest.mark.parametrize("kind,model", [("sawtooth", "vco"), ("triangle", "vco"), ("sfcw", "coherent")])
def test_oracle_forward_boundary_roots_match_mpmath(kind, model):
    """E_b: the reception instant of the wave transmitted at the boundary b, bisection in the oracle vs 50-digit bisection of c (t_r - b) = R(t_r)."""
    cfg, r = B.run_scene(kind, model)
    sc = B.scene_of(cfg, r, kind, model)
    o = sc.o
    t = np.asarray(r.t_s)
    J = B.jump_instants(sc, t[0], t[-1])
    assert J.size >= 2
    mp.mp.dps = 50
    c, Rm, xr, w, ph = (mp.mpf(o.c), mp.mpf(o.Rm), mp.mpf(o.xr), 2 * mp.pi * mp.mpf(o.fm), mp.mpf(o.ph))
    R = lambda s: Rm + xr * mp.sin(w * s + ph)
    for b in sc.w.boundaries(t[0] - 0.05, t[-1] + 0.05):
        lo, hi = mp.mpf(float(b)), mp.mpf(float(b)) + R(mp.mpf(float(b)) + 1) / (c - w * xr)
        for _ in range(190):                                                    # c (t_r - b) - R(t_r) is increasing in t_r
            m = (lo + hi) / 2
            if c * (m - b) - R(m) < 0:
                lo = m
            else:
                hi = m
        tr_ = (lo + hi) / 2
        ta = float(tr_ + R(tr_) / c + mp.mpf(sc.tau_rx))
        if t[0] < ta < t[-1]:
            assert np.min(np.abs(J - ta)) <= 16 * EPS * max(abs(ta), 1e-3)



@pytest.mark.parametrize("kind,model", MODELS)
def test_oracle_same_segment_difference_equals_the_difference_of_the_absolute_phases(kind, model):
    """The two oracle paths (exact quadratic difference inside a segment; difference of repetition-local absolute phases) agree where both are
    valid (scaled scene, |phi| ~ 1e4 cycles-rad: rounding 1e-11 cycles)."""
    if kind == "sfcw":
        w = B.Wave(kind, model, f0=1000.0, df=500.0, N=8, Ts=2.5e-3)
    else:
        w = B.Wave(kind, model, f0=1000.0, B=4000.0, Tc=0.01, Tidle=0.00225 if kind == "sawtooth" else 0.0)
    rng = np.random.default_rng(5)
    t_lo = rng.uniform(0.0, 3.0 * w.T, 4000)
    D = rng.uniform(-2.0e-3, 2.0e-3, 4000)
    n1, x1, s1 = w.local(t_lo)
    n2, x2, s2 = w.local(t_lo - D)
    same = (n1 == n2) & (s1 == s2) if kind != "sfcw" else (n1 == n2)
    assert same.sum() > 1500
    a = w.same_segment_cycles(t_lo[same], D[same])
    b = w.cycles(t_lo[same]) - w.cycles(t_lo[same] - D[same])
    assert np.max(np.abs(a - b)) <= 1e-9                                                       # EMPIRICAL: rounding of ~1e2 cycles (observed ~1e-13)

