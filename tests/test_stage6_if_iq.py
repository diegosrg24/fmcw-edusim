"""Increment 6.3: I/Q filtering, AC coupling (DC block), IF cascades, initial states and transients
(fmcwsim/if_iq.py). SYNTHETIC.

Oracles are INDEPENDENT of the module (R6.0-07): the product transfer function H(s) = G_v prod_k gain_k
prod(s - z) / prod(s - p) of the 6.1 (zeros, poles, gain) built HERE and evaluated directly at s = j 2 pi f (signed
f); exact rest responses by partial fractions of H(s) U(s) computed here (simple poles); scipy.signal.lsim / step on
scipy's own realization (ZerosPolesGain(...).to_ss() of the product built here, time normalized by w0); trapezoid
integrals of |h_sp| from the residues computed here (L1 norms, tails, sup); FFT line spectra of the sampled
baseband; scipy.special.jv is not needed (the FFT is the Jacobi-Anger oracle); least-squares fits of e^{+-j w t};
per-branch real-phasor filtering for the composed I/Q formula. Every tolerance is computed in this file; a module
value is never its own tolerance (a module BOUND is only checked to bound the error against an independent oracle).
Every parameter is an EXAMPLE; every number is SYNTHETIC.
"""
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg as sla
from scipy import signal

from fmcwsim import antenna as an
from fmcwsim import if_cascade as C
from fmcwsim import if_chain as IC
from fmcwsim import if_filter as F
from fmcwsim import if_iq as Q
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

TWO_PI = 2.0 * math.pi
W0 = TWO_PI * 1000.0                 # time normalization of the scipy realizations (conditioning only)
NUM_REL = 1.0e-3                     # relative margin of the trapezoid integrals of |h_sp| (grid of 400001 points)
RT = 1.0e-9                          # relative agreement target of two exact-FOH / closed-form evaluations

# ------------------------------------------------------------------------------------------------ chains (EXAMPLE)
HP1 = F.design("rc", 1, 50.0, kind="highpass")
HP2 = F.design("butterworth", 2, 100.0, kind="highpass")
LP4 = F.design("butterworth", 4, 2000.0)
LP4B = F.design("butterworth", 4, 2200.0)
POST = F.design("bessel", 2, 5000.0)
CHEB = F.design("chebyshev1", 3, 1500.0, ripple_db=1.0)
CASCADE = C.IFChain(hpf=HP1, gain_v=10.0, lpf=LP4, post=(POST,))
CHAINS = {
    "cascade": CASCADE,
    "lpf": C.IFChain(lpf=LP4),
    "hpf2_gain": C.IFChain(hpf=HP2, gain_v=2.0),
    "cheb_ac": C.IFChain(hpf=F.design("rc", 1, 20.0, kind="highpass"), gain_v=3.0, lpf=CHEB),
}

# ------------------------------------------------------------------------------------------------ Stage 5 scene
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
RXA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")     # constant amplitude along the chirp
MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
DELAYS = md.DelayConfig(0.25e-3, 0.1e-3)
GAMMA, KAPPA = 0.013, -0.021
IMB = iqm.IQConfig(gain_error=0.04, phase_error_rad=0.07, dc_offset_i_v=GAMMA, dc_offset_q_v=KAPPA)
SAW = wf.make_waveform(wf.example_scaled("sawtooth"))
TRI = wf.make_waveform(wf.example_scaled("triangle"))
CW = wf.example_cw_scaled()


def _scene(w, specs, pm, iq, t):
    c3 = s3.Stage3Config(w, TXC, ANT, 0.3, tuple(specs), c=1000.0, phase_model=pm)
    c4 = s4.Stage4Config(stage3=c3, antenna=RXA, chain=EX_CHAIN, noise=None)
    return s5.simulate(s5.Stage5Config(c4, MULT, iq, DELAYS, ml.LeakageConfig()), np.asarray(t, float))


# ------------------------------------------------------------------------------------------------ oracles (here)
def _sections(chain):
    out = [] if chain.hpf is None else [chain.hpf]
    if chain.lpf is not None:
        out.append(chain.lpf)
    return out + list(chain.post)


def zpk(chain):
    """Product (zeros, poles, gain) of the chain built from the 6.1 design data and G_v."""
    z, p, k = [], [], float(chain.gain_v)
    for f in _sections(chain):
        z += list(np.asarray(f.zeros_rad_s, dtype=complex))
        p += list(np.asarray(f.poles_rad_s, dtype=complex))
        k *= float(f.gain)
    return np.array(z, dtype=complex), np.array(p, dtype=complex), k


def H(chain, f_hz):
    """H(s) at s = j 2 pi f, direct product (signed f; no conjugation rule used)."""
    z, p, k = zpk(chain)
    s = 1j * TWO_PI * np.atleast_1d(np.asarray(f_hz, dtype=float))
    num = np.ones(s.shape, dtype=complex)
    den = np.ones(s.shape, dtype=complex)
    for zi in z:
        num = num * (s - zi)
    for pi in p:
        den = den * (s - pi)
    return k * num / den


def residues(chain):
    """Simple-pole partial fractions H(s) = D + sum r_i / (s - p_i)."""
    z, p, k = zpk(chain)
    r = np.array([k * np.prod(pi - z) / np.prod(np.delete(pi - p, i)) for i, pi in enumerate(p)], dtype=complex)
    return p, r, (k if len(z) == len(p) else 0.0)


def hsp(chain, tau):
    p, r, _ = residues(chain)
    h = np.zeros(np.shape(tau))
    for pi, ri in zip(p, r):
        h = h + np.real(ri * np.exp(pi * tau))
    return h


def l1_num(chain, tau0=0.0, n=400001):
    """Trapezoid integral of |h_sp| over [tau0, tau0 + 60 / min|Re p|] and max |h_sp| there."""
    p = zpk(chain)[1]
    tau = np.linspace(tau0, tau0 + 60.0 / float(np.min(np.abs(p.real))), n)
    a = np.abs(hsp(chain, tau))
    return float(np.sum((a[1:] + a[:-1]) * np.diff(tau)) / 2.0), float(np.max(a))


def tail_fn(chain, n=400001, conservative=True):
    """Numerical tail tau -> int_tau^inf |h_sp|: conservative (floor grid point, x (1 + NUM_REL)) for test-side
    tolerances, or plain linear interpolation (conservative=False) for checks that a module bound encloses it."""
    p = zpk(chain)[1]
    Tm = 60.0 / float(np.min(np.abs(p.real)))
    tau = np.linspace(0.0, Tm, n)
    a = np.abs(hsp(chain, tau))
    cum = np.concatenate([[0.0], np.cumsum((a[1:] + a[:-1]) * np.diff(tau) / 2.0)])
    total = cum[-1]

    def tail(x):
        x = np.clip(np.asarray(x, dtype=float), 0.0, Tm)
        if not conservative:
            return total - np.interp(x, tau, cum)
        idx = np.clip(np.searchsorted(tau, x, side="right") - 1, 0, n - 1)
        return (total - cum[idx]) * (1.0 + NUM_REL)
    return tail, float(total), float(np.max(a))


def rest_response(chain, t, comps, t_start):
    """Exact response to u(t) = sum Re(c e^{j w t}) for t >= t_start (0 before; rest): partial fractions of
    H(s) / (s - j w): H(j w) e^{j w tau} + sum r_i e^{p_i tau} / (p_i - j w)."""
    p, r, _ = residues(chain)
    t = np.asarray(t, dtype=float)
    tau = t - t_start
    on = tau >= 0.0
    y = np.zeros(t.shape)
    for c, w in comps:
        cc = c * np.exp(1j * w * t_start)
        yc = H(chain, w / TWO_PI)[0] * np.exp(1j * w * tau[on])
        for pi, ri in zip(p, r):
            yc = yc + ri * np.exp(pi * tau[on]) / (pi - 1j * w)
        y[on] += np.real(cc * yc)
    return y


def steady_response(chain, t, comps):
    return sum(np.real(c * H(chain, w / TWO_PI)[0] * np.exp(1j * w * np.asarray(t))) for c, w in comps)


def comps_decl(comps):
    """(U, L, K) of u = sum Re(c e^{j w t}): sup, sup|u'|, sup|u''| upper bounds (triangle inequality)."""
    return (sum(abs(c) for c, _ in comps), sum(abs(c) * abs(w) for c, w in comps),
            sum(abs(c) * w * w for c, w in comps))


def scipy_ss(chain):
    z, p, k = zpk(chain)
    return signal.ZerosPolesGain(z / W0, p / W0, k / W0 ** (len(p) - len(z))).to_ss()


def fit_lines(t, z, f_hz):
    """Least-squares coefficients (P, R, c0) of z(t) = P e^{j w t} + R e^{-j w t} + c0."""
    w = TWO_PI * f_hz
    Bm = np.stack([np.exp(1j * w * t), np.exp(-1j * w * t), np.ones(t.shape)], axis=1)
    coef, *_ = np.linalg.lstsq(Bm, z, rcond=None)
    return coef


def _reason(excinfo):
    return getattr(excinfo.value, "details", {}).get("reason")


# ================================================================================================ chain norms
@pytest.mark.parametrize("name", list(CHAINS))
def test_chain_norms_enclose_numerical_impulse_norms(name):
    ch = CHAINS[name]
    nm = Q.chain_norms(ch)
    l1, hmax = l1_num(ch)
    _, _, D = residues(ch)
    assert nm.d_chain == pytest.approx(D, abs=1e-12)
    assert nm.h1_sp_upper >= l1 * (1.0 - NUM_REL)
    assert nm.tv_upper >= (abs(D) + l1) * (1.0 - NUM_REL)
    assert nm.hsup_upper >= hmax * (1.0 - 1e-9)
    for tau in (5e-5, 3e-4, 2e-3, 1e-2):
        tl, _ = l1_num(ch, tau)
        assert nm.tail(tau) >= tl * (1.0 - NUM_REL)
    taus = np.linspace(0.0, 0.05, 400)
    tv = nm.tail(taus)
    assert np.all(np.diff(tv) <= 0.0)
    assert nm.tail(0.0) == nm.h1_sp_upper
    if name == "lpf":                     # single section: the certified enclosure is not loose
        assert nm.h1_sp_upper <= l1 * (1.0 + 1e-2)


def test_periodic_tail_encloses_the_sum_of_shifted_tails():
    ch = CASCADE
    nm = Q.chain_norms(ch)
    T = 0.01
    tail, _, _ = tail_fn(ch, conservative=False)
    for tau in (-0.01, -0.004, 0.0, 0.003):
        s = float(np.sum(tail(tau + T * np.arange(1, 40))))
        assert nm.periodic_tail(tau, T) >= s * (1.0 - NUM_REL)
        assert np.isfinite(nm.periodic_tail(tau, T))


def test_tail_bound_of_two_identical_sections_encloses_the_erlang_closed_form():
    # two identical first-order RC low-pass sections (EXAMPLE, f_c = 100 Hz): h = a^2 s e^{-a s} (Erlang-2), so the
    # exact tail is int_tau^inf h = (1 + x) e^{-x}, x = a tau (closed form, independent of the module). A tail bound
    # that ignores the convolution spreading (tau instead of tau / n) falls below it for x > 1.
    lp = F.design("rc", 1, 100.0)
    ch = C.IFChain(lpf=lp, post=(lp,))
    nm = Q.chain_norms(ch)
    a = TWO_PI * 100.0
    xs = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0])
    exact = (1.0 + xs) * np.exp(-xs)
    tb = nm.tail(xs / a)
    assert np.all(tb >= exact * (1.0 - 1e-12))
    assert tb[-1] < 1e-3                                     # not vacuous far out
    # ||h_sp||_1 = 1 exactly (positive kernel, unit DC gain; the simple-pole helpers of this file do not apply to the
    # double pole, the closed form is the oracle)
    assert nm.h1_sp_upper >= 1.0 * (1.0 - 1e-12) and nm.tail(0.0) == nm.h1_sp_upper
    eps = 1e-3
    tau = Q.memory_horizon(nm, 1.0, eps)                     # criterion holds with the exact tail
    assert (1.0 + a * tau) * math.exp(-a * tau) <= eps


def test_memory_horizon_is_the_settling_criterion_and_warm_up_masks_nothing():
    ch = C.IFChain(gain_v=3.0, lpf=LP4, post=(POST,))       # two sections, settles within the record
    nm = Q.chain_norms(ch)
    comps = [(1.0, TWO_PI * 700.0), (0.3, 0.0)]
    U, L, K = comps_decl(comps)
    eps = 1e-3
    tau = Q.memory_horizon(nm, U, eps)
    assert U * nm.tail(tau) <= eps
    assert U * nm.tail(tau * (1.0 - 1e-9)) > eps          # infimum: bisection to adjacent floats
    assert U * l1_num(ch, tau)[0] <= eps                   # the criterion holds with the true tail
    dt = 5e-6
    t = np.arange(0.0, 0.03, dt)
    u = sum(np.real(c * np.exp(1j * w * t)) for c, w in comps)
    o = Q.propagate_chain(ch, t, u, input_sup_v=U, input_lipschitz_v_per_s=L, curvature_v_per_s2=K,
                          output_tolerance_v=1e-2, warm_up_epsilon_v=eps)
    assert o.memory_horizon_s == tau
    np.testing.assert_array_equal(o.warm_up, t < t[0] + tau)
    assert not np.any(o.masked) and np.all(np.isfinite(o.output_v))
    # meaning of warm_up: after it the rest response is within eps of the response to ANY past bounded by U
    # (here the steady state); test-side FOH term from the numerical L1 norm
    yss = steady_response(ch, t, comps)
    l1, _ = l1_num(ch)
    foh = dt ** 2 * K / 8.0 * l1 * (1.0 + NUM_REL)
    late = ~o.warm_up
    assert np.max(np.abs(o.output_v[late] - yss[late])) <= eps + foh + RT
    assert np.max(np.abs(o.output_v[o.warm_up] - yss[o.warm_up])) > eps       # the indicator is not vacuous
    for mode, kw in (("explicit", {"x0": np.zeros(o.initial_state.shape)}),):
        oe = Q.propagate_chain(ch, t, u, initial_state=mode, input_sup_v=U, input_lipschitz_v_per_s=L,
                               curvature_v_per_s2=K, output_tolerance_v=1e-2, **kw)
        assert not np.any(oe.warm_up)


# ================================================================================================ propagation
@pytest.mark.parametrize("name", list(CHAINS))
def test_rest_response_on_nonuniform_grid_matches_exact_partial_fractions(name):
    ch = CHAINS[name]
    rng = np.random.default_rng(1125)
    h = 4e-6 * (0.5 + rng.random(6000))
    t = np.concatenate([[0.0], np.cumsum(h)])
    comps = [(1.0, TWO_PI * 700.0), (0.4j, TWO_PI * 1900.0), (0.3, 0.0)]
    U, L, K = comps_decl(comps)
    u = sum(np.real(c * np.exp(1j * w * t)) for c, w in comps)
    o = Q.propagate_chain(ch, t, u, input_sup_v=U, input_lipschitz_v_per_s=L, curvature_v_per_s2=K,
                          output_tolerance_v=0.05)
    y = rest_response(ch, t, comps, 0.0)
    l1, _ = l1_num(ch)
    foh = float(np.max(h)) ** 2 * K / 8.0 * l1 * (1.0 + NUM_REL)
    scale = RT * (1.0 + float(np.max(np.abs(y))))
    err = np.abs(o.output_v - y)
    assert np.max(err) <= foh + scale                                    # test-side tolerance
    assert np.all(err <= o.output_error_bound_v + scale)                 # the module bound holds
    assert o.foh_error_bound_v[0] >= float(np.max(h)) ** 2 * K / 8.0 * l1 * (1.0 - NUM_REL)
    assert o.cell_counts["regular"] == t.shape[0] - 1
    if name == "hpf2_gain":                                              # D term (D = G_v = 2) exact at t_0
        assert o.output_v[0] == pytest.approx(2.0 * u[0], rel=1e-14)


@pytest.mark.parametrize("name", ["cascade", "cheb_ac", "hpf2_gain"])
def test_cascade_matches_scipy_lsim_on_its_own_realization(name):
    ch = CHAINS[name]
    dt = 2e-6
    t = np.arange(0.0, 0.02, dt)
    comps = [(1.0, TWO_PI * 700.0), (0.25 * np.exp(0.4j), TWO_PI * 2600.0), (0.3, 0.0)]
    U, L, K = comps_decl(comps)
    u = sum(np.real(c * np.exp(1j * w * t)) for c, w in comps)
    o = Q.propagate_chain(ch, t, u, input_sup_v=U, input_lipschitz_v_per_s=L, curvature_v_per_s2=K,
                          output_tolerance_v=0.05)
    _, yl, _ = signal.lsim(scipy_ss(ch), u, t * W0)          # exact FOH of the same samples (interp=True)
    assert np.max(np.abs(o.output_v - yl)) <= 1e-8 * (1.0 + np.max(np.abs(yl)))


@pytest.mark.parametrize("name", ["cascade", "hpf2_gain", "wide"])
def test_periodic_initial_state_is_the_fourier_steady_state(name):
    ch = CHAINS.get(name) or C.IFChain(lpf=F.design("butterworth", 2, 30000.0))
    f1 = 700.0
    T = 7.0 / f1
    M = 280                                                  # coarse: fs = 28 kHz, FOH error visible for "wide"
    dt = T / M
    t = np.arange(2 * M + 1) * dt
    comps = [(1.0, TWO_PI * f1), (0.25 * np.exp(0.4j), TWO_PI * 3.0 * f1), (0.3, 0.0)]
    U, L, K = comps_decl(comps)
    u = sum(np.real(c * np.exp(1j * w * t)) for c, w in comps)
    o = Q.propagate_chain(ch, t, u, initial_state="periodic", period_s=T, input_sup_v=U,
                          input_lipschitz_v_per_s=L, curvature_v_per_s2=K, output_tolerance_v=0.5)
    yss = steady_response(ch, t, comps)
    l1, _ = l1_num(ch)
    scale = RT * (1.0 + float(np.max(np.abs(yss))))
    err = np.abs(o.output_v - yss)
    assert np.max(err) <= dt ** 2 * K / 8.0 * l1 * (1.0 + NUM_REL) + scale
    assert np.all(err <= o.output_error_bound_v + scale)
    assert o.periodic_details["m"] == M
    assert o.periodic_details["cond_I_minus_PhiT"] < 1e6
    assert not np.any(o.warm_up)
    if name == "wide":                                       # the FOH error is real and below the bound
        assert np.max(err) > 1e-4 * np.max(np.abs(yss))


def test_explicit_initial_state_decay_vs_scipy_lsim_and_state_error_bound():
    ch = CASCADE
    ss = C.combined_state_space(ch, "mixer")                 # used only as the coordinates of x0
    A, B, Cm, D = np.asarray(ss.A), np.asarray(ss.B).reshape(-1, 1), np.asarray(ss.C).reshape(1, -1), float(ss.D)
    n = A.shape[0]
    rng = np.random.default_rng(20261125)
    x0 = 0.01 * rng.standard_normal(n)
    t = np.arange(0.0, 0.04, 5e-6)
    zero = np.zeros_like(t)
    eta = 1e-3
    kw = dict(input_sup_v=0.0, input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0, output_tolerance_v=1.0)
    o = Q.propagate_chain(ch, t, zero, initial_state="explicit", x0=x0, x0_bound_v=eta, **kw)
    sysn = signal.StateSpace(A / W0, B / W0, Cm, np.array([[D]]))
    _, yl, xl = signal.lsim(sysn, zero, t * W0, X0=x0)
    assert np.max(np.abs(o.output_v - yl)) <= 1e-10 * (1.0 + np.max(np.abs(yl)))
    np.testing.assert_allclose(o.final_state, xl[-1], rtol=0, atol=1e-12 * (1.0 + np.max(np.abs(x0))))
    assert o.output_v[0] == pytest.approx(float((Cm @ x0)[0]), rel=1e-13)
    assert np.max(np.abs(yl)) > 0.05                          # a real transient, decaying
    assert abs(o.output_v[-1]) < 1e-3 * np.max(np.abs(yl))
    for _ in range(3):
        dx = rng.standard_normal(n)
        dx *= eta / np.linalg.norm(dx)
        o2 = Q.propagate_chain(ch, t, zero, initial_state="explicit", x0=x0 + dx, **kw)
        assert np.all(np.abs(o2.output_v - o.output_v) <= o.initial_state_error_bound_v * (1.0 + 1e-9) + 1e-15)
    k = np.array([0, 500, 7999])
    for j in k:                                               # bound = ||C e^{A t}||_2 eta (scipy expm here)
        ref = np.linalg.norm(Cm @ sla.expm(A * t[j])) * eta
        assert o.initial_state_error_bound_v[j] == pytest.approx(ref, rel=1e-8, abs=1e-15)


def test_step_at_a_non_sample_boundary_is_exact_and_an_undeclared_jump_is_refused():
    ch = CASCADE
    b0 = 1.234567e-3
    t = np.arange(0.0, 0.02, 5e-6)
    u = (t >= b0).astype(float)
    kw = dict(input_sup_v=1.0, input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0)
    o = Q.propagate_chain(ch, t, u, boundaries=(b0,), output_tolerance_v=1e-6, **kw)
    y = rest_response(ch, t, [(1.0, 0.0)], b0)
    assert np.max(np.abs(o.output_v - y)) <= 1e-10 * (1.0 + np.max(np.abs(y)))
    assert o.cell_counts["split"] == 1
    with pytest.raises(ValueError) as e:
        Q.propagate_chain(ch, t, u, output_tolerance_v=1e-6, **kw)
    assert _reason(e) == "declaration_contradicted"


def test_kink_between_samples_split_cell_deviation_is_bounded():
    ch = C.IFChain(lpf=LP4)
    dt = 5e-6
    t = np.arange(0.0, 0.006, dt)
    b0 = 1.0e-3 + 0.37 * dt
    m = 200.0
    u = m * np.maximum(t - b0, 0.0)
    U = m * (t[-1] - b0)
    o = Q.propagate_chain(ch, t, u, boundaries=(b0,), input_sup_v=U, input_lipschitz_v_per_s=m,
                          curvature_v_per_s2=0.0, output_tolerance_v=1e-2)
    p, r, _ = residues(ch)
    tau = np.maximum(t - b0, 0.0)
    rho = H(ch, 0.0)[0].real * tau
    for pi, ri in zip(p, r):
        rho = rho + np.real(ri * (np.exp(pi * tau) - 1.0) / pi ** 2)
    y = m * rho                                              # ramp response = integral of the step response
    _, _, hmax = tail_fn(ch)
    err = np.abs(o.output_v - y)
    scale = RT * (1.0 + np.max(np.abs(y)))
    assert np.max(err) <= m * dt * hmax * dt * (1.0 + NUM_REL) + scale      # dev <= L h over a width-h part
    assert np.all(err <= o.output_error_bound_v + scale)
    assert np.max(o.gap_error_bound_v) > 0.0 and o.cell_counts["split"] == 1
    with pytest.raises(ValueError) as e:
        Q.propagate_chain(ch, t, u, input_sup_v=U, input_lipschitz_v_per_s=m, curvature_v_per_s2=0.0,
                          output_tolerance_v=1e-2)
    assert _reason(e) == "declaration_contradicted"


def test_masks_nan_in_nan_out_and_bounds_hold_against_the_exact_oracle():
    ch = C.IFChain(gain_v=3.0, lpf=LP4)
    dt = 2e-6
    t = np.arange(0.0, 0.012, dt)
    N = t.shape[0]
    comps = [(1.0, TWO_PI * 700.0), (0.3, 0.0)]
    U, L, K = comps_decl(comps)
    u_true = sum(np.real(c * np.exp(1j * w * t)) for c, w in comps)
    u = u_true.copy()
    und = np.zeros(N, dtype=bool)
    und[2000:2004] = True
    unc = np.zeros(N, dtype=bool)
    unc[3000:3003] = True
    u[und] = np.nan
    u[unc] = 1.0e6                                           # flagged uncertain: must never enter a map
    g1, g2 = t[4000] + 0.3 * dt, t[4010] + 0.6 * dt
    mem_eps = 1e-2
    o = Q.propagate_chain(ch, t, u, uncertain=unc, gaps=((g1, g2),), input_sup_v=U, input_lipschitz_v_per_s=L,
                          curvature_v_per_s2=K, output_tolerance_v=0.5, memory_epsilon_v=mem_eps)
    gap_int = (t > g1) & (t < g2)
    np.testing.assert_array_equal(o.input_masked, und | unc)
    np.testing.assert_array_equal(o.gap_masked, gap_int)
    assert np.all(o.masked[und | unc | gap_int])
    assert np.all(np.isnan(o.output_v[o.masked])) and np.all(np.isfinite(o.output_v[~o.masked]))
    np.testing.assert_array_equal(o.masked, o.input_masked | o.gap_masked | o.memory_masked)
    assert np.any(o.memory_masked)
    mm = np.flatnonzero(o.memory_masked)
    assert mm[0] == 2004 and np.all(np.diff(mm) == 1)        # forward memory mask right after the undefined run
    assert np.all(o.undefined_error_bound_v[mm] > mem_eps)
    after_mm = np.arange(N) > mm[-1]
    assert np.all(o.undefined_error_bound_v[after_mm] <= mem_eps)
    y = rest_response(ch, t, comps, 0.0)
    m = ~o.masked
    scale = RT * (1.0 + np.max(np.abs(y)))
    err = np.abs(o.output_v - y)
    assert np.all(err[m] <= o.output_error_bound_v[m] + scale)
    # test-side tolerance: per event, deviation <= dev (U: zero part, 2U: holds within [-U, U]) times
    # min(hmax * width, tail(t - end)); plus the FOH term
    tail, l1, hmax = tail_fn(ch)
    tol = np.full(N, dt ** 2 * K / 8.0 * l1 * (1.0 + NUM_REL)) + scale
    for (lo, hi, dev) in ((t[1999], t[2004], U), (t[2999], t[3003], 2.0 * U), (t[4000], t[4011], 2.0 * U)):
        after = t >= hi
        tol[after] += dev * np.minimum(hmax * (hi - lo) * (1.0 + NUM_REL), tail(t[after] - hi))
    assert np.all(err[m] <= tol[m])
    assert np.max(err[m & (t > t[4011])]) > 1e-6             # the events are visible (not a vacuous check)


def test_propagate_chain_refusals():
    ch = C.IFChain(lpf=LP4)
    t = np.arange(0.0, 2e-3, 2e-6)
    w = TWO_PI * 700.0
    u = np.cos(w * t)
    base = dict(input_sup_v=1.0, input_lipschitz_v_per_s=w, curvature_v_per_s2=w * w, output_tolerance_v=1e-2)
    with pytest.raises(ValueError) as e:
        Q.propagate_chain(ch, t, u, **{**base, "output_tolerance_v": 1e-12})
    assert _reason(e) == "output_tolerance_exceeded" and e.value.details["bound_v"] > 1e-12
    for arg, val in (("input_sup_v", 0.5), ("input_lipschitz_v_per_s", 0.5 * w),
                     ("curvature_v_per_s2", 0.5 * w * w)):
        with pytest.raises(ValueError) as e:
            Q.propagate_chain(ch, t, u, **{**base, arg: val})
        assert _reason(e) == "declaration_contradicted" and e.value.details["argument"] == arg
    with pytest.raises(ValueError):
        Q.propagate_chain(ch, t, u, initial_state="steady", **base)
    with pytest.raises(ValueError):
        Q.propagate_chain(ch, t, u, x0=np.zeros(4), **base)
    with pytest.raises(ValueError):
        Q.propagate_chain(ch, t, u, initial_state="explicit", **base)
    with pytest.raises(ValueError) as e:
        Q.propagate_chain(ch, t, u, initial_state="periodic", period_s=1.0 / 700.0 + 0.3e-6, **base)
    assert _reason(e) == "period_grid_mismatch"
    un = u.copy()
    un[10] = np.nan
    with pytest.raises(ValueError) as e:
        Q.propagate_chain(ch, t, un, initial_state="periodic", period_s=t[500] - t[0], **base)
    assert _reason(e) == "unsupported_initial_state"
    with pytest.raises(ValueError):
        Q.propagate_chain(ch, t[::-1], u, **base)
    with pytest.raises(ValueError):
        Q.propagate_chain(ch, t, u, uncertain=np.zeros(t.shape, dtype=int), **base)
    with pytest.raises(ValueError):
        Q.propagate_chain(ch, t, u, gaps=((1e-3, 1e-3),), **base)


def test_limiting_case_lpf_only_unit_gain_agrees_with_if_chain_propagate_samples():
    dt = 2e-6
    t = np.arange(0.0, 0.01, dt)
    w = TWO_PI * 700.0
    u = np.cos(w * t) + 0.3
    kw = dict(input_sup_v=1.3, input_lipschitz_v_per_s=w, curvature_v_per_s2=w * w, output_tolerance_v=1e-2)
    o1 = Q.propagate_chain(C.IFChain(lpf=LP4), t, u, **kw)
    o2 = IC.propagate_samples(LP4, t, u, **kw)
    d = np.abs(o1.output_v - o2.output_v)
    # review R6.3-10: the rounding allowance is test-side (RT relative), not the modules' roundoff estimates
    lim = o1.output_error_bound_v + o2.output_error_bound_v + RT * (1.0 + float(np.max(np.abs(o2.output_v))))
    assert np.all(d <= lim)
    np.testing.assert_array_equal(o1.masked, o2.masked)
    assert o1.memory_horizon_s == pytest.approx(o2.memory_horizon_s, rel=1e-12)


# ================================================================================================ composed I/Q
@pytest.mark.parametrize("f", [-700.0, 700.0, 1900.0, -2500.0])
def test_composed_iq_formula_matches_per_branch_real_filtering(f):
    ci = C.IFChain(gain_v=2.0, lpf=LP4)
    cq = C.IFChain(gain_v=2.1, lpf=CHEB)                    # strongly mismatched EXAMPLE pair
    a = 1.03 * np.exp(0.035j)
    b = 0.02 * np.exp(-0.7j)
    A = 0.7 * np.exp(1.1j)
    r = Q.iq_line_response(ci, cq, [f], a, b, GAMMA, KAPPA)
    # z = a A e^{jwt} + b conj(A) e^{-jwt}: I = Re(cI e^{jwt}), Q = Re(cQ e^{jwt}) with the phasors below; each real
    # branch is filtered by its own H at s = j w (signed); z' = I' + j Q' = P e^{jwt} + R e^{-jwt}
    cI = A * (a + np.conj(b))
    cQ = -1j * A * (a - np.conj(b))
    XI = H(ci, f)[0] * cI
    XQ = H(cq, f)[0] * cQ
    P = 0.5 * (XI + 1j * XQ)
    R = 0.5 * (np.conj(XI) + 1j * np.conj(XQ))
    assert r.desired_factor[0] * A == pytest.approx(P, rel=1e-12)
    assert r.image_factor[0] * np.conj(A) == pytest.approx(R, rel=1e-12)
    assert r.image_ratio[0] == pytest.approx(abs(R) ** 2 / abs(P) ** 2, rel=1e-11)
    assert Q.image_ratio(ci, cq, [f], a, b)[0] == pytest.approx(abs(R) ** 2 / abs(P) ** 2, rel=1e-11)
    assert r.dc_v == pytest.approx(H(ci, 0.0)[0] * GAMMA + 1j * H(cq, 0.0)[0] * KAPPA, rel=1e-12)
    assert r.image_ratio_mixer == pytest.approx(abs(b) ** 2 / abs(a) ** 2, rel=1e-14)
    # numerical check of the algebra on a dense analytic grid (fit of e^{+-jwt})
    tt = np.linspace(0.0, 20.0 / abs(f), 4001)[:-1]
    w = TWO_PI * f
    zp = np.real(XI * np.exp(1j * w * tt)) + 1j * np.real(XQ * np.exp(1j * w * tt))
    Pf, Rf, c0 = fit_lines(tt, zp, f)
    assert Pf == pytest.approx(P, abs=1e-12) and Rf == pytest.approx(R, abs=1e-12) and abs(c0) < 1e-12


def _iq_periodic(ci, cq, a, b, A, f, M=5000):
    T = 0.01                                                 # 7 periods of 700 Hz
    dt = T / M
    t = np.arange(M + 1) * dt
    w = TWO_PI * f
    z = a * A * np.exp(1j * w * t) + b * np.conj(A) * np.exp(-1j * w * t)
    amp = abs(a * A) + abs(b * A)
    outs = []
    for ch, x in ((ci, z.real), (cq, z.imag)):
        outs.append(Q.propagate_chain(ch, t, x, initial_state="periodic", period_s=T, input_sup_v=amp,
                                      input_lipschitz_v_per_s=amp * abs(w), curvature_v_per_s2=amp * w * w,
                                      output_tolerance_v=1e-2))
    zp = outs[0].output_v + 1j * outs[1].output_v
    coef = fit_lines(t[:-1], zp[:-1], f)
    e = dt ** 2 * amp * w * w / 8.0 * (l1_num(ci)[0] + l1_num(cq)[0]) * (1.0 + NUM_REL) + 1e-12
    return coef, e


@pytest.mark.parametrize("f", [700.0, -700.0])
def test_identical_chains_keep_the_mixer_coefficients(f):
    ch = C.IFChain(gain_v=2.0, lpf=LP4)
    a = 1.04 * np.exp(0.035j)
    b = 0.0351 * np.exp(1.2j)
    A = 0.9 * np.exp(-0.4j)
    (P, R, c0), e = _iq_periodic(ch, ch, a, b, A, f)
    Hp, Hm = H(ch, f)[0], H(ch, -f)[0]
    assert abs(P / (A * Hp) - a) <= e / abs(A * Hp)
    assert abs(R / (np.conj(A) * Hm) - b) <= e / abs(A * Hm)
    assert abs(c0) <= e
    assert Q.image_ratio(ch, ch, [f, 3 * f, 0.1 * f], a, b) == pytest.approx(abs(b) ** 2 / abs(a) ** 2, rel=1e-12)
    rr = Q.iq_line_response(ch, ch, [f], a, b)
    assert rr.desired_factor[0] == pytest.approx(a * Hp, rel=1e-12)
    assert rr.image_factor[0] == pytest.approx(b * Hm, rel=1e-12)


@pytest.mark.parametrize("f", [700.0, -700.0, 1500.0])
def test_mismatched_chains_image_ratio_measured_by_least_squares_fit(f):
    ci = C.IFChain(lpf=LP4)
    cq = C.IFChain(lpf=LP4B)
    (P, R, c0), e = _iq_periodic(ci, cq, 1.0, 0.0, 1.0, f)          # I = cos(wt), Q = sin(wt): ideal mixer
    Pt = 0.5 * (H(ci, f)[0] + H(cq, f)[0])
    Rt = 0.5 * (H(ci, -f)[0] - H(cq, -f)[0])
    assert abs(P - Pt) <= e and abs(R - Rt) <= e
    ratio_mod = Q.image_ratio(ci, cq, [f])[0]
    assert ratio_mod == pytest.approx(abs(Rt) ** 2 / abs(Pt) ** 2, rel=1e-10)
    rho = abs(R) / abs(P)                                            # measured amplitude ratio
    drho = (e + math.sqrt(ratio_mod) * e) / (abs(P) - e)
    assert abs(rho - math.sqrt(ratio_mod)) <= drho
    assert ratio_mod > 1e-5                                         # a real filter-made image (mixer ideal)
    assert Q.image_ratio(ci, cq, [0.0])[0] == 0.0                   # H_I(0) = H_Q(0): no image at DC


# ================================================================================================ AC coupling
def test_first_order_dc_block_step_and_settling_closed_forms():
    fc = 50.0
    tau = 1.0 / (TWO_PI * fc)
    ch = C.IFChain(hpf=HP1)
    t = np.linspace(0.0, 10.0 * tau, 2001)
    s = Q.chain_step_response(ch, t)
    assert np.max(np.abs(s - np.exp(-t / tau))) <= 1e-12
    o = Q.propagate_chain(ch, t, np.ones_like(t), input_sup_v=1.0, input_lipschitz_v_per_s=0.0,
                          curvature_v_per_s2=0.0, output_tolerance_v=1e-9)
    assert np.max(np.abs((1.0 - o.output_v) - (1.0 - np.exp(-t / tau)))) <= 1e-12   # capacitor charge
    fs = Q.first_order_settling(fc)
    assert fs["tau_s"] == pytest.approx(tau, rel=1e-15)
    assert fs["t_10pct_s"] / tau == pytest.approx(2.302585092994046, rel=1e-15)
    assert fs["t_1pct_s"] / tau == pytest.approx(4.605170185988092, rel=1e-15)
    st = Q.step_settling(ch)
    assert st["t_0.1"] == pytest.approx(fs["t_10pct_s"], rel=1e-6)
    assert st["t_0.01"] == pytest.approx(fs["t_1pct_s"], rel=1e-6)
    assert Q.dc_residual(ch) == 0.0
    for chn in CHAINS.values():
        assert Q.dc_residual(chn) == pytest.approx(H(chn, 0.0)[0].real, abs=1e-12)


@pytest.mark.parametrize("name", ["cascade", "hpf2_gain", "cheb_ac"])
def test_cascade_step_response_vs_scipy_step(name):
    ch = CHAINS[name]
    t = np.linspace(0.0, 0.02, 4001)
    _, ys = signal.step(scipy_ss(ch), T=t * W0)
    s = Q.chain_step_response(ch, t)
    assert np.max(np.abs(s - ys)) <= 1e-8 * (1.0 + np.max(np.abs(ys)))
    y = rest_response(ch, t, [(1.0, 0.0)], 0.0)
    assert np.max(np.abs(s - y)) <= 1e-10 * (1.0 + np.max(np.abs(y)))
    tail, _, _ = tail_fn(ch)                                  # s(t) - s(inf) = -int_t^inf h_sp
    assert np.all(np.abs(s - H(ch, 0.0)[0].real) <= tail(t) + 1e-10 * (1.0 + np.max(np.abs(s))))


def test_single_section_step_response_equals_if_filter_step_response():
    t = np.linspace(0.0, 0.05, 1001)
    for f in (HP1, HP2, LP4):
        np.testing.assert_allclose(Q.chain_step_response(C.IFChain(hpf=f) if f.kind == "highpass"
                                                         else C.IFChain(lpf=f), t),
                                   F.step_response(f, t), rtol=0, atol=1e-12)


# ================================================================================================ filter_iq
@pytest.fixture(scope="module")
def saw():
    t = 2.0e-3 + 1.0e-6 * np.arange(12251)
    r = _scene(SAW, [s3.TargetSpec(0.8)], "vco", IMB, t)
    ci = C.IFChain(gain_v=2.0, lpf=LP4)
    cq = C.IFChain(gain_v=2.0, lpf=LP4B)
    out = Q.filter_iq(ci, cq, r, output_tolerance_v=0.05)
    return r, t, ci, cq, out


def _invalid(r, x):
    return (~np.isfinite(np.asarray(x)) | np.asarray(r.uncertain, bool) | np.asarray(r.out_of_domain_any, bool)
            | ~np.asarray(r.domain_defined_all, bool))


def test_filter_iq_filters_the_physical_branches_with_offsets_and_preserves_masks(saw):
    r, t, ci, cq, out = saw
    sig = r.signal
    assert complex(sig.dc_component_v) == pytest.approx(GAMMA + 1j * KAPPA, abs=1e-15)
    for o, x, off in ((out.i, sig.i_difference_v, GAMMA), (out.q, sig.q_difference_v, KAPPA)):
        x = np.asarray(x, dtype=float)
        bad = _invalid(r, x)
        assert np.any(bad)
        assert np.all(o.masked[bad]) and np.all(np.isnan(o.output_v[bad])) and np.all(np.isnan(o.input_v[bad]))
        np.testing.assert_array_equal(o.input_v[~bad], x[~bad] + off)     # complex_difference_v is NOT filtered
        assert np.all(np.isfinite(o.output_v[~o.masked]))
    both = out.i.masked | out.q.masked
    assert np.all(np.isnan(out.complex_output_v[both]))
    np.testing.assert_array_equal(out.complex_output_v[~both], out.i.output_v[~both] + 1j * out.q.output_v[~both])
    for br, x, off in (("I", sig.i_difference_v, GAMMA), ("Q", sig.q_difference_v, KAPPA)):
        x = np.asarray(x, dtype=float)
        assert out.declared[br]["input_sup_v"] >= np.max(np.abs(x[np.isfinite(x)] + off))
    assert any(s.startswith("u:") for s in out.excluded_regions) and any(s.startswith("s:") for s in out.excluded_regions)
    assert out.label == "SYNTHETIC"
    # sample classes of 6.2a section 4.2 computed HERE from the Stage 5 flags: uncertain samples are bridged from
    # their valid neighbours (cell class bridge), never treated as undefined (zero input, undefined bound)
    s5u = np.asarray(r.uncertain, bool)
    ood = np.asarray(r.out_of_domain_any, bool)
    dda = np.asarray(r.domain_defined_all, bool)
    for o, x, off in ((out.i, sig.i_difference_v, GAMMA), (out.q, sig.q_difference_v, KAPPA)):
        x = np.asarray(x, dtype=float) + off
        exp_und = ood | (~s5u & (~dda | ~np.isfinite(x)))
        exp_unc = s5u & ~ood
        assert np.any(exp_unc) and not np.any(exp_und)       # scene property: uncertain samples only
        np.testing.assert_array_equal(o.input_masked, exp_unc)
        for k in np.flatnonzero(exp_unc):
            for cell in (k - 1, k):
                if 0 <= cell < t.shape[0] - 1:
                    assert o.cell_class[cell] == Q.CELL_BRIDGE
        assert o.cell_counts["zero_undefined"] == 0 and np.all(o.undefined_error_bound_v == 0.0)
        assert np.max(o.gap_error_bound_v) > 0.0


def test_filter_iq_record_prefix_matches_scipy_lsim(saw):
    r, t, ci, cq, out = saw
    for o, ch, x, off in ((out.i, ci, r.signal.i_difference_v, GAMMA), (out.q, cq, r.signal.q_difference_v, KAPPA)):
        x = np.asarray(x, dtype=float)
        bad = _invalid(r, x)
        k = int(np.flatnonzero(bad)[0])
        assert k > 5000
        _, yl, _ = signal.lsim(scipy_ss(ch), x[:k] + off, (t[:k] - t[0]) * W0)
        assert np.max(np.abs(o.output_v[:k] - yl)) <= 1e-8 * (1.0 + np.max(np.abs(yl)))


def test_filter_iq_steady_state_prediction_vs_per_branch_oracle(saw):
    r, t, ci, cq, out = saw
    tg = r.signal.targets
    a, b = complex(tg.coefficient_a), complex(tg.coefficient_b)
    fd = np.asarray(tg.target_desired_frequency_hz, dtype=float)[0]
    intr = np.asarray(tg.in_transition, dtype=bool)[0]
    z0 = np.asarray(tg.target_desired_component_v, dtype=complex)[0] / a
    okf = np.isfinite(fd) & ~intr
    f_line = float(np.median(fd[okf]))
    on = okf & (np.abs(fd - f_line) <= 1e-9 * max(1.0, abs(f_line)))
    p = out.predictions[0]
    assert p.frequency_hz == f_line
    np.testing.assert_array_equal(out.prediction_window, on)
    amp = float(np.median(np.abs(z0[on])))
    assert p.amplitude_v == pytest.approx(amp, rel=1e-12)
    # per-branch steady state: I = Re((a + conj b) z0) + gamma, Q = Re(-j (a - conj b) z0) + kappa
    XI = H(ci, f_line)[0] * (a + np.conj(b))
    XQ = H(cq, f_line)[0] * (-1j) * (a - np.conj(b))
    Iss = np.real(XI * z0) + H(ci, 0.0)[0].real * GAMMA
    Qss = np.real(XQ * z0) + H(cq, 0.0)[0].real * KAPPA
    zss = Iss + 1j * Qss
    win = on & np.isfinite(zss)
    assert np.max(np.abs(out.predicted_complex_steady_v[win] - zss[win])) <= 1e-10 * np.max(np.abs(zss[win]))
    P = 0.5 * (XI + 1j * XQ)
    R = 0.5 * (np.conj(XI) + 1j * np.conj(XQ))
    assert p.response.image_ratio[0] == pytest.approx(abs(R) ** 2 / abs(P) ** 2, rel=1e-10)
    assert out.dc_prediction_v == pytest.approx(2.0 * GAMMA + 2.0j * KAPPA, rel=1e-12)
    # module output vs the steady state on constant-beat runs, test-side transient tolerance:
    # (U_rec + U_line) tail(t - s_run) + FOH term + input-error term
    w = TWO_PI * f_line
    dt = float(np.max(np.diff(t)))
    bnds = np.asarray(out.declared["I"]["boundaries"] + out.declared["Q"]["boundaries"])
    checked = 0
    for o, ch, x, off, Xb, yss in ((out.i, ci, r.signal.i_difference_v, GAMMA, XI, Iss),
                                   (out.q, cq, r.signal.q_difference_v, KAPPA, XQ, Qss)):
        x = np.asarray(x, dtype=float)
        valid = ~_invalid(r, x)
        tail, l1, _ = tail_fn(ch)
        _, _, D = residues(ch)
        Urec = float(np.max(np.abs(x[valid] + off)))
        line_amp = abs(Xb / H(ch, f_line)[0]) * amp
        Uline = line_amp + abs(off)
        eb = np.asarray(r.signal.i_difference_error_bound_v if o is out.i else r.signal.q_difference_error_bound_v)
        e_in = float(np.max(eb[valid]))
        run_on = on & valid
        start = np.zeros(t.shape)
        s_cur = -np.inf
        for k in range(t.shape[0]):
            if not run_on[k]:
                s_cur = -np.inf
                continue
            if s_cur == -np.inf or np.any((bnds > t[k - 1]) & (bnds <= t[k])):
                s_cur = t[k]
            start[k] = s_cur
        sel = run_on & ~o.masked & (t - start >= 1.5e-3)
        assert np.sum(sel) > 1000
        tol = ((Urec + Uline) * tail(t[sel] - start[sel]) + dt ** 2 * line_amp * w * w / 8.0 * l1 * (1.0 + NUM_REL)
               + (l1 + abs(D)) * (1.0 + NUM_REL) * e_in + RT * (1.0 + Urec))
        assert np.all(np.abs(o.output_v[sel] - yss[sel]) <= tol)
        checked += int(np.sum(sel))
    assert checked > 2000


@pytest.fixture(scope="module")
def cw():
    t = np.linspace(0.0, 0.02, 2001)
    return _scene(CW, [s3.TargetSpec(1.0)], None, IMB, t), t


def test_filter_iq_cw_dc_block_removes_the_static_dc_and_the_lpf_keeps_it(cw):
    r, t = cw
    lp = C.IFChain(lpf=F.design("butterworth", 2, 500.0))
    ac = C.IFChain(hpf=F.design("rc", 1, 200.0, kind="highpass"), lpf=F.design("butterworth", 2, 500.0))
    sig = r.signal
    for ch in (lp, ac):
        out = Q.filter_iq(ch, ch, r, output_tolerance_v=0.05)
        H0 = H(ch, 0.0)[0].real
        assert out.predictions[0].frequency_hz == 0.0
        assert out.dc_prediction_v == pytest.approx(H0 * (GAMMA + 1j * KAPPA), abs=1e-15)
        tail, _, _ = tail_fn(ch)
        uends = []
        for o, x, off in ((out.i, sig.i_difference_v, GAMMA), (out.q, sig.q_difference_v, KAPPA)):
            u = np.asarray(x, dtype=float) + off
            valid = ~_invalid(r, u)
            u_end = u[-1]
            const = valid & (np.abs(u - u_end) <= 1e-12 * (1.0 + abs(u_end)))
            nc = np.flatnonzero(~const)
            k0 = int(nc[-1]) + 1 if nc.size else 0                     # start of the final constant run
            s_c = t[k0]
            assert s_c < 0.006
            Urec = float(np.max(np.abs(u[valid])))
            late = (t >= s_c + 4e-3) & ~o.masked
            tol = (Urec + abs(u_end)) * tail(t[late] - s_c) + RT * (1.0 + Urec)
            assert np.all(np.abs(o.output_v[late] - H0 * u_end) <= tol)
            assert abs(o.output_v[-1] - H0 * u_end) <= 1e-6
            uends.append(u_end)
        assert abs(uends[0]) + abs(uends[1]) > 0.1                           # a real static DC at the input
        z_end = H0 * (uends[0] + 1j * uends[1])
        assert out.predicted_complex_steady_v[-1] == pytest.approx(z_end, abs=1e-9 * (1.0 + abs(z_end)))
    assert Q.dc_residual(ac) == 0.0


def test_filter_iq_refusals():
    t = 2.0e-3 + 1.0e-6 * np.arange(60)
    ch = C.IFChain(lpf=LP4)
    r_mov = _scene(SAW, [s3.TargetSpec(0.8, velocity_mps=0.5)], "vco", IMB, t)
    with pytest.raises(ValueError, match="6.6"):
        Q.filter_iq(ch, ch, r_mov, output_tolerance_v=1.0)
    r_real = _scene(SAW, [s3.TargetSpec(0.8)], "vco", None, t)
    with pytest.raises(ValueError, match="quadrature"):
        Q.filter_iq(ch, ch, r_real, output_tolerance_v=1.0)
    r_tri = _scene(TRI, [s3.TargetSpec(0.8)], "vco", IMB, t)
    with pytest.raises(ValueError, match="triangle"):
        Q.filter_iq(ch, ch, r_tri, output_tolerance_v=1.0)
    r_sf = _scene(wf.example_sfcw_scaled(), [s3.TargetSpec(0.8)], None, IMB, t)      # review R6.3-01: SFCW refused
    with pytest.raises(ValueError, match="SFCW"):
        Q.filter_iq(ch, ch, r_sf, output_tolerance_v=1.0)


# ================================================================================================ CW respiration
def test_cw_respiration_ac_coupling_distortion_matches_the_per_harmonic_prediction():
    fr, beta = 0.25, 2.0
    A = 0.8 * np.exp(0.6j)
    w = TWO_PI * fr
    lpf_ch = C.IFChain(lpf=F.design("butterworth", 2, 5.0))
    ac_ch = C.IFChain(hpf=F.design("rc", 1, 0.1, kind="highpass"), lpf=F.design("butterworth", 2, 5.0))
    T = 1.0 / fr
    M = 800
    dt = T / M
    t = np.arange(2 * M + 1) * dt
    zb = A * np.exp(1j * beta * np.sin(w * t))
    U, L, K = abs(A), abs(A) * beta * w, abs(A) * (beta * w * w + (beta * w) ** 2)
    # oracle line spectrum: FFT of one period (independent of the Jacobi-Anger closed form)
    Mf = 256
    zf = A * np.exp(1j * beta * np.sin(w * np.arange(Mf) * (T / Mf)))
    nmax = 40
    spec = {}
    for br, xf in (("I", zf.real), ("Q", zf.imag)):
        X = np.fft.fft(xf) / Mf
        spec[br] = np.concatenate([[X[0].real], 2.0 * X[1:nmax + 1]])
    n = np.arange(nmax + 1)
    preds = {}
    for name, ch in (("lpf", lpf_ch), ("ac", ac_ch)):
        pr = Q.cw_respiration_prediction(ch, beta_rad=beta, amplitude_v=A, f_r_hz=fr)
        preds[name] = pr
        N = pr.harmonics.shape[0] - 1
        assert 5 <= N < nmax
        np.testing.assert_allclose(pr.c_i, spec["I"][:N + 1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(pr.c_q, spec["Q"][:N + 1], rtol=0, atol=1e-12)
        Hn = H(ch, pr.frequency_hz)
        np.testing.assert_allclose(pr.h, Hn, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(pr.amplitude_ratio, np.abs(Hn), rtol=1e-12, atol=1e-15)
        for br in ("I", "Q"):                                 # per branch: omitted lines x sup|H| <= bound
            omitted = np.sum(np.abs(spec[br][N + 1:]))
            assert omitted * np.max(np.abs(H(ch, n * fr))) <= pr.truncation_bound_v + 1e-15
        assert pr.truncation_bound_v <= 1e-12 * abs(A)
        l1, _ = l1_num(ch)
        for br, x in (("I", zb.real), ("Q", zb.imag)):
            o = Q.propagate_chain(ch, t, x, initial_state="periodic", period_s=T, input_sup_v=U,
                                  input_lipschitz_v_per_s=L, curvature_v_per_s2=K, output_tolerance_v=1e-3)
            y_or = np.real(np.exp(1j * w * np.multiply.outer(t, n)) @ (H(ch, n * fr) * spec[br]))
            tol = dt ** 2 * K / 8.0 * l1 * (1.0 + NUM_REL) + 1e-9
            assert np.max(np.abs(o.output_v - y_or)) <= tol
            yp = pr.waveforms(t)[0 if br == "I" else 1]
            assert np.max(np.abs(o.output_v - yp)) <= tol + pr.truncation_bound_v
    # the distortion itself: the DC block removes the mean (c'_0 = 0) that the LPF alone keeps, and changes the
    # fundamental by the RC high-pass closed form |H| = x / sqrt(1 + x^2), arg H = atan(1 / x), x = f / f_c
    assert preds["ac"].c_i_filtered[0] == 0.0 and abs(preds["lpf"].c_i_filtered[0]) > 0.1
    x = fr / 0.1
    ratio = preds["ac"].amplitude_ratio[1] / preds["lpf"].amplitude_ratio[1]
    assert ratio == pytest.approx(x / math.sqrt(1.0 + x * x), rel=1e-12)
    dphi = preds["ac"].phase_change_rad[1] - preds["lpf"].phase_change_rad[1]
    assert dphi == pytest.approx(math.atan(1.0 / x), rel=1e-12)
    yl, _ = preds["lpf"].waveforms(t)
    ya, _ = preds["ac"].waveforms(t)
    assert abs(np.mean(ya[:-1])) < 1e-9 and abs(np.mean(yl[:-1]) - preds["lpf"].c_i_filtered[0].real) < 1e-9


# ================================================================================================ STC, labels
def test_stc_example_flattens_the_r4_law_below_a_second_order_highpass():
    ch = C.IFChain(hpf=F.design("butterworth", 2, 2000.0, kind="highpass"))
    R = np.linspace(0.2, 0.8, 7)
    kb = 875.0
    out = Q.stc_prediction(ch, R, beat_hz_per_m=kb, amplitude_ref_v=1.0, range_ref_m=0.8)
    a_in = (0.8 / R) ** 2
    np.testing.assert_allclose(out["amplitude_out_v"], np.abs(H(ch, kb * R)) * a_in, rtol=1e-12)
    assert out["spread_in_db"] == pytest.approx(20.0 * math.log10(16.0), rel=1e-12)
    assert out["spread_out_db"] < 1.0 < out["spread_in_db"]


def test_labels_kinds_read_only_and_vocabulary():
    ch = C.IFChain(lpf=LP4)
    t = np.arange(0.0, 1e-3, 2e-6)
    o = Q.propagate_chain(ch, t, np.zeros_like(t), input_sup_v=0.0, input_lipschitz_v_per_s=0.0,
                          curvature_v_per_s2=0.0, output_tolerance_v=1e-3)
    assert o.label == "SYNTHETIC" and o.plane == "mixer"
    assert o.kinds["output_error_bound_v"] == "bound" and o.kinds["roundoff_estimate_v"] == "estimate"
    assert o.kinds["warm_up"] == "indicator" and o.kinds["output_v"] == "deterministic_value"
    with pytest.raises(ValueError):
        o.output_v[0] = 1.0
    assert Q.chain_norms(ch).label == "SYNTHETIC"
    assert Q.iq_line_response(ch, ch, [100.0]).label == "SYNTHETIC"
    assert "OPEN" in Q.CONVENTIONS["r5_4_01"]
    src = Path(Q.__file__).read_text(encoding="utf-8")
    assert ("FORMALLY" + " ACCEPTED") not in src and "SYNTHETIC" in src


# ================================================================================================ review resolutions
def test_periodic_past_copy_part_term_bounds_a_sawtooth_with_a_jump_inside_the_first_period():
    """Review R6.3-01: periodic sawtooth u = ((t - b0) mod T) / T with the jump at a NON-sample instant b0 inside the
    first period, RC low-pass a / (s + a), a = 2 pi f_c. Oracle: the periodic steady state derived here by
    convolving a e^{-a v} with the periodic ramp: y = s/T - 1/(a T) + e^{-a s} / (1 - e^{-a T}), s = (t - b0) mod T."""
    T = 1.0e-3
    M = 200
    dt = T / M
    t = np.arange(3 * M + 1) * dt
    b0 = 50.37 * dt
    fc = 300.0
    a = TWO_PI * fc
    ch = C.IFChain(lpf=F.design("rc", 1, fc))
    sm = np.mod(t - b0, T)
    u = sm / T
    bnds = tuple(b0 + j * T for j in range(-1, 4))
    o = Q.propagate_chain(ch, t, u, initial_state="periodic", period_s=T, boundaries=bnds, input_sup_v=1.0,
                          input_lipschitz_v_per_s=1.0 / T, curvature_v_per_s2=0.0, output_tolerance_v=1e-2)
    y = sm / T - 1.0 / (a * T) + np.exp(-a * sm) / (1.0 - np.exp(-a * T))
    err = np.abs(o.output_v - y)
    scale = RT * (1.0 + float(np.max(np.abs(y))))
    assert o.cell_counts["split"] >= 3
    assert np.all(err <= o.output_error_bound_v + scale)
    # at t_0 the only rigorous term is the past-copy part term (K = 0, e_in = 0, seam J = 0): a real error there
    # that only this term covers (a mutant without it violates the bound)
    other0 = o.foh_error_bound_v[0] + o.input_error_bound_v[0] + o.initial_state_error_bound_v[0]
    assert o.periodic_details["seam_mismatch_v"] == 0.0
    assert err[0] > other0 + scale and o.gap_error_bound_v[0] > 0.0
    assert np.max(err) < 1e-3 and np.max(np.abs(y)) > 0.4     # a meaningful signal, a small split-part error


def test_periodic_seam_mismatch_term_bounds_a_non_periodic_record():
    """Review R6.3-01: a ramp record u = 0.5 + 2 t / T is NOT T-periodic (seam mismatch J = |u_m - u_0| = 2 V).
    The stated past is the T-periodic piecewise-linear extension through u_0 .. u_{m-1} (last cell u_{m-1} -> u_0);
    the module solves the periodic state of the first-period FOH copy (last cell u_{m-1} -> u_m). Oracle: scipy
    lsim (exact FOH of its own (b, a) realization of a / (s + a)) from rest 30 periods before t_0 on the stated
    past, then the record; the remaining memory of the rest start is e^{-30 a T} < 1e-200."""
    T = 1.0e-3
    M = 200
    dt = T / M
    fc = 300.0
    a = TWO_PI * fc
    t = np.arange(3 * M + 1) * dt
    u = 0.5 + 2.0 * t / T
    ch = C.IFChain(lpf=F.design("rc", 1, fc))
    o = Q.propagate_chain(ch, t, u, initial_state="periodic", period_s=T, input_sup_v=float(np.max(np.abs(u))),
                          input_lipschitz_v_per_s=2.0 / T, curvature_v_per_s2=0.0, output_tolerance_v=50.0)
    P = 30
    tt = np.concatenate([np.arange(P * M) * dt - P * T, t])
    uu = np.concatenate([np.tile(u[:M], P), u])
    _, yl, _ = signal.lsim(([a], [1.0, a]), uu, tt - tt[0])
    y = yl[P * M:]
    err = np.abs(o.output_v - y)
    scale = RT * (1.0 + float(np.max(np.abs(y))))
    assert o.periodic_details["seam_mismatch_v"] == pytest.approx(2.0, rel=1e-12)
    assert np.all(err <= o.output_error_bound_v + scale)
    # the seam error is real (about J a h / 2 at t_0) and only the seam term covers it
    other = o.foh_error_bound_v + o.gap_error_bound_v + o.input_error_bound_v + o.undefined_error_bound_v
    assert err[0] > 0.5 * 2.0 * a * dt / 2.0
    assert np.any(err > other + scale)
    assert o.initial_state_error_bound_v[0] >= err[0]


def test_input_sup_check_allows_the_declared_sample_error():
    """Review R6.3-02: input_sup_v bounds the TRUE input; a sample within U + e_in is consistent, above it not."""
    ch = C.IFChain(lpf=LP4)
    t = np.arange(0.0, 1e-3, 2e-6)
    U, e_in = 1.0, 1e-3
    kw = dict(input_sup_v=U, input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0, input_error_bound_v=e_in,
              output_tolerance_v=10.0)
    o = Q.propagate_chain(ch, t, np.full(t.shape, U + 0.5 * e_in), **kw)
    assert np.all(np.isfinite(o.output_v))
    with pytest.raises(ValueError) as e:
        Q.propagate_chain(ch, t, np.full(t.shape, U + 2.0 * e_in), **kw)
    assert _reason(e) == "declaration_contradicted" and e.value.details["argument"] == "input_sup_v"


def test_filter_iq_steady_window_excludes_the_run_start_transient(saw):
    """Review R6.3-05: steady_window = prediction_window minus the memory horizon after every run start (window
    entry, declared boundary of either branch, sample after a masked one). Checked HERE: the run starts, a
    test-side horizon from the numerical tail (true tail <= module tail bound, so the module horizon is not
    shorter), and the steady error against the per-branch steady state with a test-side tolerance."""
    r, t, ci, cq, out = saw
    eps = 0.05                                               # = output_tolerance_v of the fixture (default eps)
    sw, pw = out.steady_window, out.prediction_window
    anym = out.i.masked | out.q.masked
    assert not np.any(sw & ~pw) and not np.any(sw & anym)
    bnds = np.array(sorted(set(out.declared["I"]["boundaries"]) | set(out.declared["Q"]["boundaries"])))
    start = np.full(t.shape, np.nan)
    s_cur = np.nan
    for k in range(t.shape[0]):
        if not pw[k]:
            s_cur = np.nan
            continue
        if k == 0 or not pw[k - 1] or anym[k - 1] or np.any((bnds > t[k - 1]) & (bnds <= t[k])):
            s_cur = t[k]
        start[k] = s_cur
    age = t - start
    tg = r.signal.targets
    a, b = complex(tg.coefficient_a), complex(tg.coefficient_b)
    f_line = out.predictions[0].frequency_hz
    z0 = np.asarray(tg.target_desired_component_v, dtype=complex)[0] / a
    w = TWO_PI * f_line
    dt = float(np.max(np.diff(t)))
    tau_num = 0.0
    grid = np.linspace(0.0, 0.02, 200001)
    for br, ch in (("I", ci), ("Q", cq)):
        tail, _, _ = tail_fn(ch, conservative=False)
        tv = 2.0 * out.declared[br]["input_sup_v"] * tail(grid)
        if np.any(tv > eps):
            tau_num = max(tau_num, float(grid[np.flatnonzero(tv > eps)[-1]]))
    assert out.steady_horizon_s >= tau_num > 0.0
    assert np.all(age[sw] >= tau_num)
    early = pw & ~anym & (age < tau_num)
    assert np.any(early) and not np.any(sw & early)          # the run-start transient is excluded
    assert np.sum(sw) > 2000
    dev = np.abs(out.complex_output_v - out.predicted_complex_steady_v)
    assert np.nanmax(dev[early]) > eps                        # what was excluded really is a transient above eps
    # on the steady window the output is the steady state within eps + FOH + input-error + rounding (test-side)
    amp = out.predictions[0].amplitude_v
    for o, ch, x, off, Xb, ebarr in ((out.i, ci, r.signal.i_difference_v, GAMMA, H(ci, f_line)[0] * (a + np.conj(b)),
                                      r.signal.i_difference_error_bound_v),
                                     (out.q, cq, r.signal.q_difference_v, KAPPA,
                                      H(cq, f_line)[0] * (-1j) * (a - np.conj(b)),
                                      r.signal.q_difference_error_bound_v)):
        yss = np.real(Xb * z0) + H(ch, 0.0)[0].real * off
        _, l1, _ = tail_fn(ch)
        _, _, D = residues(ch)
        x = np.asarray(x, dtype=float)
        valid = ~_invalid(r, x)
        e_in = float(np.max(np.asarray(ebarr)[valid]))
        line_amp = abs(Xb / H(ch, f_line)[0]) * amp
        Urec = float(np.max(np.abs(x[valid] + off)))
        tol = (eps + dt ** 2 * line_amp * w * w / 8.0 * l1 * (1.0 + NUM_REL) + (l1 + abs(D)) * (1.0 + NUM_REL) * e_in
               + RT * (1.0 + Urec))
        assert np.all(np.abs(o.output_v[sw] - yss[sw]) <= tol)
    assert out.kinds["steady_window"] == "indicator" and out.prediction_complete and out.prediction_omitted == ()


def test_filter_iq_flags_an_incomplete_prediction_with_leakage_lines():
    """Review R6.3-04: a coherent TX->RX leakage path adds difference lines that are filtered but not predicted."""
    t = 2.0e-3 + 1.0e-6 * np.arange(400)
    c3 = s3.Stage3Config(SAW, TXC, ANT, 0.3, (s3.TargetSpec(0.8),), c=1000.0, phase_model="vco")
    c4 = s4.Stage4Config(stage3=c3, antenna=RXA, chain=EX_CHAIN, noise=None)
    lk = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", amplitude_v=0.01, delay_s=0.05e-3, name="lk"),))
    r = s5.simulate(s5.Stage5Config(c4, MULT, IMB, DELAYS, lk), t)
    ch = C.IFChain(gain_v=2.0, lpf=LP4)
    out = Q.filter_iq(ch, ch, r, output_tolerance_v=0.5)
    assert out.prediction_complete is False and out.prediction_omitted == ("d:lk",)
    assert "prediction_complete = False" in out.validity_note and "d:lk" in out.validity_note
    r0 = _scene(SAW, [s3.TargetSpec(0.8)], "vco", IMB, t)
    out0 = Q.filter_iq(ch, ch, r0, output_tolerance_v=0.5)
    assert out0.prediction_complete is True and "prediction_complete = False" not in out0.validity_note


def test_respiration_phase_is_nan_where_a_dc_block_zeroes_h_and_settling_reference_is_stated():
    """Review R6.3-07 / R6.3-11."""
    pr = Q.cw_respiration_prediction(C.IFChain(hpf=F.design("rc", 1, 0.1, kind="highpass")), beta_rad=1.0,
                                     amplitude_v=1.0, f_r_hz=0.25)
    assert pr.h[0] == 0.0 and pr.amplitude_ratio[0] == 0.0 and np.isnan(pr.phase_change_rad[0])
    assert np.all(np.isfinite(pr.phase_change_rad[1:]))
    lp = C.IFChain(lpf=CHEB)                                  # Chebyshev-1 step overshoots its final value
    tt = np.linspace(0.0, 0.02, 20001)
    _, ys = signal.step(scipy_ss(lp), T=tt * W0)
    s_inf = H(lp, 0.0)[0].real
    pk = Q.step_settling(lp)
    fn = Q.step_settling(lp, reference="final")
    assert pk["reference_definition"].startswith("peak") and fn["reference_definition"].startswith("final")
    assert pk["reference"] == pytest.approx(float(np.max(np.abs(ys))), rel=1e-6)
    assert fn["reference"] == pytest.approx(abs(s_inf), rel=1e-12)
    assert pk["reference"] > fn["reference"]
    for lev in (0.1, 0.01):                                   # scipy step: settled after t(level) w.r.t. |s(inf)|
        after = tt > fn[f"t_{lev:g}"] * (1.0 + 1e-6)
        assert np.all(np.abs(ys[after] - s_inf) <= lev * abs(s_inf) * (1.0 + 1e-6))
    with pytest.raises(ValueError):
        Q.step_settling(C.IFChain(hpf=HP1), reference="final")


def test_steady_window_restarts_runs_at_boundaries_and_after_masked_samples():
    """Review R6.3-05 (added after mutants M28 / M32 survived: in the sawtooth scene every boundary and masked
    sample lies at a window edge). Synthetic indicator inputs with a boundary at a non-sample instant and a masked
    sample INSIDE window runs; oracle: the run rule written here as an explicit loop."""
    dt = 1e-4
    t = np.arange(200) * dt
    window = np.ones(200, dtype=bool)
    window[120:130] = False
    masked = np.zeros(200, dtype=bool)
    masked[60] = True
    bnds = {t[30] + 0.4 * dt, t[150] + 0.9 * dt, -1.0}        # one boundary before the record (no restart)
    tau = 10.5 * dt
    exp = np.zeros(200, dtype=bool)
    s_cur = None
    for k in range(200):
        if not window[k]:
            s_cur = None
            continue
        if s_cur is None or masked[k - 1] or any(t[k - 1] < b <= t[k] for b in bnds):
            s_cur = t[k]
        exp[k] = (not masked[k]) and (t[k] - s_cur >= tau)
    got = Q._steady_window(t, window, masked, bnds, tau)
    np.testing.assert_array_equal(got, exp)
    assert not got[31 + 5] and got[31 + 11] and not got[61 + 5] and got[61 + 11] and not got[152 + 5]
