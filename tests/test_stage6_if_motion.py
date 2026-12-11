"""Tests of increment 6.2b (fmcwsim/if_motion.py): moving targets, triangle FMCW, SFCW and the CW respiration
equivalent input through ONE 6.1 filter (REAL channel). SYNTHETIC scaled scenes (c = 1000 m/s, audio-range carrier).

Independence (R6.0-07): every tolerance is computed HERE from scipy (signal.butter analog zpk design, freqs_zpk, residue,
zpk2tf, zpk2ss, lsim, linalg.expm, special.jv) and from closed forms re-derived in this file; a module value is never
its own tolerance. Oracles: J (Jacobi-Anger with scipy.special.jv + freqs_zpk + exact transient via zpk2ss/expm),
S (scipy.signal.lsim on the (b, a) realization of zpk2tf), closed-form steady states (least-squares tone fit), the
SFCW DC level H(0) x level, the triangle quasi-static response, the 6.2a `propagate` limiting case.
Test-side kernel bound: |h_sp(t)| <= sum_j |r_j| e^{sigma_j t} with r_j, p_j from scipy.signal.residue(b, a).
"""
import dataclasses
import functools
import math
import types

import numpy as np
import pytest
from scipy import linalg, signal, special

from fmcwsim import antenna as an
from fmcwsim import if_cascade as CAS
from fmcwsim import if_chain as IC
from fmcwsim import if_filter as F
from fmcwsim import if_motion as M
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

# ------------------------------------------------------------------------------------------- scene configuration
C_S = 1000.0                                   # scaled propagation speed (m/s), as the 6.2a / Stage 5 tests
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
TAU_RX, TAU_LO = 0.25e-3, 0.1e-3
DT = 2.0 ** -17                                # exact binary grid: every cell width is bitwise equal
T0 = 3.0 * 2.0 ** -24
DT_SF = 2.0 ** -14
T_STEP = 25e-3
# scaled chirp numbers re-stated here (waveform.example_scaled): f0 = 1 kHz, B = 4 kHz, Tc = 10 ms, T_idle = 2.25 ms
F0, BW, TC, TIDLE = 1.0e3, 4.0e3, 10e-3, 2.25e-3
S_CH = BW / TC
ROUND_REL = 1e-9                               # stated floating-point allowance (relative to the input scale)


def _grid(n, dt=DT):
    return T0 + dt * np.arange(n)


def _run(w, specs, t, iq=None, model="exact", tau_lo=TAU_LO):
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, 0.3, tuple(specs), c=C_S, delay_model=model),
                         antenna=ANT_SA, chain=EX_CHAIN, noise=None)
    return s5.simulate(s5.Stage5Config(c4, MULT, iq, md.DelayConfig(TAU_RX, tau_lo), ml.LeakageConfig()),
                       np.asarray(t, dtype=float))


SCENES = {
    "saw_mov": ("sawtooth", 0.8, 0.3, 3000),
    "saw0": ("sawtooth", 0.8, 0.0, 3000),
    "tri_mov": ("triangle", 0.8, 1.0, 3000),
    "sfcw": ("sfcw", 0.3, 0.0, 1700),
    "sfcw_short": ("sfcw_short", 0.3, 0.0, 300),
    "cw0": ("cw", 0.8, 0.0, 1500),
}


@functools.lru_cache(maxsize=None)
def scene(name):
    kind, R, v, n = SCENES[name]
    if kind in ("sawtooth", "triangle"):
        return _run(wf.make_waveform(wf.example_scaled(kind)), [s3.TargetSpec(R, v)], _grid(n))
    if kind == "sfcw":
        return _run(wf.example_sfcw_scaled(T_step=T_STEP), [s3.TargetSpec(R, v)], _grid(n, DT_SF))
    if kind == "sfcw_short":
        return _run(wf.example_sfcw_scaled(), [s3.TargetSpec(R, v)], _grid(n, DT_SF))
    return _run(wf.example_cw_scaled(), [s3.TargetSpec(R, v)], _grid(n))


# R6.2b-05 scenes: (kind, R, v, n, dt, delay model, filter order, f_c, eps_y)
SCENES_X = {
    "tri_first_order": ("triangle", 0.8, 1.0, 3000, DT, "first_order", 4, 1500.0, 0.05),
    "sfcw_mov": ("sfcw", 0.3, 0.5, 1700, DT_SF, "exact", 4, 2000.0, 0.01),
    "cw_mov": ("cw", 0.8, 20.0, 3000, DT, "exact", 2, 60.0, 0.05),
}


@functools.lru_cache(maxsize=None)
def scene_x(name):
    kind, R, v, n, dt, model = SCENES_X[name][:6]
    w = {"triangle": lambda: wf.make_waveform(wf.example_scaled("triangle")),
         "sfcw": lambda: wf.example_sfcw_scaled(T_step=T_STEP), "cw": wf.example_cw_scaled}[kind]()
    return _run(w, [s3.TargetSpec(R, v)], _grid(n, dt), model=model)


FINE = 8                                       # fine reference grid Delta / 8 (exact binary sub-grid)


@functools.lru_cache(maxsize=None)
def fine_scene(name):
    """The scene of SCENES re-simulated by Stage 5 on the grid Delta/FINE (contains every coarse instant exactly)."""
    kind, R, v, n = SCENES[name]
    tf = T0 + (DT / FINE) * np.arange(FINE * (n - 1) + 1)
    return _run(wf.make_waveform(wf.example_scaled(kind)), [s3.TargetSpec(R, v)], tf)


@functools.lru_cache(maxsize=None)
def iq_scene():
    return _run(wf.make_waveform(wf.example_scaled("sawtooth")), [s3.TargetSpec(0.8, 0.0)], _grid(100),
                iq=iqm.IQConfig())


# ---------------------------------------------------------------------------------------------- scipy oracles
@functools.lru_cache(maxsize=None)
def sp(order, fc, kind="lowpass"):
    """scipy's own analog Butterworth design and its partial fractions (independent of fmcwsim)."""
    z, p, k = signal.butter(order, 2.0 * math.pi * fc, btype="low" if kind == "lowpass" else "high", analog=True,
                            output="zpk")
    b, a = signal.zpk2tf(z, p, k)
    r, pr, kd = signal.residue(b, a)
    kd = np.atleast_1d(kd)
    return types.SimpleNamespace(z=z, p=p, k=k, b=b, a=a, absr=np.abs(r) * (1.0 + 1e-6), sig=pr.real,
                                 D=float(np.real(kd[0])) if kd.size else 0.0)


def H_sp(o, f):
    return signal.freqs_zpk(o.z, o.p, o.k, worN=2.0 * math.pi * np.atleast_1d(np.asarray(f, dtype=float)))[1]


def theta_sp(o, tau):
    """sum_j |r_j| e^{sigma_j tau} / |sigma_j| >= int_tau^inf |h_sp|."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    return np.exp(np.multiply.outer(tau, o.sig)) @ (o.absr / np.abs(o.sig))


def l1_sp(o):
    return float(theta_sp(o, 0.0)[0])


def tail_true(o, tau, n=200001):
    """int_tau^inf |h_sp(s)| ds, by the trapezoid rule on h_sp(s) = Re sum_j r_j e^{p_j s} (scipy residue) over
    [tau, tau + 40/|sigma_min|], plus the residue tail bound beyond; accurate to well below 1e-6 relative here."""
    r, pr, _ = signal.residue(o.b, o.a)
    T = 40.0 / float(np.min(np.abs(pr.real)))
    s = np.linspace(tau, tau + T, n)
    h = np.abs(np.real(np.exp(np.multiply.outer(s, pr)) @ r))
    return float(np.trapezoid(h, s)) + float(theta_sp(o, tau + T)[0])


def moments_sp(o):
    s = np.abs(o.sig)
    return float(np.sum(o.absr / s ** 2)), float(np.sum(2.0 * o.absr / s ** 3))


def lsim_sp(o, t, u):
    """scipy lsim on the (b, a) realization of zpk2tf, rest at t[0], FOH (interp=True); t is an exact uniform grid."""
    _, y, _ = signal.lsim((o.b, o.a), U=u, T=t - t[0], interp=True)
    return np.asarray(y, dtype=float)


def cell_kernel_bound(o, t, J, Mc):
    """B(t_k) >= |int h_sp(t_k - s) (u1 - u2)(s) ds| when u1 - u2 vanishes outside the cells J (bool, N - 1) and
    |u1 - u2| <= 2 Mc on cell c (Mc (N - 1,)): sum_c 2 Mc int_cell sum_j |r_j| e^{sigma_j (t_k - s)} ds, by recursion."""
    N = t.shape[0]
    S = np.zeros(o.sig.shape[0])
    out = np.zeros(N)
    w = o.absr / np.abs(o.sig)
    for k in range(1, N):
        d = t[k] - t[k - 1]
        e = np.exp(o.sig * d)
        S = S * e
        if J[k - 1]:
            S = S + 2.0 * Mc[k - 1] * w * (1.0 - e)
        out[k] = float(np.sum(S))
    return out


def window_mask(t, lo, hi):
    return (t >= lo) & (t < hi)


# ---------------------------------------------------------------------------------- test-side closed forms
def tgt(R, v, model="exact"):
    """'exact' delay model (moving_target.py docstring, re-derived): tau(u) = 2 R(u)/(c + v), t_tx = kappa (t - tau_rx)
    - q, q = 2 R_ref/(c + v), E(b) = tau_rx + (b + q)/kappa. 'first_order' (moving_target.py: tau = 2 R(t)/c, Richards
    eq. (2.88) as cited there; re-derived): with the antenna instant x = t - tau_rx and R(x) = R_ref + v x (t_ref = 0),
    t_tx = x - 2 (R_ref + v x)/c = (1 - 2 v/c) x - 2 R_ref/c: kappa = 1 - 2 v/c, q = 2 R_ref/c."""
    if model == "first_order":
        return 1.0 - 2.0 * v / C_S, 2.0 * R / C_S
    kap = (C_S - v) / (C_S + v)
    q = 2.0 * R / (C_S + v)
    return kap, q


def f_chirp(x, kind):
    """Instantaneous frequency of the scaled chirp at generator instants x (Hz), re-derived from the numbers."""
    x = np.asarray(x, dtype=float)
    if kind == "sawtooth":
        T = TC + TIDLE
        tau = np.mod(x, T)
        return np.where(tau < TC, F0 + S_CH * tau, F0)
    T = 2.0 * TC
    tau = np.mod(x, T)
    return np.where(tau < TC, F0 + S_CH * tau, F0 + BW - S_CH * (tau - TC))


def f_wave(x, kind):
    """Stage 1 frequency law re-stated from the example numbers: chirps (f_chirp), the scaled SFCW (f0 = 1 kHz,
    df = 500 Hz, N = 8, T_step = T_STEP: f = f0 + df (floor(x / T_step) mod N)) and the scaled CW (1 kHz)."""
    x = np.asarray(x, dtype=float)
    if kind == "sfcw":
        return 1.0e3 + 500.0 * np.mod(np.floor(x / T_STEP), 8)
    if kind == "cw":
        return np.full(x.shape, 1.0e3)
    return f_chirp(x, kind)


def boundaries_gen(kind, lo, hi):
    if kind == "sawtooth":
        T = TC + TIDLE
        n = np.arange(math.floor(lo / T) - 1, math.floor(hi / T) + 2)
        return np.sort(np.concatenate([n * T, n * T + TC]))
    if kind == "triangle":
        T = 2.0 * TC
        n = np.arange(math.floor(lo / T) - 1, math.floor(hi / T) + 2)
        return np.sort(np.concatenate([n * T, n * T + TC]))
    j = np.arange(math.floor(lo / T_STEP) - 1, math.floor(hi / T_STEP) + 2)
    return j * T_STEP


def L_E_instants(kind, R, v, t, model="exact"):
    if kind == "cw":
        return np.zeros(0), np.zeros(0)
    kap, q = tgt(R, v, model)
    b = boundaries_gen(kind, float(t[0]) - 0.05, float(t[-1]) + 0.05)
    return b + TAU_LO, TAU_RX + (b + q) / kap


def cells_meeting(t, intervals, pad=1e-12):
    lo, hi = t[:-1], t[1:]
    J = np.zeros(t.shape[0] - 1, dtype=bool)
    for a, z in intervals:
        J |= (hi >= a - pad) & (lo <= z + pad)
    return J


def prop(name, order=4, fc=1500.0, **kw):
    kw.setdefault("output_tolerance_v", 0.05)
    return M.propagate_extended(F.design("butterworth", order, fc), scene(name), **kw)


# ================================================================================= (a) oracle J (respiration)
RESP = dict(amplitude_v=0.8, wavelength_m=0.125, displacement_m=0.02, rate_hz=0.25, phase0_rad=0.6, dc_v=0.1)
RESP_T = np.arange(4000) * 2.0 ** -9            # exact grid from t0 = 0
RESP_FILTERS = (("lowpass", 4, 1.0), ("highpass", 2, 0.1))


def _oracle_J(o, t, A, beta, phi0, dc, fr, N=60):
    """Steady state with scipy.special.jv + freqs_zpk, and the exact REST transient -C e^{A (t - t0)} x_ss(t0) on the
    zpk2ss realization; truncation input bound 2 |A| sum_{n>N} (|beta|/2)^n/n! (|J_n| <= (|beta|/2)^n/n!)."""
    w = 2.0 * math.pi * fr
    n = np.arange(-N, N + 1)
    J = special.jv(n, beta)
    a = 0.5 * A * J * (np.exp(1j * phi0) + (-1.0) ** n * np.exp(-1j * phi0))
    a = a.astype(complex)
    a[N] += dc
    H = signal.freqs_zpk(o.z, o.p, o.k, worN=n * w)[1]
    E = np.exp(1j * np.multiply.outer(t, n * w))
    yss = (E @ (H * a)).real
    Ass, Bss, Css, Dss = signal.zpk2ss(o.z, o.p, o.k)
    I = np.eye(Ass.shape[0])
    xss0 = np.zeros(Ass.shape[0], dtype=complex)
    for nn, an_ in zip(n, a):
        xss0 = xss0 + np.linalg.solve(1j * nn * w * I - Ass, Bss[:, 0] * an_) * np.exp(1j * nn * w * t[0])
    xss0 = xss0.real
    d = t[1] - t[0]
    Phi = linalg.expm(Ass * d)
    xh = -xss0.copy()
    trans = np.empty(t.shape[0])
    for k in range(t.shape[0]):
        trans[k] = float(Css[0] @ xh)
        xh = Phi @ xh
    x = abs(beta) / 2.0
    tail = sum(x ** m / math.factorial(m) for m in range(N + 1, N + 40))
    return yss, yss + trans, 2.0 * abs(A) * tail * 1.01, H[N:], a[N:]


def trunc_test(A, beta, N):
    """2 |A| sum_{n > N} (|beta|/2)^n / n! (|J_n(beta)| <= (|beta|/2)^n / n!, both +n and -n), summed HERE to n = N + 80
    and inflated by 1 %: for |beta| <= 10 the omitted terms are < 1e-30 of the first one, far inside the 1 %."""
    x = abs(beta) / 2.0
    return 2.0 * abs(A) * sum(x ** m / math.factorial(m) for m in range(N + 1, N + 81)) * 1.01


@pytest.mark.parametrize("kind,order,fc", RESP_FILTERS)
def test_a_oracle_J_steady_state_and_transient(kind, order, fc):
    """(a) oracle J: method P output on the equivalent IF-node input vs y_ss (jv, freqs_zpk) + exact REST transient,
    within the test FOH bound ||h||_1 Delta^2/8 max|u''| (||h||_1 <= sum |r|/|sigma| from scipy residues, max|u''| <=
    |A| |beta| w^2 (|beta| + 1) derived here) + truncation + stated roundoff; the module's transient bound encloses the
    oracle transient; module coefficients and Bessel values match jv / freqs_zpk."""
    inp = M.respiration_if_input(RESP_T, **RESP)
    filt = F.design("butterworth", order, fc, kind)
    eq = M.filter_equivalent_input(filt, inp, output_tolerance_v=1e-3)
    o = sp(order, fc, kind)
    A, lam, xr, fr, phi0, dc = (RESP[k] for k in ("amplitude_v", "wavelength_m", "displacement_m", "rate_hz",
                                                   "phase0_rad", "dc_v"))
    beta = 4.0 * math.pi * xr / lam
    w = 2.0 * math.pi * fr
    yss, ytrue, trunc_in, Hn, an_ = _oracle_J(o, RESP_T, A, beta, phi0, dc, fr)
    L1 = l1_sp(o)
    upp = abs(A) * abs(beta) * w * w * (abs(beta) + 1.0)
    d = RESP_T[1] - RESP_T[0]
    foh = L1 * d * d / 8.0 * upp
    tol = foh + (L1 + abs(o.D)) * trunc_in + ROUND_REL * (abs(A) + abs(dc)) * (1.0 + L1)
    y = np.asarray(eq.filtered.output_v)
    ok = ~np.asarray(eq.filtered.masked)
    assert ok.sum() == RESP_T.shape[0]
    err = np.abs(y - ytrue)[ok]
    assert np.all(err <= tol), (float(err.max()), tol)
    # the module's REST transient bound encloses the oracle transient (plus the truncation of the module's y_ss at its
    # n_max, computed HERE (R6.2b-08): (||h||_1 + |D|) 2 |A| sum_{n > n_max} (|beta|/2)^n / n!, never a module value)
    dev = np.abs(np.asarray(eq.steady_state_v) - ytrue)
    allow = ROUND_REL * (abs(A) + abs(dc)) * (1.0 + L1) + (L1 + abs(o.D)) * trunc_in
    trunc_mod = (L1 + abs(o.D)) * trunc_test(A, beta, eq.prediction.n_max)
    assert np.all(dev <= np.asarray(eq.transient_bound_v) + trunc_mod + allow)
    # and the module's composite claim |y_true - y_ss,N| <= steady_state_deviation_bound_v (the object under test)
    assert np.all(dev <= np.asarray(eq.steady_state_deviation_bound_v) + allow)
    # the module's steady-state series equals the oracle steady state (both truncations + roundoff) at every instant
    assert np.all(np.abs(np.asarray(eq.steady_state_v) - yss) <= allow + trunc_mod)
    # and after the oracle transient has decayed below 1e-6 V the filtered output follows it within tol + that
    late = theta_sp(o, RESP_T - RESP_T[0]) * (abs(A) + abs(dc)) <= 1e-6
    if kind == "lowpass":
        assert late.sum() > 500
    assert np.all(np.abs(y - yss)[late] <= tol + 1e-6)
    # coefficients and Bessel values vs scipy
    pred = eq.prediction
    nm = pred.n_max
    assert np.all(np.abs(pred.bessel_j - special.jv(np.arange(nm + 1), beta)) <= 1e-13)
    assert np.all(np.abs(pred.output_coefficients_v - (Hn * an_)[:nm + 1]) <= 1e-11 * (abs(A) + abs(dc)))
    assert np.all(np.abs(pred.input_coefficients_v - an_[:nm + 1]) <= 1e-13 * (abs(A) + abs(dc)))
    x = abs(beta) / 2.0
    assert pred.truncation_input_bound_v >= 2.0 * abs(A) * x ** (nm + 1) / math.factorial(nm + 1)
    assert np.all(np.abs(pred.amplitude_factor - np.abs(Hn[:nm + 1])) <= 1e-12)


def test_a_dc_dominated_transient_and_large_beta():
    """(a) oracle J in two regimes the main case does not reach: (i) a dc-dominated input (dc = 1 V, A = 0.01 V): the
    module's REST transient bound must enclose the oracle transient, which here is ~ dc at the start (so the dc part
    of the bound is exercised); (ii) beta ~ 6 rad (x_r = 0.06 m, lambda = 0.125 m), beyond the first zeros of J_0 and
    J_1, so some J_n(beta) < 0: Bessel values and coefficients vs scipy.special.jv / freqs_zpk."""
    o = sp(4, 1.0)
    filt = F.design("butterworth", 4, 1.0)
    p1 = dict(amplitude_v=0.01, wavelength_m=0.125, displacement_m=0.02, rate_hz=0.25, phase0_rad=0.6, dc_v=1.0)
    inp = M.respiration_if_input(RESP_T, **p1)
    eq = M.filter_equivalent_input(filt, inp, output_tolerance_v=1e-3)
    beta = 4.0 * math.pi * 0.02 / 0.125
    yss, ytrue, trunc_in, _, _ = _oracle_J(o, RESP_T, 0.01, beta, 0.6, 1.0, 0.25)
    L1 = l1_sp(o)
    allow = ROUND_REL * (0.01 + 1.0) * (1.0 + L1) + (L1 + abs(o.D)) * trunc_in
    dev = np.abs(np.asarray(eq.steady_state_v) - ytrue)
    assert float(np.max(dev)) > 0.5                       # the transient is dominated by the dc step
    trunc_mod = (L1 + abs(o.D)) * trunc_test(0.01, beta, eq.prediction.n_max)   # test-side (R6.2b-08)
    assert np.all(dev <= np.asarray(eq.transient_bound_v) + trunc_mod + allow)
    p2 = dict(RESP, displacement_m=0.06)
    inp2 = M.respiration_if_input(RESP_T, **p2)
    pred = M.cw_harmonic_prediction(filt, inp2)
    beta2 = 4.0 * math.pi * 0.06 / 0.125
    nm = pred.n_max
    jv = special.jv(np.arange(nm + 1), beta2)
    assert np.any(jv < -0.1)
    assert np.all(np.abs(pred.bessel_j - jv) <= 1e-13)
    _, _, _, Hn, an_ = _oracle_J(o, RESP_T[:2], RESP["amplitude_v"], beta2, RESP["phase0_rad"], RESP["dc_v"], 0.25)
    sc = abs(RESP["amplitude_v"]) + abs(RESP["dc_v"])
    assert np.all(np.abs(pred.input_coefficients_v - an_[:nm + 1]) <= 1e-13 * sc)
    assert np.all(np.abs(pred.output_coefficients_v - (Hn * an_)[:nm + 1]) <= 1e-11 * sc)


def test_a_butterworth_leading_order_and_dc_delay():
    """(a) R6.0-21: |H(f_k)| vs the leading-order 1 - (f_k/f_c)^{2n}/2 (0 <= exact - approx <= 3/8 x^2 for x <= 1,
    Taylor of (1 + x)^(-1/2)); tau_g(0) = sum -Re p / |p|^2 from scipy's poles; per-harmonic group delay vs a central
    difference of the scipy phase."""
    inp = M.respiration_if_input(RESP_T, **RESP)
    filt = F.design("butterworth", 4, 1.0)
    pred = M.cw_harmonic_prediction(filt, inp)
    o = sp(4, 1.0)
    f = np.asarray(pred.harmonic_frequencies_hz)
    xx = (f / 1.0) ** 8
    ex = np.abs(H_sp(o, f))
    apx = np.asarray(pred.butterworth_leading_order)
    sel = xx <= 1.0
    assert sel.sum() >= 4
    assert np.all(ex[sel] - apx[sel] >= -1e-12)
    assert np.all(ex[sel] - apx[sel] <= 3.0 / 8.0 * xx[sel] ** 2 + 1e-12)
    assert np.all(np.abs(np.asarray(pred.butterworth_exact_ratio) - ex) <= 1e-12)
    # R6.2b-01: the pair is a pair of RATIOS to |G| |H(0)| for any gain: leading order 1 - x/2 re-derived here, exact
    # ratio |G H(f)| / (|G| |H(0)|) from scipy (H(0) = 1 for scipy's Butterworth low-pass), same Taylor window
    for G in (1.0, -2.0, 10.0):
        pg = M.cw_harmonic_prediction(CAS.IFChain(lpf=filt, gain_v=G), inp)
        lo_g, ex_g = np.asarray(pg.butterworth_leading_order), np.asarray(pg.butterworth_exact_ratio)
        assert np.all(np.abs(lo_g - (1.0 - 0.5 * xx)) <= 1e-12)
        assert np.all(np.abs(ex_g - np.abs(G * H_sp(o, f)) / (abs(G) * abs(H_sp(o, 0.0)[0]))) <= 1e-12)
        assert np.all(ex_g[sel] - lo_g[sel] >= -1e-12)
        assert np.all(ex_g[sel] - lo_g[sel] <= 3.0 / 8.0 * xx[sel] ** 2 + 1e-12)
        assert pg.units["butterworth_leading_order"] == pg.units["butterworth_exact_ratio"] == "1"
    tg0 = float(np.sum(-o.p.real / np.abs(o.p) ** 2))
    assert abs(pred.group_delay_dc_s - tg0) <= 1e-12 * tg0
    h = 1e-6
    for k in range(1, 6):
        fk = float(f[k])
        ph = np.unwrap(np.angle(H_sp(o, [fk - h, fk, fk + h])))
        tg = -(ph[2] - ph[0]) / (2.0 * h * 2.0 * math.pi)
        assert abs(pred.group_delay_s[k] - tg) <= 1e-6 * abs(tg)
    # continuous phase arg H(f_n): scipy phase unwrapped from f = 0 on a dense grid that CONTAINS every f_n (step
    # 2.5e-5 Hz, phase steps << pi), read at the f_n themselves (no interpolation); per-harmonic phase delay
    # -arg H(f_n) / (2 pi f_n) (R6.0-21; NaN at n = 0). 1e-9 rad: stated allowance for two double-precision phase
    # evaluations (6.1 pole/zero sum vs scipy angle + unwrap).
    fg = np.unique(np.concatenate([np.linspace(0.0, float(f[-1]), 200001), f]))
    phg = np.unwrap(np.angle(H_sp(o, fg)))
    assert float(np.max(np.abs(np.diff(phg)))) < 0.1
    ph_n = phg[np.searchsorted(fg, f)]
    assert np.all(np.abs(np.asarray(pred.phase_shift_rad) - ph_n) <= 1e-9)
    pdl = np.asarray(pred.phase_delay_s)
    assert math.isnan(pdl[0])
    assert np.all(np.abs(pdl[1:] + ph_n[1:] / (2.0 * math.pi * f[1:])) <= 1e-9 / (2.0 * math.pi * f[1:]))
    assert np.all(pdl[1:] > 0.0)                           # a causal low-pass delays every harmonic
    # an IFChain with a gain: the transfer is G_v H and the L1 bound scales with |G_v|
    ch = CAS.IFChain(lpf=filt, gain_v=-2.0)
    pc = M.cw_harmonic_prediction(ch, inp)
    assert np.all(np.abs(pc.transfer_h + 2.0 * H_sp(o, f)) <= 1e-12)
    assert pc.transfer_l1_bound >= 2.0 * pred.transfer_l1_bound * (1.0 - 1e-12)


# ======================================================================================== (b) oracle S (lsim)
B_CASES = (("saw_mov", "sawtooth", 1500.0, 0.05), ("tri_mov", "triangle", 1500.0, 0.05), ("sfcw", "sfcw", 2000.0, 0.01))


@pytest.mark.parametrize("name,kind,fc,eps", B_CASES)
def test_b_oracle_S_lsim(name, kind, fc, eps):
    """(b) oracle S: |y_P - y_lsim| <= sum over the cells J where method P's input may differ from the linear
    interpolant (cells meeting the closed transition intervals [min(L, E), max(L, E)] for policy gap; cells holding an
    L or E instant for policy filter; L, E re-derived here) of 2 M_c int_cell K, K from scipy residues; + stated
    roundoff allowance. Checked at every unmasked instant."""
    r = scene(name)
    _, R, v, _ = SCENES[name]
    res = prop(name, fc=fc, output_tolerance_v=eps)
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.difference_v, dtype=float)
    o = sp(4, fc)
    yl = lsim_sp(o, t, u)
    L, E = L_E_instants(kind, R, v, t)
    if res.transition_policy == "gap":
        J = cells_meeting(t, [(min(a, z), max(a, z)) for a, z in zip(L, E)])
    else:
        J = cells_meeting(t, [(x, x) for x in np.concatenate([L, E])])
    Mc = np.maximum(np.abs(u[:-1]), np.abs(u[1:]))
    B = cell_kernel_bound(o, t, J, Mc)
    allow = ROUND_REL * float(np.max(np.abs(u))) * (1.0 + l1_sp(o))
    y = np.asarray(res.output_v)
    ok = ~np.asarray(res.masked)
    assert ok.sum() > 0.4 * t.shape[0]
    err = np.abs(y - yl)[ok]
    assert np.all(err <= (B + allow)[ok]), (float(np.max(err - (B + allow)[ok])), float(err.max()))
    expected = {"sawtooth": "gap", "sfcw": "gap", "triangle": "filter"}[kind]
    assert res.transition_policy == expected


# ======================================================================== (c) steady state vs H(f_b) (LS fit)
def _ls(t, y, f):
    X = np.column_stack([np.cos(2.0 * math.pi * f * t), -np.sin(2.0 * math.pi * f * t)])
    P = np.linalg.pinv(X)
    c = P @ y
    return complex(c[0], c[1]), np.sum(np.abs(P), axis=1)


def test_c_steady_state_tone_fit_stationary_sawtooth():
    """(c) stationary sawtooth, Butterworth-4 at 700 Hz: on each ramp window [n T + tau_e, n T + T_c + tau_lo) after
    the test settling time, the LS output phasor equals H(f_b) x the LS input phasor (f_b = -S D, D = tau_rx + 2R/c -
    tau_lo, all re-derived), within the LS propagation of the pointwise bound eps_k = FOH_test + 4 A Theta(t_k - w0)
    + roundoff (A = |env|, constant for a stationary target with the constant_aperture law)."""
    r = scene("saw0")
    res = prop("saw0", fc=700.0, output_tolerance_v=0.05)
    o = sp(4, 700.0)
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.difference_v, dtype=float)
    y = np.asarray(res.output_v)
    ok = ~np.asarray(res.masked)
    A = float(np.max(np.abs(np.asarray(r.signal.targets.target_difference_envelope_v)[0]))) * (1.0 + 1e-9)
    e_in = float(np.nanmax(np.asarray(r.difference_error_bound_v)))
    D = TAU_RX + 2.0 * 0.8 / C_S - TAU_LO
    fb = -S_CH * D
    Hb = complex(H_sp(o, fb)[0])
    L1 = l1_sp(o)
    foh = L1 * DT * DT / 8.0 * A * (2.0 * math.pi * fb) ** 2
    T = TC + TIDLE
    checked = 0
    for n in range(0, 3):
        w0, w1 = n * T + TAU_RX + 2.0 * 0.8 / C_S, n * T + TC + TAU_LO
        tau = 0.0
        while 4.0 * A * theta_sp(o, tau)[0] > 1e-3:
            tau += 1e-5
        sel = ok & window_mask(t, w0 + tau, min(w1, float(t[-1]) + DT))
        if sel.sum() < 100:
            continue
        ts, ys, us = t[sel], y[sel], u[sel]
        eps = foh + 4.0 * A * theta_sp(o, ts - w0) + ROUND_REL * A * (1.0 + L1)
        Yf, Py = _ls(ts, ys, fb)
        Uf, Pu = _ls(ts, us, fb)
        tolY = float(np.sum(np.abs(np.linalg.pinv(np.column_stack(
            [np.cos(2 * math.pi * fb * ts), -np.sin(2 * math.pi * fb * ts)]))) * eps[None, :]))
        tolU = float(np.sum(Pu)) * (e_in + ROUND_REL * A)
        assert abs(Yf - Hb * Uf) <= tolY + abs(Hb) * tolU, (abs(Yf - Hb * Uf), tolY)
        assert abs(abs(Uf) - A) <= 1e-6 * A
        checked += 1
    assert checked >= 2
    ramps = [p for p in res.predictions if p.segment_label == "ramp" and p.settled]
    assert len(ramps) >= 2
    for p in ramps:
        assert abs(p.beat_frequency_hz - fb) <= 1e-9 * 5e3
        assert abs(p.amplitude_factor - abs(Hb)) <= 1e-12
        assert p.doppler_frequency_hz == 0.0
        # steady window re-derived here: [n T + tau_e, n T + T_c + tau_lo) clipped to the record (echo and LO on ramp n)
        n = p.segment_index
        assert abs(p.generator_start_s - n * T) <= 1e-12 and abs(p.generator_end_s - (n * T + TC)) <= 1e-12
        assert abs(p.window_start_s - max(n * T + TAU_RX + 2.0 * 0.8 / C_S, float(t[0]))) <= 1e-12
        assert abs(p.window_end_s - min(n * T + TC + TAU_LO, float(t[-1]))) <= 1e-12


# ================================================================================ (d) SFCW: H(0) x level
@pytest.mark.parametrize("kind", ("lowpass", "highpass"))
def test_d_sfcw_dwell_final_value(kind):
    """(d) stationary SFCW (T_step = 25 ms), Butterworth-4 at 2 kHz, low-pass (H(0) = 1) and high-pass (H(0) = 0, so
    H(0) x level is not the level itself): at the module's level instant of every settled dwell, |y - H(0) level| <=
    4 A Theta(t - w0) + (||h||_1 + |D| + |H(0)|) e_in + roundoff (the dwell field is constant on [b + tau_e,
    b' + tau_lo), DERIVED for the 'continuous' convention); windows re-derived here; H(0), D from scipy."""
    r = scene("sfcw")
    res = M.propagate_extended(F.design("butterworth", 4, 2000.0, kind), r, output_tolerance_v=0.01)
    o = sp(4, 2000.0, kind)
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.difference_v, dtype=float)
    A = float(np.max(np.abs(np.asarray(r.signal.targets.target_difference_envelope_v)[0]))) * (1.0 + 1e-9)
    e_in = float(np.nanmax(np.asarray(r.difference_error_bound_v)))
    H0 = float(np.real(H_sp(o, 0.0)[0]))
    L1 = l1_sp(o)
    tau_e = TAU_RX + 2.0 * 0.3 / C_S
    assert res.settling_short is True
    # the settling claim, checked with the accurately integrated kernel tail (the residue bound is looser)
    U = res.derived_inputs["U_in_v"]
    assert U >= float(np.max(np.abs(u)))
    assert 2.0 * U * tail_true(o, res.settling_time_s) <= 0.01 * (1.0 + 1e-6)
    assert res.settling_time_s <= 0.1 * T_STEP
    done = 0
    for d in res.dwells:
        j = d.dwell_index
        w0, w1 = j * T_STEP + tau_e, (j + 1) * T_STEP + TAU_LO
        if not d.settled:
            continue
        assert abs(d.window_start_s - max(w0, float(t[0]))) <= 1e-12
        assert abs(d.window_end_s - min(w1, float(t[-1]))) <= 1e-12
        k = int(np.flatnonzero(t == d.level_instant_s)[0])
        assert d.level_v == u[k]
        y = float(np.asarray(res.output_v)[k])
        tol = (4.0 * A * float(theta_sp(o, t[k] - w0)[0]) + (L1 + abs(o.D) + abs(H0)) * e_in
               + ROUND_REL * A * (1.0 + L1 + abs(o.D)))
        assert abs(y - H0 * u[k]) <= tol, (j, abs(y - H0 * u[k]), tol)
        assert abs(d.predicted_output_v - H0 * u[k]) <= 1e-12 * abs(u[k])
        assert abs(d.transfer_dc - H0) <= 1e-12
        assert d.dc_level is True
        done += 1
    assert done >= 3
    # the dwell levels follow the step: different dwells, different levels (a staircase, not one constant)
    lv = [d.level_v for d in res.dwells if d.settled]
    assert np.ptp(lv) > 0.1 * A


# ================================================================================ (e) triangle up / down beats
def test_e_triangle_up_down_beats_moving_target():
    """(e) receding target (v = 1 m/s, c = 1000 m/s scaled) on the triangle, Butterworth-4 at 750 Hz.
    Predictions vs closed forms re-derived here: f_b,up = -S D + f_D < 0 < f_b,down = +S D + f_D, f_D < 0, and
    Stage 5 beat_frequency_hz (sign convention CHECKED); |H(f_b)| from scipy. Pointwise: |y_P - Re[H(f_b(t)) env(t)]| <=
    B_S(t) (method P vs lsim, cells holding L / E) + FOH of lsim (||h||_1 Delta^2/8 K_test) + quasi-static budget
    a_max (r M1 + pi |f_b'| M2) + 2 a_max Theta(t - w0) + (|H| + ||h||_1) e_in + roundoff, at settled instants."""
    name = "tri_mov"
    r = scene(name)
    _, R, v, _ = SCENES[name]
    fc = 750.0
    res = prop(name, fc=fc, output_tolerance_v=0.05)
    o = sp(4, fc)
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.difference_v, dtype=float)
    env = np.asarray(r.signal.targets.target_difference_envelope_v)[0]
    fb5 = np.asarray(r.signal.targets.beat_frequency_hz)[0]
    e_in = float(np.nanmax(np.asarray(r.difference_error_bound_v)))
    kap, q = tgt(R, v)
    f_max = F0 + BW
    # --- prediction records vs test closed forms
    ups = [p for p in res.predictions if p.segment_label == "up" and p.settled]
    downs = [p for p in res.predictions if p.segment_label == "down" and p.settled]
    assert ups and downs
    for p in ups + downs:
        # steady window re-derived here: LO on the segment from b + tau_lo, echo from E(b) = tau_rx + (b + q)/kappa
        # (the instant at which t_tx = kappa (t - tau_rx) - q crosses b), clipped to the record
        b, b2 = p.generator_start_s, p.generator_end_s
        assert abs((b2 - b) - TC) <= 1e-12 and abs(b / TC - round(b / TC)) <= 1e-9
        assert (p.segment_label == "up") == (round(b / TC) % 2 == 0)
        ws = max(b + TAU_LO, TAU_RX + (b + q) / kap, float(t[0]))
        we = min(b2 + TAU_LO, TAU_RX + (b2 + q) / kap, float(t[-1]))
        assert abs(p.window_start_s - ws) <= 1e-12 and abs(p.window_end_s - we) <= 1e-12
        assert abs(p.window_midpoint_s - 0.5 * (ws + we)) <= 1e-12
        tm = p.window_midpoint_s
        ttx = kap * (tm - TAU_RX) - q
        ftx = float(f_chirp(ttx, "triangle"))
        fD = (kap - 1.0) * ftx
        Dm = (tm - ttx) - TAU_LO
        s = S_CH if p.segment_label == "up" else -S_CH
        fb = -s * Dm + fD
        assert abs(p.beat_frequency_hz - fb) <= 1e-9 * f_max
        assert abs(p.doppler_frequency_hz - fD) <= 1e-9 * f_max
        assert fD < 0.0
        assert abs(p.beat_rate_hz_per_s - (kap * kap - 1.0) * s) <= 1e-9 * S_CH
        k = int(np.argmin(np.abs(t - tm)))
        assert abs(p.beat_frequency_hz - fb5[k]) <= abs((kap * kap - 1.0) * s) * abs(t[k] - tm) + 1e-9 * f_max
        assert p.beat_check == "CHECKED"
        assert abs(p.amplitude_factor - abs(H_sp(o, fb)[0])) <= 1e-12
        assert abs(p.transfer_h - H_sp(o, fb)[0]) <= 1e-12
        # D2.5 phase bias: exact arg H(f_b) - arg H(f_b,range) and the linear -2 pi tau_g(f_b,range) f_D, from scipy
        frng = -s * Dm
        assert abs(p.range_beat_hz - frng) <= 1e-9 * f_max
        bias = float(np.angle(H_sp(o, fb)[0] / H_sp(o, frng)[0]))
        assert abs(p.filter_phase_bias_rad - bias) <= 1e-9
        hh = 1e-4
        ph = np.unwrap(np.angle(H_sp(o, [frng - hh, frng + hh])))
        tg = -(ph[1] - ph[0]) / (2.0 * hh * 2.0 * math.pi)
        lin = -2.0 * math.pi * tg * (fb - frng)
        assert abs(p.filter_phase_bias_linear_rad - lin) <= 1e-6 * abs(lin)
    assert all(p.beat_frequency_hz < 0.0 for p in ups) and all(p.beat_frequency_hz > 0.0 for p in downs)
    assert abs(abs(ups[0].amplitude_factor) - abs(downs[0].amplitude_factor)) > 1e-3   # up and down differ (f_D)
    # --- pointwise quasi-static check
    L, E = L_E_instants("triangle", R, v, t)
    J = cells_meeting(t, [(x, x) for x in np.concatenate([L, E])])
    Mc = np.maximum(np.abs(u[:-1]), np.abs(u[1:]))
    yl = lsim_sp(o, t, u)
    BS = cell_kernel_bound(o, t, J, Mc)
    L1 = l1_sp(o)
    M1, M2 = moments_sp(o)
    a_max = float(np.max(np.abs(env))) + e_in
    Rdot = C_S * v / (C_S + v)                                       # d R_refl / dt, R_refl = c R(u)/(c + v)
    R_min = C_S * (R + v * (float(t[0]) - TAU_RX - 0.05)) / (C_S + v)  # generous lower end
    ra, raa = 2.0 * abs(Rdot) / R_min, 6.0 * Rdot ** 2 / R_min ** 2   # |a'|/a, |a''|/a for a ~ 1/R_refl^2
    taus = np.array([(x - (kap * (x - TAU_RX) - q)) for x in (float(t[0]) - 0.05, float(t[-1]) + 0.05)])
    Dmax = float(np.max(np.abs(taus - TAU_LO)))
    wb = 2.0 * math.pi * (S_CH * Dmax + abs(1.0 - kap) * f_max)
    K_t = a_max * (wb * wb + 2.0 * math.pi * S_CH * (1.0 + kap * kap) + 2.0 * ra * wb + raa)
    foh = L1 * DT * DT / 8.0 * K_t
    y = np.asarray(res.output_v)
    ok = ~np.asarray(res.masked)
    n_chk = 0
    for p in ups + downs:
        w0, w1 = p.window_start_s, p.window_end_s
        fdot = abs((kap * kap - 1.0) * S_CH)
        qs = a_max * (ra * M1 + math.pi * fdot * M2)
        # the module's stated quasi-static bound A_hat (r M1 + pi |f_b'| M2) contains at least the beat-drift part
        # with A_hat >= max|env| (catalogue ceiling) and M2 from scipy residues (1e-5: residue inflation of sp())
        assert p.amplitude_bound_v >= float(np.max(np.abs(env)))
        assert p.quasi_static_bound_v >= (1.0 - 1e-5) * float(np.max(np.abs(env))) * math.pi * fdot * M2
        sel = ok & window_mask(t, w0, w1)
        sel &= 2.0 * a_max * theta_sp(o, t - w0) <= 2e-3
        idx = np.flatnonzero(sel)
        Hk = H_sp(o, fb5[idx])
        yqs = (Hk * env[idx]).real
        tol = (BS[idx] + foh + qs + 2.0 * a_max * theta_sp(o, t[idx] - w0) + (np.abs(Hk) + L1) * e_in
               + ROUND_REL * a_max * (1.0 + L1))
        err = np.abs(y[idx] - yqs)
        assert np.all(err <= tol), (p.segment_label, float(np.max(err - tol)))
        assert np.all(np.abs(y[idx] - yl[idx]) <= BS[idx] + ROUND_REL * a_max * (1.0 + L1))
        n_chk += idx.size
    assert n_chk > 300
    # R6.2b-04: the reported H is the MIDPOINT value; the module's midpoint_transfer_deviation_bound equals the bound
    # pi M1 |f_b'| T_w re-derived here (M1 from scipy residues; 1e-5: residue inflation of sp()) and encloses
    # |H(f_b(t)) - H(f_b(t_mid))| at every sample of the window (f_b(t) from the closed forms of this file, H from scipy)
    for p in ups + downs:
        s = S_CH if p.segment_label == "up" else -S_CH
        fdot = (kap * kap - 1.0) * s
        Tw = p.window_end_s - p.window_start_s
        mdb = math.pi * M1 * abs(fdot) * Tw
        assert abs(p.midpoint_transfer_deviation_bound - mdb) <= 1e-5 * mdb
        tt = t[window_mask(t, p.window_start_s, p.window_end_s)]
        ttx = kap * (tt - TAU_RX) - q
        fbt = kap * f_chirp(ttx, "triangle") - f_chirp(tt - TAU_LO, "triangle")
        dev = np.abs(H_sp(o, fbt) - H_sp(o, p.beat_frequency_hz)[0])
        assert float(np.max(dev)) <= p.midpoint_transfer_deviation_bound
        assert float(np.max(dev)) > 0.05 * p.midpoint_transfer_deviation_bound      # the drift is not negligible here
        assert p.kinds["midpoint_transfer_deviation_bound"] == "bound" and p.units["midpoint_transfer_deviation_bound"] == "1"
    # D2.5 phase bias: exact vs linearization, both from the record; sign of the linear term = -sign(f_D tau_g).
    # Allowance (R6.2b-07, DERIVED here, replaces an unjustified 5 %): Taylor with Lagrange remainder,
    # |phi(f_b) - phi(f_r) - phi'(f_r) (f_b - f_r)| <= (1/2) sup_[f_r, f_b] |phi''| (f_b - f_r)^2, phi'' = (2 pi)^2
    # d^2 phi / d omega^2; scipy's Butterworth low-pass has no finite zero, phi = -sum_k arg(j omega - p_k), and with
    # p_k = -s_k + j nu_k, x = omega - nu_k: |d^2/d omega^2 arg(j omega - p_k)| = 2 s_k |x| / (x^2 + s_k^2)^2, increasing
    # in |x| up to s_k / sqrt(3) and decreasing beyond, so its sup over the interval is attained at the clamp of
    # s_k / sqrt(3) into the |x| range (exact per pole; the sum of per-pole sups bounds the sup of the sum).
    # + 1e-9 rad: stated allowance for the double-precision phase / group-delay evaluations (as test a).
    assert o.z.size == 0
    for p in ups + downs:
        assert p.filter_phase_bias_linear_rad * p.doppler_frequency_hz <= 0.0
        fr_, fb_ = p.range_beat_hz, p.beat_frequency_hz
        w_lo, w_hi = 2.0 * math.pi * min(fr_, fb_), 2.0 * math.pi * max(fr_, fb_)
        g2 = 0.0
        for pk in o.p:
            sk, a_, b_ = abs(pk.real), w_lo - pk.imag, w_hi - pk.imag
            xlo, xhi = (0.0, max(-a_, b_)) if a_ <= 0.0 <= b_ else (min(abs(a_), abs(b_)), max(abs(a_), abs(b_)))
            xx_ = min(max(sk / math.sqrt(3.0), xlo), xhi)
            g2 += 2.0 * sk * xx_ / (xx_ * xx_ + sk * sk) ** 2
        allow_d25 = 0.5 * (2.0 * math.pi) ** 2 * g2 * (fb_ - fr_) ** 2
        assert abs(p.filter_phase_bias_rad - p.filter_phase_bias_linear_rad) <= allow_d25 + 1e-9
        assert allow_d25 <= 0.05 * abs(p.filter_phase_bias_rad)      # the derived allowance is tighter than the old 5 %


# ================================================================================== (f) limiting cases
@pytest.mark.parametrize("name,policy", (("saw0", "gap"), ("cw0", "filter")))
def test_f_stationary_reproduces_if_chain_propagate(name, policy):
    """(f) v = 0: propagate_extended equals if_chain.propagate (6.2a, accepted) with the same transition policy: the same
    mask, outputs within the stated roundoff allowance, the same REST residual series."""
    r = scene(name)
    filt = F.design("butterworth", 4, 1500.0)
    ext = M.propagate_extended(filt, r, output_tolerance_v=0.05)
    ref = IC.propagate(filt, r, transition_policy=policy, output_tolerance_v=0.05, residual_tolerance_v=math.inf)
    assert ext.transition_policy == policy
    assert np.array_equal(np.asarray(ext.masked), np.asarray(ref.masked))
    ok = ~np.asarray(ref.masked)
    u = np.asarray(r.difference_v)
    assert np.all(np.abs(np.asarray(ext.output_v)[ok] - np.asarray(ref.output_v)[ok])
                  <= ROUND_REL * float(np.max(np.abs(u))))
    assert set(ext.residual_bound_v) == set(ref.residual_bound_v)
    for k in ref.residual_bound_v:
        a, b = np.asarray(ext.residual_bound_v[k]), np.asarray(ref.residual_bound_v[k])
        assert np.all(np.abs(a - b) <= 1e-9 * np.maximum(np.abs(b), 1e-300))


@pytest.mark.parametrize("flag", ("domain_defined_all", "out_of_domain_any"))
def test_f_stage5_mask_classification_matches_if_chain_propagate(flag):
    """(f) the Stage 5 sample classification is the 6.2a one: a copy of the stationary sawtooth result with ONE valid,
    unmasked interior sample flagged domain_defined_all = False (uncertain False) or out_of_domain_any = True is
    undefined for both propagate_extended and if_chain.propagate (6.2a, accepted): equal masks (mask_to_end: masked from
    that sample on), equal outputs within roundoff, and both refuse with reason undefined_input under 'refuse'."""
    r = scene("saw0")
    filt = F.design("butterworth", 4, 1500.0)
    base = np.asarray(prop("saw0").masked)
    unc = np.asarray(r.uncertain)
    cand = np.flatnonzero(~base & ~unc & np.asarray(r.domain_defined_all) & ~np.asarray(r.out_of_domain_any))
    k = int(cand[cand >= r.t_s.shape[0] // 2][0])
    arr = np.array(getattr(r, flag), dtype=bool, copy=True)
    arr[k] = not arr[k]
    arr.setflags(write=False)
    r2 = dataclasses.replace(r, **{flag: arr})
    ext = M.propagate_extended(filt, r2, output_tolerance_v=0.05)
    ref = IC.propagate(filt, r2, transition_policy="gap", output_tolerance_v=0.05, residual_tolerance_v=math.inf)
    mk = np.asarray(ext.masked)
    assert np.array_equal(mk, np.asarray(ref.masked))
    assert bool(mk[k:].all()) and not bool(base[k:].all())
    ok = ~np.asarray(ref.masked)
    assert np.all(np.abs(np.asarray(ext.output_v)[ok] - np.asarray(ref.output_v)[ok])
                  <= ROUND_REL * float(np.max(np.abs(np.asarray(r.difference_v)))))
    for fn in (lambda: M.propagate_extended(filt, r2, output_tolerance_v=0.05, undefined_input_policy="refuse"),
               lambda: IC.propagate(filt, r2, transition_policy="gap", output_tolerance_v=0.05,
                                    residual_tolerance_v=math.inf, undefined_input_policy="refuse")):
        with pytest.raises(ValueError) as ei:
            fn()
        assert _reason(ei) == "undefined_input"


def test_f_very_high_cutoff_returns_the_input():
    """(f) f_c = 200 kHz (|p| Delta ~ 9.6 <= 30): at settled instants of the stationary sawtooth windows (ramp, f_b =
    -S D; idle, f_b = 0), |y - u| <= |1 - H(f_b)| A + FOH_test + 4 A Theta(t - w0) + roundoff (scipy H, residues).
    output_tolerance_v = 1 V: with |p| Delta ~ 9.6 the 6.2a edge-cell (hold) parts after a gap exceed 0.05 V at the
    first instant released by the memory criterion, and 6.2a then refuses (see IMPLEMENTATION_NOTES); the oracle
    tolerance below does not depend on output_tolerance_v."""
    r = scene("saw0")
    fc = 2.0e5
    res = prop("saw0", fc=fc, output_tolerance_v=1.0)
    o = sp(4, fc)
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.difference_v, dtype=float)
    y = np.asarray(res.output_v)
    ok = ~np.asarray(res.masked)
    A = float(np.max(np.abs(np.asarray(r.signal.targets.target_difference_envelope_v)[0]))) * (1.0 + 1e-9)
    L1 = l1_sp(o)
    tau_e = TAU_RX + 2.0 * 0.8 / C_S
    T = TC + TIDLE
    n_chk = 0
    for n in range(0, 3):
        for (w0, w1, fb) in ((n * T + tau_e, n * T + TC + TAU_LO, -S_CH * (tau_e - TAU_LO)),
                             (n * T + TC + tau_e, (n + 1) * T + TAU_LO, 0.0)):
            idx = np.flatnonzero(ok & window_mask(t, w0, w1))
            if not idx.size:
                continue
            foh = L1 * DT * DT / 8.0 * A * (2.0 * math.pi * fb) ** 2
            tol = (abs(1.0 - H_sp(o, fb)[0]) * A + foh + 4.0 * A * theta_sp(o, t[idx] - w0)
                   + ROUND_REL * A * (1.0 + L1))
            assert np.all(np.abs(y[idx] - u[idx]) <= tol)
            n_chk += idx.size
    assert n_chk > 1000
    assert float(np.max(np.abs(y[ok]))) > 0.9 * A


# ====================================================================================== (g) declared bounds
@pytest.mark.parametrize("name,kind", (("saw_mov", "sawtooth"), ("tri_mov", "triangle"), ("sfcw", "sfcw")))
def test_g_declared_bounds_enclose_samples(name, kind):
    """(g) U_in >= max|u|, U' >= |finite difference| on every cell with two valid ends, K_cell >= |second difference| on
    triplets that hold no L / E instant (re-derived here), with the Stage 5 sample error e_in added."""
    r = scene(name)
    _, R, v, _ = SCENES[name]
    res = prop(name, fc=2000.0, output_tolerance_v=0.05) if kind == "sfcw" else prop(name)
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.difference_v, dtype=float)
    e_in = float(np.nanmax(np.asarray(r.difference_error_bound_v)))
    di = res.derived_inputs
    assert float(np.max(np.abs(u))) <= di["U_in_v"] + e_in
    d1 = np.abs(np.diff(u)) / np.diff(t)
    assert np.all(d1 <= di["U_prime_v_per_s"] + 2.0 * e_in / np.diff(t))
    L, E = L_E_instants(kind, R, v, t)
    inst = np.sort(np.concatenate([L, E]))
    lo, hi = t[:-2], t[2:]
    i0 = np.searchsorted(inst, lo, side="left")
    i1 = np.searchsorted(inst, hi, side="right")
    free = i1 == i0
    h = t[1] - t[0]
    d2 = np.abs(u[2:] - 2.0 * u[1:-1] + u[:-2]) / h ** 2
    K = np.asarray(res.curvature_v_per_s2)
    Kt = np.maximum(K[:-1], K[1:])
    assert free.sum() > 0.8 * free.shape[0]
    assert np.all(d2[free] <= Kt[free] + 4.0 * e_in / h ** 2)


def test_g_respiration_bounds_enclose_samples():
    """(g) respiration input: sup, Lipschitz and curvature bounds vs samples and finite differences (dense grid)."""
    t = np.arange(20001) * 2.0 ** -12
    for xr in (0.0005, 0.02, 0.06):
        inp = M.respiration_if_input(t, amplitude_v=-1.3, wavelength_m=0.125, displacement_m=xr, rate_hz=0.3,
                                     phase0_rad=-2.0, dc_v=0.05)
        u = np.asarray(inp.u_v)
        h = t[1] - t[0]
        assert float(np.max(np.abs(u))) <= inp.sup_bound_v
        assert float(np.max(np.abs(np.diff(u)))) / h <= inp.lipschitz_bound_v_per_s * (1.0 + 1e-9) + 1e-9 / h
        d2 = float(np.max(np.abs(u[2:] - 2 * u[1:-1] + u[:-2]))) / h ** 2
        assert d2 <= inp.curvature_bound_v_per_s2 * (1.0 + 1e-9) + 1e-9 / h ** 2
        beta = 4.0 * math.pi * xr / 0.125
        w = 2.0 * math.pi * 0.3
        assert abs(inp.beta_rad - beta) <= 1e-15 * beta
        assert abs(inp.curvature_bound_v_per_s2 - 1.3 * beta * w * w * (beta + 1.0)) <= 1e-12 * inp.curvature_bound_v_per_s2
        assert np.all(u == 0.05 - 1.3 * np.cos(-2.0 + beta * np.sin(w * t)))
        assert inp.label == "SYNTHETIC" and "not an end-to-end" in inp.model


# ============================================================================================ (h) refusals
def _reason(excinfo):
    return getattr(excinfo.value, "details", {}).get("reason")


def test_h_refuses_iq_and_scope():
    filt = F.design("butterworth", 4, 1500.0)
    with pytest.raises(ValueError) as ei:
        M.propagate_extended(filt, iq_scene(), output_tolerance_v=0.05)
    assert _reason(ei) == "out_of_scope" and "I/Q" in str(ei.value)
    with pytest.raises(ValueError) as ei:
        M.propagate_extended(filt, scene("sfcw_short"), field="total", output_tolerance_v=0.05, settling_policy="flag")
    assert _reason(ei) == "out_of_scope" and scene("sfcw_short").total_output_evaluated is False
    hp = F.design("butterworth", 2, 50.0, "highpass")
    for ch in (CAS.IFChain(hpf=hp, lpf=filt), CAS.IFChain(lpf=filt, gain_v=2.0)):
        with pytest.raises(ValueError) as ei:
            M.propagate_extended(ch, scene("saw0"), output_tolerance_v=0.05)
        assert _reason(ei) == "out_of_scope"
    # a single-section IFChain with gain 1 is the same filter
    a = M.propagate_extended(CAS.IFChain(lpf=filt), scene("saw0"), output_tolerance_v=0.05)
    b = prop("saw0")
    assert np.array_equal(np.asarray(a.output_v), np.asarray(b.output_v), equal_nan=True)


def test_h_refuses_settling_not_short_and_flags():
    """(h) SFCW with T_step = 2.5 ms: the settling time at a 0.01 V tolerance is not << T_step for a 2 kHz
    Butterworth-4 (test check: 2 U int_{0.1 T_step}^inf |h| > 0.01, U = max|u|, the tail integrated from scipy's
    residues)."""
    r = scene("sfcw_short")
    o = sp(4, 2000.0)
    U = float(np.max(np.abs(np.asarray(r.difference_v))))
    assert 2.0 * U * tail_true(o, 0.1 * 2.5e-3) > 0.01
    filt = F.design("butterworth", 4, 2000.0)
    with pytest.raises(ValueError) as ei:
        M.propagate_extended(filt, r, output_tolerance_v=0.01)
    assert _reason(ei) == "settling_not_short"
    assert ei.value.details["settling_time_s"] > 0.1 * 2.5e-3
    res = M.propagate_extended(filt, r, output_tolerance_v=0.01, settling_policy="flag")
    assert res.settling_short is False


def test_h_refuses_invalid_parameters():
    t = np.arange(10) * 0.01
    good = dict(amplitude_v=1.0, wavelength_m=0.125, displacement_m=0.005, rate_hz=0.25)
    for key, bad in (("wavelength_m", 0.0), ("wavelength_m", -1.0), ("rate_hz", 0.0), ("amplitude_v", math.nan),
                     ("displacement_m", math.inf), ("amplitude_v", True), ("rate_hz", 1j)):
        kw = dict(good)
        kw[key] = bad
        with pytest.raises(ValueError) as ei:
            M.respiration_if_input(t, **kw)
        assert _reason(ei) == "invalid_argument"
    for tt in (np.array([0.0, math.nan]), np.zeros((2, 2)), np.array([], dtype=float), np.array([1j, 2j]),
               np.array([0.0, 1.0 + 0j]), ["a", "b"]):
        with pytest.raises(ValueError) as ei:
            M.respiration_if_input(tt, **good)
        assert _reason(ei) == "invalid_argument"
    filt = F.design("butterworth", 4, 1500.0)
    for kw in ({"field": "iq"}, {"initial_state": "periodic"}, {"transition_policy": "zero"},
               {"undefined_input_policy": "declared_bound"}, {"settling_policy": "ignore"},
               {"residual_tolerance_v": 0.0}, {"settling_ratio": -1.0}, {"settling_tolerance_v": math.nan}):
        with pytest.raises(ValueError) as ei:
            M.propagate_extended(filt, scene("saw0"), output_tolerance_v=0.05, **kw)
        assert _reason(ei) == "invalid_argument"
    with pytest.raises(ValueError) as ei:
        M.propagate_extended(filt, scene("saw0"), output_tolerance_v=0.0)
    assert _reason(ei) == "invalid_argument"
    inp = M.respiration_if_input(t, amplitude_v=1.0, wavelength_m=0.125, displacement_m=20.0, rate_hz=0.25)
    with pytest.raises(ValueError) as ei:
        M.cw_harmonic_prediction(filt, inp)
    assert _reason(ei) == "truncation_not_resolved"
    with pytest.raises(ValueError):
        M.cw_harmonic_prediction(filt, {"amplitude_v": 1.0})
    with pytest.raises(ValueError):
        M.cw_harmonic_prediction(filt, inp, n_max=0)


def test_h_residual_tolerance_refusal_and_explicit_start():
    """A finite residual tolerance below the REST U-C series refuses; an explicit start reports +inf residual."""
    filt = F.design("butterworth", 4, 1500.0)
    rb = IC.residual_bounds(filt, scene("saw0"))
    smax = max(float(np.max(v)) for v in rb.series.values())
    with pytest.raises(ValueError) as ei:
        M.propagate_extended(filt, scene("saw0"), output_tolerance_v=0.05, residual_tolerance_v=1e-3 * smax)
    assert _reason(ei) == "residual_tolerance_exceeded"
    n = F.state_space(filt).A.shape[0]
    ex = M.propagate_extended(filt, scene("saw0"), output_tolerance_v=0.05, initial_state="explicit",
                              x0=np.zeros(n), provenance="test: rest state given explicitly")
    assert all(np.all(np.isinf(v)) for v in ex.residual_bound_v.values())
    assert np.all(np.isinf(np.asarray(ex.total_deviation_bound_v)))
    rest = prop("saw0")
    ok = ~np.asarray(rest.masked)
    assert np.allclose(np.asarray(ex.output_v)[ok], np.asarray(rest.output_v)[ok], rtol=0, atol=1e-12)


def test_h_total_field_is_conditional():
    """Field 'total' (total_output_evaluated): the input error term is ESTIMATED and the output bound is conditional;
    no residual series."""
    r = scene("saw0")
    assert r.total_output_evaluated is True
    res = prop("saw0", field="total", fc=1500.0, output_tolerance_v=5.0)
    assert res.output_bound_conditional is True
    assert res.declared_bounds_basis["input_error_bound_v"].startswith("ESTIMATED")
    assert len(res.residual_bound_v) == 0
    assert res.label == "SYNTHETIC" and res.kinds["residual_bound_v"] == "bound"


# ============================================== (i) CERTIFIED bound vs a continuous-time (fine-grid) reference
@pytest.mark.parametrize("name,kind", (("tri_mov", "triangle"), ("saw_mov", "sawtooth")))
def test_i_certified_bound_encloses_fine_grid_reference(name, kind):
    """(i) R6.2b-03: the CERTIFIED output_error_bound_v of method P, computed from the DERIVED declared bounds (U_in, U',
    K_cell, e_in), encloses an independent continuous-time reference y_ref: Stage 5 re-simulated on the grid Delta/8,
    filtered by scipy lsim (FOH) on the zpk2tf (b, a) realization. Reference error (computed HERE, never from the
    module): (1) FOH on fine cells with no L / E instant (triangle) or meeting no transition interval [min(L, E),
    max(L, E)] (sawtooth, whose frequency law jumps): ||h||_1 h^2/8 K_t, K_t = a (w_b^2 + 2 pi S (1 + kappa^2) + 2 r w_b
    + r2) with w_b = 2 pi (S D_max + |1 - kappa| f_max) (|f_b| ceiling, f continuous and S-Lipschitz on each segment),
    2 pi S (1 + kappa^2) >= |d omega_b/dt|, r, r2 the 1/R^2 envelope rates (as test e) and a >= sup|env| (fine sample
    max x (1 + r h) + e_in); (2) on the other fine cells |u - u_lin| <= 2 a, response <= the residue cell-kernel sum;
    (3) the Stage 5 fine-sample error (||h||_1 + |D|) e_in. Asserted at every unmasked instant with the stated roundoff.
    Also: K_cell >= |fine second difference| - 4 e_in/h^2 on fine triplets INSIDE the transition intervals (no L / E
    instant in the triplet), which checks the triangle 'outside ceiling everywhere' rule (E17) and the 6.2a inside
    ceiling of the sawtooth."""
    r, rf = scene(name), fine_scene(name)
    _, R, v, n = SCENES[name]
    fc = 1500.0
    res = prop(name, fc=fc, output_tolerance_v=0.05)
    o = sp(4, fc)
    t, tf = np.asarray(r.t_s, dtype=float), np.asarray(rf.t_s, dtype=float)
    assert np.array_equal(tf[::FINE], t)
    uf = np.asarray(rf.difference_v, dtype=float)
    assert bool(np.all(np.isfinite(uf))) and not bool(np.any(rf.uncertain)) and bool(np.all(rf.domain_defined_all))
    envf = np.asarray(rf.signal.targets.target_difference_envelope_v)[0]
    e_in = float(np.nanmax(np.asarray(rf.difference_error_bound_v)))
    hf = DT / FINE
    kap, q = tgt(R, v)
    f_max = F0 + BW
    Rdot = C_S * v / (C_S + v)
    R_min = C_S * (R + v * (float(t[0]) - TAU_RX - 0.05)) / (C_S + v)
    ra, raa = 2.0 * abs(Rdot) / R_min, 6.0 * Rdot ** 2 / R_min ** 2
    taus = np.array([(x - (kap * (x - TAU_RX) - q)) for x in (float(t[0]) - 0.05, float(t[-1]) + 0.05)])
    Dmax = float(np.max(np.abs(taus - TAU_LO)))
    wb = 2.0 * math.pi * (S_CH * Dmax + abs(1.0 - kap) * f_max)
    a_sup = float(np.max(np.abs(envf))) * (1.0 + ra * hf) + e_in
    K_t = a_sup * (wb * wb + 2.0 * math.pi * S_CH * (1.0 + kap * kap) + 2.0 * ra * wb + raa)
    L1 = l1_sp(o)
    Lf, Ef = L_E_instants(kind, R, v, tf)
    if kind == "sawtooth":
        Jf = cells_meeting(tf, [(min(a, z), max(a, z)) for a, z in zip(Lf, Ef)])
    else:
        Jf = cells_meeting(tf, [(x, x) for x in np.concatenate([Lf, Ef])])
    Bf = cell_kernel_bound(o, tf, Jf, np.full(tf.shape[0] - 1, a_sup))[::FINE]
    ref_err = L1 * hf * hf / 8.0 * K_t + Bf + (L1 + abs(o.D)) * e_in
    yref = lsim_sp(o, tf, uf)[::FINE]
    y = np.asarray(res.output_v)
    ob = np.asarray(res.filtered.output_error_bound_v)
    ok = ~np.asarray(res.masked)
    allow = ROUND_REL * a_sup * (1.0 + L1)
    assert ok.sum() > 0.5 * t.shape[0]
    err = np.abs(y - yref)[ok]
    assert np.all(err <= (ob + ref_err)[ok] + allow), float(np.max(err - (ob + ref_err)[ok]))
    # non-vacuity (a scene property, not a tolerance of the claim): on at least half of the unmasked instants the
    # reference error is below a quarter of the certified bound, so the enclosure is tested there and not absorbed by
    # the reference allowance. Elsewhere the conservative L / E cell term 2 a int_cell |h| (a ~ 9.4 V) dominates for
    # the filter memory after each L / E instant (observed fractions at writing: 0.60 triangle, 0.80 sawtooth).
    assert np.mean(ref_err[ok] <= 0.25 * ob[ok]) >= 0.5
    # K_cell inside the transition intervals (fine triplets m-1, m, m+1 strictly inside [min(L, E), max(L, E)])
    K = np.asarray(res.curvature_v_per_s2)
    inst = np.sort(np.concatenate([Lf, Ef]))
    m = np.arange(1, tf.shape[0] - 1)
    free = np.searchsorted(inst, tf[m + 1], side="right") == np.searchsorted(inst, tf[m - 1], side="left")
    inside = np.zeros(m.shape[0], dtype=bool)
    for a, z in zip(Lf, Ef):
        inside |= (tf[m - 1] > min(a, z)) & (tf[m + 1] < max(a, z))
    sel = free & inside
    assert sel.sum() > 1000
    d2 = np.abs(uf[m + 1] - 2.0 * uf[m] + uf[m - 1]) / hf ** 2
    Kc = np.maximum(K[(m - 1) // FINE], K[np.minimum(m // FINE, K.shape[0] - 1)])
    assert np.all(d2[sel] <= Kc[sel] + 4.0 * e_in / hf ** 2)


TAU_LO_NEAR = TAU_RX + 2.0 * 0.8 / C_S - 1.7e-4    # LO delay chosen so that D = tau_e - tau_lo = 1.7e-4 s at R = 0.8 m


def test_i_curvature_where_the_beat_rate_dominates():
    """(i) R6.2b-03 follow-up (mutation survivor 44 of the resolution run): K_cell = a (w^2 + Omega_dot + 2 r w + r2)
    must keep the beat-rate term Omega_dot, which the other scenes do not exercise (there w^2 dominates). Here the LO
    delay makes D = 1.7e-4 s, so |f_b| ~ S D + |1 - kappa| f_max ~ 78 Hz while at a triangle vertex the beat changes at
    |f_b'| ~ S (1 + kappa^2) (LO and echo on opposite slopes inside T_i): a |omega_b'| ~ 20 x a omega_b^2. Checked on the
    fine grid Delta/8: K_cell >= |second difference| - 4 e_in/h^2 on fine triplets strictly inside the transition
    intervals [min(L, E), max(L, E)] (no L / E in the triplet; L, E re-derived here with this tau_lo), and the scene
    really exercises the term: there the fine curvature exceeds 2 x a_sup (w_b^2 + 2 r w_b + r2), the part of K_t
    without Omega_dot (w_b, r, r2, a_sup derived here as in test i)."""
    n = 3000
    tri = wf.make_waveform(wf.example_scaled("triangle"))
    t = _grid(n)
    tf = T0 + (DT / FINE) * np.arange(FINE * (n - 1) + 1)
    r = _run(tri, [s3.TargetSpec(0.8, 1.0)], t, tau_lo=TAU_LO_NEAR)
    rf = _run(tri, [s3.TargetSpec(0.8, 1.0)], tf, tau_lo=TAU_LO_NEAR)
    res = M.propagate_extended(F.design("butterworth", 4, 1500.0), r, output_tolerance_v=0.05)
    uf = np.asarray(rf.difference_v, dtype=float)
    assert bool(np.all(np.isfinite(uf)))
    envf = np.asarray(rf.signal.targets.target_difference_envelope_v)[0]
    e_in = float(np.nanmax(np.asarray(rf.difference_error_bound_v)))
    hf = DT / FINE
    R, v = 0.8, 1.0
    kap, q = tgt(R, v)
    b = boundaries_gen("triangle", float(t[0]) - 0.05, float(t[-1]) + 0.05)
    Lf, Ef = b + TAU_LO_NEAR, TAU_RX + (b + q) / kap
    Rdot = C_S * v / (C_S + v)
    R_min = C_S * (R + v * (float(t[0]) - TAU_RX - 0.05)) / (C_S + v)
    ra, raa = 2.0 * abs(Rdot) / R_min, 6.0 * Rdot ** 2 / R_min ** 2
    taus = np.array([(x - (kap * (x - TAU_RX) - q)) for x in (float(t[0]) - 0.05, float(t[-1]) + 0.05)])
    Dmax = float(np.max(np.abs(taus - TAU_LO_NEAR)))
    wb = 2.0 * math.pi * (S_CH * Dmax + abs(1.0 - kap) * (F0 + BW))
    a_sup = float(np.max(np.abs(envf))) * (1.0 + ra * hf) + e_in
    no_rate = a_sup * (wb * wb + 2.0 * ra * wb + raa)
    K = np.asarray(res.curvature_v_per_s2)
    inst = np.sort(np.concatenate([Lf, Ef]))
    m = np.arange(1, tf.shape[0] - 1)
    free = np.searchsorted(inst, tf[m + 1], side="right") == np.searchsorted(inst, tf[m - 1], side="left")
    inside = np.zeros(m.shape[0], dtype=bool)
    for a, z in zip(Lf, Ef):
        inside |= (tf[m - 1] > min(a, z)) & (tf[m + 1] < max(a, z))
    sel = free & inside
    assert sel.sum() > 100
    d2 = np.abs(uf[m + 1] - 2.0 * uf[m] + uf[m - 1]) / hf ** 2
    Kc = np.maximum(K[(m - 1) // FINE], K[np.minimum(m // FINE, K.shape[0] - 1)])
    assert np.all(d2[sel] <= Kc[sel] + 4.0 * e_in / hf ** 2), float(np.max(d2[sel] / Kc[sel]))
    assert float(np.max(d2[sel])) > 2.0 * no_rate


# ===================================== (j) first_order delay model, moving SFCW and moving CW (R6.2b-05)
@pytest.mark.parametrize("name", tuple(SCENES_X))
def test_j_first_order_moving_sfcw_moving_cw(name):
    """(j) R6.2b-05: paths reachable from 6.6 that the other tests do not exercise. Closed forms re-derived HERE (tgt
    with the scene's delay model, f_wave): steady windows [max(b + tau_lo, E(b), t0), min(b' + tau_lo, E(b'), t1)),
    beat f_b = kappa f(t_tx) - f(t - tau_lo) and Doppler f_D = (kappa - 1) f(t_tx) at the midpoint (CW: f_b = f_D =
    (kappa - 1) f0, window = the record; SFCW: s = 0, so f_b = f_D and no in-segment drift), the Stage 5 beat at the
    nearest valid sample (sign CHECKED), and oracle S: |y_P - y_lsim| <= the cell-kernel sum over the cells where
    method P's input may differ from the linear interpolant (gap: cells meeting [min(L, E), max(L, E)]; filter: cells
    holding L or E; CW: none) + stated roundoff. Moving SFCW: every dwell has dc_level False and a NaN H(0) x level
    prediction (a Doppler tone, not a DC level)."""
    kind, R, v, n, dt, model, order, fc, eps = SCENES_X[name]
    r = scene_x(name)
    res = M.propagate_extended(F.design("butterworth", order, fc), r, output_tolerance_v=eps)
    assert res.delay_model == model
    o = sp(order, fc)
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.difference_v, dtype=float)
    fb5 = np.asarray(r.signal.targets.beat_frequency_hz)[0]
    kap, q = tgt(R, v, model)
    f_max = 1.0e3 + 500.0 * 7 if kind == "sfcw" else (1.0e3 if kind == "cw" else F0 + BW)
    preds = res.predictions
    assert len(preds) >= (1 if kind == "cw" else 3)
    n_checked = 0
    for p in preds:
        assert abs(p.kappa - kap) <= 1e-15
        if kind == "cw":
            ws, we = float(t[0]), float(t[-1])
        else:
            b, b2 = p.generator_start_s, p.generator_end_s
            ws = max(b + TAU_LO, TAU_RX + (b + q) / kap, float(t[0]))
            we = min(b2 + TAU_LO, TAU_RX + (b2 + q) / kap, float(t[-1]))
        assert abs(p.window_start_s - ws) <= 1e-12 and abs(p.window_end_s - we) <= 1e-12
        tm = 0.5 * (ws + we)
        ttx = kap * (tm - TAU_RX) - q
        ftx = float(f_wave(ttx, kind))
        fD = (kap - 1.0) * ftx
        fb = kap * ftx - float(f_wave(tm - TAU_LO, kind))
        assert abs(p.beat_frequency_hz - fb) <= 1e-9 * f_max
        assert abs(p.doppler_frequency_hz - fD) <= 1e-9 * f_max
        assert (fD < 0.0) == (v > 0.0)
        if kind in ("cw", "sfcw"):
            assert abs(p.beat_frequency_hz - p.doppler_frequency_hz) <= 1e-9 * f_max
            assert p.beat_rate_hz_per_s == 0.0 and p.midpoint_transfer_deviation_bound == 0.0
        if kind == "cw":
            assert abs(fb - (kap - 1.0) * 1.0e3) <= 1e-9 * f_max
        assert abs(p.transfer_h - H_sp(o, fb)[0]) <= 1e-12
        if p.beat_check != "NOT_CHECKED":
            assert p.beat_check == "CHECKED"
            k = int(np.flatnonzero(t == p.check_instant_s)[0])
            assert abs(fb5[k] - fb) <= abs((kap * kap - 1.0) * p.slope_hz_per_s) * abs(t[k] - tm) + 1e-9 * f_max
            n_checked += 1
    assert n_checked >= (1 if kind == "cw" else 2)
    # oracle S (method P vs lsim on the same samples)
    yl = lsim_sp(o, t, u)
    L, E = L_E_instants(kind, R, v, t, model)
    if res.transition_policy == "gap":
        J = cells_meeting(t, [(min(a, z), max(a, z)) for a, z in zip(L, E)])
    else:
        J = cells_meeting(t, [(x, x) for x in np.concatenate([L, E])])
    Mc = np.maximum(np.abs(u[:-1]), np.abs(u[1:]))
    B = cell_kernel_bound(o, t, J, Mc)
    allow = ROUND_REL * float(np.max(np.abs(u))) * (1.0 + l1_sp(o))
    y = np.asarray(res.output_v)
    ok = ~np.asarray(res.masked)
    assert ok.sum() > 0.4 * t.shape[0]
    err = np.abs(y - yl)[ok]
    assert np.all(err <= (B + allow)[ok]), float(np.max(err - (B + allow)[ok]))
    assert res.transition_policy == {"triangle": "filter", "sfcw": "gap", "cw": "filter"}[kind]
    if kind == "sfcw":
        assert len(res.dwells) >= 3
        for d in res.dwells:
            assert d.dc_level is False and math.isnan(d.predicted_output_v)
        # every dwell segment of the moving target is a Doppler tone at (kappa - 1) f_j
        for p in preds:
            j = p.segment_index
            assert abs(p.doppler_frequency_hz - (kap - 1.0) * (1.0e3 + 500.0 * (j % 8))) <= 1e-9 * f_max


# ================================================== (k) vocabulary of every result record (R6.2b-02)
VOCAB = ("deterministic_value", "deterministic_transfer", "expected_value", "time_averaged", "realization", "bound",
         "indicator", "estimate", "parameter", "coordinate", "representation")
META = ("units", "kinds", "conventions", "label", "scope", "validity_note")


def test_k_vocabulary_complete_on_every_record():
    """(k) CONTRACTS section 3: every result dataclass (RespirationIFInput, CWHarmonicPrediction, EquivalentInputResult,
    ExtendedFilteredIF, SegmentPrediction, DwellRecord) carries units, kinds, conventions, label 'SYNTHETIC', scope and
    validity_note; its kinds map names EXACTLY its data fields, with a kind of the binding vocabulary (first word);
    its units keys are data fields. Specific kinds fixed by the review: phase_curvature_rad is a deterministic value
    (an exact maximum), settled_from_s a coordinate."""
    inp = M.respiration_if_input(RESP_T, **RESP)
    filt = F.design("butterworth", 4, 1.0)
    eq = M.filter_equivalent_input(filt, inp, output_tolerance_v=1e-3)
    ext = prop("tri_mov")
    sf = M.propagate_extended(F.design("butterworth", 4, 2000.0), scene("sfcw"), output_tolerance_v=0.01)
    recs = [inp, eq.prediction, eq, ext, ext.predictions[0], sf, sf.dwells[0]]
    names = {type(x).__name__ for x in recs}
    assert names == {"RespirationIFInput", "CWHarmonicPrediction", "EquivalentInputResult", "ExtendedFilteredIF",
                     "SegmentPrediction", "DwellRecord"}
    for x in recs:
        data = {f.name for f in dataclasses.fields(x)} - set(META)
        for attr in META:
            assert hasattr(x, attr), (type(x).__name__, attr)
        assert x.label == "SYNTHETIC" and isinstance(x.scope, str) and x.scope
        assert isinstance(x.validity_note, str) and "SYNTHETIC" in x.validity_note
        assert len(x.conventions) > 0
        assert set(x.kinds) == data, (type(x).__name__, sorted(set(x.kinds) ^ data))
        assert set(x.units) <= data, (type(x).__name__, sorted(set(x.units) - data))
        for key, kd in x.kinds.items():
            assert kd.split()[0] in VOCAB, (type(x).__name__, key, kd)
    sp_ = ext.predictions[0]
    assert sp_.kinds["phase_curvature_rad"].split()[0] == "deterministic_value"
    assert sp_.kinds["settled_from_s"].split()[0] == "coordinate"
    assert sf.dwells[0].kinds["settled_from_s"].split()[0] == "coordinate"
    assert sp_.kinds["beat_check"] == "indicator" and "not an independent physics validation" in M.SegmentPrediction.__doc__
