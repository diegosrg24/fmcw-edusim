"""Stage 3, increment 3.3 — one point target moving at constant radial velocity. SYNTHETIC.

Predictions M1-M16 (written and committed before the first run): docs/reviews/3.3_moving_target_validation.md.

Oracles independent of fmcwsim.moving_target, all in EXACT rational arithmetic (fractions.Fraction) on the binary
values of the float inputs:
  * kinematics: the reflection instant s solves c (t - s) = R(s) with R(s) = R_ref + v (s - t_ref); tau = 2 (t - s);
  * phase: the cumulative cycles of every Stage 1 waveform and phase convention, written here from the
    definitions (right-continuous segments); lag = 2 pi [cyc(t) - cyc(t - tau)];
  * frequency: f(t) written here; f_echo = (1 - dtau/dt) f(t - tau).
The oracle is exact at any |t|, so it does not share the cancellation of the absolute-instant formulation.

Tolerance of the phase lag (record, section 4; nothing is fitted to measured errors):
    TOL = 16 eps 2 pi f_max (T_rep + tau)  +  2 pi |f(t) - f_echo(t)| 2 eps |t|   (+ 8 eps 2 pi B |t| for the SFCW
    'coherent' convention across steps);  CW: 4 eps 2 pi f0 tau + the instant term.
3.6 note (review 3.6 R-09): this is the tolerance as first written. Its instant term is not sufficient for moving
targets (review 3.5 Q-01); the corrected bound B' and its tests are at the end of this file (record 3.6 section 2).
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest

from fmcwsim import antenna as an
from fmcwsim import moving_target as mv
from fmcwsim import radar_equation as rq
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import tx_chain as ch
from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
TWO_PI = 2.0 * math.pi
C0 = 299_792_458.0
A_IN, R_LOAD, G_PA_DB, D_DBI, ETA = 0.3, 50.0, 13.0, 20.0, 0.8        # EXAMPLE values (NB-B1 chain)
TXC = tx.TxConfig(gain_db=G_PA_DB, phase_rad=0.7, R_load=R_LOAD)
ANT = an.AntennaConfig(D_DBI, ETA)
R0 = 1.5                                                             # EXAMPLE range [m]

LAB = wf.example_lab_like()                                           # sawtooth 2.1475 GHz + 505 MHz in 20 ms
SAW = wf.make_waveform(LAB)
SAW_IDLE = wf.SawtoothFMCW(2.1475e9, 505e6, 2.0 ** -6, 2.0 ** -8)     # T_c + T_idle exact in binary
TRI = wf.TriangleFMCW(2.1475e9, 505e6, 20e-3)
SFCW = wf.example_sfcw_band_matched()                                 # 2.1475 GHz, 100 steps of 5.05 MHz, 0.2 ms
CW = wf.example_cw_lab_like()                                         # 2.1475 GHz


# --------------------------------------------------------------------------- exact oracles
def _kin(R_ref, v, t_ref, c, t, model="exact", T_rep=None):
    """Exact delay tau [s] (Fraction) of the wave received at t."""
    R_ref, v, t_ref, c, t = F(R_ref), F(v), F(t_ref), F(c), F(t)
    if model == "exact":
        s = (c * t - R_ref + v * t_ref) / (c + v)                  # c (t - s) = R_ref + v (s - t_ref)
        assert c * (t - s) == R_ref + v * (s - t_ref)
        return 2 * (t - s)
    if model == "first_order":
        return 2 * (R_ref + v * (t - t_ref)) / c
    Tr = F(T_rep)
    return 2 * (R_ref + v * (math.floor(t / Tr) * Tr - t_ref)) / c


def _chirp_parts(w):
    cfg = w.cfg
    return F(cfg.f0), F(cfg.B), F(cfg.Tc), F(cfg.T_rep), cfg.waveform


def _cyc(w, t, model):
    """Exact cumulative cycles (phase / 2 pi, phi0 = 0, no amplifier phase) at the instant t (Fraction)."""
    if isinstance(w, wf.CWWaveform):
        return F(w.f0) * t
    if isinstance(w, wf.SteppedFrequencyWaveform):
        T, f0, df, N = F(w.T_step), F(w.f0), F(w.df), w.N
        j = math.floor(t / T)
        u = t - j * T
        n, k = divmod(j, N)
        fk = f0 + k * df
        if model == "coherent":
            return fk * t
        if model == "reset":
            return fk * u
        return n * (N * f0 * T + df * T * N * (N - 1) / 2) + k * f0 * T + df * T * k * (k - 1) / 2 + fk * u
    f0, B, Tc, Tr, kind = _chirp_parts(w)
    S = B / Tc
    n = math.floor(t / Tr)
    x = t - n * Tr
    if x < Tc:
        loc = f0 * x + S * x * x / 2
    else:
        u = x - Tc
        loc = f0 * Tc + S * Tc * Tc / 2 + (f0 * u if kind == "sawtooth" else (f0 + B) * u - S * u * u / 2)
    if model == "reset":
        return loc
    c_rep = f0 * Tc + S * Tc * Tc / 2 + f0 * (Tr - Tc) if kind == "sawtooth" else 2 * f0 * Tc + B * Tc
    return n * c_rep + loc


def _freq(w, t):
    """Exact instantaneous frequency [Hz] at the instant t (Fraction)."""
    if isinstance(w, wf.CWWaveform):
        return F(w.f0)
    if isinstance(w, wf.SteppedFrequencyWaveform):
        return F(w.f0) + (math.floor(t / F(w.T_step)) % w.N) * F(w.df)
    f0, B, Tc, Tr, kind = _chirp_parts(w)
    x = t - math.floor(t / Tr) * Tr
    if x < Tc:
        return f0 + B / Tc * x
    return f0 if kind == "sawtooth" else f0 + B - B / Tc * (x - Tc)


def _dtau(v, c, model):
    v, c = F(v), F(c)
    return {"exact": 2 * v / (c + v), "first_order": 2 * v / c, "stop_and_hop": F(0)}[model]


def _oracle(w, t, R_ref, v, t_ref=0.0, model="vco", delay_model="exact", c=C0):
    """(lag [rad], f_echo [Hz], offset [Hz], tau [s]) as floats from exact rationals, and the tolerance of the lag."""
    T_rep = None if isinstance(w, wf.CWWaveform) else w.T_rep
    tau = _kin(R_ref, v, t_ref, c, t, delay_model, T_rep)
    tF = F(t)
    lag = TWO_PI * float(_cyc(w, tF, model) - _cyc(w, tF - tau, model))
    k = 1 - _dtau(v, c, delay_model)
    f_echo = k * _freq(w, tF - tau)
    off = _freq(w, tF) - f_echo
    if isinstance(w, wf.CWWaveform):
        tol = 4 * EPS * TWO_PI * w.f0 * float(tau)
    else:
        tol = 16 * EPS * TWO_PI * w.f_max * (w.T_rep + float(tau))
    tol += TWO_PI * abs(float(off)) * 2 * EPS * abs(t)
    if isinstance(w, wf.SteppedFrequencyWaveform) and model == "coherent" and _freq(w, tF) != _freq(w, tF - tau):
        tol += 8 * EPS * TWO_PI * w.bandwidth * abs(t)       # review S-06: only across steps (was unconditional)
    return lag, float(f_echo), float(off), float(tau), tol


def _tx(w):
    return tx.Transmitter(w, TXC, A_in=A_IN)


def _chain(w=None):
    return ch.TransmitChain(wf.example_cw_scaled() if w is None else w, TXC, ANT, A_in=A_IN)


def _rel(a, b, rel):
    return math.isclose(a, b, rel_tol=rel, abs_tol=0.0)


# instants: repetition-local offsets x [s] (inside the ramp, inside the first delay after the repetition start,
# near the end) at several absolute offsets t0 (multiples of 20 ms)
X_SAW = (5.0e-9, 0.0031, 0.0077, 0.0123, 0.0189)
T0S = (0.0, 1.0, 100.0, 1.0e5)


# --------------------------------------------------------------------------- M1, M2: kinematics
@pytest.mark.parametrize("v", [0.5, -0.5, 1e-3, -340.0, 7800.0, 0.0])
def test_m1_exact_delay_solves_the_round_trip_equations(v):
    """M1: tau(t) = 2 R(t) / (c + v) is the solution of c (t - s) = R(s), tau = 2 (t - s); the range of reflection
    is c tau / 2 = R(t) c / (c + v)."""
    R_ref = 1.0e6       # first run: 1500 m put the 340 m/s and 7800 m/s targets behind the radar (refused; record 6.1)
    tgt = mv.MovingPointTarget(R_ref, v, t_ref_s=0.25)
    e = mv.MovingEcho(_tx(SAW), tgt)
    for t in (0.0, 0.25, 0.3331, 1.0, 100.0031):
        tau = _kin(R_ref, v, 0.25, C0, t)
        assert _rel(float(e.delay(t)), float(tau), 8 * EPS)
        assert _rel(float(e.range_at_reflection(t)), float(F(C0) * tau / 2), 8 * EPS)
        assert _rel(float(tgt.range_at(t)), R_ref + v * (t - 0.25), 4 * EPS)
    assert _rel(e.time_scale, float((F(C0) - F(v)) / (F(C0) + F(v))), 4 * EPS)
    assert _rel(e.beta, v / C0, 2 * EPS) or v == 0.0


def test_m2_delay_models_and_their_differences():
    """M2: 'first_order' = 2 R(t) / c (Richards 2.88); it exceeds the exact delay by tau_1 v / (c + v) (2.25e-7 rad
    of carrier phase at 1.5 m, 0.5 m/s, 2.1475 GHz); 'stop_and_hop' = 2 R(n T_rep) / c is constant inside a
    repetition."""
    v = 0.5
    tgt = mv.MovingPointTarget(R0, v)
    ex, fo, sh = (mv.MovingEcho(_tx(SAW), tgt, delay_model=m) for m in mv.DELAY_MODELS)
    for t in (0.0031, 1.0123, 37.0077):
        t1 = float(_kin(R0, v, 0.0, C0, t, "first_order"))
        assert _rel(float(fo.delay(t)), t1, 8 * EPS)
        assert _rel(float(fo.delay(t)) - float(ex.delay(t)), t1 * v / (C0 + v), 1e-5)
        n = math.floor(t / 0.02)
        assert _rel(float(sh.delay(t)), 2.0 * (R0 + v * n * 0.02) / C0, 8 * EPS)
    assert abs(TWO_PI * 2.1475e9 * (float(fo.delay(0.0)) - float(ex.delay(0.0))) - 2.2520e-7) < 1e-10
    ts = 0.04 + np.array([1e-4, 0.005, 0.0199])
    assert np.ptp(sh.delay(ts)) == 0.0 and np.ptp(ex.delay(ts)) > 0.0
    assert (fo.time_scale, sh.time_scale) == (1.0 - 2.0 * v / C0, 1.0)
    assert _rel(ex.doppler_factor, 2.0 * v / (C0 + v), 4 * EPS) and sh.doppler_factor == 0.0
    assert _rel(fo.doppler_factor, 2.0 * v / C0, 4 * EPS)


# --------------------------------------------------------------------------- M3: stationary limit
@pytest.mark.parametrize("w,model", [(CW, "vco"), (SAW, "vco"), (SAW, "reset"), (TRI, "vco"),
                                     (SFCW, "continuous"), (SFCW, "coherent"), (SFCW, "reset")])
def test_m3_stationary_limit(w, model):
    """M3: v = 0: the three delay models coincide with tau = 2 R / c; the lag equals the exact oracle and the 3.1
    Echo (within the 3.1 budget at small t); f_echo = f(t - tau); no Doppler."""
    T = _tx(w)
    tgt = mv.MovingPointTarget(R0, 0.0, 0.6 * np.exp(1j * 0.4))
    models = mv.DELAY_MODELS if w is not CW else mv.DELAY_MODELS[:2]
    old = tg.Echo(T, tg.PointTarget(R0, 0.6 * np.exp(1j * 0.4)))
    t = np.array([0.0031, 0.0077, 0.0123, 0.0189, 0.0231])
    for dm in models:
        e = mv.MovingEcho(T, tgt, delay_model=dm)
        assert np.all(e.delay(t) == old.tau)
        lag = e.delay_phase(t, model=model)
        for ti, li in zip(t, lag):
            ref, f_e, off, _, tol = _oracle(w, float(ti), R0, 0.0, model=model, delay_model=dm)
            assert abs(li - ref) <= tol
        budget_31 = 8 * EPS * TWO_PI * w.f_max * 0.05
        # phase_lag = phi_TX - phi_echo = psi - arg(Gamma), the definition of increment 3.1 (first run: the
        # prediction compared psi itself with the 3.1 lag and was wrong by arg(Gamma) = 0.4 rad; record 6.1)
        assert np.max(np.abs(e.phase_lag(t, model=model) - (lag - 0.4))) <= 4 * EPS * 200.0
        assert np.max(np.abs(e.phase_lag(t, model=model) - old.phase_lag(t, model=model))) <= budget_31 + 2 * tol
        assert np.max(np.abs(e.inst_frequency(t) - old.inst_frequency(t))) <= 4 * EPS * w.f_max
        assert np.all(e.doppler_shift(t) == 0.0)
        assert np.max(np.abs(e.frequency_offset(t) - old.frequency_offset(t))) <= 8 * EPS * w.f_max
        assert np.max(np.abs(e.phase(t, model=model) - old.phase(t, model=model))) <= budget_31 + 2 * tol


# --------------------------------------------------------------------------- M4, M5: CW Doppler
@pytest.mark.parametrize("v", [0.5, -0.5])
def test_m4_cw_doppler_sign_and_value(v):
    """M4: CW: psi(t) = 2 pi f0 tau(t); f_echo = kappa f0; f_D = -2 v f0 / (c + v): -7.16329 Hz receding at
    0.5 m/s, +7.16329 Hz approaching (2.1475 GHz); the lag grows for a receding target at the rate -2 pi f_D."""
    f0 = CW.f0
    e = mv.MovingEcho(_tx(CW), mv.MovingPointTarget(R0, v))
    fd = -2.0 * v * f0 / (C0 + v)
    assert abs(abs(fd) - 7.16329) < 1e-5 and (fd < 0.0) == (v > 0.0)
    for t in (0.0, 0.37, 1.0, 2.5):
        ref, f_e, off, tau, tol = _oracle(CW, t, R0, v)
        assert abs(float(e.delay_phase(t)) - ref) <= tol
        assert _rel(float(e.delay_phase(t)), TWO_PI * f0 * 2.0 * (R0 + v * t) / (C0 + v), 8 * EPS)
        assert _rel(float(e.doppler_shift(t)), fd, 8 * EPS)
        assert _rel(float(e.inst_frequency(t)), f0 * (C0 - v) / (C0 + v), 4 * EPS)
        assert _rel(float(e.frequency_offset(t)), -fd, 8 * EPS)
    rate = (float(e.delay_phase(2.0)) - float(e.delay_phase(1.0))) / 1.0
    assert _rel(rate, -TWO_PI * fd, 1e-12)
    assert _rel(mv.doppler_first_order(v, f0), -2.0 * v / (C0 / f0), 4 * EPS)
    assert _rel(mv.doppler_first_order(v, 1.0e3, c=343.0), -2.0 * v * 1.0e3 / 343.0, 4 * EPS)   # after mutant F10
    assert abs(mv.doppler_first_order(v, f0) - fd) < 2e-8                 # first order vs exact: relative v / c


def test_m5_richards_table_2_8():
    """M5: Richards Table 2.8 (PDF p. 151): |Doppler shift| for 1 m/s at 1, 6, 10, 35, 95 GHz is printed as 6.67,
    40.0, 66.7, 233, 633 Hz. Computed 2 v f / c: 6.671, 40.03, 66.71, 233.5, 633.8 (the last printed value is
    the truncation, not the rounding, of 633.8)."""
    printed = {1e9: 6.67, 6e9: 40.0, 10e9: 66.7, 35e9: 233.0, 95e9: 633.0}
    for f, p in printed.items():
        d = mv.doppler_first_order(-1.0, f)                              # approaching: positive shift
        assert d > 0.0 and _rel(d, 2.0 * f / C0, 4 * EPS)
        assert abs(d - p) < (0.05 if p < 100 else 1.0)
        assert mv.doppler_first_order(1.0, f) == -d


# --------------------------------------------------------------------------- M6: millimetre and micrometre
@pytest.mark.parametrize("t0", [0.0, 1.0e5])
def test_m6_millimetre_and_micrometre_displacements(t0):
    """M6: a displacement d changes the CW lag by 4 pi d / (lambda (1 + beta)): 0.0900165 rad per millimetre and
    9.00165e-5 rad per micrometre at 2.1475 GHz; the same at an absolute offset of 1e5 s; and for the sawtooth
    within the stated tolerance."""
    lam = C0 / CW.f0
    for v, d in ((1e-3, 1e-3), (-1e-3, -1e-3), (1e-6, 1e-6)):
        tgt = mv.MovingPointTarget(R0, v, t_ref_s=t0)
        e = mv.MovingEcho(_tx(CW), tgt)
        dlag = float(e.delay_phase(t0 + 1.0)) - float(e.delay_phase(t0))
        expected = 4.0 * math.pi * d / (lam * (1.0 + v / C0))
        assert abs(dlag - expected) <= 1e-12
        assert abs(abs(expected) - (0.0900165 if abs(d) == 1e-3 else 9.00165e-5)) < 1e-6 * abs(expected) + 1e-10
        es = mv.MovingEcho(_tx(SAW), tgt)
        for x in (0.0031, 0.0123):
            a, b = t0 + x, t0 + 1.0 + x
            ra, _, _, _, tola = _oracle(SAW, a, R0, v, t0)
            rb, _, _, _, tolb = _oracle(SAW, b, R0, v, t0)
            got = float(es.delay_phase(b)) - float(es.delay_phase(a))
            assert abs(got - (rb - ra)) <= tola + tolb
            assert tola + tolb < 0.03 * 9.0e-5                           # the bound itself resolves 1 um to 3 %


# --------------------------------------------------------------------------- M7-M9: the lag against the oracle
def _check_lag(w, model, v, delay_model, xs, t0s, t_ref_at_t0=True):
    T = _tx(w)
    worst = 0.0
    for t0 in t0s:
        tgt = mv.MovingPointTarget(R0, v, t_ref_s=t0 if t_ref_at_t0 else 0.0)
        e = mv.MovingEcho(T, tgt, delay_model=delay_model)
        ts = np.array([t0 + x for x in xs])
        lag, fe, off = e.delay_phase(ts, model=model), e.inst_frequency(ts), e.frequency_offset(ts)
        for i, t in enumerate(ts):
            ref, f_e, o, _, tol = _oracle(w, float(t), R0, v, tgt.t_ref_s, model, delay_model)
            assert abs(lag[i] - ref) <= tol, (w, model, v, delay_model, t, lag[i] - ref, tol)
            assert abs(fe[i] - f_e) <= 4 * EPS * w.f_max + 2 * (w.bandwidth / w.T_rep * 2) * EPS * abs(t) + 1e-12
            # review S-06 (TIGHTENED): both frequencies are taken at local instants that share the rounding of x,
            # so inside one ramp or step the offset carries 8 eps f_max only, whatever |t| (record, section 5).
            # Across a frequency jump (|offset| of the order of B or df) the instant term S eps |t| remains.
            same = abs(o) < 1.0e4
            assert abs(off[i] - o) <= 8 * EPS * w.f_max + (0.0 if same else 2 * (w.bandwidth / w.T_rep * 2) * EPS * abs(t)) + 1e-12
            worst = max(worst, abs(lag[i] - ref) / tol)
    return worst


@pytest.mark.parametrize("model", ["vco", "reset"])
@pytest.mark.parametrize("v", [0.5, -0.5])
@pytest.mark.parametrize("delay_model", list(mv.DELAY_MODELS))
def test_m7_sawtooth_lag_against_the_exact_oracle(model, v, delay_model):
    """M7: sawtooth (with and without idle), both phase conventions, both directions, the three delay models,
    absolute offsets up to 1e5 s, including instants inside the first delay after the repetition start (the
    echo still belongs to the previous repetition)."""
    _check_lag(SAW, model, v, delay_model, X_SAW, T0S)
    _check_lag(SAW_IDLE, model, v, delay_model, (5.0e-9, 0.0031, 0.0123, 2.0 ** -6 + 4.0e-9, 0.0157, 0.0189),
               (0.0, 2.0 ** -6 + 2.0 ** -8, 5.0 * 2.0 ** 2))


def test_m7b_sawtooth_closed_forms():
    """M7 closed forms inside the ramp (both instants in the same ramp): psi = 2 pi (f0 tau + S x tau - S tau^2/2);
    offset = S tau + (2 v / (c + v)) f(t_tx): 252.67 Hz at 1.5 m, +-7.81 Hz of Doppler term at x = 7.7 ms
    (f = 2.342 GHz, 0.5 m/s); an approaching target LOWERS the offset of the up-ramp, a receding one raises it
    (range-Doppler coupling). Offsets are differences of two frequencies near 2.5 GHz: absolute rounding
    8 eps f_max = 4.7e-6 Hz."""
    S = LAB.B / LAB.Tc
    x = 0.0077
    out = {}
    for v in (0.5, 0.0, -0.5):
        e = mv.MovingEcho(_tx(SAW), mv.MovingPointTarget(R0, v))
        tau = float(e.delay(x))
        assert abs(float(e.delay_phase(x)) - TWO_PI * (LAB.f0 * tau + S * x * tau - S * tau * tau / 2)) <= 1.2e-6
        f_tx = LAB.f0 + S * (x - tau)
        assert abs(float(e.frequency_offset(x)) - (S * tau + 2.0 * v / (C0 + v) * f_tx)) <= 8 * EPS * SAW.f_max
        assert _rel(float(e.doppler_shift(x)), -2.0 * v / (C0 + v) * f_tx, 1e-12) or v == 0.0
        out[v] = float(e.frequency_offset(x))
    assert out[-0.5] < out[0.0] < out[0.5]
    assert abs(out[0.0] - 252.675) < 0.01 and abs((out[0.5] - out[0.0]) - 8.4603) < 0.01     # 7.81 Doppler + 0.65 range change


@pytest.mark.parametrize("v", [0.5, -0.5])
def test_m8_triangle_lag_and_the_two_ramp_offsets(v):
    """M8: triangle: lag against the oracle on both ramps; offset = +S tau + D on the up-ramp and -S tau + D on the
    down-ramp, D = (2 v / (c + v)) f(t_tx): the half-difference of the two offsets is the delay term and the
    half-sum the Doppler term (exactly, with the tau and f(t_tx) of each instant)."""
    _check_lag(TRI, "vco", v, "exact", (0.0031, 0.0123, 0.0231, 0.0377), T0S)
    _check_lag(TRI, "reset", v, "first_order", (0.0031, 0.0231), (0.0, 100.0))
    e = mv.MovingEcho(_tx(TRI), mv.MovingPointTarget(R0, v))
    S, kf = 505e6 / 20e-3, 2.0 * v / (C0 + v)
    xu, xd = 0.0123, 0.0323
    tu, td = float(e.delay(xu)), float(e.delay(xd))
    fu = 2.1475e9 + S * (xu - tu)
    fd = 2.1475e9 + 505e6 - S * (xd - td - 0.02)
    up, dn = float(e.frequency_offset(xu)), float(e.frequency_offset(xd))
    tol_f = 8 * EPS * TRI.f_max
    assert abs(up - (S * tu + kf * fu)) <= tol_f and abs(dn - (-S * td + kf * fd)) <= tol_f
    assert abs((up - dn) / 2.0 - S * (tu + td) / 2.0) < 0.5            # delay term 252.7 Hz; residue kf (fu - fd) / 2
    assert abs((up + dn) / 2.0 - kf * (fu + fd) / 2.0) < 1.0           # Doppler term; residue S (tu - td) / 2 = -+0.84 Hz
    assert ((up + dn) / 2.0 > 0.0) == (v > 0.0) and (up - dn) / 2.0 > 250.0


@pytest.mark.parametrize("model", ["continuous", "coherent", "reset"])
@pytest.mark.parametrize("v", [0.5, -0.5])
def test_m9_sfcw_lag_three_conventions(model, v):
    """M9: SFCW: inside a dwell (later than the delay) psi = 2 pi f_k tau(t) for the three conventions; inside the
    first delay of a dwell the echo is still at the previous step and the conventions differ; from one sweep to
    the next the lag of the same step advances by 2 pi f_k 2 v T_rep / (c + v) (0.90017 rad at step 0)."""
    T_step = SFCW.T_step
    xs = (5.0e-9, 0.7e-4, 3 * T_step + 5.0e-9, 3 * T_step + 1.1e-4, 99 * T_step + 1.3e-4)
    _check_lag(SFCW, model, v, "exact", xs, T0S)
    _check_lag(SFCW, model, v, "stop_and_hop", xs, (0.0, 1.0))
    e = mv.MovingEcho(_tx(SFCW), mv.MovingPointTarget(R0, v))
    for k in (0, 3, 99):
        t = k * T_step + 1.1e-4
        f_k = SFCW.f0 + k * SFCW.df
        assert abs(float(e.delay_phase(t, model=model)) - TWO_PI * f_k * float(e.delay(t))) <= 1.2e-6
        adv = float(e.delay_phase(t + SFCW.T_rep, model=model)) - float(e.delay_phase(t, model=model))
        assert abs(adv - TWO_PI * f_k * 2.0 * v * SFCW.T_rep / (C0 + v)) <= 2.4e-6
    adv0 = float(e.delay_phase(1.1e-4 + SFCW.T_rep, model=model)) - float(e.delay_phase(1.1e-4, model=model))
    assert abs(abs(adv0) - 0.90017) < 1e-4


# --------------------------------------------------------------------------- M10: stop-and-hop
def test_m10_stop_and_hop_against_exact():
    """M10: 'stop_and_hop' has no Doppler inside a repetition (f_echo = f(t - tau_n), offset = S tau_n) and its lag
    departs from the exact one by 2 pi f 2 v (t - n T_rep) / c: up to 0.90 rad (f0) ... 1.11 rad (f_max) at the
    end of a 20 ms repetition for 0.5 m/s; it is refused for CW."""
    v = 0.5
    tgt = mv.MovingPointTarget(R0, v)
    ex, sh = mv.MovingEcho(_tx(SAW), tgt), mv.MovingEcho(_tx(SAW), tgt, delay_model="stop_and_hop")
    S = LAB.B / LAB.Tc
    for x in (0.0031, 0.0123, 0.0199):
        t = 0.04 + x
        tau_n = 2.0 * (R0 + v * 0.04) / C0
        assert abs(float(sh.frequency_offset(t)) - S * tau_n) <= 8 * EPS * SAW.f_max
        assert float(sh.doppler_shift(t)) == 0.0
        d = float(ex.delay_phase(t)) - float(sh.delay_phase(t))
        f_tx = LAB.f0 + S * (x - tau_n)
        assert abs(d - TWO_PI * f_tx * 2.0 * v * x / C0) < 1e-5
    d_end = float(ex.delay_phase(0.04 + 0.0199999)) - float(sh.delay_phase(0.04 + 0.0199999))
    assert 0.90 < d_end < 1.112
    with pytest.raises(ValueError, match="no repetition"):
        mv.MovingEcho(_tx(CW), tgt, delay_model="stop_and_hop")


# --------------------------------------------------------------------------- M11: large absolute time
def test_m11_large_time_cancellation_is_avoided():
    """M11: the lag of the same local instant, with the target's reference instant moved along, does not depend on
    the absolute offset t0 = m T_rep (differences within the stated tolerance), while the absolute-instant
    formulation phi(t) - phi(t - tau) (written here with the Stage 1 API, as increment 3.1 does) is wrong by more
    than 1e-2 rad at 1e5 s (1 mm is 0.09 rad)."""
    T = _tx(SAW)
    v = -1e-3
    xs = (0.0031, 0.0077, 0.0123, 0.0189)
    base = mv.MovingEcho(T, mv.MovingPointTarget(R0, v)).delay_phase(np.array(xs))
    for t0, min_old in ((1.0, 0.0), (100.0, 1e-5), (1.0e4, 1e-3), (1.0e5, 1e-2), (1.0e6, 1e-1)):
        e = mv.MovingEcho(T, mv.MovingPointTarget(R0, v, t_ref_s=t0))
        worst_new = worst_old = 0.0
        for x, b in zip(xs, base):
            t = t0 + x
            ref, _, _, tau, tol = _oracle(SAW, t, R0, v, t0)
            new = float(e.delay_phase(t))
            old = float(T.phase(t) - T.phase(t - tau))
            assert abs(new - ref) <= tol
            assert abs(new - b) <= tol + 1.2e-6
            worst_new, worst_old = max(worst_new, abs(new - ref)), max(worst_old, abs(old - ref))
        assert worst_new < 1.3e-6 and worst_old >= min_old


# --------------------------------------------------------------------------- M12: echo phase and signal
def test_m12_echo_phase_and_replica():
    """M12: phi_echo(t) = phi_TX(t) - psi(t) + arg(Gamma); the replica is |Gamma| A_out cos(phi_echo); model and
    phi0 are passed to the generator and phi0 cancels in the lag."""
    g = wf.SawtoothFMCW(1.0e3, 4.0e3, 10e-3, 2.25e-3)                    # scaled: the carrier can be sampled
    T = tx.Transmitter(g, TXC, A_in=A_IN)
    gam = 0.5 * np.exp(-1j * 1.1)
    tgt = mv.MovingPointTarget(2.0e5, -3.0e4, gam)                        # scaled: delay 1.3 ms, large Doppler
    e = mv.MovingEcho(T, tgt)
    fs = 80e3
    t = np.arange(0, 2000) / fs + 0.37 / fs
    for model in ("vco", "reset"):
        lag = e.delay_phase(t, model=model)
        assert np.max(np.abs(lag - e.delay_phase(t, model=model, phi0=0.9))) < 1e-9
        ph = e.phase(t, model=model, phi0=0.9)
        assert np.max(np.abs(ph - (T.phase(t, model=model, phi0=0.9) - lag - 1.1))) < 1e-9
        assert np.max(np.abs(e.phase_lag(t, model=model) - (lag + 1.1))) < 1e-9          # psi - arg(Gamma)
        s = e.signal(t, fs=fs, model=model, phi0=0.9)
        assert np.max(np.abs(s - 0.5 * T.A_out * np.cos(ph))) <= 4 * EPS * T.A_out
        for i in (3, 700, 1999):
            ref, f_e, off, _, tol = _oracle(g, float(t[i]), 2.0e5, -3.0e4, model=model)
            assert abs(lag[i] - ref) <= tol
            assert _rel(float(e.inst_frequency(t[i])), f_e, 1e-12)
    assert e.time_scale > 1.0 and np.all(e.doppler_shift(t) > 0.0)       # approaching: compressed, shifted up
    with pytest.raises(ValueError):
        e.signal(np.arange(0, 100) / 8e3, fs=8e3)                         # 8 kHz <= 2 f_max = 10 kHz
    assert np.all(mv.MovingEcho(T, mv.MovingPointTarget(2.0e5, -3.0e4, 0.0)).signal(t, fs=fs) == 0.0)


# --------------------------------------------------------------------------- M13: power with motion
def test_m13_power_quantities_follow_the_range_of_reflection():
    """M13: Q_t(t) = EIRP / (4 pi R_refl^2), Q_b(t) = sigma Q_t / (4 pi R_refl^2), a_b = sqrt(2 Q_b), with
    R_refl = c tau(t) / 2, written here from the raw inputs; equal to the 3.2 RadarEquation of a stationary target
    at R_refl; v = 0 reproduces 3.2; one millimetre at 1.5 m changes Q_b by -4 d / R = -0.267 % (-0.0116 dB)."""
    eirp = ETA * 10.0 ** (D_DBI / 10.0) * 10.0 ** (G_PA_DB / 10.0) * A_IN * A_IN / (2.0 * R_LOAD)
    c = _chain(SAW)
    gam, s_ref = 0.6 * np.exp(1j * 0.4), 2.5
    sigma = 0.36 * s_ref
    for v in (0.5, -0.5, 0.0):
        m = mv.MovingRadarEquation(c, mv.MovingPointTarget(R0, v, gam), s_ref)
        t = np.array([0.0, 0.0123, 0.5031, 1.0077])
        qt, qb, ab = m.power_density_at_target(t), m.power_density_at_radar(t), m.wave_amplitude_at_radar(t)
        for i, ti in enumerate(t):
            Rr = float(F(C0) * _kin(R0, v, 0.0, C0, float(ti)) / 2)
            assert _rel(qt[i], eirp / (4 * math.pi * Rr ** 2), 64 * EPS)
            assert _rel(qb[i], eirp * sigma / ((4 * math.pi) ** 2 * Rr ** 4), 64 * EPS)
            assert _rel(ab[i], math.sqrt(2.0 * qb[i]), 4 * EPS)
            snap = m.snapshot(float(ti))
            assert _rel(snap.power_density_at_radar, qb[i], 32 * EPS)
            assert _rel(snap.power_density_at_target, qt[i], 32 * EPS)
        if v == 0.0:
            st = rq.RadarEquation(c, tg.PointTarget(R0, gam), s_ref)
            assert np.max(np.abs(qb / st.power_density_at_radar - 1.0)) <= 16 * EPS
            assert np.max(np.abs(qt / st.power_density_at_target - 1.0)) <= 16 * EPS
            assert np.max(np.abs(m.echo_wave(t, strict=False)
                                 - st.wave_amplitude_at_radar * np.cos(m.echo.phase(t)))) <= 16 * EPS * st.wave_amplitude_at_radar
        assert _rel(m.rcs, sigma, 4 * EPS) and _rel(m.eirp, eirp, 64 * EPS)
        w = m.echo_wave(t, strict=False, model="reset")
        assert np.max(np.abs(w - ab * np.cos(m.echo.phase(t, model="reset")))) <= 4 * EPS * np.max(ab)
        A_e = 0.01
        assert np.max(np.abs(m.received_power(t, A_e) / (qb * A_e) - 1.0)) <= 4 * EPS
    mm = mv.MovingRadarEquation(c, mv.MovingPointTarget(R0, 1e-3), 1.0)
    q = mm.power_density_at_radar(np.array([0.0, 1.0]))
    assert abs((q[1] / q[0] - 1.0) - (-4e-3 / R0)) < 2e-5
    assert abs(10 * math.log10(q[1] / q[0]) + 0.0116) < 1e-4
    # 1 / R^4 between two STATIONARY targets (first run: q[0] of the moving target was used; its range of
    # reflection at t = 0 is R c / (c + v), not R, so the ratio differed from 16 by 4 beta = 1.3e-11; record 6.1)
    near = mv.MovingRadarEquation(c, mv.MovingPointTarget(R0, 0.0), 1.0).power_density_at_radar(0.0)
    far = mv.MovingRadarEquation(c, mv.MovingPointTarget(3.0, 0.0), 1.0).power_density_at_radar(0.0)
    assert _rel(float(near) / float(far), 16.0, 64 * EPS)
    assert abs((float(q[0]) / float(near) - 1.0) - 4.0 * 1e-3 / C0) < 1e-13   # reflected at R c/(c+v): closer by beta
    with pytest.raises(ValueError, match="radiated power"):
        mv.MovingRadarEquation(c, mv.MovingPointTarget(0.05, 0.0), 1.0).received_power(0.0, 1.0)
    # added after the first mutation run (survivors W14, W15, D16, D17): the delay model and c reach the power
    # quantities; results that are not normal finite numbers are refused; -0.0 normalised
    tgt = mv.MovingPointTarget(R0, 0.5)
    sh = mv.MovingRadarEquation(c, tgt, 1.0, delay_model="stop_and_hop")
    ts = 0.04 + np.array([1e-4, 0.0199])
    assert sh.echo.delay_model == "stop_and_hop" and np.ptp(sh.power_density_at_radar(ts)) == 0.0
    assert np.ptp(mv.MovingRadarEquation(c, tgt, 1.0).power_density_at_radar(ts)) > 0.0
    snd = mv.MovingRadarEquation(c, mv.MovingPointTarget(R0, 34.3), 1.0, c=343.0)
    assert snd.echo.c == 343.0 and _rel(float(snd.echo.range_at_reflection(0.0)), R0 / 1.1, 4 * EPS)
    assert _rel(float(snd.power_density_at_radar(0.0)), eirp / ((4 * math.pi) ** 2 * (R0 / 1.1) ** 4), 64 * EPS)
    with pytest.raises(ValueError, match="not representable"):
        mv.MovingRadarEquation(c, mv.MovingPointTarget(1e-170, 0.0), 1.0).power_density_at_target(0.0)   # overflow
    with pytest.raises(ValueError, match="not representable"):
        mv.MovingRadarEquation(c, mv.MovingPointTarget(1e3, 0.0), 1e-300).power_density_at_radar(0.0)   # subnormal
    assert float(mv.MovingRadarEquation(c, mv.MovingPointTarget(1e3, 0.0), 0.0).power_density_at_radar(0.0)) == 0.0
    assert math.copysign(1.0, mv.MovingRadarEquation(c, tgt, -0.0).rcs_ref) == 1.0


# --------------------------------------------------------------------------- M14: domain and validation
def test_m14_domain_and_validation():
    T = _tx(SAW)
    ok = mv.MovingPointTarget(R0, -0.5)
    e = mv.MovingEcho(T, ok)
    for bad in (C0, -C0, 2 * C0):
        with pytest.raises(ValueError, match="< c"):
            mv.MovingEcho(T, mv.MovingPointTarget(R0, bad))
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            mv.MovingPointTarget(R0, bad)
        with pytest.raises(ValueError):
            mv.MovingPointTarget(R0, 0.1, t_ref_s=bad)
    for bad in (True, "1", None, 1j, [0.1]):
        with pytest.raises(TypeError):
            mv.MovingPointTarget(R0, bad)
    with pytest.raises(ValueError):
        mv.MovingPointTarget(-1.0, 0.1)
    with pytest.raises(ValueError):
        mv.MovingPointTarget(R0, 0.1, 1.5)                                # |Gamma| > 1
    with pytest.raises(ValueError, match="delay_model"):
        mv.MovingEcho(T, ok, delay_model="exactly")
    with pytest.raises(TypeError):
        mv.MovingEcho(T, tg.PointTarget(R0))
    with pytest.raises(TypeError):
        mv.MovingEcho(SAW, ok)
    with pytest.raises(TypeError):
        mv.MovingRadarEquation(T, ok, 1.0)                                # a bare Transmitter has no antenna
    # the approaching target reaches the radar at t = 3 s: refused beyond, allowed at the instant itself for the delay
    with pytest.raises(ValueError, match="reached the radar"):
        e.delay(3.0001)
    with pytest.raises(ValueError, match="reached the radar"):
        e.delay_phase(np.array([1.0, 3.5]))
    assert float(e.delay(2.9999)) > 0.0
    hit = mv.MovingEcho(T, mv.MovingPointTarget(1.0, -1.0))
    assert float(hit.delay(1.0)) == 0.0 and float(hit.delay_phase(1.0)) == 0.0
    with pytest.raises(ValueError, match="singular"):
        mv.MovingRadarEquation(_chain(SAW), mv.MovingPointTarget(1.0, -1.0), 1.0).power_density_at_radar(1.0)
    # non-finite instants are missing instants
    out = e.delay_phase(np.array([0.0031, math.nan, math.inf]))
    assert np.isfinite(out[0]) and np.isnan(out[1]) and np.isnan(out[2])
    assert np.isnan(e.delay(math.nan)) and np.isnan(e.inst_frequency(math.nan)) and np.isnan(e.phase(math.nan))
    q = mv.MovingRadarEquation(_chain(SAW), ok, 1.0).power_density_at_radar(np.array([0.5, math.nan]))
    assert np.isfinite(q[0]) and np.isnan(q[1])
    with pytest.raises(TypeError):
        e.delay(np.array([1.0 + 0j]))
    with pytest.raises(ValueError):
        e.delay_phase(SAW.t_lim * 2)                                       # Stage 1 time limit
    # read-only attributes, normalised zeros, chain accepted as a source
    for name in ("transmitter", "target", "c", "delay_model"):
        with pytest.raises(AttributeError):
            setattr(e, name, None)
    z = mv.MovingPointTarget(R0, -0.0, t_ref_s=-0.0)
    assert math.copysign(1.0, z.velocity_mps) == 1.0 and math.copysign(1.0, z.t_ref_s) == 1.0
    assert mv.MovingEcho(_chain(SAW), ok).transmitter.waveform is SAW
    assert mv.MovingEcho(T, ok, c=343.0).c == 343.0
    with pytest.raises(ValueError):
        mv.MovingEcho(T, mv.MovingPointTarget(R0, 400.0), c=343.0)
    with pytest.raises(ValueError):
        mv.doppler_first_order(1.0, 0.0)
    with pytest.raises(ValueError):
        mv.MovingRadarEquation(_chain(SAW), ok, -1.0)

    class Other(wf.Waveform):                                             # a waveform outside Stage 1
        T_rep = bandwidth = f_min = 1.0

        def inst_frequency(self, t):
            return t

        def phase(self, t, model="vco", phi0=0.0):
            return t

        def segment(self, t):
            return t

    with pytest.raises(TypeError, match="Stage 1 waveforms"):
        mv.MovingEcho(tx.Transmitter(Other(), TXC), ok)


# --------------------------------------------------------------------------- M15: sound-speed scale check
def test_m15_scaled_case_where_first_order_fails():
    """M15: with v / c = 0.1 (scaled: c = 343 m/s, v = -34.3 m/s) the exact Doppler factor is
    kappa = (c - v) / (c + v) = 11 / 9 while the first-order model gives 1.2; the exact delay and lag follow the
    oracle; the first-order lag is wrong by 2 pi f tau_1 beta / (1 + beta)."""
    g = wf.CWWaveform(1.0e3)
    T = tx.Transmitter(g, TXC)
    tgt = mv.MovingPointTarget(100.0, -34.3)
    ex, fo = mv.MovingEcho(T, tgt, c=343.0), mv.MovingEcho(T, tgt, c=343.0, delay_model="first_order")
    assert _rel(ex.time_scale, 11.0 / 9.0, 4 * EPS) and _rel(fo.time_scale, 1.2, 4 * EPS)
    assert _rel(float(ex.inst_frequency(0.5)), 1.0e3 * 11.0 / 9.0, 4 * EPS)
    for t in (0.0, 0.5, 1.7):
        ref, _, _, tau, tol = _oracle(g, t, 100.0, -34.3, c=343.0)
        assert abs(float(ex.delay_phase(t)) - ref) <= tol
        t1 = 2.0 * (100.0 - 34.3 * t) / 343.0
        assert _rel(float(fo.delay_phase(t)) - float(ex.delay_phase(t)), TWO_PI * 1.0e3 * t1 * (-0.1) / 0.9, 1e-9)


# --------------------------------------------------------------------------- M16: integration
@pytest.mark.parametrize("w,model", [(CW, "vco"), (SAW, "vco"), (TRI, "vco"), (SFCW, "continuous")])
def test_m16_integration_generator_tx_chain_moving_target(w, model):
    """M16: Generator -> TX chain -> moving target for the four waveforms: to first order in v the lag changes
    antisymmetrically with the direction; the power follows the range; Stage 2 budget untouched."""
    c = _chain(w)
    budget = c.budget()
    t = np.array([0.0031, 0.2123, 0.9077])
    lags, qs = {}, {}
    for v in (0.5, 0.0, -0.5):
        m = mv.MovingRadarEquation(c, mv.MovingPointTarget(R0, v, t_ref_s=0.0), 1.0)
        lags[v], qs[v] = m.echo.delay_phase(t, model=model), m.power_density_at_radar(t)
        assert np.all(np.isfinite(m.echo_wave(t, strict=False, model=model)))
    up, dn = lags[0.5] - lags[0.0], lags[-0.5] - lags[0.0]
    assert np.all(up[1:] > 0.0) and np.all(dn[1:] < 0.0)
    assert np.max(np.abs(up + dn)) <= 1e-6 * np.max(np.abs(up)) + 3e-6
    assert np.all(qs[0.5][1:] < qs[0.0][1:]) and np.all(qs[-0.5][1:] > qs[0.0][1:])
    assert c.budget() == budget


# --------------------------------------------------------------------------- after the independent review (3.3)
def _first_float_after(target):
    t = float(target)
    while F(t) <= target:
        t = float(np.nextafter(t, np.inf))
    while F(float(np.nextafter(t, -np.inf))) > target:
        t = float(np.nextafter(t, -np.inf))
    return t


def test_review_s01_just_after_the_echo_crosses_a_boundary():
    """Review S-01 (MAJOR, confirmed): the local instant x carries the rounding of n T_rep (up to eps |t| / 2), so
    for the first float64 instants after b + tau the code can still place the delayed instant before the boundary
    b. The bound as first stated (instant term with |f - f_echo| AT the instant) is exceeded there. Asserted:
    (1) the violation exists (the finding is kept visible); (2) with the 'vco' convention the error stays below
    2 pi B 2 eps |t| plus the arithmetic term (the lag is continuous across the crossing); (3) with 'reset' the
    result is either the exact lag or the lag of the other side (one whole ramp of phase away); (4) instants at
    least eps |t| (two float spacings here) after the crossing satisfy the stated bound."""
    t0, reps = 1.0e4, 600
    Tr, tau = F(SAW.T_rep), _kin(R0, 0.0, 0.0, C0, 0.0)
    n0 = math.floor(F(t0) / Tr)
    ramp = TWO_PI * (SAW.cfg.f0 * SAW.cfg.Tc + 0.5 * SAW.cfg.B * SAW.cfg.Tc)        # phase of one whole ramp [rad]
    for model in ("vco", "reset"):
        e = mv.MovingEcho(_tx(SAW), mv.MovingPointTarget(R0, 0.0))
        viol = other = 0
        for m in range(reps):
            cross = (n0 + m) * Tr + tau
            t = _first_float_after(cross)
            if float(F(t) - cross) <= 16 * EPS * SAW.T_rep:
                continue                                                    # Stage 1 tolerance zone (declared)
            ref, _, _, _, tol = _oracle(SAW, t, R0, 0.0, 0.0, model)
            err = abs(float(e.delay_phase(t, model=model)) - ref)
            if err > tol:
                viol += 1
                if model == "vco":
                    assert err <= tol + TWO_PI * SAW.bandwidth * 2 * EPS * t
                else:
                    other += 1
                    assert abs(err - ramp) < 1.0                           # the lag of the other side
            t2 = float(np.nextafter(np.nextafter(t, np.inf), np.inf))       # > eps |t| after the crossing
            assert float(F(t2) - cross) > EPS * t
            ref2, _, _, _, tol2 = _oracle(SAW, t2, R0, 0.0, 0.0, model)
            assert abs(float(e.delay_phase(t2, model=model)) - ref2) <= tol2
        assert viol > 0                                                     # reviewer: 96 of 600 at 1e4 s
        assert model == "vco" or other == viol


def test_review_s02_absolute_phases_lose_the_lag_at_large_times():
    """Review S-02 (MAJOR, confirmed): `phase` returns phi_TX(t) - psi + arg(Gamma) rounded to the spacing of
    phi_TX(t). The lag formed from two RETURNED phases is therefore as inaccurate at large |t| as in increment
    3.1, while `phase_lag` is not. Asserted at 1e5 s: the route through `phase` is wrong by far more than the
    bound of the lag (documented loss) but by no more than two spacings of phi_TX; `phase_lag` is inside its bound."""
    gam = 0.6 * np.exp(1j * 0.4)
    T = _tx(SAW)
    t0 = 1.0e5
    e = mv.MovingEcho(T, mv.MovingPointTarget(R0, 1e-3, gam, t_ref_s=t0))
    worst_route = 0.0
    for x in (0.0031, 0.0077, 0.0123, 0.0189):
        t = t0 + x
        ref, _, _, _, tol = _oracle(SAW, t, R0, 1e-3, t0)
        ref -= 0.4                                                          # psi - arg(Gamma)
        assert abs(float(e.phase_lag(t)) - ref) <= tol + 4 * EPS
        route = float(T.phase(t)) - float(e.phase(t))
        assert abs(route - ref) <= 2.0 * np.spacing(abs(float(T.phase(t))))
        worst_route = max(worst_route, abs(route - ref))
    assert worst_route > 1.0e3 * tol                                        # reviewer: 0.15 rad against 1.2e-6 rad


def test_review_s07_behaviour_found_untested_by_the_reviewer_mutants():
    """Review S-07 (surviving reviewer mutants N21, N24, N30, N33, N34): the received power is compared with the
    RADIATED power (not the EIRP); `snapshot` carries the propagation speed; `range_at` gives NaN for a
    non-finite instant; the sampling guard of `echo_wave` is strict by default; a negative aperture is refused."""
    c = _chain(SAW)
    m = mv.MovingRadarEquation(c, mv.MovingPointTarget(R0, 0.0), 1.0)
    qb, P_rad = float(m.power_density_at_radar(0.0)), c.budget().P_rad
    assert P_rad < 0.5 * m.eirp
    with pytest.raises(ValueError, match="radiated power"):
        m.received_power(0.0, 1.5 * P_rad / qb)                             # above P_rad, far below the EIRP
    assert _rel(float(m.received_power(0.0, 0.9 * P_rad / qb)), 0.9 * P_rad, 8 * EPS)
    with pytest.raises(ValueError):
        m.received_power(0.0, -1.0)
    snd = mv.MovingRadarEquation(c, mv.MovingPointTarget(R0, 34.3), 1.0, c=343.0)
    assert snd.snapshot(0.0).echo.c == 343.0
    r = mv.MovingPointTarget(R0, 0.5).range_at(np.array([np.inf, -np.inf, np.nan, 2.0]))
    assert np.all(np.isnan(r[:3])) and r[3] == R0 + 1.0
    t = np.arange(8) / 1.0e3
    with pytest.raises(ValueError):
        m.echo_wave(t, fs=1.0e3)                                            # 1 kS/s for a 2.65 GHz signal, strict


# ------------------------------------------- increment 3.6, Part A: corrected instant term (record 3.6 sections 2, 5)
def _bounds_36(w, t, R_ref, v, t_ref, model, dm):
    """(lag oracle, old documented 3.3 tolerance + dR term, corrected B' = old + 2 pi |f(x) - f(x - tau)| 2 eps |t|),
    from exact rationals (record 3.6 section 2)."""
    lag, _, _, tau, tol = _oracle(w, t, R_ref, v, t_ref, model=model, delay_model=dm)
    f_hi = w.f0 if isinstance(w, wf.CWWaveform) else w.f_max
    dR = 2 * EPS * max(R_ref, abs(v * (t - t_ref)))
    old = tol + TWO_PI * f_hi * (2 / C0) * dR
    tF = F(t)
    bx = 0.0 if isinstance(w, wf.CWWaveform) else TWO_PI * abs(float(_freq(w, tF) - _freq(w, tF - F(tau)))) * 2 * EPS * abs(t)
    return lag, old, old + bx


def _in_domain_36(w, t, tau):
    """Clear of the 3.3 domain exclusion with margin: local time and delayed local time farther than
    64 eps max(|t|, T_rep) from every segment / step boundary (exact rationals)."""
    if isinstance(w, wf.CWWaveform):
        return True
    tF, tauF = F(t), F(tau)
    if isinstance(w, wf.SteppedFrequencyWaveform):
        P, bs = F(w.T_step), [F(0)]
    else:
        P, bs = F(w.cfg.T_rep), [F(0), F(w.cfg.Tc)]
    lim = 64 * EPS * max(abs(t), float(w.T_rep))

    def dist(y):
        return min(abs(float(((y - b + P / 2) % P) - P / 2)) for b in bs)
    return dist(tF) > lim and dist(tF - tauF) > lim


def _wrapdiff(a, b):
    return abs((a - b + math.pi) % TWO_PI - math.pi)


def _check_36(w, model, dm, R_ref, v, t_ref, ts):
    e = mv.MovingEcho(_tx(w), mv.MovingPointTarget(R_ref, v, t_ref_s=t_ref), delay_model=dm)
    n = viol_old = 0
    worst = 0.0
    for t in ts:
        t = float(t)
        tau = float(e.delay(t))
        if not _in_domain_36(w, t, tau):
            continue
        lag, old, new = _bounds_36(w, t, R_ref, v, t_ref, model, dm)
        err = _wrapdiff(float(e.delay_phase(t, model=model)) if not isinstance(w, wf.CWWaveform)
                        else float(e.delay_phase(t)), lag)
        assert err <= new, (type(w).__name__, model, dm, v, t, err, new)
        n += 1
        viol_old += err > old
        worst = max(worst, err / new)
    return n, viol_old, worst


def test_a1_q01_counterexample_reproduced_and_corrected():
    """3.6 A1: delay and Doppler parts cancel (|v| = 15.8 m/s ~ S R / f at 1.5 m): the documented 3.3 instant term
    |f - f_echo| vanishes; the old bound is violated, the corrected B' holds (exact rational oracle)."""
    rng = np.random.default_rng(361)
    tot_n = tot_old = 0
    worst = 0.0
    for w, model, v, dx, lo, hi, dm in ((SAW, "vco", -15.8, 0.0, 1e-4, 0.0199, "exact"),
                                         (SAW, "reset", -15.8, 0.0, 1e-4, 0.0199, "exact"),
                                         (SAW, "vco", -15.8, 0.0, 1e-4, 0.0199, "first_order"),
                                         (TRI, "vco", 15.8, 0.03, 0.0201, 0.0399, "exact")):
        for t0 in (1e8, 1e10):
            t0 = math.floor(t0 / w.T_rep) * w.T_rep
            n, vo, wr = _check_36(w, model, dm, 1.5, v, t0 + dx, t0 + rng.uniform(lo, hi, 60))
            assert n >= 50
            tot_n, tot_old, worst = tot_n + n, tot_old + vo, max(worst, wr)
    assert tot_old >= 1 and worst <= 0.1, (tot_old, worst)


@pytest.mark.parametrize("w,model", [(SAW, "vco"), (SAW, "reset"), (TRI, "vco"), (TRI, "reset"),
                                     (SFCW, "continuous"), (SFCW, "reset"), (SFCW, "coherent"), (CW, "vco")])
def test_a2_corrected_bound_both_directions_boundaries(w, model):
    """3.6 A2: no-cancellation and cancellation speeds, both directions, random instants plus boundary-region
    instants (b + tau/4, tau/2, 3 tau/4 after every segment / step start), t0 in {0, 1e4, 1e8} s (CW also 1e10 s):
    B' holds at every in-domain instant."""
    rng = np.random.default_rng(362)
    t0s = (0.0, 1e4, 1e8, 1e10) if w is CW else (0.0, 1e4, 1e8)
    for v in (0.5, -0.5, 15.8, -15.8):
        for t0 in t0s:
            if w is not CW:
                t0 = math.floor(t0 / w.T_rep) * w.T_rep
            span = 0.05 if w is CW else float(w.T_rep)          # R(t) > 0 for 15.8 m/s approaching
            ts = list(t0 + rng.uniform(1e-4, span - 1e-4, 40))
            if w is not CW:
                tau = 2 * 1.5 / C0
                P = w.T_step if isinstance(w, wf.SteppedFrequencyWaveform) else w.T_rep
                bs = [0.0] if isinstance(w, wf.SteppedFrequencyWaveform) else [0.0, w.cfg.Tc]
                # first run (record 3.6 section 6.1): range(3) was a bad input for the triangle (T_rep = 40 ms):
                # at 15.8 m/s approaching the target reached the radar inside the window
                for k in range(2):
                    for b in bs:
                        for q in (0.25, 0.5, 0.75):
                            ts.append(float(F(t0) + k * F(P) + F(b) + F(q * tau)))
            n, _, _ = _check_36(w, model, "exact", 1.5, v, t0, ts)
            assert n >= 30


def test_a3_stationary_offset_is_the_delay_part():
    """3.6 A3: for v = 0 the Doppler factor is exactly 0, so frequency_offset = f(x) - f(x - tau) bitwise: the old and
    the corrected instant terms coincide and the 3.4 bound is unchanged."""
    for w in (SAW, TRI, SFCW, CW):
        e = mv.MovingEcho(_tx(w), mv.MovingPointTarget(1.5, 0.0))
        t = np.array([1e-4, 0.0031, 0.0123, 0.0201, 1.0e4 + 0.0077])
        f_now, f_then = e._f_pair(t)
        assert e.doppler_factor == 0.0
        assert np.array_equal(e.frequency_offset(t), f_now - f_then)


# --------------------------------------- increment 3.6c (review 3.6 R-01): slopes and the local-time term, exact
def _slope(w, y):
    """Exact df/dt [Hz/s] at the instant y (Fraction), from the waveform definition (segments right-continuous)."""
    if not isinstance(w, wf.LinearFMWaveform):
        return F(0)
    f0, B, Tc, Tr, kind = _chirp_parts(w)
    x = y - math.floor(y / Tr) * Tr
    if x < Tc:
        return B / Tc
    return F(0) if kind == "sawtooth" else -B / Tc


def _ds(w, t, tau):
    """|slope(t) - slope(t - tau)| [Hz/s] (t float, tau float or Fraction), exact."""
    tF = F(t)
    return abs(float(_slope(w, tF) - _slope(w, tF - F(tau))))


def _D(w, t):
    return EPS * max(abs(t), float(w.T_rep))


def _delta_b(w, t, tau):
    """Corrected local-time term [rad] (record 3.6c section 1): 2 pi ds (D 2 eps |t| + D^2 / 2)."""
    if not isinstance(w, wf.LinearFMWaveform):
        return 0.0
    D = _D(w, t)
    return TWO_PI * _ds(w, t, tau) * (D * 2 * EPS * abs(t) + 0.5 * D * D)
