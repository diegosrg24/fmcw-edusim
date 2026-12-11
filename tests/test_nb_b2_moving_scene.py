"""Increment 3.5: several moving point targets, coherent superposition at the aperture plane (SYNTHETIC).
Predictions J1-J19 of docs/reviews/3.5_multi_moving_target_validation.md, section 5 (committed before the first run).
Oracles: kinematics, amplitudes and lags in exact rational arithmetic of the float inputs (written here); the phase
laws are the reviewed Fraction functions of the 3.3 tests (_cyc, _freq); closed forms where stated."""
import cmath
import itertools
import math
from fractions import Fraction as F

import numpy as np
import pytest

import test_nb_b2_moving_target as M3            # exact phase laws and EXAMPLE objects of increment 3.3 (reviewed)
from fmcwsim import moving_scene as ms
from fmcwsim import moving_target as mv
from fmcwsim import multi_target as mt
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import tx_chain as ch
from fmcwsim import waveform as wf

EPS, TWO_PI, C0 = M3.EPS, M3.TWO_PI, M3.C0
SAW, TRI, SFCW, CW = M3.SAW, M3.TRI, M3.SFCW, M3.CW
SAW_NI = wf.SawtoothFMCW(2.1475e9, 505e6, 20.0000001e-3)                     # 'reset' jump: 0.24 cycles (3.4 T-02)
SFCW_NI = wf.SteppedFrequencyWaveform(2.1475e9, 5.05e6, 100, 0.2003e-3)
MP, P = mv.MovingPointTarget, tg.PointTarget
WAVES = [(CW, "vco"), (SAW, "vco"), (SAW, "reset"), (TRI, "vco"), (SFCW, "continuous"), (SFCW, "reset"),
         (SFCW, "coherent")]
X_IN = {"CW": (0.0031, 0.0123), "SAW": (0.0031, 0.0123), "TRI": (0.0123, 0.0231), "SFCW": (6.1e-4 + 1.1e-4, 99 * 2e-4 + 1.3e-4)}


def _key(w):
    return {id(CW): "CW", id(SAW): "SAW", id(TRI): "TRI", id(SFCW): "SFCW"}[id(w)]


def _three(t_ref=0.0):
    return [(MP(1.5, 0.5, 1.0, t_ref), 1.0), (MP(1.62, -0.3, 0.7 * cmath.exp(1j), t_ref), 2.0),
            (MP(2.31, 0.0, 0.4 * cmath.exp(-2j), t_ref), 0.5)]


# ---------------------------------------------------------------- oracles (exact rationals)
def _tau(p, t, c=C0, dm="exact", T_rep=None):
    """Exact delay [s] (Fraction) of the delay model for the reception instant t (float)."""
    if isinstance(p, tg.PointTarget):
        p = MP(p.range_m, 0.0, p.reflection)
    R_ref, v, tr, tF, cF = F(p.range_ref_m), F(p.velocity_mps), F(p.t_ref_s), F(t), F(c)
    te = tF if dm != "stop_and_hop" else math.floor(tF / F(T_rep)) * F(T_rep)
    R = R_ref + v * (te - tr)
    return 2 * R / (cF + v) if dm == "exact" else 2 * R / cF


def _a(chain, p, s, t, c=C0, dm="exact"):
    """sqrt(2 Q_b) at R_refl = c tau / 2 (EIRP of Stage 2 taken as an exact input)."""
    if isinstance(p, tg.PointTarget):
        p = MP(p.range_m, 0.0, p.reflection)
    T_rep = None if isinstance(chain.waveform, wf.CWWaveform) else chain.waveform.T_rep
    Rr = F(c) * _tau(p, t, c, dm, T_rep) / 2
    q = 2 * F(chain.budget().eirp) * F(abs(p.reflection)) ** 2 * F(s) / (F((4 * math.pi) ** 2) * Rr ** 4)
    return math.sqrt(float(q))


def _L(w, p, t, model, c=C0, dm="exact", reduce=True):
    """Exact lag psi - arg(Gamma) [rad]; cycles reduced modulo 1 if reduce (valid where only exp(-jL) is used)."""
    if isinstance(p, tg.PointTarget):
        p = MP(p.range_m, 0.0, p.reflection)
    T_rep = None if isinstance(w, wf.CWWaveform) else w.T_rep
    tF = F(t)
    cyc = M3._cyc(w, tF, model) - M3._cyc(w, tF - _tau(p, t, c, dm, T_rep), model)
    if reduce:
        cyc = cyc - math.floor(cyc)
    return TWO_PI * float(cyc) - cmath.phase(complex(p.reflection))


def _z(chain, targets, t, model, c=C0, dm="exact"):
    return sum(_a(chain, p, s, t, c, dm) * cmath.exp(-1j * _L(chain.waveform, p, t, model, c, dm)) for p, s in targets)


def _crossing(p, n, T, b, c=C0):
    """Exact reception instant t* (Fraction) at which x - tau(t) = b for repetition n ('exact' delay)."""
    R_ref, v, tr, cF = F(p.range_ref_m), F(p.velocity_mps), F(p.t_ref_s), F(c)
    return (n * T + b + 2 * (R_ref - v * tr) / (cF + v)) * (cF + v) / (cF - v)


def _chain_tx(w, theta):
    return ch.TransmitChain(w, tx.TxConfig(gain_db=M3.TXC.gain_db, phase_rad=theta, R_load=M3.TXC.R_load), M3.ANT,
                            A_in=M3.A_IN)


def _scene(w, targets, **kw):
    return ms.MovingScene(M3._chain(w), targets, **kw)


# --------------------------------------------------------------------------- J1
@pytest.mark.parametrize("w", [CW, SAW, TRI, SFCW])
def test_j1_empty_scene(w):
    s = _scene(w, [])
    t = np.array([0.0, 0.0031, 0.02, 1.0e5 + 0.0123])
    z = s.phasor(t)
    assert z.dtype == complex and z.shape == t.shape and np.all(z == 0)
    assert np.all(s.coherent_power_density(t) == 0) and np.all(s.interference_term(t) == 0)
    assert np.all(s.incoherent_power_density(t) == 0) and np.all(s.max_coherent_power_density(t) == 0)
    assert not np.any(s.uncertain(t)) and np.all(s.error_bound(t) == 0) and s.n_targets == 0
    assert s.phase_lags(t).shape == (0, 4) and np.isnan(s.phasor(np.nan))


# --------------------------------------------------------------------------- J2
@pytest.mark.parametrize("dm", ["exact", "first_order", "stop_and_hop"])
@pytest.mark.parametrize("w,model", WAVES)
def test_j2_one_moving_target_equals_increment_3_3(w, model, dm):
    if dm == "stop_and_hop" and w is CW:
        return
    c = M3._chain(w)
    p = MP(1.5, -0.4, 0.6 * cmath.exp(0.4j), 0.002)
    s = ms.MovingScene(c, [(p, 2.5)], delay_model=dm)
    mre = mv.MovingRadarEquation(c, p, 2.5, delay_model=dm)
    t = np.array(X_IN[_key(w)]) + np.array([0.0, 0.5])
    kw = {"model": model}
    a = mre.wave_amplitude_at_radar(t)
    L = mre.echo.phase_lag(t, **kw)
    assert np.array_equal(s.amplitudes(t)[0], a) and np.array_equal(s.phase_lags(t, **kw)[0], L)
    assert np.array_equal(s.phasor(t, **kw), a * np.exp(-1j * L))
    assert np.max(np.abs(s.coherent_power_density(t, **kw) / mre.power_density_at_radar(t) - 1.0)) <= 64 * EPS
    assert np.array_equal(s.incoherent_power_density(t), mre.power_density_at_radar(t))


# --------------------------------------------------------------------------- J3
@pytest.mark.parametrize("w,model", WAVES)
def test_j3_zero_velocity_limit_reproduces_3_4(w, model):
    st = [(P(1.5, 1.0), 1.0), (P(1.62, 0.7 * cmath.exp(1j)), 2.0), (P(2.31, 0.4 * cmath.exp(-2j)), 0.5)]
    mo = [(MP(p.range_m, 0.0, p.reflection), s_) for p, s_ in st]
    c = M3._chain(w)
    s34, s35, s35p = mt.StationaryScene(c, st), ms.MovingScene(c, mo), ms.MovingScene(c, st)
    t = np.array(X_IN[_key(w)]) + np.array([0.0, 1.0e4 if w is CW else 500000 * w.T_rep])
    kw = {"model": model}
    assert np.array_equal(s35.phase_lags(t, **kw), s34.phase_lags(t, **kw))
    A = float(np.sum(s34.amplitudes))
    assert np.max(np.abs(s35.phasor(t, **kw) - s34.phasor(t, **kw))) <= A * 16 * EPS
    for f in ("phasor", "phase_lags", "interference_term", "uncertain", "error_bound"):
        assert np.array_equal(getattr(s35, f)(t, **({} if f == "uncertain" else kw)),
                              getattr(s35p, f)(t, **({} if f == "uncertain" else kw)), equal_nan=False), f


# --------------------------------------------------------------------------- J4
@pytest.mark.parametrize("w,model", [(SAW, "vco"), (SFCW, "coherent"), (CW, "vco"), (TRI, "vco")])
def test_j4_order_of_targets_does_not_matter(w, model):
    t = np.array(X_IN[_key(w)]) + np.array([0.0, 0.5 if w is CW else 25 * w.T_rep])   # approaching targets: R > 0
    for group in (_three(0.0), [(MP(1.5, 0.5, 1.0), 1.0), (MP(1.5, -0.5, 1.0), 1.0), (MP(1.5, 0.5, -1.0), 1.0),
                                (MP(1.5, 0.5, 1.0, 0.001), 1.0)]):
        ref = None
        for perm in itertools.permutations(group):
            s = _scene(w, list(perm))
            out = (s.phasor(t, model=model), s.interference_term(t, model=model), s.uncertain(t),
                   s.error_bound(t, model=model), s.phase_lags(t, model=model), s.amplitudes(t))
            if ref is None:
                ref = out
            assert all(np.array_equal(a_, b_) for a_, b_ in zip(out, ref))


# --------------------------------------------------------------------------- J5
@pytest.mark.parametrize("w,model", [(CW, "vco"), (SAW, "vco"), (SFCW, "coherent")])
def test_j5_zero_reflection_cancellation_and_linearity(w, model):
    t = np.array(X_IN[_key(w)])
    for t0 in (0.0, 1.0e5):
        tt = t + (t0 if w is CW else math.floor(t0 / w.T_rep) * w.T_rep)
        s0 = _scene(w, [(MP(1.5, 0.5, 0.0, t0), 1.0)])
        assert np.all(s0.phasor(tt, model=model) == 0) and not np.any(s0.uncertain(tt))
        g = 0.6 * cmath.exp(0.4j)
        sc = _scene(w, [(MP(1.5, 0.5, g, t0), 1.0), (MP(1.5, 0.5, -g, t0), 1.0)])
        assert np.all(np.abs(sc.phasor(tt, model=model)) <= sc.error_bound(tt, model=model))
        assert np.all(sc.coherent_power_density(tt, model=model) >= 0)
        g1, g2 = 0.6 * cmath.exp(0.4j), 0.3 * cmath.exp(-1.1j)
        s2 = _scene(w, [(MP(1.5, -0.3, g1, t0), 1.0), (MP(1.5, -0.3, g2, t0), 1.0)])
        s1 = _scene(w, [(MP(1.5, -0.3, g1 + g2, t0), 1.0)])
        tol = s2.error_bound(tt, model=model) + s1.error_bound(tt, model=model)
        assert np.all(np.abs(s2.phasor(tt, model=model) - s1.phasor(tt, model=model)) <= tol)


# --------------------------------------------------------------------------- J6
def test_j6_cw_doppler_beat_of_two_moving_targets():
    lam = C0 / CW.f0
    tg_ = [(MP(1.5, 0.5, 1.0), 1.0), (MP(1.5 + lam / 8, -0.5, 1.0), 1.0)]
    c = M3._chain(CW)
    s = ms.MovingScene(c, tg_)
    fD = [float(-2 * F(v) / (F(C0) + F(v)) * F(CW.f0)) for v in (0.5, -0.5)]
    beat = abs(fD[1] - fD[0])
    assert abs(beat - 14.326578) < 1e-6
    ts = np.linspace(0.0, 0.5, 201)
    it = s.interference_term(ts)
    A = s.amplitudes(ts)
    for k, t in enumerate(ts):
        a1, a2 = _a(c, *tg_[0], t), _a(c, *tg_[1], t)
        ex = a1 * a2 * math.cos(_L(CW, tg_[0][0], t, "vco") - _L(CW, tg_[1][0], t, "vco"))
        assert abs(it[k] - ex) <= 2 * (a1 + a2) * float(s.error_bound(t)), (t, it[k], ex)
    # exact Delta L is linear in t (CW): zero crossings of cos(Delta L) every 1 / (2 beat)
    rate = TWO_PI * float(F(CW.f0) * (2 * F(0.5) / (F(C0) + F(0.5)) - 2 * F(-0.5) / (F(C0) + F(-0.5))))
    assert abs(abs(rate) / TWO_PI - beat) <= 1e-6 * beat
    q = s.coherent_power_density(ts)
    lo, hi = (A[0] - A[1]) ** 2 / 2, (A[0] + A[1]) ** 2 / 2
    tol = 2 * np.sum(A, axis=0) * s.error_bound(ts)
    assert np.all(q >= lo - tol) and np.all(q <= hi + tol)
    tf = np.linspace(0.0, 0.5, 20001)
    r = s.coherent_power_density(tf) / ((np.sum(s.amplitudes(tf), axis=0)) ** 2 / 2)
    # First run (record 6.1): an extra, NOT derived literal "min Q_coh / Q_inc < 1e-3" failed (1.07e-3): the depth of
    # a null is set by the instantaneous amplitude imbalance (a1 - a2)^2 / 2, which J6 states. Replaced by the
    # derived statement: the grid reaches both instantaneous envelopes to within the grid's phase step
    # (2 pi 14.33 Hz * 25 us = 2.25e-3 rad -> (1 - cos) / 2 < 1.3e-6 of the swing).
    A_f = s.amplitudes(tf)
    lo_f, hi_f = (A_f[0] - A_f[1]) ** 2 / 2, (A_f[0] + A_f[1]) ** 2 / 2
    pos = (s.coherent_power_density(tf) - lo_f) / (hi_f - lo_f)
    assert r.max() > 0.999 and pos.max() > 1 - 2e-6 and pos.min() < 2e-6


# --------------------------------------------------------------------------- J7
def test_j7_cw_equal_velocities_no_beat():
    tg_ = [(MP(1.5, 0.5, 1.0), 1.0), (MP(1.6, 0.5, cmath.exp(0.3j)), 1.0)]
    c = M3._chain(CW)
    s = ms.MovingScene(c, tg_)
    ts = np.array([0.001, 0.25, 0.5, 0.9])
    L = s.phase_lags(ts)
    dL = L[0] - L[1]
    ex = float(TWO_PI * F(CW.f0) * 2 * (F(1.5) - F(1.6)) / (F(C0) + F(0.5))) - 0.0 + 0.3
    b = s.error_bound(ts) / np.min(s.amplitudes(ts), axis=0)
    assert np.all(np.abs(dL - ex) <= 2 * b)
    fD = float(-2 * F(0.5) / (F(C0) + F(0.5)) * F(CW.f0))
    assert abs((L[0][-1] - L[0][0]) - TWO_PI * (-fD) * (ts[-1] - ts[0])) <= 2 * b[-1] + 2 * b[0]
    assert abs(fD + 7.163289) < 1e-6


# --------------------------------------------------------------------------- J8
def test_j8_sawtooth_interference_rate_delay_and_doppler_parts():
    tg_ = [(MP(1.5, 0.5, 1.0), 1.0), (MP(1.8, -0.5, 1.0), 1.0)]
    c = M3._chain(SAW)
    s = ms.MovingScene(c, tg_)
    f0, B, Tc = F(SAW.cfg.f0), F(SAW.cfg.B), F(SAW.cfg.Tc)
    S = B / Tc
    x = F(1, 100)

    def off(p):
        ta = _tau(p, float(x))
        return (f0 + S * x) - (1 - 2 * F(p.velocity_mps) / (F(C0) + F(p.velocity_mps))) * (f0 + S * (x - ta))
    o1, o2 = off(tg_[0][0]), off(tg_[1][0])
    assert abs(float(o1) - 261.52258845591655) < 1e-6 and abs(float(o2) - 294.3619764095216) < 1e-6
    h = 1e-6
    dL = lambda t: _L(SAW, tg_[0][0], t, "vco", reduce=False) - _L(SAW, tg_[1][0], t, "vco", reduce=False)
    rate = (dL(0.01 + h) - dL(0.01 - h)) / (2 * h)
    assert abs(rate / (TWO_PI * float(o1 - o2)) - 1) < 1e-4
    mod_off = [float(e.frequency_offset(0.01)) for e in s.echoes]
    assert abs(mod_off[0] - float(o1)) < 1e-6 and abs(mod_off[1] - float(o2)) < 1e-6
    for t in np.linspace(1e-4, 0.0199, 100):
        a1, a2 = _a(c, *tg_[0], t), _a(c, *tg_[1], t)
        ex = a1 * a2 * math.cos(_L(SAW, tg_[0][0], t, "vco") - _L(SAW, tg_[1][0], t, "vco"))
        assert abs(float(s.interference_term(t)) - ex) <= 2 * (a1 + a2) * float(s.error_bound(t))


# --------------------------------------------------------------------------- J9
@pytest.mark.parametrize("w,model", WAVES)
def test_j9_precision_against_exact_rationals_up_to_1e6_s(w, model):
    c = M3._chain(w)
    for t0 in (0.0, 1.0, 1.0e2, 1.0e4, 1.0e5, 1.0e6):
        if w is not CW:
            t0 = math.floor(t0 / w.T_rep) * w.T_rep
        tgs = _three(t0)
        s = ms.MovingScene(c, tgs)
        for x in X_IN[_key(w)]:
            t = t0 + x
            z, b = complex(s.phasor(t, model=model)), float(s.error_bound(t, model=model))
            assert not math.isnan(b)
            assert abs(z - _z(c, tgs, t, model)) <= b, (t0, x, abs(z - _z(c, tgs, t, model)), b)
            A = float(np.sum(s.amplitudes(t)))
            assert b <= (1e-12 if w is CW else 4e-6) * A


def test_j9b_changing_ranges_and_far_reference():
    for w, model in WAVES:
        c = M3._chain(w)
        tgs = [(MP(1.5, 1e-7, 1.0), 1.0), (MP(1.7, -1e-7, cmath.exp(0.5j)), 1.0)]
        s = ms.MovingScene(c, tgs)
        for t0 in (1.0e4, 1.0e5, 1.0e6):
            if w is not CW:
                t0 = math.floor(t0 / w.T_rep) * w.T_rep
            t = t0 + X_IN[_key(w)][0]
            assert abs(complex(s.phasor(t, model=model)) - _z(c, tgs, t, model)) <= float(s.error_bound(t, model=model))
    c = M3._chain(CW)
    far = [(MP(3.0e8 + 1.5, -300.0, 1.0, -1.0e6), 1.0)]
    s = ms.MovingScene(c, far)
    for t in (0.0031, 0.0041):        # first run (record 6.1): 0.0123 s was a bad input (R(t) = 1.5 - 300 t < 0 there)
        b = float(s.error_bound(t))
        assert abs(complex(s.phasor(t)) - _z(c, far, t, "vco")) <= b
        assert b >= 1e-7 * float(s.amplitudes(t)[0])


# --------------------------------------------------------------------------- J10
def test_j10_absolute_phase_route_loses_the_lag_s02_contrast():
    t0 = 5_000_000 * SAW.T_rep
    p = MP(1.5, 0.5, 1.0, t0)
    c = M3._chain(SAW)
    e = mv.MovingEcho(c, p)
    s = ms.MovingScene(c, [(p, 1.0)])
    worst = 0.0
    for x in (0.0031, 0.0077, 0.0123, 0.0189):
        t = t0 + x
        L_ex = _L(SAW, p, t, "vco", reduce=False)
        L_abs = float(c.transmitter.phase(t) - e.phase(t))
        worst = max(worst, abs(L_abs - L_ex))
        assert abs(float(s.phase_lags(t)[0]) - L_ex) <= float(s.error_bound(t)) / float(s.amplitudes(t)[0])
    assert worst > 1e-3


# --------------------------------------------------------------------------- J11
def test_j11_mask_at_moving_echo_crossings():
    cw = _scene(CW, _three())
    assert not np.any(cw.uncertain(np.array([0.0, 1e-9, 1e6, 123456.789])))
    p = MP(1.5, 0.5, 1.0, 1.0e4)
    for w, model in ((SAW, "vco"), (SAW_NI, "reset"), (SFCW_NI, "reset")):
        c = M3._chain(w)
        s = ms.MovingScene(c, [(p, 1.0)])
        Tb = F(w.T_step) if isinstance(w, wf.SteppedFrequencyWaveform) else F(w.T_rep)
        n0 = math.floor(F(1.0e4) / Tb)
        wrong = 0
        ts = []
        for m in range(300):
            t = M3._first_float_after(_crossing(p, n0 + m, Tb, F(0)))
            ts.append(t)
            assert bool(s.uncertain(t)), (w, m)
            b_out = float(s.error_bound(t + 1e-6, model=model))
            if abs(complex(s.phasor(t, exclude_uncertain=False, model=model)) - _z(c, [(p, 1.0)], t, model)) > b_out:
                wrong += 1
        ts = np.array(ts)
        assert np.all(np.isnan(s.phasor(ts, model=model))) and np.all(np.isnan(s.phase_lags(ts, model=model)))
        assert np.all(np.isfinite(s.phasor(ts, exclude_uncertain=False, model=model)))
        if w is not SAW:
            assert wrong > 0, w


# --------------------------------------------------------------------------- J12
def test_j12_echo_snap_zone_with_motion():
    p = MP(1.5, 0.5, 1.0)
    c = M3._chain(SAW_NI)
    s = ms.MovingScene(c, [(p, 1.0)])
    for n in (0, 1, 3):
        ts = _crossing(p, n, F(SAW_NI.T_rep), F(0))
        t = float(ts - F(5e-17))
        assert 3.0e-17 < float(ts - F(t)) < 7.5e-17
        z = complex(s.phasor(t, exclude_uncertain=False, model="reset"))
        assert abs(z - _z(c, [(p, 1.0)], t, "reset")) > 1e3 * float(s.error_bound(t + 1e-6, model="reset"))
        assert bool(s.uncertain(t)) and np.isnan(s.phasor(t, model="reset"))


# --------------------------------------------------------------------------- J13
@pytest.mark.parametrize("w,model", [(SAW, "vco"), (SAW_NI, "reset")])
def test_j13_mask_needs_the_delay_rounding_term(w, model):
    # First run (record 6.1): the predicted m(t) ~ 2e-17 s was WRONG (m grows with |t|: 3.0e-15 s at t ~ 0.45 s), so
    # dtau (8.9e-15 s) was only 3 m. Re-set at small |t| with larger cancelling terms: R(t) = 1.5 m - 3e4 (t - 0.1),
    # dR ~ 1.3e-5 m, dtau ~ 8.9e-14 s, m < 6e-16 s on 0 <= t <= 0.08 s.
    p = MP(3.0e10 + 1.5, -3.0e4, 1.0, -1.0e6 + 0.1)
    c = M3._chain(w)
    s = ms.MovingScene(c, [(p, 1.0)])
    T = F(w.T_rep)
    only_dtau = checked = 0
    for n in range(0, 4):
        tsF = _crossing(p, n, T, F(0))
        t_s = float(tsF)
        tau = float(s.delays(t_s)[0])
        m = 2 * (16 * EPS * max(abs(t_s), float(w.T_rep) + tau) + EPS * abs(t_s))
        dR = 2 * EPS * max(p.range_ref_m, abs(p.velocity_mps) * (abs(t_s - p.t_ref_s) + float(w.T_rep))) \
            + EPS * abs(p.velocity_mps) * abs(t_s)
        dtau = 2 * dR / (C0 - abs(p.velocity_mps)) + 4 * EPS * tau
        assert dtau > 100 * m
        for sg in (-1, 1):
            t = float(tsF + sg * F(0.5 * dtau))
            x = float(w.segment(t)[1])
            d = s._boundary_distance(x - float(s.delays(t)[0]))
            assert bool(s.uncertain(t))
            only_dtau += d > m
            for k in (1.5, 3.0, 8.0):
                t2 = float(tsF + sg * F(k * (m + 2 * dtau)))
                if bool(s.uncertain(t2)):
                    continue
                checked += 1
                assert abs(complex(s.phasor(t2, model=model)) - _z(c, [(p, 1.0)], t2, model)) <= float(
                    s.error_bound(t2, model=model))
    assert only_dtau > 0 and checked >= 15


# --------------------------------------------------------------------------- J14
@pytest.mark.parametrize("w,model", WAVES[1:])
def test_j14_accuracy_just_outside_the_mask_at_large_times(w, model):
    c = M3._chain(w)
    t0 = math.floor(1.0e5 / w.T_rep) * w.T_rep
    tgs = _three(t0)
    s = ms.MovingScene(c, tgs)
    Tb = F(w.T_step) if w is SFCW else F(w.T_rep)
    bs = [F(0)] if w is SFCW else [F(0), F(w.cfg.Tc)]
    n0 = math.floor(F(t0) / Tb)
    checked = 0
    for r in (0, 1):
        for b in bs:
            cr = [(r + n0) * Tb + b] + [_crossing(p, n0 + r, Tb, b) for p, _ in tgs]
            for cross in cr:
                tc = float(cross)
                m = 2 * (16 * EPS * max(abs(tc), float(w.T_rep) + 2 * 2.4 / C0) + EPS * abs(tc))
                for k in (1.5, 3.0, 8.0):
                    t = float(cross + F(k * m))
                    if bool(s.uncertain(t)):
                        continue
                    checked += 1
                    assert abs(complex(s.phasor(t, model=model)) - _z(c, tgs, t, model)) <= float(
                        s.error_bound(t, model=model)), (r, b, k)
    assert checked >= 20


# --------------------------------------------------------------------------- J15
@pytest.mark.parametrize("w,model", WAVES)
def test_j15_identities_and_inequalities(w, model):
    s = _scene(w, _three())
    t = np.linspace(1e-4, 0.9, 997)
    q = s.coherent_power_density(t, model=model)
    ok = np.isfinite(q)
    assert ok.sum() > 900
    qi = s.incoherent_power_density(t)
    A = np.sum(s.amplitudes(t), axis=0)
    it = s.interference_term(t, model=model)
    assert np.all(np.abs((q - qi - it)[ok]) <= 8 * EPS * A[ok] ** 2)
    assert np.all(q[ok] >= 0) and np.all(q[ok] <= A[ok] ** 2 / 2 * (1 + 8 * EPS))
    assert np.all(A ** 2 / 2 <= 3 * qi * (1 + 8 * EPS))


# --------------------------------------------------------------------------- J16
def test_j16_domain():
    c = M3._chain(SAW)
    with pytest.raises(ValueError):
        ms.MovingScene(c, [(MP(1.5, -1.0), 1.0)]).phasor(2.0)            # reached the radar at t = 1.5 s
    with pytest.raises(ValueError):
        ms.MovingScene(c, [(MP(1.5, C0), 1.0)])
    for bad in ([P(1.5)], [(P(1.5), 1.0, 0.0)], [[P(1.5), 1.0]], [("x", 1.0)]):
        with pytest.raises(TypeError):
            ms.MovingScene(c, bad)
    with pytest.raises(TypeError):
        ms.MovingScene(c.transmitter, [])
    with pytest.raises(ValueError):
        ms.MovingScene(M3._chain(CW), [(MP(1.5, 0.1), 1.0)], delay_model="stop_and_hop")
    with pytest.raises(ValueError):
        ms.MovingScene(c, [(MP(1.5, 0.1), 1.0)], delay_model="nonsense")
    with pytest.raises(ValueError):
        ms.MovingScene(c, [(MP(1.5, 0.1), -1.0)])
    s = ms.MovingScene(c, _three())
    out = s.phasor(np.array([np.nan, 0.0031, np.inf]))
    assert np.isnan(out[0]) and np.isfinite(out[1]) and np.isnan(out[2])


# --------------------------------------------------------------------------- J17
def test_j17_phase_offsets_in_the_bound():
    for w, x in ((CW, 0.0031), (SAW, 0.0123), (SFCW, 99 * 2e-4 + 1.3e-4)):
        model = "continuous" if w is SFCW else "vco"
        for theta, phi0 in ((0.7, 1.0e6), (0.7, 1.0e12), (1.0e9, 0.0), (1.0e9, -3.0e11)):
            c = _chain_tx(w, theta)
            tgs = _three(0.0)
            s = ms.MovingScene(c, tgs)
            assert abs(complex(s.phasor(x, model=model, phi0=phi0)) - _z(c, tgs, x, model)) <= float(
                s.error_bound(x, model=model, phi0=phi0))


# --------------------------------------------------------------------------- J18
def test_j18_micrometre_displacement():
    t = 1.0e5 + 0.0031
    base = [(MP(1.5, 0.5, 1.0, 1.0e5), 1.0), (MP(1.7, -0.2, 1.0, 1.0e5), 1.0)]
    moved = [(MP(1.5 + 1e-6, 0.5, 1.0, 1.0e5), 1.0), base[1]]
    c = M3._chain(CW)
    sa, sb = ms.MovingScene(c, base), ms.MovingScene(c, moved)
    La, Lb = sa.phase_lags(t), sb.phase_lags(t)
    ex = float(4 * math.pi * F(CW.f0) * (F(1.5 + 1e-6) - F(1.5)) / (F(C0) + F(0.5)))
    assert abs(ex - 9.0017e-5) < 1e-8
    tol = (float(sa.error_bound(t)) + float(sb.error_bound(t))) / float(sa.amplitudes(t)[0])
    assert abs((Lb[0] - La[0]) - ex) <= tol
    assert La[1] == Lb[1]


# --------------------------------------------------------------------------- J19
@pytest.mark.parametrize("dm", ["exact", "first_order", "stop_and_hop"])
@pytest.mark.parametrize("w,model", WAVES)
def test_j19_integration(w, model, dm):
    if dm == "stop_and_hop" and w is CW:
        return
    c = M3._chain(w)
    budget = c.budget()
    s = ms.MovingScene(c, _three(), delay_model=dm)
    t = np.linspace(1e-4, 0.3, 301)
    q = s.coherent_power_density(t, model=model)
    unc = s.uncertain(t)
    assert np.all(np.isfinite(q[~unc])) and np.all(np.isnan(q[unc]))
    ref = sum(mv.MovingRadarEquation(c, p, s_, delay_model=dm).power_density_at_radar(t) for p, s_ in s.targets)
    assert np.allclose(s.incoherent_power_density(t), ref, rtol=4 * EPS, atol=0)
    assert c.budget() == budget


# ------------------------------------------------- added after the first mutation run (record 6.4), not pre-registered
def _bound_formula(s, t, model=None, phi0=0.0):
    """error_bound recomputed from record section 4.3 (inputs tau, offsets, step frequencies taken from 3.3)."""
    w = s.chain.waveform
    N = s.n_targets
    tot = 0.0
    a = s.amplitudes(t)
    for i, (p, _) in enumerate(s.targets):
        e = s.echoes[i]
        tau = float(e.delay(t))
        off = abs(float(e.frequency_offset(t)))
        f_now, f_then = (float(v) for v in e._f_pair(t))
        Tr = 0.0 if w is CW else float(w.T_rep)
        dR = 2 * EPS * max(p.range_ref_m, abs(p.velocity_mps) * (abs(t - p.t_ref_s) + Tr))
        if s.delay_model == "stop_and_hop":
            dR += EPS * abs(p.velocity_mps) * abs(t)
        if w is CW:
            b = 4 * EPS * TWO_PI * w.f0 * tau + TWO_PI * w.f0 * (2 / s.c) * dR
        else:
            b = 16 * EPS * TWO_PI * w.f_max * (Tr + tau) + TWO_PI * w.f_max * (2 / s.c) * dR
            if isinstance(w, wf.SteppedFrequencyWaveform) and model == "coherent" and f_now != f_then:
                b += 8 * EPS * TWO_PI * w.bandwidth * abs(t)
            b += TWO_PI * off * 2 * EPS * abs(t)
            b += TWO_PI * abs(f_now - f_then) * 2 * EPS * abs(t)             # review 3.5 Q-01 (delay part)
            b += M3._delta_b(w, t, tau)                                     # review 3.6 R-01 (record 3.6c)
        b += 4 * EPS * (abs(phi0) + abs(s.chain.transmitter.cfg.phase_rad))
        rho = 3 * dR / (0.5 * s.c * tau) + (88 + N) * EPS
        tot += float(a[i]) * (b + rho)
    return tot


def test_j20_error_bound_is_the_documented_formula():
    """Survivors B5, B7, B8, M2, M11 (record 6.4): error_bound equals record 4.3 recomputed here."""
    cases = []
    for w, model in WAVES:
        t0 = 0.0 if w is CW else math.floor(1.0e5 / w.T_rep) * w.T_rep
        xs = list(X_IN[_key(w)]) + ([] if w is CW else [4.0e-9])
        if w is SFCW:
            xs.append(7 * 2e-4 + 5.0e-9)                                   # cross-step (first tau of a dwell)
        cases.append((w, model, "exact", _three(t0), [t0 + x for x in xs]))
    t0 = 5_000_000 * SAW.T_rep
    cases.append((SAW, "vco", "stop_and_hop", _three(t0), [t0 + 0.0031, t0 + 0.0123]))
    cases.append((SAW, "vco", "exact", [(MP(1.0e4, 0.3, 1.0), 1.0)], [0.0031]))             # R_ref dominates dR
    cases.append((CW, "vco", "exact", [(MP(3.0e8 + 1.5, -300.0, 1.0, -1.0e6), 1.0)], [0.0031]))
    for w, model, dm, tgs, ts in cases:
        s = ms.MovingScene(M3._chain(w), tgs, delay_model=dm)
        for t in ts:
            if bool(s.uncertain(t)):
                continue
            assert math.isclose(float(s.error_bound(t, model=model)), _bound_formula(s, t, model), rel_tol=1e-12), (w, dm, t)
            assert math.isclose(float(s.error_bound(t, model=model, phi0=1e6)), _bound_formula(s, t, model, 1e6), rel_tol=1e-12)


def test_j21_mask_width_reception_boundaries_and_masked_outputs():
    """Survivors M5, M7, M8, I3, B10, C6 (record 6.4): instants 9-33 eps|t| (33 lies between 32 and 34, so the
    eps|t| term of the margin is needed) after reception boundaries (repetition
    start, T_c, triangle apex, idle) at 1e6 s are flagged; the interference term and the bound are NaN there; a
    zero-reflection target does not mask its own echo crossing."""
    for w in (SAW, TRI, M3.SAW_IDLE, SFCW):
        Tb = F(w.T_step) if w is SFCW else F(w.T_rep)
        n0 = math.floor(F(1.0e6) / Tb)
        bs = [F(0)] if w is SFCW else [F(0), F(w.cfg.Tc)]
        t0 = float(n0 * Tb)
        # R = 150 m (tau = 1 us): the echo-crossing band (x = tau) is far from the reception boundary, so only
        # the reception term of the margin can flag these instants (with R = 1.5 m the echo band covered them).
        s = _scene(w, [(MP(150.0, 0.5, 1.0, t0), 1.0)])
        for b in bs:
            cross = n0 * Tb + b
            for k in (9.0, 15.0, 33.0):
                t = M3._first_float_after(cross + F(k * EPS * float(cross)))
                assert bool(s.uncertain(t)), (w, b, k)
                assert np.isnan(s.interference_term(t)) and np.isnan(s.error_bound(t)) and np.isnan(s.phasor(t))
    p0 = MP(1.5, 0.5, 0.0, 1.0e4)
    s0 = _scene(SAW, [(p0, 1.0)])
    n0 = math.floor(F(1.0e4) / F(SAW.T_rep))
    ts = np.array([M3._first_float_after(_crossing(p0, n0 + m, F(SAW.T_rep), F(0))) for m in range(20)])
    assert not np.any(s0.uncertain(ts))
    s1 = _scene(SAW, [(p0, 1.0), (MP(1.5, 0.5, 1.0, 1.0e4), 1.0)])
    assert np.all(s1.uncertain(ts)) and np.all(np.isnan(s1.interference_term(ts)))


def test_j22_slow_speed_long_delay_delays_and_api():
    """Survivors C1, C5, D1, M9, Q4 (record 6.4): (a) c = 343 m/s, R = 12 m (tau = 70 ms > T_rep): lags and z
    against the exact oracle with the scene's c; the mask floor T_rep + tau_max flags reception-boundary instants at
    0.8 of its margin; (b) `delays` equals the exact delay; (c) `max_coherent_power_density`; (d) a PointTarget is
    read with t_ref = 0."""
    c = M3._chain(SAW)
    tgs = [(MP(12.0, 0.01, 1.0), 1.0), (MP(9.0, -0.02, cmath.exp(0.5j)), 1.0)]
    s = ms.MovingScene(c, tgs, c=343.0)
    for t in (0.0031, 0.0123, 0.0431):
        assert abs(complex(s.phasor(t)) - _z(c, tgs, t, "vco", c=343.0)) <= float(s.error_bound(t))
    tau_max = float(np.max(s.delays(0.04)))
    assert tau_max > SAW.T_rep
    m_floor = 2 * 16 * EPS * (SAW.T_rep + tau_max)
    t = float(2 * F(SAW.T_rep) + F(0.8 * m_floor))
    assert 0.8 * m_floor > 2 * (16 * EPS * max(t, SAW.T_rep) + EPS * t) and bool(s.uncertain(t))
    for dm in ("exact", "first_order"):
        sd = ms.MovingScene(c, _three(), delay_model=dm)
        for t in (0.0031, 0.31):
            d = sd.delays(t)
            for i, (p, _) in enumerate(sd.targets):
                assert abs(d[i] - float(_tau(p, t, C0, dm))) <= 4 * EPS * float(_tau(p, t, C0, dm))
    t = np.array([0.0031, 0.0123])
    s3 = _scene(SAW, _three())
    assert np.array_equal(s3.max_coherent_power_density(t), np.sum(s3.amplitudes(t), axis=0) ** 2 / 2.0)
    sp = _scene(SAW, [(P(1.5, 1.0), 1.0)])
    assert sp.targets[0][0] == MP(1.5, 0.0, 1.0, 0.0)


def test_j23_exclude_uncertain_keyword_only_and_phi0_checked():
    """3.4 verification V-02/V-03 applied to 3.5 (record 6.4): a positional second argument is refused; error_bound
    applies the Stage 1 phi0 rules like the generator."""
    s = _scene(SAW, _three())
    for f in (s.phase_lags, s.phasor, s.coherent_power_density, s.interference_term):
        with pytest.raises(TypeError):
            f(0.0031, "reset")
    for bad, exc in ((float("nan"), ValueError), (float("inf"), ValueError), (True, TypeError), ("1.0", TypeError)):
        with pytest.raises(exc):
            s.error_bound(0.0031, phi0=bad)


# ------------------------------------------------ added in the resolution of the 3.5 skeptic review (Q-01, Q-03)
def test_j24_bound_holds_when_delay_and_doppler_parts_cancel():
    """Review 3.5 Q-01: with |v| ~ S R / f the frequency offset nearly vanishes while the delay part does not; the
    rounding of the local time multiplies the delay part. Unmasked instants at 1e8 and 1e10 s must be within the
    bound (the reviewer found 404 of 2400 outside the former bound)."""
    rng = np.random.default_rng(24)
    for w, model, v, dx, lo, hi, dm in ((SAW, "vco", -15.8, 0.0, 1e-4, 0.0199, "exact"),
                                         (SAW, "reset", -15.8, 0.0, 1e-4, 0.0199, "first_order"),
                                         (TRI, "vco", 15.8, 0.03, 0.0201, 0.0399, "exact")):
        c = M3._chain(w)
        for t0 in (1e8, 1e10):
            t0 = math.floor(t0 / w.T_rep) * w.T_rep
            tg_ = [(MP(1.5, v, 1.0, t0 + dx), 1.0)]
            s = ms.MovingScene(c, tg_, delay_model=dm)
            ts = t0 + rng.uniform(lo, hi, 60)
            checked = 0
            for t in ts[~s.uncertain(ts)]:
                t = float(t)
                checked += 1
                assert abs(complex(s.phasor(t, model=model)) - _z(c, tg_, t, model, dm=dm)) <= float(
                    s.error_bound(t, model=model)), (w, model, dm, t0, t)
            assert checked >= 50


def test_j25_dtau_rounding_term_needed_for_long_delays():
    """Review 3.5 Q-03 (kills survivor M3): with c = 343 m/s and tau ~ 70 ms the 8 eps tau sliver at the edge of the
    echo band (1.2e-16 s) is wider than the float spacing (5.6e-17 s near t*); instants inside it are flagged."""
    p = MP(12.0, 0.01, 1.0)
    s = ms.MovingScene(M3._chain(SAW), [(p, 1.0)], c=343.0)
    T = F(SAW.T_rep)
    inside = 0
    for n in range(2, 12):
        tsF = _crossing(p, n, T, F(0), c=343.0)
        tsf = float(tsF)
        tau = float(s.delays(tsf)[0])
        m = 2 * (16 * EPS * max(abs(tsf), float(SAW.T_rep) + tau) + EPS * abs(tsf))
        dR = 2 * EPS * max(p.range_ref_m, abs(p.velocity_mps) * (abs(tsf - p.t_ref_s) + float(SAW.T_rep)))
        edge = m + 2 * (2 * dR / (343.0 - abs(p.velocity_mps)) + 4 * EPS * tau)   # record 4.2, written out
        for sg in (-1, 1):
            for frac in (0.25, 0.5, 0.75):
                t = float(tsF + sg * F(edge - frac * 8 * EPS * tau))
                inside += bool(s.uncertain(t))
    assert inside >= 50
