"""Increment 4.1 — receive antenna and power at the receiver port (SYNTHETIC).
Predictions P1-P18 and tests T1-T20 of docs/reviews/4.1_receive_antenna_validation.md (pre-registered, committed
before fmcwsim/receiver.py existed). Oracles independent of fmcwsim.receiver:
  * exact rationals of the reviewed Stage 3 oracles (test_nb_b2_moving_target, test_nb_b2_moving_scene) for a_i, L_i,
    tau_i and f_echo,i;
  * the port scale k_i = (c / f_echo) sqrt(q_p G / (4 pi)) written here; closed forms with plain math;
  * ratio identities in Fraction; reviewed Stage 3 scalar functions of radar_equation, elementwise.
No test compares the module with itself. Tolerances are those of the record, section 6."""
import cmath
import math
import shutil
import subprocess
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

import test_nb_b2_moving_scene as M5
import test_nb_b2_moving_target as M3
from fmcwsim import antenna as an
from fmcwsim import moving_target as mv
from fmcwsim import radar_equation as rq
from fmcwsim import receiver as rx
from fmcwsim import stage3 as s3
from fmcwsim import target as tg
from fmcwsim import waveform as wf

EPS, C0 = M3.EPS, M3.C0
SAW, TRI, SFCW, CW, SAW_IDLE = M3.SAW, M3.TRI, M3.SFCW, M3.CW, M3.SAW_IDLE
CW24 = wf.CWWaveform(2.4e9)
WAVES = M5.WAVES
TS = s3.TargetSpec
FOUR_PI = 4.0 * math.pi
EIRP = 1.4365888668                      # EXAMPLE chain (record section 5)
D_TX, D_RX = 0.60, 0.22                  # ASSUMED aperture sizes [m] (record 2.7)


def _cfg(w, targets=(), **kw):
    return s3.Stage3Config(w, M3.TXC, M3.ANT, M3.A_IN, tuple(targets), **kw)


def _ant(G=10.0, f_ref=2.4e9, law="constant_gain", **kw):
    return rx.ReceiveAntennaConfig(gain=G, f_ref_hz=f_ref, law=law, **kw)


def _pairs(specs):
    return [(mv.MovingPointTarget(s.range_m, s.velocity_mps, s.reflection, s.t_ref_s), s.rcs_ref_m2) for s in specs]


def _tq(w, t0, xs):
    if w is not CW and w is not CW24:
        t0 = math.floor(t0 / w.T_rep) * w.T_rep
    return t0, np.array([t0 + x for x in xs])


def _f_echo(w, spec, t, model="vco", c=C0):
    """Exact f_echo [Hz] (float of the Fraction oracle)."""
    return M3._oracle(w, float(t), spec.range_m, spec.velocity_mps, spec.t_ref_s, model, "exact", c)[1]


def _k(f_e, G, q_p=1.0, c=C0, law="constant_gain", f_ref=2.4e9):
    lam = float(F(c) / F(f_e)) if law == "constant_gain" else float(F(c) / F(f_ref))
    return lam * math.sqrt(q_p * G / FOUR_PI)


def _b_oracle(w, specs, t, model, G, q_p=1.0, c=C0, law="constant_gain", f_ref=2.4e9):
    chain = _cfg(w).build_chain()
    out = 0j
    for spec, (p, s_) in zip(specs, _pairs(specs)):
        a = M5._a(chain, p, s_, float(t), c)
        L = M5._L(w, p, float(t), model, c)
        out += _k(_f_echo(w, spec, t, model, c), G, q_p, c, law, f_ref) * a * cmath.exp(-1j * L)
    return out


FIVE = [(8.0, 0.5, 1.0, 1.0), (8.7, -0.3, 0.7 * cmath.exp(1j), 2.0), (10.0, 0.0, 0.4 * cmath.exp(-2j), 0.5),
        (9.1, 1.2, 0.9, 1.5), (12.3, 0.0, -0.5, 3.0)]


def _five(t_ref):
    return [TS(R, v, g, s, t_ref) for R, v, g, s in FIVE]


# --------------------------------------------------------------------------- T1
def test_t1_config_validation_and_constructors():
    for bad in (dict(gain=-1.0), dict(gain=float("nan")), dict(gain=float("inf")), dict(f_ref_hz=0.0),
                dict(f_ref_hz=-2.4e9), dict(f_ref_hz=float("nan")), dict(law="isotropic"), dict(mismatch=1.01),
                dict(mismatch=-0.1), dict(polarization=1.5), dict(polarization=float("nan")),
                dict(aperture_size_m=0.0), dict(aperture_size_m=-0.2), dict(aperture_size_source="GUESSED"),
                dict(memory_s=-1e-9), dict(memory_s=float("nan"))):
        kw = dict(gain=10.0, f_ref_hz=2.4e9)
        kw.update(bad)
        with pytest.raises((ValueError, TypeError)):
            rx.ReceiveAntennaConfig(**kw)
    a = rx.ReceiveAntennaConfig.from_dbi(10.0, f_ref_hz=2.4e9)
    assert math.isclose(a.gain, 10.0, rel_tol=4 * EPS) and a.law == "constant_gain"
    assert a.mismatch == 1.0 and a.polarization == 1.0 and a.aperture_size_m is None and a.memory_s is None
    s = rx.ReceiveAntennaConfig.same_as_tx(M3.ANT, f_ref_hz=2.4e9)
    assert s.law == "constant_gain" and math.isclose(s.gain, M3.ANT.gain, rel_tol=0.0, abs_tol=0.0)
    ok = rx.ReceiveAntennaConfig(0.0, 2.4e9, mismatch=0.0, polarization=0.0, memory_s=0.0)   # zeros are allowed
    assert ok.gain == 0.0
    with pytest.raises(TypeError):
        rx.port_quantities("not a result", a)
    with pytest.raises(TypeError):
        rx.port_quantities(s3.simulate(_cfg(CW24, [TS(10.0)]), 0.0031), "not an antenna")


# --------------------------------------------------------------------------- T2
def test_t2_effective_aperture_laws():
    f = np.array([2.1475e9, 2.4e9, 2.6525e9])
    A = _ant(80.0).effective_aperture(f, C0)
    for fi, Ai in zip(f, A):
        assert math.isclose(Ai, rq.effective_aperture(80.0, C0 / fi), rel_tol=4 * EPS)
    assert math.isclose(A[1], 0.0993343, rel_tol=1e-6) and math.isclose(A[0], 0.124067, rel_tol=1e-5)    # P1
    assert math.isclose(A[0] / A[2], float((F(2.6525e9) / F(2.1475e9)) ** 2), rel_tol=16 * EPS)           # P2
    assert math.isclose(A[0] / A[2], 1.52561, rel_tol=1e-5)
    # law (a) does not depend on f_ref; the laws agree at f_ref
    assert np.array_equal(_ant(80.0, 1.0e9).effective_aperture(f, C0), A)
    b = _ant(80.0, 2.4e9, "constant_aperture")
    Ab, Gb = b.effective_aperture(f, C0), b.gain_at(f, C0)
    assert np.all(Ab == Ab[1]) and math.isclose(Ab[1], A[1], rel_tol=4 * EPS)                             # P3
    for fi, Gi in zip(f, Gb):
        assert math.isclose(Gi / 80.0, float((F(fi) / F(2.4e9)) ** 2), rel_tol=16 * EPS)
    assert np.all(_ant(80.0).gain_at(f, C0) == 80.0)
    q = _ant(80.0, polarization=0.5, mismatch=0.3)
    assert np.allclose(q.available_aperture(f, C0) / A, 0.5, rtol=4 * EPS, atol=0)


# --------------------------------------------------------------------------- T3
@pytest.mark.parametrize("w", [CW, SAW, TRI, SFCW])
def test_t3_zero_targets(w):
    t = np.array([0.0031, 0.0123, 1.0e3 + 0.0031])
    p = rx.port_quantities(s3.simulate(_cfg(w), t), _ant())
    for f in ("echo_frequency_hz", "effective_aperture_m2", "available_power_w", "delivered_power_w",
              "incident_power_density_w_m2"):
        assert getattr(p, f).shape == (0, 3), f
    for f in ("available_phasor", "delivered_phasor", "coherent_available_power_w", "incoherent_available_power_w",
              "coherent_delivered_power_w", "available_phasor_error_bound", "delivered_phasor_error_bound"):
        assert np.all(getattr(p, f) == 0), f


# --------------------------------------------------------------------------- T4
@pytest.mark.parametrize("w,model", WAVES)
def test_t4_one_target_is_the_stage3_composition(w, model):
    spec = TS(10.0, 0.5, 0.6 * cmath.exp(0.4j), 2.0, 0.0)
    _, t = _tq(w, 1.0e3, M5.X_IN[M5._key(w)])
    spec = TS(10.0, 0.5, 0.6 * cmath.exp(0.4j), 2.0, float(t[0]))
    r = s3.simulate(_cfg(w, [spec], phase_model=model), t)
    p = rx.port_quantities(r, _ant(10.0))
    f_e = r.tx_frequency_hz - r.frequency_offsets_hz[0]
    k = (C0 / f_e) * math.sqrt(10.0 / FOUR_PI)
    kz = k * r.phasor
    d = np.abs(p.available_phasor - kz)
    assert np.all(d <= 2 * math.sqrt(2) * np.spacing(np.abs(kz))), d
    A = np.array([rq.effective_aperture(10.0, C0 / fe) for fe in f_e])
    assert np.all(np.abs(p.available_power_w[0] / (r.power_densities[0] * A) - 1) <= 64 * EPS)
    assert np.all(np.abs(p.coherent_available_power_w / p.available_power_w[0] - 1) <= 64 * EPS)
    assert np.array_equal(p.incident_power_density_w_m2, r.power_densities)


# --------------------------------------------------------------------------- T5
@pytest.mark.parametrize("w,model", WAVES)
def test_t5_many_targets_against_exact_rationals(w, model):
    for t0 in (0.0, 1.0e3, 1.0e5):
        if w is CW and t0 > 1.0e4:
            t0 = 1.0e4
        t0, t = _tq(w, t0, M5.X_IN[M5._key(w)])
        specs = _five(t0)
        r = s3.simulate(_cfg(w, specs, phase_model=model), t)
        p = rx.port_quantities(r, _ant(10.0))
        for k_, tk in enumerate(t):
            ex = _b_oracle(w, specs, tk, model, 10.0)
            assert abs(complex(p.available_phasor[k_]) - ex) <= p.available_phasor_error_bound[k_], (t0, tk)
            assert p.available_phasor_error_bound[k_] >= p.stage3.error_bound[k_] * min(
                _k(_f_echo(w, s, tk, model), 10.0) for s in specs)


# --------------------------------------------------------------------------- T6
@pytest.mark.parametrize("w,model", [(CW24, "vco"), (SAW, "vco"), (SFCW, "coherent")])
def test_t6_coherent_addition_and_cancellation(w, model):
    g = 0.6 * cmath.exp(0.4j)
    for t0 in (0.0, 1.0e3):
        t0, t = _tq(w, t0, M5.X_IN["SFCW" if w is SFCW else "SAW"])
        one = rx.port_quantities(s3.simulate(_cfg(w, [TS(10.0, 0.5, g, 1.0, t0)], phase_model=model), t), _ant())
        two = rx.port_quantities(s3.simulate(_cfg(w, [TS(10.0, 0.5, g, 1.0, t0)] * 2, phase_model=model), t), _ant())
        can = rx.port_quantities(s3.simulate(_cfg(w, [TS(10.0, 0.5, g, 1.0, t0), TS(10.0, 0.5, -g, 1.0, t0)],
                                                  phase_model=model), t), _ant())
        P = one.available_power_w[0]
        assert np.all(np.abs(two.coherent_available_power_w / (4 * P) - 1) <= 64 * EPS)
        assert np.all(np.abs(two.incoherent_available_power_w / (2 * P) - 1) <= 64 * EPS)
        assert np.all(np.abs(can.available_phasor) <= can.available_phasor_error_bound)
        assert np.all(np.abs(can.incoherent_available_power_w / (2 * P) - 1) <= 64 * EPS)


# --------------------------------------------------------------------------- T7
def test_t7_echo_frequency_not_tx_frequency():
    # CW, moving target: f_echo = f0 (c - v) / (c + v)
    spec = TS(10.0, 0.5, 1.0, 1.0)
    t = np.array([0.0031, 0.0123])
    r = s3.simulate(_cfg(CW24, [spec]), t)
    p = rx.port_quantities(r, _ant(10.0))
    fe = float(F(2.4e9) * (F(C0) - F(0.5)) / (F(C0) + F(0.5)))
    assert np.all(np.abs(p.echo_frequency_hz[0] / fe - 1) <= 4 * EPS)
    A_tx = rq.effective_aperture(10.0, C0 / 2.4e9)
    rel = p.effective_aperture_m2[0] / A_tx - 1
    assert np.all(np.abs(rel - 4 * 0.5 / C0) <= 16 * EPS)                              # (c+v)^2/(c-v)^2 - 1 ~ 4v/c
    # sawtooth, stationary at 10 m: f_tx - f_echo = S tau, A_e0 ratio 1 + 2 S tau / f (P14)
    spec = TS(10.0)
    t = np.array([0.0031, 0.0123])
    r = s3.simulate(_cfg(SAW, [spec]), t)
    p = rx.port_quantities(r, _ant(10.0))
    for k_, tk in enumerate(t):
        fe = _f_echo(SAW, spec, tk)
        assert abs(p.echo_frequency_hz[0, k_] - fe) <= p.echo_frequency_error_hz[0, k_]
        A_e = rq.effective_aperture(10.0, C0 / fe)
        assert math.isclose(p.effective_aperture_m2[0, k_], A_e, rel_tol=16 * EPS)
        ratio = p.effective_aperture_m2[0, k_] / rq.effective_aperture(10.0, C0 / r.tx_frequency_hz[k_]) - 1
        S, tau = 505e6 / 20e-3, 20.0 / C0
        assert math.isclose(ratio, 2 * S * tau / fe, rel_tol=1e-5)                       # ~1.4e-6 at 2.4 GHz


# --------------------------------------------------------------------------- T8
def test_t8_available_delivered_and_the_q_factors():
    t0, t = _tq(SAW, 1.0e3, M5.X_IN["SAW"])
    r = s3.simulate(_cfg(SAW, _five(t0)), t)
    base = rx.port_quantities(r, _ant(10.0))
    q = rx.port_quantities(r, _ant(10.0, mismatch=0.9, polarization=0.5))
    A = base.effective_aperture_m2
    assert np.all(np.abs(q.delivered_power_w / (0.45 * r.power_densities * A) - 1) <= 64 * EPS)        # P11
    assert np.all(np.abs(q.available_power_w / (0.5 * r.power_densities * A) - 1) <= 64 * EPS)
    assert np.all(np.abs(np.abs(q.delivered_phasor) / np.abs(base.available_phasor) - math.sqrt(0.45)) <= 64 * EPS)
    assert np.all(np.abs(q.coherent_delivered_power_w / (0.9 * q.coherent_available_power_w) - 1) <= 64 * EPS)
    assert np.array_equal(base.delivered_power_w, base.available_power_w)
    m0 = rx.port_quantities(r, _ant(10.0, mismatch=0.0))
    assert np.all(m0.delivered_power_w == 0) and np.all(m0.delivered_phasor == 0)                      # P12
    assert np.all(m0.delivered_phasor_error_bound == 0) and np.all(m0.coherent_delivered_power_w == 0)
    assert np.array_equal(m0.available_phasor, base.available_phasor)
    assert np.array_equal(m0.available_power_w, base.available_power_w)
    p0 = rx.port_quantities(r, _ant(10.0, polarization=0.0))
    for f in ("available_power_w", "delivered_power_w", "available_phasor", "delivered_phasor",
              "available_phasor_error_bound", "delivered_phasor_error_bound", "coherent_available_power_w"):
        assert np.all(getattr(p0, f) == 0), f
    assert np.array_equal(p0.effective_aperture_m2, A) and np.all(p0.available_aperture_m2 == 0)


# --------------------------------------------------------------------------- T9
def test_t9_richards_2_8_identity_and_domain():
    lam = C0 / 2.4e9
    same = rx.ReceiveAntennaConfig.same_as_tx(M3.ANT, f_ref_hz=2.4e9, aperture_size_m=D_TX)
    for R, Pref in ((10.0, 9.036741e-8), (1.5, 1.785035e-4)):
        r = s3.simulate(_cfg(CW24, [TS(R)]), np.array([0.0031]))
        p = rx.port_quantities(r, same, tx_aperture_size_m=D_TX)
        closed = r.eirp_w * 80.0 * lam * lam / (FOUR_PI ** 3 * R ** 4)
        assert math.isclose(p.available_power_w[0, 0], closed, rel_tol=64 * EPS)                     # P6, P7
        assert math.isclose(p.available_power_w[0, 0], Pref, rel_tol=1e-6)
        assert math.isclose(p.available_power_w[0, 0],
                            rq.received_power_same_antenna(r.eirp_w / 80.0, 80.0, lam, 1.0, R), rel_tol=64 * EPS)
        assert p.available_power_w[0, 0] < r.eirp_w / 80.0                                           # P_r < P_t
        assert bool(p.out_of_domain[0, 0]) == (R == 1.5)
    r = s3.simulate(_cfg(CW24, [TS(10.0)]), np.array([0.0031]))
    p = rx.port_quantities(r, _ant(10.0))
    assert math.isclose(p.available_power_w[0, 0], 1.129593e-8, rel_tol=1e-6)                         # P5
    assert math.isclose(r.power_densities[0, 0], 9.097305e-7, rel_tol=1e-6)                          # P4


# --------------------------------------------------------------------------- T10
def test_t10_sweep_behaviour_of_the_two_laws():
    spec = TS(10.0)
    tau = float(F(20) / F(C0))
    n = 3
    T = SAW.T_rep
    t = np.array([n * T + tau + 1e-6, (n + 1) * T + tau - 1e-6, (n + 1) * T + tau + 1e-6])
    r = s3.simulate(_cfg(SAW, [spec]), t)
    pa = rx.port_quantities(r, _ant(10.0))
    fe = [_f_echo(SAW, spec, tk) for tk in t]
    P = pa.available_power_w[0]
    assert math.isclose(P[1] / P[0] * (r.power_densities[0, 0] / r.power_densities[0, 1]),
                        (fe[0] / fe[1]) ** 2, rel_tol=64 * EPS)
    assert math.isclose(P[0] / P[1] * (r.power_densities[0, 1] / r.power_densities[0, 0]), 1.52561, rel_tol=1e-3)
    assert math.isclose(P[2] / P[1] * (r.power_densities[0, 1] / r.power_densities[0, 2]), 1.52561, rel_tol=1e-3)
    pb = rx.port_quantities(r, _ant(10.0, law="constant_aperture"))                                   # P9
    ratio = pb.available_power_w[0] / r.power_densities[0]
    assert np.max(ratio) / np.min(ratio) - 1 <= 4 * EPS


# --------------------------------------------------------------------------- T11
def test_t11_two_target_coherent_range():
    t = np.linspace(0.0031, 0.0032, 7)
    r = s3.simulate(_cfg(CW24, [TS(8.0), TS(10.0, 0.0, cmath.exp(0.3j))]), t)
    p = rx.port_quantities(r, _ant(10.0))
    P1, P2 = p.available_power_w[:, 0]
    assert math.isclose(P1, 2.7577944e-8, rel_tol=1e-6) and math.isclose(P2, 1.1295926e-8, rel_tol=1e-6)
    lo, hi = (math.sqrt(P1) - math.sqrt(P2)) ** 2, (math.sqrt(P1) + math.sqrt(P2)) ** 2
    assert math.isclose(lo, 3.5741e-9, rel_tol=1e-4) and math.isclose(hi, 7.4174e-8, rel_tol=1e-4)    # P10
    assert np.all(p.coherent_available_power_w >= lo * (1 - 64 * EPS))
    assert np.all(p.coherent_available_power_w <= hi * (1 + 64 * EPS))
    d = p.coherent_available_power_w - p.incoherent_available_power_w
    assert np.allclose(p.interference_available_w, d, rtol=0, atol=64 * EPS * hi)


# --------------------------------------------------------------------------- T12
def test_t12_per_target_scaling_before_summation_reset_window():
    specs = [TS(8.0), TS(10.0, 0.0, cmath.exp(1.1j))]
    t1, t2 = float(F(16) / F(C0)), float(F(20) / F(C0))
    n = 5
    tk = n * SAW.T_rep + 0.5 * (t1 + t2)                     # t - tau1 just after the reset, t - tau2 just before
    r = s3.simulate(_cfg(SAW, specs), np.array([tk]))
    assert not r.uncertain[0]
    p = rx.port_quantities(r, _ant(10.0))
    fe = p.echo_frequency_hz[:, 0]
    assert fe[0] < 2.1476e9 and fe[1] > 2.652e9
    A = p.effective_aperture_m2[:, 0]
    assert math.isclose(A[0] / A[1], 1.52561, rel_tol=1e-4)
    ex = _b_oracle(SAW, specs, tk, "vco", 10.0)
    eb = p.available_phasor_error_bound[0]
    assert abs(complex(p.available_phasor[0]) - ex) <= eb
    kbar = float(np.mean(np.sqrt(p.available_aperture_m2[:, 0])))
    assert abs(kbar * complex(r.phasor[0]) - ex) > 100 * eb                                            # P15


# --------------------------------------------------------------------------- T13
def test_t13_adversarial_bound_composition():
    k = np.array([[1.0], [100.0]])
    a = np.array([[1.0], [1.0]])
    eb_z = np.array([1e-3])
    zero = np.zeros((2, 1))
    b = rx.scaled_phasor_bound(k, a, eb_z, zero, 2)
    # Stage 3 bound concentrated on the large-k target: true scaled error 100 * 1e-3; a mean form gives 50.5e-3
    assert b[0] >= 100 * 1e-3
    b = rx.scaled_phasor_bound(k, np.array([[2.0], [1.0]]), np.array([0.0]), np.array([[1e-6], [0.0]]), 2)
    assert b[0] >= 2e-6
    b = rx.scaled_phasor_bound(np.zeros((2, 1)), a, eb_z, zero, 2)
    assert b[0] == 0.0
    b = rx.scaled_phasor_bound(np.zeros((0, 1)), np.zeros((0, 1)), np.array([0.0]), np.zeros((0, 1)), 0)
    assert b[0] == 0.0


# --------------------------------------------------------------------------- T14
@pytest.mark.parametrize("w,model", WAVES)
def test_t14_echo_frequency_error_bound(w, model):
    for t0 in (0.0, 1.0e3, 1.0e5):
        t0, t = _tq(w, t0, M5.X_IN[M5._key(w)])
        specs = _five(t0)
        p = rx.port_quantities(s3.simulate(_cfg(w, specs, phase_model=model), t), _ant())
        for i, s in enumerate(specs):
            for k_, tk in enumerate(t):
                fe = _f_echo(w, s, tk, model)
                assert abs(p.echo_frequency_hz[i, k_] - fe) <= p.echo_frequency_error_hz[i, k_], (t0, i, tk)
                assert p.echo_frequency_error_hz[i, k_] <= 1e-6 * fe                    # not vacuous


# --------------------------------------------------------------------------- T15
def _uncertain_instants(w, spec, n):
    tau = float(F(2) * F(spec.range_m) / F(C0))
    T = w.T_step if isinstance(w, wf.SteppedFrequencyWaveform) else w.T_rep
    c = n * T + tau
    return np.array([c + d * EPS * c for d in range(-40, 41)] + [n * T + 0.4 * T])


@pytest.mark.parametrize("w", [SAW, SFCW])
@pytest.mark.parametrize("law", ["constant_gain", "constant_aperture"])
def test_t15_masks_propagate_and_inputs_unchanged(w, law):
    spec = TS(10.0)
    t = _uncertain_instants(w, spec, 50)
    r = s3.simulate(_cfg(w, [spec]), t)
    assert np.any(r.uncertain) and not r.uncertain[-1]                                   # precondition
    keep = {f: np.array(getattr(r, f), copy=True) for f in ("phasor", "amplitudes", "power_densities",
                                                            "frequency_offsets_hz", "error_bound")}
    p = rx.port_quantities(r, _ant(10.0, law=law))
    u = r.uncertain
    for f in ("echo_frequency_hz", "effective_aperture_m2", "available_power_w", "delivered_power_w"):
        assert np.all(np.isnan(getattr(p, f)[0][u])) and np.all(np.isfinite(getattr(p, f)[0][~u])), f
    for f in ("available_phasor", "delivered_phasor", "available_phasor_error_bound", "delivered_phasor_error_bound",
              "coherent_available_power_w"):
        assert np.all(np.isnan(getattr(p, f)[u])) and np.all(np.isfinite(getattr(p, f)[~u])), f
    assert p.stage3 is r and np.array_equal(p.uncertain, r.uncertain)
    for f, v in keep.items():
        assert np.array_equal(getattr(r, f), v, equal_nan=True), f
    # stop-and-hop: Stage 3 masks the amplitudes too; nothing is repaired
    rs = s3.simulate(_cfg(w, [TS(10.0, 0.5)], delay_model="stop_and_hop"), t)
    ps = rx.port_quantities(rs, _ant(10.0, law=law))
    assert np.all(np.isnan(ps.available_power_w[0][rs.uncertain]))


# --------------------------------------------------------------------------- T16
def test_t16_far_field_indicators():
    ant = _ant(10.0, aperture_size_m=D_RX)
    r = s3.simulate(_cfg(SAW, [TS(1.5), TS(10.0, 0.5)]), np.array([0.0031, 0.0123]))
    p = rx.port_quantities(r, ant, tx_aperture_size_m=D_TX)
    for i, v in enumerate((0.0, 0.5)):
        f_hi = float(F(SAW.f_max) * (F(C0) + F(v)) / (F(C0) - F(v)))
        assert math.isclose(p.far_field_threshold_tx_m[i], rq.far_field_distance(D_TX, C0 / f_hi), rel_tol=4 * EPS)
        assert math.isclose(p.far_field_threshold_rx_m[i], rq.far_field_distance(D_RX, C0 / f_hi), rel_tol=4 * EPS)
    assert math.isclose(p.far_field_threshold_tx_m[0], 6.3704, rel_tol=1e-4)                        # P13
    assert math.isclose(p.far_field_threshold_rx_m[0], 2 * D_RX ** 2 / (C0 / SAW.f_max), rel_tol=4 * EPS)
    assert math.isclose(p.far_field_threshold_rx_m[0], 0.8564, rel_tol=1e-3)
    assert np.all(~p.far_field_tx[0]) and np.all(p.far_field_rx[0]) and np.all(p.out_of_domain[0])
    assert np.all(p.far_field_tx[1]) and np.all(p.far_field_rx[1]) and not np.any(p.out_of_domain[1])
    assert p.domain_evaluated["far_field_tx"] and p.domain_evaluated["far_field_rx"]
    # not declared: NOT EVALUATED, never "satisfied"
    q = rx.port_quantities(r, _ant(10.0))
    assert q.far_field_tx is None and q.far_field_rx is None and q.far_field_threshold_tx_m is None
    assert not q.domain_evaluated["far_field_tx"] and not q.domain_evaluated["far_field_rx"]
    assert not np.any(q.out_of_domain)
    # boundary, CW stationary
    thr = rq.far_field_distance(D_TX, C0 / 2.4e9)
    for R, inside in ((thr * (1 - 1e-9), False), (thr * (1 + 1e-9), True)):
        rr = s3.simulate(_cfg(CW24, [TS(R)]), np.array([0.0031]))
        pp = rx.port_quantities(rr, _ant(10.0), tx_aperture_size_m=D_TX)
        assert bool(pp.far_field_tx[0, 0]) is inside and bool(pp.out_of_domain[0, 0]) is (not inside)
    with pytest.raises(ValueError):
        rx.port_quantities(r, ant, tx_aperture_size_m=-0.1)
    with pytest.raises(ValueError):
        rx.port_quantities(r, ant, tx_aperture_size_m=0.5, tx_aperture_size_source="GUESSED")


# --------------------------------------------------------------------------- T17
def _mem(w, ta, t, spec=TS(10.0)):
    r = s3.simulate(_cfg(w, [spec]), np.asarray(t, dtype=float))
    return rx.port_quantities(r, _ant(10.0, memory_s=ta))


def test_t17_antenna_memory_indicator():
    tau = float(F(20) / F(C0))
    ta = 1e-9
    n = 3
    # sawtooth without idle: jump at every repetition start
    T = SAW.T_rep
    t = [n * T + tau + 0.5e-9, n * T + tau + 2e-9, n * T + tau - 0.5e-9, n * T + 0.4 * T]
    p = _mem(SAW, ta, t)
    assert list(p.antenna_memory_flag[0]) == [True, False, False, False]
    assert list(p.out_of_domain[0]) == [True, False, False, False] and p.domain_evaluated["antenna_memory"]
    t = [1.0e3 + tau + 0.5e-9 for _ in range(1)]
    t = [math.floor(1.0e3 / T) * T + tau + 0.5e-9, math.floor(1.0e3 / T) * T + tau + 3e-9]
    assert list(_mem(SAW, ta, t).antenna_memory_flag[0]) == [True, False]
    # sawtooth with idle: jump at the ramp end (T_c), none at the idle -> ramp transition
    Tc, Ti = 2.0 ** -6, 2.0 ** -8
    Tr = Tc + Ti
    t = [n * Tr + Tc + tau + 0.5e-9, n * Tr + tau + 0.5e-9, n * Tr + Tc + tau + 2e-9]
    assert list(_mem(SAW_IDLE, ta, t).antenna_memory_flag[0]) == [True, False, False]
    # SFCW: every step
    Ts = SFCW.T_step
    t = [37 * Ts + tau + 0.5e-9, 37 * Ts + tau + 2e-9, 100 * Ts + tau + 0.5e-9, 37.5 * Ts]
    assert list(_mem(SFCW, ta, t).antenna_memory_flag[0]) == [True, False, True, False]
    # triangle and CW: no jumps, never flagged
    t = [n * TRI.T_rep + TRI.cfg.Tc + tau + d for d in (-1e-9, 0.5e-9, 2e-9)] + [n * TRI.T_rep + tau + 0.5e-9]
    assert not np.any(_mem(TRI, ta, t).antenna_memory_flag)
    assert not np.any(_mem(CW24, ta, [0.0031, 0.5]).antenna_memory_flag)
    # moving target: the window follows the target's own delay
    sp = TS(10.0, 0.5, 1.0, 1.0, n * T)                         # R = 10 m at the repetition start
    tau_m = float(F(2) * F(10.0) / (F(C0) + F(0.5)))            # range drift over ~67 ns: ~1e-16 s, negligible
    assert list(_mem(SAW, ta, [n * T + tau_m + 0.5e-9, n * T + tau_m + 2e-9], sp).antenna_memory_flag[0]) == \
        [True, False]
    # refusals: window not below half the shortest segment / J / (4 S)
    with pytest.raises(ValueError):
        _mem(SAW_IDLE, 2.0e-3, [0.0031])
    with pytest.raises(ValueError):
        _mem(SFCW, 0.15e-3, [0.0031])
    with pytest.raises(ValueError):
        _mem(SAW, 6.0e-3, [0.0031])
    # not declared
    p = rx.port_quantities(s3.simulate(_cfg(SAW, [TS(10.0)]), np.array([0.0031])), _ant(10.0))
    assert p.antenna_memory_flag is None and not p.domain_evaluated["antenna_memory"]


# --------------------------------------------------------------------------- T18
def test_t18_propagation_speed_reaches_the_wavelength():
    c = 2.0e8
    r = s3.simulate(_cfg(CW24, [TS(10.0)], c=c), np.array([0.0031]))
    p = rx.port_quantities(r, _ant(10.0))
    assert math.isclose(p.wavelength_m[0, 0], c / 2.4e9, rel_tol=2 * EPS)
    assert math.isclose(p.effective_aperture_m2[0, 0], rq.effective_aperture(10.0, c / 2.4e9), rel_tol=16 * EPS)
    pb = rx.port_quantities(r, _ant(10.0, law="constant_aperture"))
    assert math.isclose(pb.effective_aperture_m2[0, 0], rq.effective_aperture(10.0, c / 2.4e9), rel_tol=16 * EPS)


# --------------------------------------------------------------------------- T19
def test_t19_metadata_units_read_only():
    r = s3.simulate(_cfg(SAW, [TS(10.0), TS(8.0)]), np.array([0.0031, 0.0123]))
    p = rx.port_quantities(r, _ant(10.0))
    assert p.label == "SYNTHETIC"
    assert "NOT" in p.scope and "IF" in p.scope and "mixer" in p.scope
    for f in ("echo_frequency_hz", "effective_aperture_m2", "available_power_w", "delivered_power_w",
              "available_phasor", "delivered_phasor", "available_phasor_error_bound", "incident_power_density_w_m2"):
        assert f in p.units, f
        arr = getattr(p, f)
        with pytest.raises(ValueError):
            arr[..., 0] = 0
    assert p.units["available_phasor"].startswith("W^0.5") and p.units["effective_aperture_m2"] == "m^2"
    assert p.units["available_power_w"] == "W" and p.units["incident_power_density_w_m2"] == "W/m^2"
    assert isinstance(p.provenance, dict) and p.provenance
    assert isinstance(p.quasi_stationary, dict) and isinstance(p.conventions, dict)
    qs = p.quasi_stationary
    assert math.isclose(qs["local_bandwidth_hz"], 158902.4858, rel_tol=1e-8)                          # P16
    assert math.isclose(qs["relative_aperture_change_f_min"], 1.4799e-4, rel_tol=1e-4)


# --------------------------------------------------------------------------- T20
STAGE_FILES = {
    "stage-1-complete": ["fmcwsim/waveform.py"],
    "stage-2-complete": ["fmcwsim/waveform.py", "fmcwsim/transmitter.py", "fmcwsim/antenna.py",
                         "fmcwsim/tx_chain.py", "fmcwsim/provenance.py"],
    "stage-3-complete": ["fmcwsim/target.py", "fmcwsim/radar_equation.py", "fmcwsim/moving_target.py",
                         "fmcwsim/multi_target.py", "fmcwsim/moving_scene.py", "fmcwsim/stage3.py"],
}


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
@pytest.mark.parametrize("tag", sorted(STAGE_FILES))
def test_t20_accepted_stage_modules_unchanged(tag):
    root = Path(__file__).resolve().parents[1]
    if subprocess.run(["git", "rev-parse", "--verify", "-q", tag], cwd=root, capture_output=True).returncode != 0:
        pytest.skip(f"tag {tag} not present in this checkout")
    d = subprocess.run(["git", "diff", "--quiet", tag, "--"] + STAGE_FILES[tag], cwd=root)
    assert d.returncode == 0, f"accepted modules changed since {tag}"


# --------------------------------------------------------------------------- T21 (added AFTER the mutation run)
@pytest.mark.parametrize("w", [SAW, TRI, SFCW, CW24])
def test_t21_port_bound_wiring_includes_the_echo_frequency_term(w):
    """Added after mutant M13 (dk term dropped in port_quantities) survived: the port bound must equal the section-3
    composition with dk = k df / (f - df) (law (a)), the dk recomputed here from the reported echo frequency and its
    error. A wiring test, not an accuracy test."""
    t0, t = _tq(w, 1.0e5, M5.X_IN["SFCW" if w is SFCW else "SAW"])
    r = s3.simulate(_cfg(w, _five(t0)), t)
    p = rx.port_quantities(r, _ant(10.0))
    k = np.sqrt(p.available_aperture_m2)
    f, df = p.echo_frequency_hz, p.echo_frequency_error_hz
    dk = (C0 / f) * math.sqrt(10.0 / FOUR_PI) * df / (f - df)
    ref = rx.scaled_phasor_bound(k, r.amplitudes, r.error_bound, dk, 5)
    assert np.allclose(p.available_phasor_error_bound, ref, rtol=1e-12, atol=0)
    assert np.all(rx.scaled_phasor_bound(k, r.amplitudes, r.error_bound, 0 * dk, 5) < p.available_phasor_error_bound)


# --------------------------------------------------------------------------- T22, T23 (added in the 4.1 resolution)
def test_t22_far_field_floor_and_defined_instants():
    """Review R4.1-01: a small declared aperture must not certify 'far field' at R < 10 lambda (project convention).
    Review R4.1-02: refused (NaN range) and non-finite instants are not 'out of domain'; domain_defined says so."""
    lam_hi = C0 / SAW.f_max
    r = s3.simulate(_cfg(SAW, [TS(0.10), TS(12.0 * lam_hi)]), np.array([0.0031]))
    p = rx.port_quantities(r, _ant(10.0, aperture_size_m=0.05), tx_aperture_size_m=0.05)
    assert p.far_field_threshold_rx_m[0] < 0.10                                  # 2 d^2 / lambda alone would pass
    assert math.isclose(p.far_field_min_range_m[0], 10.0 * lam_hi, rel_tol=4 * EPS)
    assert not p.far_field_rx[0, 0] and not p.far_field_tx[0, 0] and p.out_of_domain[0, 0]
    assert p.far_field_rx[1, 0] and p.far_field_tx[1, 0] and not p.out_of_domain[1, 0]
    q = rx.port_quantities(r, _ant(10.0))
    assert q.far_field_min_range_m is None
    # non-finite instants: no value, not "out of domain"
    rc = s3.simulate(_cfg(CW24, [TS(1.5)]), np.array([0.0031, np.nan, np.inf]))
    pc = rx.port_quantities(rc, _ant(10.0, aperture_size_m=D_RX), tx_aperture_size_m=D_TX)
    assert list(pc.domain_defined[0]) == [True, False, False]
    assert list(pc.out_of_domain[0]) == [True, False, False]
    # stop-and-hop: Stage 3 refuses the range at uncertain instants
    t = _uncertain_instants(SAW, TS(10.0), 50)
    rs = s3.simulate(_cfg(SAW, [TS(10.0, 0.5)], delay_model="stop_and_hop"), t)
    ps = rx.port_quantities(rs, _ant(10.0, aperture_size_m=D_RX), tx_aperture_size_m=D_TX)
    nan_r = np.isnan(rs.reflection_ranges_m[0])
    assert np.all(~ps.domain_defined[0][nan_r]) and np.all(~ps.out_of_domain[0][nan_r])
    assert np.all(ps.domain_defined[0][~rs.uncertain])


@pytest.mark.parametrize("w", [SAW, SAW_IDLE, SFCW])
def test_t23_memory_window_fast_approaching_target(w):
    """Review R4.1-03: the reception-time window maps to an emission-time window longer by (c+|v|)/(c-|v|) for an
    approaching target; just before tau_a after the jump the instant must be flagged. Exact reception instant of the
    jump from Fractions: t_j - tau(t_j) = jump, tau = 2 R(t) / (c + v), R(t) = R0 + v (t - t_ref)."""
    v, R0, ta = -3.0e6, 1.0e4, 1.0e-6
    if isinstance(w, wf.SteppedFrequencyWaveform):
        jump = F(37) * F(w.T_step)
    elif w is SAW_IDLE:
        jump = 3 * F(w.T_rep) + F(w.cfg.Tc)
    else:
        jump = 3 * F(w.T_rep)
    spec = TS(R0, v, 1.0, 1.0, float(jump))
    u = 2 * F(R0) / (F(C0) - F(v))                     # t_j - jump
    tj = jump + u
    assert tj - 2 * (F(R0) + F(v) * (tj - jump)) / (F(C0) + F(v)) == jump
    t = np.array([float(tj + F(a) * F(ta)) for a in (0.5, 0.99, 1.2)])
    p = _mem(w, ta, t, spec)
    assert list(p.antenna_memory_flag[0]) == [True, True, False]
