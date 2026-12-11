"""Increment 4.2 — receiver-port voltage and ideal linear receive chain (SYNTHETIC).
Predictions P1-P16 and tests T1-T23 of docs/reviews/4.2_rx_chain_validation.md (pre-registered, committed before
fmcwsim/rx_chain.py existed). Oracles independent of fmcwsim.rx_chain:
  * Decimal (40 digits) for square roots, powers of ten and cos/sin (Taylor series written here);
  * the reviewed 4.1 oracle _b_oracle (exact Stage 3 rationals; independent of receiver.py) for the port phasor;
  * closed forms with plain math.
Absolute (independent) oracles: T2, T3, T5, T11, T17, T18, T19, and the Decimal anchors added to T7 and T12.
Metamorphic relations between module outputs: T6-T10, T12, T13, T20 (anchored by T3 and T17). (Review 4.2 R4.2-06:
the earlier sentence "No test compares the module with itself" was false as written.)
T24-T26 were added by the resolution of review 4.2 (R4.2-01, R4.2-02, R4.2-12)."""
import cmath
import math
import subprocess
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest

import test_nb_b2_moving_scene as M5
import test_nb_b2_moving_target as M3
import test_nb_b3_receive_antenna as R41
from fmcwsim import provenance as pv
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import stage3 as s3

getcontext().prec = 40
EPS, C0 = M3.EPS, M3.C0
SAW, TRI, SFCW, CW = M3.SAW, M3.TRI, M3.SFCW, M3.CW
CW24 = R41.CW24
WAVES = M5.WAVES
TS = s3.TargetSpec
D_TX, D_RX = R41.D_TX, R41.D_RX
D = Decimal


# ----------------------------------------------------------------------------- independent Decimal oracles
def _dsqrt(x):
    return D(x).sqrt()


def _dpow10(x):
    """10**x for a float x, 40 digits (Decimal power with a non-integral exponent)."""
    return D(10) ** D(x)


def _dpi():
    getcontext().prec += 5
    # Machin: pi = 16 atan(1/5) - 4 atan(1/239)
    def atan_inv(n):
        x, n2, s, k, term = D(1) / n, D(n) * n, D(0), 0, D(1) / n
        while True:
            t = term / (2 * k + 1)
            if t == 0:
                break
            s += t if k % 2 == 0 else -t
            term /= n2
            k += 1
        return s
    p = 16 * atan_inv(5) - 4 * atan_inv(239)
    getcontext().prec -= 5
    return +p


def _dcos_sin(theta):
    """cos and sin of a float theta (|theta| <= 2 pi) by Taylor series in Decimal."""
    x = D(theta)
    c, s, term, k = D(0), D(0), D(1), 0
    while True:
        if k % 4 == 0:
            c += term
        elif k % 4 == 1:
            s += term
        elif k % 4 == 2:
            c -= term
        else:
            s -= term
        k += 1
        term = term * x / k
        if abs(term) < D(10) ** -45 and k > 4:
            break
    return c, s


def _stage_factor(G, R_in, R_out, theta):
    """Exact model factor sqrt(G R_out / R_in) e^{-j theta} of float inputs, as Decimal (re, im)."""
    s = (D(G) * D(R_out) / D(R_in)).sqrt()
    c_, s_ = _dcos_sin(theta)
    return s * c_, -s * s_


def _cmul(a, b):
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def _cabs(a):
    return (a[0] * a[0] + a[1] * a[1]).sqrt()


def _dc(z):
    return D(float(z.real)), D(float(z.imag))


def _err(zc, ex):
    """|zc - ex| in Decimal, zc a Python/numpy complex, ex a Decimal pair."""
    return _cabs((D(float(zc.real)) - ex[0], D(float(zc.imag)) - ex[1]))


# ----------------------------------------------------------------------------- scenes
def _port(w=SAW, specs=(TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))), t=(0.0031,), ant=None, model=None, **kw):
    r = s3.simulate(R41._cfg(w, specs, phase_model=model) if model else R41._cfg(w, specs), np.asarray(t, float))
    return rx.port_quantities(r, ant if ant is not None else R41._ant(10.0), **kw)


def _chain(*stages, R=50.0):
    return rc.ReceiverChainConfig(reference_impedance_ohm=R, stages=tuple(stages))


EX = rc.RxStage


def _rel(a, b):
    return np.abs(np.asarray(a) / np.asarray(b) - 1.0)


# ----------------------------------------------------------------------------- T1
def test_t1_config_validation_from_db_and_no_delay():
    for bad in (dict(gain=0.0), dict(gain=-1.0), dict(gain=float("nan")), dict(gain=float("inf")),
                dict(gain=1.0, r_out_ohm=0.0), dict(gain=1.0, r_out_ohm=-50.0), dict(gain=1.0, r_out_ohm=float("inf")),
                dict(gain=1.0, insertion_phase_rad=7.0), dict(gain=1.0, insertion_phase_rad=float("nan")),
                dict(gain=1.0 + 1.0j)):
        with pytest.raises((ValueError, TypeError)):
            rc.RxStage("x", **bad)
    for R in (0.0, -50.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            rc.ReceiverChainConfig(reference_impedance_ohm=R)
    with pytest.raises(TypeError):
        rc.ReceiverChainConfig(stages=("not a stage",))
    with pytest.raises(TypeError):
        rc.ReceiverChainConfig(50.0, (), 1e-9)                    # no delay parameter exists
    with pytest.raises(TypeError):
        rc.ReceiverChainConfig(reference_impedance_ohm=50.0, delay_s=1e-9)
    assert rc.RxStage.from_db("lna", 20.0).gain == 100.0
    assert rc.RxStage.from_db("x", 10.0).gain == 10.0
    g3 = rc.RxStage.from_db("cable", -3.0).gain
    assert abs(D(g3) / _dpow10(-0.3) - 1) <= 4 * D(EPS)
    for gdb in (-3.0, 0.0, 17.3, 60.0, -40.0):
        assert abs(rc.RxStage.from_db("x", gdb).gain_db - gdb) <= 1e-12 * max(1.0, abs(gdb))
    assert rc.RxStage("x", 100.0).gain_db == 20.0
    st = rc.RxStage("x", 2.0, None, 1.0)
    assert st.r_out_ohm is None and st.insertion_phase_rad == 1.0
    ch = _chain(EX("a", 10.0, 75.0), EX("b", 0.5), EX("c", 2.0, 200.0, -0.25))
    assert ch.impedances_ohm == (50.0, 75.0, 75.0, 200.0) and ch.output_impedance_ohm == 200.0
    assert abs(ch.total_gain - 10.0) <= 4 * EPS * 10 and abs(ch.total_gain_db - 10.0) <= 1e-12
    assert ch.total_insertion_phase_rad == -0.25
    assert _chain().total_gain == 1.0 and _chain().output_impedance_ohm == 50.0 and _chain().stages == ()


# ----------------------------------------------------------------------------- T2
def test_t2_helpers_and_plan_value():
    for P, R in ((1.78504e-4, 50.0), (1.405146883985886e-08, 75.0), (3.7e-21, 1.0e-3), (0.0, 50.0)):
        v = rc.power_to_peak_voltage(P, R)
        ex = (2 * D(P) * D(R)).sqrt()
        assert (v == 0.0 and ex == 0) or abs(D(v) / ex - 1) <= 2 * D(EPS)
        r = rc.peak_to_rms(v)
        assert (r == 0.0 and v == 0.0) or abs(D(r) / (D(v) / D(2).sqrt()) - 1) <= 2 * D(EPS)
    v = rc.power_to_peak_voltage(1.78504e-4, 50.0)
    # First run (record 4.2 section 11.1): the pre-registered literal "0.09447327" FAILED; it was a truncation of the
    # exact 0.094473276644774 (rounds to 0.09447328). Literal corrected and an exact Decimal check added.
    assert f"{v:.8f}" == "0.13360539" and f"{rc.peak_to_rms(v):.8f}" == "0.09447328"
    assert abs(D(rc.peak_to_rms(v)) / (D(1.78504e-4) * D(50)).sqrt() - 1) <= 4 * D(EPS)
    arr = rc.power_to_peak_voltage(np.array([1e-8, np.nan]), 50.0)
    assert np.isnan(arr[1]) and math.isclose(arr[0], math.sqrt(1e-6), rel_tol=4 * EPS)
    with pytest.raises(ValueError):
        rc.power_to_peak_voltage(1.0, 0.0)
    with pytest.raises(ValueError):
        rc.power_to_peak_voltage(-1.0, 50.0)


# ----------------------------------------------------------------------------- T3
@pytest.mark.parametrize("w,model", WAVES)
def test_t3_port_voltage_against_independent_oracle(w, model):
    qm = 0.81
    for t0 in (0.0, 1.0e3):
        t0, t = R41._tq(w, t0, M5.X_IN[M5._key(w)])
        specs = R41._five(t0)
        r = s3.simulate(R41._cfg(w, specs, phase_model=model), t)
        p = rx.port_quantities(r, R41._ant(10.0, mismatch=qm))
        for R in (50.0, 75.0):
            res = rc.receive_chain(p, _chain(R=R))
            for k, tk in enumerate(t):
                b_ex = R41._b_oracle(w, specs, tk, model, 10.0)           # available, exact rationals
                ex = complex(math.sqrt(R * qm) * b_ex.real, math.sqrt(R * qm) * b_ex.imag)
                tol = res.port_voltage_error_bound_v[k] + 8 * EPS * abs(ex)
                assert abs(complex(res.port_voltage_phasor_v[k]) - ex) <= tol, (t0, k, R)
            assert np.array_equal(res.output_voltage_phasor_v, res.port_voltage_phasor_v)


# ----------------------------------------------------------------------------- T4
@pytest.mark.parametrize("w,model", WAVES)
def test_t4_power_peak_rms_identities(w, model):
    t0, t = R41._tq(w, 1.0e3, M5.X_IN[M5._key(w)])
    p = _port(w, R41._five(t0), t, R41._ant(10.0, mismatch=0.64), model=model)
    for R in (50.0, 75.0, 1.0e-3, 1.0e4):
        res = rc.receive_chain(p, _chain(R=R))
        Vp, Vr = res.port_voltage_peak_v, res.port_voltage_rms_v
        assert np.all(_rel(Vp * Vp / (2 * R), p.coherent_delivered_power_w) <= 16 * EPS)
        assert np.all(_rel(Vr * math.sqrt(2.0), Vp) <= 4 * EPS)
        assert np.all(_rel(Vr * Vr / R, p.coherent_delivered_power_w) <= 16 * EPS)
        assert np.all(_rel(res.port_power_w, p.coherent_delivered_power_w) <= 16 * EPS)
        assert np.all(_rel(Vp, np.abs(res.port_voltage_phasor_v)) <= 2 * EPS)


# ----------------------------------------------------------------------------- T5
def test_t5_example_numbers():
    p = _port(ant=rx.ReceiveAntennaConfig(10.0, 2.4e9, "constant_gain"))
    assert f"{p.coherent_delivered_power_w[0]:.7e}" == "1.4051469e-08"
    r50 = rc.receive_chain(p, _chain(R=50.0))
    r75 = rc.receive_chain(p, _chain(R=75.0))
    assert f"{r50.port_voltage_peak_v[0]:.7e}" == "1.1853889e-03"
    assert f"{r50.port_voltage_rms_v[0]:.7e}" == "8.3819654e-04"
    assert [f"{x:.7e}" for x in r50.target_port_voltage_peak_v[:, 0]] == ["1.7899583e-03", "1.1462306e-03"]
    assert f"{r75.port_voltage_peak_v[0]:.7e}" == "1.4517990e-03"


# ----------------------------------------------------------------------------- T6
def test_t6_gain_and_loss_scale_power_and_voltage_correctly():
    p = _port(t=(0.0031, 0.0123))
    v0 = rc.receive_chain(p, _chain()).port_voltage_phasor_v
    P0 = p.coherent_delivered_power_w
    g20 = rc.receive_chain(p, _chain(EX.from_db("lna", 20.0)))
    assert np.all(_rel(np.abs(g20.output_voltage_phasor_v), 10.0 * np.abs(v0)) <= 16 * EPS)
    assert np.all(_rel(g20.output_power_w, 100.0 * P0) <= 16 * EPS)
    l3 = rc.receive_chain(p, _chain(EX.from_db("cable", -3.0)))
    pr, vr = float(_dpow10(-0.3)), float(_dpow10(-0.15))
    assert f"{pr:.8f}" == "0.50118723" and f"{vr:.8f}" == "0.70794578"
    assert np.all(_rel(l3.output_power_w, pr * P0) <= 16 * EPS)
    assert np.all(_rel(np.abs(l3.output_voltage_phasor_v), vr * np.abs(v0)) <= 16 * EPS)
    assert np.all(np.abs(np.abs(l3.output_voltage_phasor_v) / np.abs(v0) - pr) > 0.2)   # never a voltage factor


# ----------------------------------------------------------------------------- T7
@pytest.mark.parametrize("w,model", [(SAW, "vco"), (TRI, "vco"), (SFCW, "continuous"), (CW, "vco")])
def test_t7_cascade_equals_one_stage_db_add(w, model):
    t0, t = R41._tq(w, 1.0e3, M5.X_IN[M5._key(w)])
    p = _port(w, R41._five(t0), t, model=model)
    two = rc.receive_chain(p, _chain(EX.from_db("lna", 20.0), EX.from_db("cable", -3.0)))
    one = rc.receive_chain(p, _chain(EX.from_db("all", 17.0)))
    assert abs(two.total_gain_db - 17.0) <= 1e-12 and abs(D(two.total_gain) / _dpow10(1.7) - 1) <= 8 * D(EPS)
    assert f"{two.total_gain:.6f}" == "50.118723"
    d = np.abs(two.output_voltage_phasor_v - one.output_voltage_phasor_v)
    assert np.all(d <= two.output_voltage_error_bound_v + one.output_voltage_error_bound_v
                  + 8 * EPS * np.abs(one.output_voltage_phasor_v))
    v0 = np.abs(two.port_voltage_phasor_v)
    assert np.all(_rel(np.abs(two.output_voltage_phasor_v), float(_dpow10(0.85)) * v0) <= 32 * EPS)
    # Decimal anchor (resolution R4.2-06): output against the exact factor of the stored float gains
    Fx = _cmul(_stage_factor(two.chain.stages[0].gain, 50.0, 50.0, 0.0), _stage_factor(two.chain.stages[1].gain, 50.0, 50.0, 0.0))
    for k in range(len(t)):
        assert _err(two.output_voltage_phasor_v[k], _cmul(Fx, _dc(complex(two.port_voltage_phasor_v[k])))) <= D(
            float(two.output_voltage_error_bound_v[k]))


# ----------------------------------------------------------------------------- T8
def test_t8_reference_impedance_scaling_at_fixed_power():
    p = _port(t=(0.0031, 0.0123))
    a, b = rc.receive_chain(p, _chain(R=50.0)), rc.receive_chain(p, _chain(R=75.0))
    s = float(_dsqrt(1.5))
    assert f"{s:.7f}" == "1.2247449"
    assert np.all(_rel(np.abs(b.port_voltage_phasor_v), s * np.abs(a.port_voltage_phasor_v)) <= 16 * EPS)
    assert np.all(_rel(b.port_power_w, a.port_power_w) <= 16 * EPS)


# ----------------------------------------------------------------------------- T9
def test_t9_unequal_impedances_and_transformer():
    p = _port(t=(0.0031, 0.0123))
    base = rc.receive_chain(p, _chain())
    tr = rc.receive_chain(p, _chain(EX("balun 1:4", 1.0, 200.0)))
    assert tr.output_impedance_ohm == 200.0
    assert np.all(_rel(np.abs(tr.output_voltage_phasor_v), 2.0 * np.abs(base.port_voltage_phasor_v)) <= 8 * EPS)
    assert np.all(_rel(tr.output_power_w, base.port_power_w) <= 16 * EPS)
    rt = rc.receive_chain(p, _chain(EX("up", 1.0, 75.0), EX("down", 1.0, 50.0)))
    assert np.all(np.abs(rt.output_voltage_phasor_v - base.port_voltage_phasor_v)
                  <= rt.output_voltage_error_bound_v + base.port_voltage_error_bound_v)
    # amplifier 50 -> 75 ohm with 10 dB: |v_out| = sqrt(10 * 75 / 50) |v_in|
    am = rc.receive_chain(p, _chain(EX("amp", 10.0, 75.0)))
    assert np.all(_rel(np.abs(am.output_voltage_phasor_v), float(_dsqrt(15)) * np.abs(base.port_voltage_phasor_v))
                  <= 16 * EPS)
    assert np.all(_rel(am.output_power_w, 10.0 * base.port_power_w) <= 16 * EPS)
    assert np.all(_rel(am.output_voltage_rms_v ** 2 / 75.0, am.output_power_w) <= 16 * EPS)


# ----------------------------------------------------------------------------- T10
def test_t10_unity_stage_is_the_identity():
    p = _port(t=(0.0031, 0.0123, np.nan))
    base = rc.receive_chain(p, _chain())
    one = rc.receive_chain(p, _chain(EX("unity", 1.0), EX("unity2", 1.0, 50.0, 0.0)))
    assert np.array_equal(one.output_voltage_phasor_v, base.port_voltage_phasor_v, equal_nan=True)
    assert np.array_equal(one.output_power_w, base.port_power_w, equal_nan=True)


# ----------------------------------------------------------------------------- T11
def test_t11_insertion_phase_sign_and_power():
    p = _port(t=(0.0031, 0.0123))
    base = rc.receive_chain(p, _chain()).port_voltage_phasor_v
    for th in (0.5, -1.3, math.pi / 2, 2 * math.pi, -2 * math.pi):
        res = rc.receive_chain(p, _chain(EX("ph", 1.0, None, th)))
        out = res.output_voltage_phasor_v
        assert np.all(_rel(res.output_power_w, rc.receive_chain(p, _chain()).port_power_w) <= 16 * EPS)
        c_, s_ = _dcos_sin(th)
        for k in range(len(out)):
            ex = _cmul(_dc(base[k]), (c_, -s_))
            assert _err(out[k], ex) <= D(float(res.output_voltage_error_bound_v[k]))       # ex: exact factor x computed input
        if abs(th) < math.pi:
            assert np.all(np.abs(np.angle(out / base) + th) <= 1e-14)          # arg change is -theta (a LAG)
    q = rc.receive_chain(p, _chain(EX("q", 1.0, None, math.pi / 2))).output_voltage_phasor_v
    assert np.all(np.abs(q - (-1j) * base) <= 4 * EPS * np.abs(base))


# ----------------------------------------------------------------------------- T12
def test_t12_total_insertion_phase_is_the_sum():
    p = _port(t=(0.0031,))
    a = rc.receive_chain(p, _chain(EX("a", 2.0, None, 0.4), EX("b", 3.0, 75.0, -1.1), EX("c", 0.5, None, 2.0)))
    assert a.total_insertion_phase_rad == 0.4 + (-1.1) + 2.0
    b = rc.receive_chain(p, _chain(EX("all", 3.0, 75.0, 0.4 + (-1.1) + 2.0)))
    assert abs(complex(a.output_voltage_phasor_v[0] - b.output_voltage_phasor_v[0])) <= (
        a.output_voltage_error_bound_v[0] + b.output_voltage_error_bound_v[0] + 8 * EPS * abs(b.output_voltage_phasor_v[0]))
    # Decimal anchor (resolution R4.2-06): exact product of the three stage factors
    Fx = _cmul(_cmul(_stage_factor(2.0, 50.0, 50.0, 0.4), _stage_factor(3.0, 50.0, 75.0, -1.1)),
               _stage_factor(0.5, 75.0, 75.0, 2.0))
    assert _err(a.output_voltage_phasor_v[0], _cmul(Fx, _dc(complex(a.port_voltage_phasor_v[0])))) <= D(
        float(a.output_voltage_error_bound_v[0]))


# ----------------------------------------------------------------------------- T13
@pytest.mark.parametrize("w,model", [(CW24, "vco"), (SAW, "vco"), (SFCW, "coherent")])
def test_t13_linearity_coherent_summation_and_null(w, model):
    g = 0.6 * cmath.exp(0.4j)
    ch = _chain(EX.from_db("lna", 30.0, insertion_phase_rad=0.7), EX("tr", 1.0, 200.0))
    t0, t = R41._tq(w, 1.0e3, M5.X_IN["SFCW" if w is SFCW else "SAW"])
    sA, sB = TS(10.0, 0.5, g, 1.0, t0), TS(13.0, -0.4, 0.8, 2.0, t0)
    both = rc.receive_chain(_port(w, [sA, sB], t, model=model), ch)
    ea = rc.receive_chain(_port(w, [sA], t, model=model), ch)
    eb = rc.receive_chain(_port(w, [sB], t, model=model), ch)
    d = np.abs(both.output_voltage_phasor_v - (ea.output_voltage_phasor_v + eb.output_voltage_phasor_v))
    assert np.all(d <= both.output_voltage_error_bound_v + ea.output_voltage_error_bound_v
                  + eb.output_voltage_error_bound_v + 4 * EPS * np.abs(both.output_voltage_phasor_v))
    G = ch.total_gain
    assert np.all(_rel(both.target_output_power_w, G * both.port.delivered_power_w) <= 16 * EPS)
    can = rc.receive_chain(_port(w, [TS(10.0, 0.5, g, 1.0, t0), TS(10.0, 0.5, -g, 1.0, t0)], t, model=model), ch)
    assert np.all(np.abs(can.output_voltage_phasor_v) <= can.output_voltage_error_bound_v)
    assert np.all(can.output_voltage_error_bound_v > 0)


# ----------------------------------------------------------------------------- T14
def test_t14_zero_power_gives_zero_voltage():
    ch = _chain(EX.from_db("lna", 40.0, insertion_phase_rad=1.0), EX("tr", 1.0, 200.0))
    for p in (_port(specs=(), t=(0.0031, 0.0123)),
              _port(t=(0.0031, 0.0123), ant=R41._ant(10.0, mismatch=0.0)),
              _port(t=(0.0031, 0.0123), ant=R41._ant(10.0, polarization=0.0))):
        res = rc.receive_chain(p, ch)
        for f in ("port_voltage_phasor_v", "output_voltage_phasor_v"):
            assert np.all(getattr(res, f) == 0), f
        for f in ("port_power_w", "output_power_w", "port_voltage_peak_v", "output_voltage_rms_v"):
            assert np.all(getattr(res, f) == 0.0), f
        assert np.all(np.isfinite(res.output_voltage_error_bound_v))
    pa = _port(t=(0.0031,), ant=R41._ant(10.0, mismatch=0.0))
    assert pa.coherent_available_power_w[0] > 0                                   # available power is not zero


# ----------------------------------------------------------------------------- T15
def test_t15_out_of_domain_survives_gain():
    p = _port(CW24, [TS(1.5), TS(8.0)], (0.0031, 0.0123), R41._ant(10.0, aperture_size_m=D_RX), tx_aperture_size_m=D_TX)
    assert np.all(p.out_of_domain[0]) and not np.any(p.out_of_domain[1])           # precondition
    res = rc.receive_chain(p, _chain(EX.from_db("lna", 40.0), EX.from_db("amp", 20.0)))
    assert np.array_equal(res.out_of_domain, p.out_of_domain)
    assert np.array_equal(res.domain_defined, p.domain_defined)
    assert list(res.out_of_domain_any) == [True, True]
    assert res.domain_evaluated == p.domain_evaluated
    ok = rc.receive_chain(_port(CW24, [TS(8.0)], (0.0031,), R41._ant(10.0, aperture_size_m=D_RX),
                                tx_aperture_size_m=D_TX), _chain(EX.from_db("lna", 40.0)))
    assert list(ok.out_of_domain_any) == [False]
    e = rc.receive_chain(_port(specs=(), t=(0.0031, np.nan)), _chain())
    assert e.out_of_domain_any.shape == (2,) and not np.any(e.out_of_domain_any)
    assert list(e.domain_defined_all) == [True, False]


# ----------------------------------------------------------------------------- T16
@pytest.mark.parametrize("w", [SAW, SFCW])
def test_t16_masks_and_non_finite_instants(w):
    spec = TS(10.0)
    t = R41._uncertain_instants(w, spec, 50)
    r = s3.simulate(R41._cfg(w, [spec]), t)
    assert np.any(r.uncertain) and not r.uncertain[-1]
    p = rx.port_quantities(r, R41._ant(10.0))
    res = rc.receive_chain(p, _chain(EX.from_db("lna", 20.0, insertion_phase_rad=0.3)))
    u = r.uncertain
    nan_p = np.isnan(p.delivered_phasor)
    for f in ("port_voltage_phasor_v", "output_voltage_phasor_v", "output_power_w", "output_voltage_peak_v"):
        a = getattr(res, f)
        assert np.array_equal(np.isnan(a), nan_p), f
    for f in ("port_voltage_error_bound_v", "output_voltage_error_bound_v"):
        assert np.all(np.isnan(getattr(res, f)[u])) and np.all(np.isfinite(getattr(res, f)[~u])), f
    assert np.array_equal(res.uncertain, p.uncertain) and np.array_equal(res.domain_defined, p.domain_defined)
    assert not np.any(res.domain_defined_all[u])
    n = rc.receive_chain(_port(t=(0.0031, np.nan, np.inf)), _chain(EX("g", 4.0)))
    assert np.isfinite(n.output_voltage_phasor_v[0]) and np.all(np.isnan(n.output_voltage_phasor_v[1:]))
    assert list(n.domain_defined_all) == [True, False, False]


# ----------------------------------------------------------------------------- T17
@pytest.mark.parametrize("w,model", WAVES)
def test_t17_adversarial_error_bound(w, model):
    rng = np.random.default_rng(42)
    for t0 in (0.0, 1.0e3, 1.0e5):
        if w is CW and t0 > 1.0e4:
            t0 = 1.0e4
        t0, t = R41._tq(w, t0, M5.X_IN[M5._key(w)])
        p = _port(w, R41._five(t0), t, R41._ant(10.0, mismatch=0.7), model=model)
        for trial in range(3):
            M = int(rng.integers(1, 7))
            Rs = [float(x) for x in rng.choice([50.0, 75.0, 200.0, 1.0e-3, 1.0e6], size=M + 1)]
            stages = []
            for k in range(M):
                gdb = float(rng.uniform(-40.0, 60.0))
                th = 0.0 if rng.random() < 0.3 else float(rng.uniform(-2 * math.pi, 2 * math.pi))
                stages.append(EX.from_db(f"s{k}", gdb, r_out_ohm=Rs[k + 1], insertion_phase_rad=th))
            ch = _chain(*stages, R=Rs[0])
            res = rc.receive_chain(p, ch)
            for i in range(len(t)):
                bdel = _dc(complex(p.delivered_phasor[i]))
                F_cum = (D(Rs[0]).sqrt(), D(0))
                ex = _cmul(F_cum, bdel)
                assert _err(res.port_voltage_phasor_v[i], ex) + _cabs(F_cum) * D(
                    float(p.delivered_phasor_error_bound[i])) <= D(float(res.port_voltage_error_bound_v[i]))
                R_in = Rs[0]
                for k, st in enumerate(stages):
                    R_out = st.r_out_ohm if st.r_out_ohm is not None else R_in
                    F_cum = _cmul(F_cum, _stage_factor(st.gain, R_in, R_out, st.insertion_phase_rad))
                    R_in = R_out
                    ex = _cmul(F_cum, bdel)
                    lhs = _err(res.stage_voltage_phasor_v[k, i], ex) + _cabs(F_cum) * D(
                        float(p.delivered_phasor_error_bound[i]))
                    assert lhs <= D(float(res.stage_voltage_error_bound_v[k, i])), (t0, trial, k, i)
            assert np.array_equal(res.output_voltage_phasor_v, res.stage_voltage_phasor_v[-1])


# ----------------------------------------------------------------------------- T18
def test_t18_per_target_voltages_and_powers():
    t0, t = R41._tq(SAW, 1.0e3, M5.X_IN["SAW"])
    p = _port(SAW, R41._five(t0), t, R41._ant(10.0, mismatch=0.5))
    ch = _chain(EX.from_db("lna", 20.0), EX("tr", 1.0, 200.0))
    res = rc.receive_chain(p, ch)
    Pd = p.delivered_power_w
    assert np.all(_rel(res.target_port_voltage_peak_v, np.sqrt(2.0 * 50.0 * Pd)) <= 16 * EPS)
    assert np.all(_rel(res.target_output_power_w, 100.0 * Pd) <= 16 * EPS)
    assert np.all(_rel(res.target_output_voltage_peak_v, np.sqrt(2.0 * 200.0 * 100.0 * Pd)) <= 16 * EPS)
    assert res.target_port_voltage_peak_v.shape == Pd.shape


# ----------------------------------------------------------------------------- T19
def test_t19_stage_powers_are_cumulative():
    p = _port(t=(0.0031, 0.0123))
    gs = [EX.from_db("a", 20.0), EX.from_db("b", -3.0, r_out_ohm=75.0), EX.from_db("c", 10.0, insertion_phase_rad=1.0)]
    res = rc.receive_chain(p, _chain(*gs))
    P0 = p.coherent_delivered_power_w
    cum = 1.0
    assert res.stage_power_w.shape == (3, 2)
    for k, st in enumerate(gs):
        cum *= st.gain
        assert np.all(_rel(res.stage_power_w[k], cum * P0) <= 64 * EPS), k
    assert np.array_equal(res.output_power_w, res.stage_power_w[-1])
    z = rc.receive_chain(p, _chain())
    assert z.stage_power_w.shape == (0, 2) and z.stage_voltage_phasor_v.shape == (0, 2)


# ----------------------------------------------------------------------------- T20
def test_t20_output_peak_rms_consistency():
    p = _port(t=(0.0031, 0.0123))
    res = rc.receive_chain(p, _chain(EX.from_db("lna", 25.0, r_out_ohm=300.0)))
    R = res.output_impedance_ohm
    assert R == 300.0
    assert np.all(_rel(res.output_voltage_peak_v ** 2 / (2 * R), res.output_power_w) <= 16 * EPS)
    assert np.all(_rel(res.output_voltage_rms_v ** 2 / R, res.output_power_w) <= 16 * EPS)
    assert np.all(_rel(res.output_voltage_peak_v / res.output_voltage_rms_v, math.sqrt(2.0)) <= 4 * EPS)
    assert np.all(_rel(res.output_power_w, float(_dpow10(2.5)) * p.coherent_delivered_power_w) <= 16 * EPS)


# ----------------------------------------------------------------------------- T21
def test_t21_metadata_read_only_inputs_unchanged():
    p = _port(t=(0.0031, 0.0123))
    keep = {f: np.array(getattr(p, f), copy=True) for f in ("delivered_phasor", "delivered_phasor_error_bound",
                                                            "out_of_domain", "delivered_power_w")}
    ch = _chain(EX.from_db("lna", 20.0, insertion_phase_rad=0.2))
    res = rc.receive_chain(p, ch)
    for f, v in keep.items():
        assert np.array_equal(getattr(p, f), v, equal_nan=True), f
    assert res.port is p and res.chain is ch and res.label == "SYNTHETIC"
    s = res.scope
    for phrase in ("NOT an IF", "NOT a mixer output", "no noise"):
        assert phrase in s, phrase
    assert "NOT MODELLED" in res.receiver_delay
    assert res.provenance["fingerprint"] == pv.source_fingerprint()
    for f in ("port_voltage_phasor_v", "output_voltage_phasor_v", "port_voltage_peak_v", "output_voltage_rms_v",
              "port_voltage_error_bound_v", "target_port_voltage_peak_v"):
        assert res.units[f].startswith("V"), f
    for f in ("port_power_w", "output_power_w", "stage_power_w", "target_output_power_w"):
        assert res.units[f] == "W", f
    assert res.units["output_impedance_ohm"] == "ohm"
    for k in ("port_voltage", "rms", "delivered_not_available", "stage", "insertion_phase", "receiver_delay",
              "real_waveform", "q_phase", "validity"):
        assert k in res.conventions, k
    for f in ("port_voltage_phasor_v", "stage_voltage_phasor_v", "output_power_w", "out_of_domain_any"):
        with pytest.raises(ValueError):
            getattr(res, f)[...] = 0


# ----------------------------------------------------------------------------- T22
def test_t22_types():
    p = _port()
    with pytest.raises(TypeError):
        rc.receive_chain(p.stage3, _chain())
    with pytest.raises(TypeError):
        rc.receive_chain(p, (EX("a", 1.0),))
    assert "zero phase" in rc.receive_chain(p, _chain()).conventions["q_phase"]


# ----------------------------------------------------------------------------- T23
STAGE_FILES = {"stage-3-complete": ["fmcwsim/waveform.py", "fmcwsim/antenna.py", "fmcwsim/transmitter.py",
                                    "fmcwsim/tx_chain.py", "fmcwsim/target.py", "fmcwsim/radar_equation.py",
                                    "fmcwsim/moving_target.py", "fmcwsim/multi_target.py",
                                    "fmcwsim/moving_scene.py", "fmcwsim/stage3.py"],
               "840b891": ["fmcwsim/receiver.py"]}


@pytest.mark.parametrize("ref", sorted(STAGE_FILES))
def test_t23_accepted_modules_and_receiver_unchanged(ref):
    root = Path(__file__).resolve().parents[1]
    if subprocess.run(["git", "rev-parse", "--verify", "-q", ref], cwd=root, capture_output=True).returncode != 0:
        pytest.skip(f"{ref} not present in this checkout")
    d = subprocess.run(["git", "diff", "--quiet", ref, "--"] + STAGE_FILES[ref], cwd=root)
    assert d.returncode == 0, f"modules changed since {ref}"


# ----------------------------------------------------------------------------- T24 (resolution, R4.2-01 / R4.2-02)
def test_t24_bound_domain_refusals_and_gain_sum():
    """Review 4.2 counterexamples are refused; total_gain_db is a sum; no crash for accepted chains."""
    with pytest.raises(ValueError):                         # counterexample R4.2-01 (G = 1e-300, R 1e10 -> 1e-10)
        rc.ReceiverChainConfig(1e10, (rc.RxStage("a", 1e-300, r_out_ohm=1e-10),))
    with pytest.raises(ValueError):
        rc.RxStage("a", 1e-300)
    with pytest.raises(ValueError):                         # overflow case R4.2-01
        rc.RxStage("a", 1e300)
    with pytest.raises(ValueError):
        rc.RxStage("a", 1.0, r_out_ohm=1e-10)
    with pytest.raises(ValueError):
        rc.ReceiverChainConfig(1e13)
    with pytest.raises(ValueError):                         # R4.2-02: from_db overflow -> ValueError, not OverflowError
        rc.RxStage.from_db("x", 4000.0)
    with pytest.raises(ValueError):                         # R4.2-02: two -200 dB stages (product would underflow)
        rc.ReceiverChainConfig(50.0, (rc.RxStage("a", 1e-20), rc.RxStage("b", 1e-20), rc.RxStage("c", 1e-30),) * 10)
    with pytest.raises(ValueError):                         # partial cascade beyond +600 dB even if it comes back
        rc.ReceiverChainConfig(50.0, tuple(rc.RxStage.from_db(f"u{k}", 300.0) for k in range(3))
                               + tuple(rc.RxStage.from_db(f"d{k}", -300.0) for k in range(3)))
    ch = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("a", -300.0), rc.RxStage.from_db("b", -300.0)))
    assert ch.total_gain_db == -600.0 and ch.total_gain > 0.0 and math.isfinite(ch.total_gain)
    res = rc.receive_chain(_port(t=(0.0031,)), ch)                # accepted extreme chain: no crash, bound finite
    assert res.total_gain_db == -600.0 and np.all(np.isfinite(res.output_voltage_error_bound_v))
    ex = _cmul(_cmul(_stage_factor(ch.stages[0].gain, 50.0, 50.0, 0.0), _stage_factor(ch.stages[1].gain, 50.0, 50.0, 0.0)),
               _dc(complex(res.port_voltage_phasor_v[0])))
    assert _err(res.output_voltage_phasor_v[0], ex) <= D(float(res.output_voltage_error_bound_v[0]))
    gs = (rc.RxStage.from_db("a", 17.3), rc.RxStage.from_db("b", -3.0), rc.RxStage("c", 7.0))
    s = rc.ReceiverChainConfig(50.0, gs)
    assert s.total_gain_db == 0.0 + gs[0].gain_db + gs[1].gain_db + gs[2].gain_db
    assert abs(s.total_gain_db - 10 * math.log10(s.total_gain)) <= 1e-12
    with pytest.raises(ValueError):
        rc.peak_to_rms(-1.0)                                # R4.2-12


# ----------------------------------------------------------------------------- T25 (resolution, R4.2-01)
def test_t25_bound_refused_for_subnormal_or_nonfinite_values():
    """The normal-float assumption of the bound is enforced at run time: a non-zero |x| or |y| below 2^-960, or a
    non-finite y, gives a NaN bound (never a false finite bound). Inputs injected into a copy of a 4.1 PortResult."""
    import dataclasses
    p = _port(t=(0.0031, 0.0123, 0.0091))          # (0.02 s would be a repetition boundary: uncertain, NaN by design)
    assert not np.any(p.uncertain)
    tiny = np.array([1e-300 + 1e-300j, 0.0 + 0.0j, complex(p.delivered_phasor[2])])
    q = dataclasses.replace(p, delivered_phasor=tiny,
                            delivered_phasor_error_bound=np.array([0.0, 0.0, float(p.delivered_phasor_error_bound[2])]))
    res = rc.receive_chain(q, _chain(rc.RxStage.from_db("l", -100.0)))
    assert np.isnan(res.port_voltage_error_bound_v[0]) and np.isnan(res.output_voltage_error_bound_v[0])
    assert res.output_voltage_phasor_v[1] == 0 and res.output_voltage_error_bound_v[1] == 0.0       # exact zero kept
    assert np.isfinite(res.output_voltage_error_bound_v[2])
    big = dataclasses.replace(p, delivered_phasor=np.array([1e300 + 0j, 1.0 + 0j, 1.0 + 0j]))
    rb = rc.receive_chain(big, _chain(rc.RxStage.from_db("g", 300.0)))
    assert np.isinf(abs(rb.output_voltage_phasor_v[0])) and np.isnan(rb.output_voltage_error_bound_v[0])


# ----------------------------------------------------------------------------- T26 (resolution, R4.2-04)
def test_t26_validity_convention_text():
    res = rc.receive_chain(_port(), _chain())
    v = res.conventions["validity"]
    assert "NOT a validity certificate" in v and "domain_evaluated" in v
    assert "normal floats" in res.conventions["error_bound"].lower() or "NORMAL floats" in res.conventions["error_bound"]
