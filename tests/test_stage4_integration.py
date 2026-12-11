"""Increment 4.4: integrated Stage 4 receiver (record docs/reviews/4.4_stage4_integration_validation.md).

PRE-REGISTERED (committed before fmcwsim/stage4.py exists). T1-T29 map to predictions P1-P28 and the C2 wording check.
Oracles: Decimal from the EXAMPLE parameters (independent of the package), the exact-rational port oracle of the 4.1
tests, closed forms, and the separately composed blocks (composition identity). SYNTHETIC.
"""
import dataclasses
import math
import subprocess
from decimal import Decimal as D, getcontext
from pathlib import Path

import numpy as np
import pytest

import test_nb_b2_moving_scene as M5
import test_nb_b3_receive_antenna as R41
import test_nb_b3_rx_noise as T43
from fmcwsim import provenance as pv
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import rx_noise as rn
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4

getcontext().prec = 50
EPS = R41.EPS
U = EPS / 2
TS = s3.TargetSpec
CW24, SAW, TRI, SFCW = R41.CW24, R41.SAW, R41.TRI, R41.SFCW
D_TX, D_RX = R41.D_TX, R41.D_RX
EX_CHAIN, EX_SPECS = T43.EX_CHAIN, T43.EX_SPECS
ROOT = Path(__file__).resolve().parents[1]
PI = D("3.14159265358979323846264338327950288419716939937510")
DC, DK, DT0 = D(299792458), D("1.380649e-23"), D(290)
T1 = (0.0031,)


def d(x):
    return D(float(x))


def p10(x_db):
    return D(10) ** (D(x_db) / D(10))


def _ant(G=10.0, **kw):
    kw.setdefault("aperture_size_m", D_RX)
    return R41._ant(G, **kw)


def _cfg4(w=CW24, specs=(TS(10.0),), ant=None, chain=EX_CHAIN, noise="default", dtx=D_TX, **kw3):
    if isinstance(noise, str):
        noise = T43._noise()
    return s4.Stage4Config(stage3=R41._cfg(w, specs, **kw3), antenna=ant if ant is not None else _ant(),
                           chain=chain, noise=noise, tx_aperture_size_m=dtx)


def _run(cfg, t=T1, **kw):
    return s4.simulate(cfg, np.asarray(t, dtype=float), **kw)


# ----------------------------------------------------------------------------- independent Decimal oracle (E1)
def _e1(R=10, Rref=50, qm=1, B="600e6", Ta=290, f="2.4e9", G=10):
    P_in = D("0.3") ** 2 / (2 * D(50))
    eirp = P_in * p10(13) * D("0.8") * p10(20)
    R_, f_ = D(R), D(f)
    lam = DC / f_
    Q = eirp / (4 * PI * R_ ** 2) / (4 * PI * R_ ** 2)
    Ae = lam ** 2 * D(G) / (4 * PI)
    Pav = Q * Ae
    Gt = p10(20) * p10(-3)
    Vp = (2 * D(Rref) * D(qm) * Pav).sqrt()
    Te = (p10(2) - 1) * DT0 + (1 / p10(-3) - 1) * DT0 / p10(20)
    Tsys = D(Ta) + Te
    Nin = DK * Tsys * D(B)
    return dict(Q=Q, Ae=Ae, Pav=Pav, Vp=Vp, Vo=(Gt * D(200) / D(Rref)).sqrt() * Vp, Pout=Gt * D(qm) * Pav, Tsys=Tsys,
                Nin=Nin, Nout=Nin * Gt, Env=2 * D(200) * Nin * Gt, snr=Pav / Nin)


def rel(a, b):
    return abs(D(float(a)) / b - 1)


# ----------------------------------------------------------------------------- composition helpers
SKIP = {"provenance", "config", "stage3", "port", "chain", "antenna", "budget", "noise", "units", "conventions"}


def _same(a, b, path=""):
    for f in dataclasses.fields(a):
        if f.name in SKIP:
            continue
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert x.shape == y.shape and np.array_equal(x, y, equal_nan=True), path + f.name
        elif isinstance(x, float) and math.isnan(x):
            assert math.isnan(y), path + f.name
        else:
            assert x == y, path + f.name


def _compose(cfg, t, exclude_uncertain=True):
    r3 = s3.simulate(cfg.stage3, np.asarray(t, dtype=float), exclude_uncertain=exclude_uncertain)
    p = rx.port_quantities(r3, cfg.antenna, tx_aperture_size_m=cfg.tx_aperture_size_m,
                           tx_aperture_size_source=cfg.tx_aperture_size_source)
    c = rc.receive_chain(p, cfg.chain)
    n = rn.rf_snr(c, cfg.noise) if cfg.noise is not None else None
    return r3, p, c, n


# ----------------------------------------------------------------------------- T1 composition (P1)
@pytest.mark.parametrize("w,model,specs", [(CW24, None, (TS(10.0),)),
                                           (SAW, "vco", (TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j)))),
                                           (TRI, "vco", (TS(9.0, 0.2),)),
                                           (SFCW, "coherent", (TS(8.0), TS(12.0, 0.0, -0.5)))])
def test_t1_composition_bitwise(w, model, specs):
    kw = {} if model is None else {"phase_model": model}
    cfg = _cfg4(w, specs, **kw)
    t = (0.0031, 0.0123)
    r = _run(cfg, t)
    r3, p, c, n = _compose(cfg, t)
    _same(r.stage3, r3, "stage3.")
    _same(r.port, p, "port.")
    _same(r.chain_result, c, "chain.")
    _same(r.noise_result, n, "noise.")
    _same(r.noise_result.budget, n.budget, "budget.")
    assert r.port.stage3 is r.stage3 and r.chain_result.port is r.port and r.noise_result.budget.chain is cfg.chain
    for f_, src in (("echo_frequency_hz", p), ("incident_power_density_w_m2", p), ("effective_aperture_m2", p),
                    ("available_power_w", p), ("delivered_power_w", p), ("coherent_available_power_w", p),
                    ("coherent_delivered_power_w", p), ("port_voltage_phasor_v", c), ("output_voltage_phasor_v", c),
                    ("output_power_w", c), ("output_voltage_error_bound_v", c), ("snr_rf_coherent", n),
                    ("snr_rf_coherent_db", n), ("snr_rf_coherent_error_bound", n), ("snr_rf_target_db", n),
                    ("snr_rf_incoherent_sum", n), ("signal_outside_band", n), ("snr_out_of_domain", n),
                    ("uncertain", c), ("domain_defined_all", c), ("out_of_domain_any", c)):
        assert np.array_equal(getattr(r, f_), getattr(src, f_), equal_nan=True), f_
    for f_ in ("reference_impedance_ohm", "output_impedance_ohm", "total_gain", "total_gain_db",
               "total_insertion_phase_rad"):
        assert getattr(r, f_) == getattr(c, f_), f_
    assert r.output_noise_power_w == n.output_noise_power_w and r.input_noise_power_w == n.input_noise_power_w
    assert r.output_noise_envelope_mean_square_v2 == n.budget.output_envelope_mean_square_v2
    assert r.system_noise_temperature_k == n.budget.system_noise_temperature_k
    assert r.noise_figure_db == n.budget.noise_figure_db and r.noise_bandwidth_hz == n.budget.noise_bandwidth_hz
    assert r.domain_evaluated == n.domain_evaluated


# ----------------------------------------------------------------------------- T2 zero targets (P2)
def test_t2_zero_targets():
    r = _run(_cfg4(CW24, ()))
    assert r.available_power_w.shape == (0, 1) and r.echo_frequency_hz.shape == (0, 1)
    assert r.output_voltage_phasor_v[0] == 0 and r.output_power_w[0] == 0.0
    assert r.snr_defined and r.snr_rf_coherent[0] == 0.0 and r.snr_rf_coherent_db[0] == -math.inf
    assert r.snr_rf_coherent_error_bound[0] == 0.0
    assert r.snr_rf_coherent_db_interval[0, 0] == -math.inf and r.snr_rf_coherent_db_interval[1, 0] == -math.inf
    assert r.output_noise_power_w > 0.0


# ----------------------------------------------------------------------------- T3 E1 closed form (P3)
def test_t3_example_closed_form():
    r = _run(_cfg4())
    e = _e1()
    tol = D("1e-12")
    assert rel(r.incident_power_density_w_m2[0, 0], e["Q"]) <= tol
    assert rel(r.effective_aperture_m2[0, 0], e["Ae"]) <= tol
    assert rel(r.available_power_w[0, 0], e["Pav"]) <= tol and r.delivered_power_w[0, 0] == r.available_power_w[0, 0]
    assert rel(abs(r.port_voltage_phasor_v[0]), e["Vp"]) <= tol
    assert rel(abs(r.output_voltage_phasor_v[0]), e["Vo"]) <= tol
    assert rel(r.output_power_w[0], e["Pout"]) <= tol
    dphi = float(np.angle(r.output_voltage_phasor_v[0] / r.port_voltage_phasor_v[0]))
    assert abs(dphi + math.pi / 3) <= 1e-12
    assert rel(r.system_noise_temperature_k, e["Tsys"]) <= tol
    assert rel(r.input_noise_power_w, e["Nin"]) <= tol and rel(r.output_noise_power_w, e["Nout"]) <= tol
    assert rel(r.output_noise_envelope_mean_square_v2, e["Env"]) <= tol
    assert rel(r.snr_rf_coherent[0], e["snr"]) <= tol
    assert f"{float(r.snr_rf_coherent_db[0]):.6f}" == "34.695706"
    assert not r.out_of_domain_any[0] and not r.snr_out_of_domain[0] and r.domain_defined_all[0]
    assert r.domain_evaluated == {"far_field_rx": True, "far_field_tx": True, "antenna_memory": False,
                                  "noise_band": True}


# ----------------------------------------------------------------------------- T4 five targets, every family (P4)
@pytest.mark.parametrize("w,model", M5.WAVES)
def test_t4_five_targets_against_exact_port_oracle(w, model):
    t0, t = R41._tq(w, 0.0, M5.X_IN[M5._key(w)])
    specs = R41._five(t0)
    ant = _ant(10.0, mismatch=0.8, polarization=0.9)
    cfg = _cfg4(w, specs, ant=ant, noise=None, phase_model=model)
    r = _run(cfg, t)
    F = math.sqrt(0.8) * math.sqrt(50.0) * math.sqrt(EX_CHAIN.total_gain * 200.0 / 50.0) * complex(
        math.cos(math.pi / 3), -math.sin(math.pi / 3))
    for k_, tk in enumerate(t):
        ex = R41._b_oracle(w, specs, tk, model, 10.0, q_p=0.9) * F
        v = complex(r.output_voltage_phasor_v[k_])
        assert abs(v - ex) <= r.output_voltage_error_bound_v[k_] + 8 * EPS * abs(v), (w, model, tk)
    assert r.noise_result is None and r.snr_rf_coherent is None
    assert np.array_equal(r.snr_out_of_domain, r.out_of_domain_any)


# ----------------------------------------------------------------------------- T5 delay models (P5)
@pytest.mark.parametrize("dm", ["exact", "first_order", "stop_and_hop"])
def test_t5_delay_models(dm):
    cfg = _cfg4(SAW, (TS(10.0, 0.5),), delay_model=dm)
    t = (0.0031, 0.0123)
    r = _run(cfg, t)
    r3, p, c, n = _compose(cfg, t)
    _same(r.chain_result, c)
    _same(r.noise_result, n)
    assert np.all(np.isfinite(r.snr_rf_coherent))
    spec = TS(10.0)
    tu = R41._uncertain_instants(SAW, spec, 50)
    ru = _run(_cfg4(SAW, (spec,), delay_model=dm), tu)
    u = ru.uncertain
    assert np.any(u) and not u[-1]
    assert np.all(np.isnan(ru.snr_rf_coherent[u])) and np.all(np.isnan(ru.output_voltage_phasor_v[u]))
    assert np.all(np.isnan(ru.snr_rf_coherent_error_bound[u]))
    if dm == "stop_and_hop":
        assert np.all(np.isnan(ru.available_power_w[0][u]))


# ----------------------------------------------------------------------------- T6 coherent addition (P6)
def test_t6_coherent_addition():
    r1 = _run(_cfg4(CW24, (TS(10.0),)))
    r2 = _run(_cfg4(CW24, (TS(10.0), TS(10.0))))
    assert rel(r2.coherent_available_power_w[0], 4 * d(r1.coherent_available_power_w[0])) <= 8 * D(EPS)
    assert rel(r2.output_power_w[0], 4 * d(r1.output_power_w[0])) <= 16 * D(EPS)
    assert rel(r2.snr_rf_coherent[0], 4 * d(r1.snr_rf_coherent[0])) <= 16 * D(EPS)
    assert rel(r2.snr_rf_incoherent_sum[0], 2 * d(r1.snr_rf_incoherent_sum[0])) <= 16 * D(EPS)


# ----------------------------------------------------------------------------- T7 coherent cancellation (P7)
def test_t7_cancellation_absolute_uncertainty():
    r = _run(_cfg4(CW24, (TS(10.0, 0.0, 1.0), TS(10.0, 0.0, -1.0))))
    assert abs(r.output_voltage_phasor_v[0]) <= r.output_voltage_error_bound_v[0]
    snr, e = float(r.snr_rf_coherent[0]), float(r.snr_rf_coherent_error_bound[0])
    assert snr <= e and e > 0.0
    lo, hi = r.snr_rf_coherent_db_interval[:, 0]
    assert lo == -math.inf                                                  # no useful relative precision
    assert abs(hi - 10.0 * math.log10(snr + e)) <= 1e-12 and hi >= 10.0 * math.log10(e) - 1e-12
    r1 = _run(_cfg4())                                                      # ordinary case: finite interval
    lo1, hi1 = r1.snr_rf_coherent_db_interval[:, 0]
    s1, e1 = float(r1.snr_rf_coherent[0]), float(r1.snr_rf_coherent_error_bound[0])
    assert abs(lo1 - 10.0 * math.log10(s1 - e1)) <= 1e-12 and abs(hi1 - 10.0 * math.log10(s1 + e1)) <= 1e-12
    assert lo1 < float(r1.snr_rf_coherent_db[0]) < hi1 and hi1 - lo1 < 1e-4


# ----------------------------------------------------------------------------- T8 A_e0 frequency dependence (P8)
def test_t8_effective_aperture_over_the_sweep():
    spec = TS(10.0)
    tau = 2 * 10.0 / R41.C0
    T = SAW.T_rep
    t = (3 * T + tau + 1e-6, 4 * T - 1e-6)
    r = _run(_cfg4(SAW, (spec,)), t)
    A = r.effective_aperture_m2[0]
    fe = [R41._f_echo(SAW, spec, tk) for tk in t]
    assert rel(A[0] / A[1], (d(fe[1]) / d(fe[0])) ** 2) <= D("1e-12")
    assert abs(10 * math.log10(A[0] / A[1]) - 1.834444) <= 1e-3
    ra = _run(_cfg4(SAW, (spec,), ant=_ant(10.0, law="constant_aperture")), t)
    assert ra.effective_aperture_m2[0, 0] == ra.effective_aperture_m2[0, 1]


# ----------------------------------------------------------------------------- T9 available vs delivered (P9)
def test_t9_mismatch_delivered_power_and_snr_refusal():
    r = _run(_cfg4(ant=_ant(10.0, mismatch=0.5)))
    e = _e1(qm=D("0.5"))
    assert rel(r.delivered_power_w[0, 0], d(r.available_power_w[0, 0]) / 2) <= 4 * D(EPS)
    assert rel(abs(r.port_voltage_phasor_v[0]), e["Vp"]) <= D("1e-12")
    assert not r.snr_defined and "mismatch" in r.snr_undefined_reason
    assert np.all(np.isnan(r.snr_rf_coherent)) and np.all(np.isnan(r.snr_rf_coherent_db_interval))
    for f_ in ("input_noise_power_w", "output_noise_power_w", "system_noise_temperature_k",
               "output_noise_envelope_mean_square_v2", "output_noise_quadrature_variance_v2"):
        assert math.isnan(getattr(r, f_)), f_
    b = r.matched_source_noise_budget
    assert b is not None and b.matched_source_assumed and math.isfinite(b.input_noise_power_w)
    assert "NOT a valid SNR" in r.matched_source_noise_budget_note
    assert math.isfinite(r.noise_figure_db) and math.isfinite(r.receiver_noise_temperature_k)


# ----------------------------------------------------------------------------- T10 voltage vs power gain (P10)
def test_t10_voltage_and_power_gain():
    r = _run(_cfg4())
    g = abs(r.output_voltage_phasor_v[0]) / abs(r.port_voltage_phasor_v[0])
    assert rel(g, (d(r.total_gain) * d(r.output_impedance_ohm) / d(r.reference_impedance_ohm)).sqrt()) <= 16 * D(EPS)
    assert rel(r.output_power_w[0] / r.chain_result.port_power_w[0], d(r.total_gain)) <= 16 * D(EPS)
    assert r.output_power_w[0] != r.chain_result.port_power_w[0]


# ----------------------------------------------------------------------------- T11 reference impedance (P11)
def test_t11_reference_impedance():
    r50 = _run(_cfg4())
    r75 = _run(_cfg4(chain=rc.ReceiverChainConfig(75.0, EX_CHAIN.stages)))
    assert rel(abs(r75.port_voltage_phasor_v[0]), _e1(Rref=75)["Vp"]) <= D("1e-12")
    assert rel(r75.output_power_w[0], d(r50.output_power_w[0])) <= 16 * D(EPS)
    assert r75.snr_rf_coherent[0] == r50.snr_rf_coherent[0]


# ----------------------------------------------------------------------------- T12 cascade order (P12)
def test_t12_cascade_order():
    st = EX_CHAIN.stages
    rev_chain = rc.ReceiverChainConfig(50.0, (st[1], st[0]) + st[2:])
    rev_specs = (EX_SPECS[1], EX_SPECS[0]) + EX_SPECS[2:]
    r = _run(_cfg4())
    rr = _run(_cfg4(chain=rev_chain, noise=T43._noise(specs=rev_specs)))
    assert f"{rr.noise_figure_db:.7f}" == "5.0000000" and f"{r.noise_figure_db:.7f}" == "2.0271870"
    assert abs(float(r.snr_rf_coherent_db[0] - rr.snr_rf_coherent_db[0]) - 2.972813) <= 1e-6
    assert rel(rr.output_power_w[0], d(r.output_power_w[0])) <= 16 * D(EPS)


# ----------------------------------------------------------------------------- T13 3.01 dB convention (P13)
def test_t13_peak_envelope_convention():
    r = _run(_cfg4())
    RM, N = r.output_impedance_ohm, r.output_noise_power_w
    assert r.output_noise_envelope_mean_square_v2 == (2.0 * RM) * N
    assert r.output_noise_quadrature_variance_v2 == RM * N
    assert abs(10 * math.log10(r.output_noise_envelope_mean_square_v2 / (RM * N)) - 3.0102999566) <= 1e-9


# ----------------------------------------------------------------------------- T14 signal + noise identity (P14)
def test_t14_signal_plus_noise_power():
    r = _run(_cfg4())
    v = complex(r.output_voltage_phasor_v[0])
    R = d(r.output_impedance_ohm)
    lhs = (d(v.real) ** 2 + d(v.imag) ** 2 + d(r.output_noise_envelope_mean_square_v2)) / (2 * R)
    rhs = d(r.output_power_w[0]) + d(r.output_noise_power_w)
    assert abs(lhs / rhs - 1) <= 16 * D(EPS)


# ----------------------------------------------------------------------------- T15 SNR quantities (P15)
def test_t15_snr_from_the_right_quantities():
    r = _run(_cfg4(SAW, (TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j)))))
    s, e = d(r.snr_rf_coherent[0]), d(r.snr_rf_coherent_error_bound[0])
    a = d(r.coherent_available_power_w[0]) / d(r.input_noise_power_w)
    b = d(r.output_power_w[0]) / d(r.output_noise_power_w)
    for x in (a, b):
        assert abs(x - s) <= e + 64 * D(U) * s
    inc = d(r.snr_rf_incoherent_sum[0])
    assert abs(inc - s) > 1000 * e                                           # coherent is not the incoherent sum


# ----------------------------------------------------------------------------- T16 zero signal (P16)
def test_t16_zero_signal_positive_noise():
    r = _run(_cfg4(ant=_ant(10.0, polarization=0.0)))
    assert r.snr_defined and r.output_power_w[0] == 0.0 and r.snr_rf_coherent[0] == 0.0
    assert r.snr_rf_coherent_db[0] == -math.inf and r.output_noise_power_w > 0.0


# ----------------------------------------------------------------------------- T17 B_n = 0, T_sys = 0 (P17)
def test_t17_zero_bandwidth_and_zero_temperature():
    r = _run(_cfg4(noise=T43._noise(B=0.0, fc=None)))
    assert r.input_noise_power_w == 0.0 and r.output_noise_power_w == 0.0
    assert not r.snr_defined and "B_n = 0" in r.snr_undefined_reason and np.all(np.isnan(r.snr_rf_coherent))
    quiet = tuple(("te", n, 0.0) for _, n, _ in EX_SPECS)
    r0 = _run(_cfg4(noise=T43._noise(Ta=0.0, specs=quiet)))
    assert r0.system_noise_temperature_k == 0.0 and r0.snr_rf_coherent[0] == math.inf
    rz = _run(_cfg4(CW24, (), noise=T43._noise(Ta=0.0, specs=quiet)))
    assert math.isnan(rz.snr_rf_coherent[0])                                 # 0 / 0


# ----------------------------------------------------------------------------- T18 out-of-band echo (P18)
def test_t18_out_of_band():
    r = _run(_cfg4(noise=T43._noise(B=300e6, fc=2.0e9)))
    assert r.band_evaluated and bool(np.all(r.signal_outside_band)) and bool(r.snr_out_of_domain[0])
    assert not r.out_of_domain_any[0]
    r2 = _run(_cfg4(noise=T43._noise(B=600e6, fc=2.4e9)))
    assert not np.any(r2.signal_outside_band) and not r2.snr_out_of_domain[0]


# ----------------------------------------------------------------------------- T19 masks and near field (P19)
def test_t19_masked_instants_and_near_field():
    spec = TS(10.0)
    tu = R41._uncertain_instants(SAW, spec, 50)
    r = _run(_cfg4(SAW, (spec,)), tu)
    u = r.uncertain
    assert np.any(u) and np.all(np.isnan(r.stage3.phasor[u])) and np.all(np.isnan(r.snr_rf_coherent[u]))
    assert not np.any(r.domain_defined_all[u])
    rk = _run(_cfg4(SAW, (spec,)), tu, exclude_uncertain=False)
    assert np.all(np.isfinite(rk.stage3.phasor[u])) and np.all(np.isnan(rk.stage3.error_bound[u]))
    # near field: out-of-domain mathematical example (1.5 m inside 2 d^2 / lambda of the TX aperture)
    rn_ = _run(_cfg4(CW24, (TS(1.5),)))
    assert rn_.domain_evaluated["far_field_tx"] and not rn_.port.far_field_tx[0, 0]
    assert rn_.out_of_domain_any[0] and rn_.snr_out_of_domain[0]
    rn0 = _run(_cfg4(CW24, (TS(1.5),), noise=None))
    assert rn0.snr_out_of_domain[0] and rn0.domain_evaluated["noise_band"] is False


# ----------------------------------------------------------------------------- T20 unevaluated indicators (P20)
def test_t20_unevaluated_indicators_are_not_a_certificate():
    cfg = _cfg4(CW24, (TS(1.5),), ant=R41._ant(10.0), dtx=None, noise=T43._noise(fc=None))
    r = _run(cfg)
    assert not r.out_of_domain_any[0] and not r.snr_out_of_domain[0]
    assert r.domain_evaluated == {"far_field_rx": False, "far_field_tx": False, "antenna_memory": False,
                                  "noise_band": False}
    assert "not a validity certificate" in r.validity_note
    assert _run(_cfg4()).domain_evaluated["noise_band"] is True


# ----------------------------------------------------------------------------- T21 antenna memory (P21)
def test_t21_antenna_memory():
    tau = 2 * 10.0 / R41.C0
    T = SAW.T_rep
    t = (3 * T + tau + 0.5e-9, 3 * T + 0.4 * T)
    r = _run(_cfg4(SAW, (TS(10.0),), ant=_ant(10.0, memory_s=1e-9)), t)
    assert list(r.out_of_domain_any) == [True, False] and list(r.snr_out_of_domain) == [True, False]
    assert r.domain_evaluated["antenna_memory"]


# ----------------------------------------------------------------------------- T22 large time (P22)
def test_t22_large_time_bounds():
    T = SAW.T_rep
    t_big = math.floor(1.0e4 / T) * T + 0.0031
    rs = _run(_cfg4(SAW, (TS(10.0),)), (0.0031,))
    rb = _run(_cfg4(SAW, (TS(10.0),)), (t_big,))
    for f_ in ("output_voltage_error_bound_v", "snr_rf_coherent_error_bound"):
        a, b = float(getattr(rs, f_)[0]), float(getattr(rb, f_)[0])
        assert math.isfinite(a) and math.isfinite(b) and b > a, f_


# ----------------------------------------------------------------------------- T23 C2 limiting case (P23)
def test_t23_cross_term_integer_and_noninteger_windows():
    S = D("505e6") / D("0.02")
    dfp = S * (2 * D(10) / DC - 2 * D(8) / DC)
    assert f"{float(dfp):.10g}" == "336.8997362"
    Pd = 1 / dfp
    ant = _ant(10.0, law="constant_aperture")
    specs = (TS(8.0), TS(10.0))
    t0 = D("0.001")

    def window(n_per, M, midpoint):
        k = np.arange(int(n_per * M))
        off = 0.5 if midpoint else 0.0
        t = np.array([float(t0 + (D(int(x)) + D(off)) * Pd / D(M)) for x in k])
        r = _run(_cfg4(SAW, specs, ant=ant, noise=None), t)
        P1, P2 = r.available_power_w
        assert np.max(np.abs(P1 / P1[0] - 1)) <= 1e-12 and np.max(np.abs(P2 / P2[0] - 1)) <= 1e-12
        AA = 2 * math.sqrt(P1[0] * P2[0])                                    # A1 A2 in P = |b|^2 / 2 units
        X = r.coherent_available_power_w - P1 - P2
        fe = r.echo_frequency_hz
        assert abs(abs(float(fe[0, 0] - fe[1, 0])) / float(dfp) - 1) <= 1e-8    # difference of two ~2.2 GHz floats
        bm, eb = np.abs(r.port.available_phasor), r.port.available_phasor_error_bound
        tol = float(np.max(bm * eb + 0.5 * eb * eb)) + 1e-12 * AA            # propagated bound on X, plus rounding
        return X, AA, tol

    X, AA, tol = window(5, 64, False)
    assert abs(float(np.mean(X))) <= tol                                     # integer number of beat periods
    X, AA, tol = window(4.5, 2048, True)
    # phase psi(t) of the cross term from single-target runs (linear superposition)
    b1 = _run(_cfg4(SAW, (specs[0],), ant=ant, noise=None), (float(t0), float(t0 + Pd / 8))).port.available_phasor
    b2 = _run(_cfg4(SAW, (specs[1],), ant=ant, noise=None), (float(t0), float(t0 + Pd / 8))).port.available_phasor
    psi0 = float(np.angle(b1[0] * np.conj(b2[0])))
    step = float(np.angle(b1[1] * np.conj(b2[1]) / (b1[0] * np.conj(b2[0]))))
    s = 1.0 if step > 0 else -1.0
    assert abs(abs(step) - math.pi / 4) <= 1e-6
    W = 2 * math.pi * s * 4.5
    closed = AA * (math.sin(psi0 + W) - math.sin(psi0)) / W                 # mean of AA cos(psi0 + 2 pi s df u)
    assert abs(float(np.mean(X)) - closed) <= tol + 1e-6 * AA               # + midpoint-rule error (< 4e-7 AA)
    assert abs(closed) > 1e-3 * AA                                           # the non-integer window is not zero


# ----------------------------------------------------------------------------- T24 C1 bypass (P24)
def test_t24_no_top_level_matched_noise_for_mismatch():
    r = _run(_cfg4(ant=_ant(10.0, mismatch=0.9)))
    for f_ in dataclasses.fields(r):
        v = getattr(r, f_.name)
        if "noise" in f_.name and f_.name not in ("matched_source_noise_budget", "matched_source_noise_budget_note",
                                                  "noise_result", "noise_bandwidth_hz", "noise_figure_db",
                                                  "receiver_noise_temperature_k"):
            assert isinstance(v, float) and math.isnan(v), f_.name
    assert r.matched_source_noise_budget.matched_source_assumed


# ----------------------------------------------------------------------------- T25 no receiver delay (P25)
def test_t25_no_receiver_delay():
    assert not [f_.name for f_ in dataclasses.fields(s4.Stage4Config) if "delay" in f_.name]
    r = _run(_cfg4())
    assert "NOT" in r.receiver_delay and "deferred" in r.receiver_delay


# ----------------------------------------------------------------------------- T26 labels, units, planes (P26)
def test_t26_labels_units_reference_planes():
    r = _run(_cfg4())
    assert r.label == "SYNTHETIC" and "mixer" in r.scope and "NOT" in r.scope and "detection" in r.scope
    for f_ in dataclasses.fields(r):
        if isinstance(getattr(r, f_.name), np.ndarray) or f_.name.endswith(("_w", "_v", "_hz", "_k", "_db", "_ohm",
                                                                           "_v2", "_m2")):
            assert f_.name in r.units, f_.name
    for k_ in ("aperture_plane", "antenna_port", "receiver_output"):
        assert k_ in r.reference_planes
    assert r.provenance["fingerprint"] == pv.source_fingerprint()


# ----------------------------------------------------------------------------- T27 frozen code (P27)
def test_t27_frozen_code():
    def changed(ref, *paths):
        return subprocess.run(["git", "diff", "--name-only", ref, "--", *paths], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.split()
    def at_stage4(path):
        return subprocess.run(["git", "cat-file", "-e", f"stage-4-complete:{path}"], cwd=ROOT,
                              capture_output=True).returncode == 0
    allowed = {"fmcwsim/__init__.py", "fmcwsim/receiver.py", "fmcwsim/rx_chain.py", "fmcwsim/rx_noise.py",
               "fmcwsim/stage4.py"}
    # Modules ADDED after stage-4-complete (Stage 5 onward, e.g. fmcwsim/mixer.py) are outside this Stage 4
    # assertion; every file that existed at stage-4-complete is still checked (record 5.1 section 11, R-1).
    ch = set(changed("stage-3-complete", "fmcwsim"))
    assert {p for p in ch if at_stage4(p)} <= allowed
    assert all(not at_stage4(p) for p in ch - allowed)
    assert changed("840b891", "fmcwsim/receiver.py") == []
    assert changed("2d65664", "fmcwsim/rx_chain.py") == []


# ----------------------------------------------------------------------------- T28 range law (P28)
def test_t28_range_law():
    for R, lit in ((7.0, 40.891784), (20.0, 22.654506)):
        r = _run(_cfg4(CW24, (TS(R),)))
        assert abs(float(r.snr_rf_coherent_db[0]) - lit) <= 1e-6
        assert not r.out_of_domain_any[0]


# ----------------------------------------------------------------------------- T29 C2 wording
def test_t29_c2_wording():
    s = rn.CONVENTIONS["snr"]
    assert "constant amplitudes" in s and "integer" in s and "beat" in s
