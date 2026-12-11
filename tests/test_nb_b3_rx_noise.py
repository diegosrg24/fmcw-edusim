"""Increment 4.3 tests: receiver noise, noise figure, cascade, RF SNR (record docs/reviews/4.3_rx_noise_validation.md).

PRE-REGISTERED: this file was committed together with the record, BEFORE fmcwsim/rx_noise.py existed.

Absolute oracles (written here, never calling rx_noise for an expected value):
  * Decimal (50 digits): k T, 10^(NF/10), (F - 1) T0, passive (1/G - 1) T_p, the cascade by temperatures AND by the
    Friis noise-factor form (two independent algebraic forms), Planck x/(e^x - 1), SNR from the accepted 4.1 powers,
    Richards (2.84)-form closed SNR for one target, envelope statistics from their definitions;
  * exact trigonometric averages on uniform grids for the passband power of a circular envelope;
  * the Gaussian integral s sqrt(2 pi) for the equivalent noise bandwidth.
Metamorphic relations (labelled as such): N_out = N_in G_total, bandwidth and range scaling, order dependence, the
two bookkeepings of antenna efficiency, equality with the 4.2 output powers.
No noise samples are generated (plan P-04). Random numbers are used only to draw adversarial CONFIGURATIONS (T21).
"""
import dataclasses
import inspect
import math
import subprocess
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest

import test_nb_b2_moving_target as M3
import test_nb_b3_receive_antenna as R41
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import rx_noise as rn
from fmcwsim import stage3 as s3

getcontext().prec = 50
D = Decimal
EPS = M3.EPS
U = EPS / 2
SAW, TRI, SFCW = M3.SAW, M3.TRI, M3.SFCW
CW24 = R41.CW24
TS = s3.TargetSpec
D_TX, D_RX = R41.D_TX, R41.D_RX
DK = D("1.380649e-23")
DH = D("6.62607015e-34")
DT0 = D(290)
DPI = D("3.14159265358979323846264338327950288419716939937510")


# ----------------------------------------------------------------------------- independent Decimal oracles
def d(x):
    """Exact decimal value of a binary float."""
    return D(float(x))


def dpow10_10(x_db):
    """10^(x/10) for a float x, 50 digits."""
    return D(10) ** (d(x_db) / D(10))


def ddb(x):
    return D(10) * x.log10()


def d_stage_te(spec, gain):
    kind = spec[0]
    if kind == "nf":
        return (dpow10_10(spec[2]) - 1) * DT0
    if kind == "te":
        return d(spec[2])
    if kind == "passive":
        return (1 / d(gain) - 1) * d(spec[2])
    raise AssertionError(kind)


def d_stage_F(spec, gain):
    """Noise factor of a stage, written in the F form (not via the cascade code path)."""
    kind = spec[0]
    if kind == "nf":
        return dpow10_10(spec[2])
    if kind == "te":
        return 1 + d(spec[2]) / DT0
    return 1 + (1 / d(gain) - 1) * d(spec[2]) / DT0


def d_cascade_te(specs, gains):
    tot, P = D(0), D(1)
    for s, g in zip(specs, gains):
        tot += d_stage_te(s, g) / P
        P *= d(g)
    return tot


def d_friis(specs, gains):
    """F = F1 + (F2 - 1)/G1 + ... (Jankiraman (4.12))."""
    F = [d_stage_F(s, g) for s, g in zip(specs, gains)]
    if not F:
        return D(1)
    tot, P = F[0], d(gains[0])
    for f, g in zip(F[1:], gains[1:]):
        tot += (f - 1) / P
        P *= d(g)
    return tot


def d_planck_ratio(f, T):
    x = DH * d(f) / (DK * d(T))
    return x / (x.exp() - 1)


def rel(a, b):
    a, b = D(float(a)), D(b) if not isinstance(b, D) else b
    return abs(a / b - 1)


# ----------------------------------------------------------------------------- configurations and scenes
def _item(spec):
    kind, name, val = spec
    if kind == "nf":
        return rn.StageNoise.active_nf(name, val)
    if kind == "te":
        return rn.StageNoise.active_te(name, val)
    return rn.StageNoise.passive(name, val)


EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
EX_SPECS = (("nf", "LNA", 2.0), ("passive", "cable", 290.0), ("passive", "1:4 transformer", 290.0),
            ("passive", "phase stage", 290.0))
EX_GAINS = [s.gain for s in EX_CHAIN.stages]


def _noise(B=600e6, Ta=290.0, specs=EX_SPECS, fc=2.4e9):
    return rn.NoiseConfig(noise_bandwidth_hz=B, antenna_temperature_k=Ta, stage_noise=tuple(_item(s) for s in specs),
                          passband_center_hz=fc)


def _ant(G=10.0, **kw):
    return R41._ant(G, aperture_size_m=D_RX, aperture_size_source="ASSUMED", **kw)


def _port(w=SAW, specs=(TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))), t=(0.0031,), ant=None):
    r = s3.simulate(R41._cfg(w, specs), np.asarray(t, float))
    return rx.port_quantities(r, ant if ant is not None else _ant(), tx_aperture_size_m=D_TX)


def _cr(port=None, chain=EX_CHAIN):
    return rc.receive_chain(port if port is not None else _port(), chain)


def _d_sys(Ta, specs=EX_SPECS, gains=EX_GAINS):
    return d(Ta) + d_cascade_te(specs, gains)


def _chain_of(gains_db, names):
    return rc.ReceiverChainConfig(50.0, tuple(rc.RxStage.from_db(n, g) for n, g in zip(names, gains_db)))


# ----------------------------------------------------------------------------- T1 NF <-> F <-> T_e
@pytest.mark.parametrize("nf", [0.0, 1e-9, 1e-6, 0.5, 2.0, 3.0, 10.0, 30.0, 100.0])
def test_t1_noise_figure_conversions(nf):
    F = rn.noise_factor_from_db(nf)
    assert rel(F, dpow10_10(nf)) <= 4 * EPS
    Te = rn.noise_temperature_from_db(nf)
    if nf == 0.0:
        assert Te == 0.0
    else:
        assert rel(Te, (dpow10_10(nf) - 1) * DT0) <= 64 * EPS        # also kills 10**(x/10) - 1 (N16) at 1e-9, 1e-6
        assert abs(rn.noise_figure_db_from_temperature(Te) - nf) <= 1e-12 * max(1.0, nf)
    assert rn.noise_figure_db_from_temperature(0.0) == 0.0


def test_t1b_conversion_refusals():
    for bad in (-0.1, 100.0001, 1e-12, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError)):
            rn.noise_factor_from_db(bad)
        with pytest.raises((TypeError, ValueError)):
            rn.noise_temperature_from_db(bad)
    for bad in ("3", None, 1 + 2j):
        with pytest.raises((TypeError, ValueError)):
            rn.noise_temperature_from_db(bad)
    for bad in (-1.0, float("nan"), float("inf"), 3e12):        # domain: 0 <= T_e <= T0 (10^10 - 1) (NF <= 100 dB)
        with pytest.raises((TypeError, ValueError)):
            rn.noise_figure_db_from_temperature(bad)


# ----------------------------------------------------------------------------- T2 T_e = 0; Richards anchors
def test_t2_noiseless_and_richards_anchors():
    assert rn.noise_temperature_from_db(0.0) == 0.0
    assert rn.passive_noise_temperature(1.0, 290.0) == 0.0
    ch = rc.ReceiverChainConfig(50.0, (rc.RxStage("a", 1.0), rc.RxStage.from_db("g", 20.0)))
    b = rn.noise_budget(ch, rn.NoiseConfig(1e6, 123.0, (rn.StageNoise.passive("a", 290.0),
                                                        rn.StageNoise.active_nf("g", 0.0))))
    assert b.receiver_noise_temperature_k == 0.0
    assert b.system_noise_temperature_k == 123.0
    assert b.noise_factor == 1.0 and b.noise_figure_db == 0.0
    # Richards p. 146: 2 dB -> "about 170 K", 10 dB -> "over 2600 K" (P10)
    assert abs(rn.noise_temperature_from_db(2.0) - 169.619026) <= 5e-7
    assert abs(rn.noise_temperature_from_db(10.0) - 2610.0) <= 1e-9
    assert abs(rn.noise_temperature_from_db(3.0) - 288.626071) <= 5e-7


# ----------------------------------------------------------------------------- T3 dB against linear
def test_t3_db_is_not_linear():
    assert abs(rn.noise_factor_from_db(3.0) - 1.9952623149688795) <= 4 * EPS
    assert abs(rn.noise_temperature_from_db(3.0) - 3.0 * 290.0) > 100.0


# ----------------------------------------------------------------------------- T4 cascade: two independent forms
def test_t4_example_cascade_against_both_forms():
    b = rn.noise_budget(EX_CHAIN, _noise())
    Te = d_cascade_te(EX_SPECS, EX_GAINS)
    F_friis = d_friis(EX_SPECS, EX_GAINS)
    assert abs(F_friis - (1 + Te / DT0)) < D("1e-40")                    # analytic equivalence (Decimal)
    assert rel(b.receiver_noise_temperature_k, Te) <= 64 * EPS
    assert rel(b.noise_factor, F_friis) <= 64 * EPS
    assert abs(D(b.noise_figure_db) - ddb(F_friis)) <= D("1e-12")
    assert f"{b.receiver_noise_temperature_k:.6f}" == "172.505287"         # P6 literal
    assert f"{b.noise_figure_db:.7f}" == "2.0271870"
    contrib = [d_stage_te(s, g) for s, g in zip(EX_SPECS, EX_GAINS)]
    P = D(1)
    for k_, (c_, g_) in enumerate(zip(contrib, EX_GAINS)):
        exp = c_ / P
        if exp == 0:
            assert b.stage_contribution_k[k_] == 0.0
        else:
            assert rel(b.stage_contribution_k[k_], exp) <= 64 * EPS
        P *= d(g_)
    assert abs(sum(b.stage_contribution_k) - b.receiver_noise_temperature_k) <= 8 * EPS * b.receiver_noise_temperature_k
    assert list(b.stage_names) == [s.name for s in EX_CHAIN.stages]
    assert np.array_equal(b.stage_gain, np.array(EX_GAINS))


@pytest.mark.parametrize("seed", range(6))
def test_t4b_random_cascades_against_friis(seed):
    rng = np.random.default_rng(1000 + seed)
    M = int(rng.integers(1, 7))
    gdb = rng.uniform(-40.0, 40.0, M)
    names = [f"s{i}" for i in range(M)]
    ch = _chain_of(gdb, names)
    specs = []
    for i, s in enumerate(ch.stages):
        r_ = rng.uniform()
        if s.gain <= 1.0 and r_ < 0.4:
            specs.append(("passive", s.name, float(rng.uniform(1.0, 1000.0))))
        elif r_ < 0.7:
            specs.append(("nf", s.name, float(rng.uniform(0.0, 20.0))))
        else:
            specs.append(("te", s.name, float(rng.uniform(0.0, 5000.0))))
    b = rn.noise_budget(ch, _noise(B=1e6, Ta=50.0, specs=specs, fc=None))
    g = [s.gain for s in ch.stages]
    assert rel(b.noise_factor, d_friis(specs, g)) <= 256 * EPS
    assert rel(b.receiver_noise_temperature_k, d_cascade_te(specs, g)) <= 256 * EPS


# ----------------------------------------------------------------------------- T5 passive loss at any T_p
@pytest.mark.parametrize("L_db,Tp", [(10.0, 290.0), (10.0, 77.0), (10.0, 400.0), (3.0, 1e-6), (0.01, 1e9),
                                     (300.0, 290.0), (1e-9, 290.0)])
def test_t5_passive_loss(L_db, Tp):
    G = rc.RxStage.from_db("pad", -L_db).gain
    Te = rn.passive_noise_temperature(G, Tp)
    exp = (1 / d(G) - 1) * d(Tp)
    assert rel(Te, exp) <= 8 * EPS
    b = rn.noise_budget(rc.ReceiverChainConfig(50.0, (rc.RxStage("pad", G),)),
                        rn.NoiseConfig(1e6, 290.0, (rn.StageNoise.passive("pad", Tp),)))
    assert rel(b.stage_noise_temperature_k[0], exp) <= 8 * EPS
    assert rel(b.stage_noise_factor[0], 1 + exp / DT0) <= 8 * EPS
    if Tp == 290.0:                                                    # P23: NF = attenuation at T0
        assert abs(D(b.noise_figure_db) - ddb(1 / d(G))) <= D("1e-12")


def test_t5b_p7_values():
    G10 = rc.RxStage.from_db("pad", -10.0).gain
    for Tp, F_exp in ((290.0, "10.000000"), (77.0, "3.3896552"), (400.0, "13.413793")):
        b = rn.noise_budget(rc.ReceiverChainConfig(50.0, (rc.RxStage("pad", G10),)),
                            rn.NoiseConfig(1e6, 290.0, (rn.StageNoise.passive("pad", Tp),)))
        assert f"{b.noise_factor:.{len(F_exp.split('.')[1])}f}" == F_exp
    for bad in (0.0, -0.5, 1.5, float("nan")):
        with pytest.raises((TypeError, ValueError)):
            rn.passive_noise_temperature(bad, 290.0)
    with pytest.raises(ValueError):
        rn.passive_noise_temperature(0.5, -1.0)


# ----------------------------------------------------------------------------- T6 order of the cascade
def test_t6_order_matters():
    a = rn.noise_budget(EX_CHAIN, _noise())
    rev = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("cable", -3.0), rc.RxStage.from_db("LNA", 20.0)))
    b = rn.noise_budget(rev, rn.NoiseConfig(600e6, 290.0, (rn.StageNoise.passive("cable", 290.0),
                                                           rn.StageNoise.active_nf("LNA", 2.0))))
    assert f"{b.noise_figure_db:.7f}" == "5.0000000"                       # P6: L F_LNA = 10^0.5
    assert abs(D(b.noise_figure_db) - D(5)) <= D("1e-13")
    assert abs((b.noise_figure_db - a.noise_figure_db) - 2.972813) <= 1e-6
    # P24 (Jankiraman's rule): equal NF, the higher gain first is better
    hi = rn.noise_budget(_chain_of([20.0, 10.0], ["a", "b"]),
                         rn.NoiseConfig(1e6, 290.0, (rn.StageNoise.active_nf("a", 3.0), rn.StageNoise.active_nf("b", 3.0))))
    lo = rn.noise_budget(_chain_of([10.0, 20.0], ["a", "b"]),
                         rn.NoiseConfig(1e6, 290.0, (rn.StageNoise.active_nf("a", 3.0), rn.StageNoise.active_nf("b", 3.0))))
    assert f"{hi.noise_figure_db:.7f}" == "3.0216093" and f"{lo.noise_figure_db:.7f}" == "3.2114019"


def test_t6b_textbook_examples():
    # Jankiraman 2018 p. 98 (P8): two amplifiers 10 dB gain, NF 3 dB; printed "0.21 dB"
    ch = _chain_of([10.0, 10.0], ["amp1", "amp2"])
    b = rn.noise_budget(ch, rn.NoiseConfig(1e3, 290.0, (rn.StageNoise.active_nf("amp1", 3.0),
                                                        rn.StageNoise.active_nf("amp2", 3.0))))
    inc = b.noise_figure_db - 3.0
    assert abs(inc - 0.2114019067325486) <= 1e-12
    assert abs(inc - 0.21) <= 0.005                                        # printed conclusion agrees to 2 decimals
    # Mahafza 2022 p. 240 (P9): F printed 5.3629 / 5.3628, 7.294 dB; exact 5.3619706 (printed value NOT reproduced)
    ch = _chain_of([-1.0, 20.0, -8.0, 60.0], ["cable", "RF amp", "mixer", "IF amp"])
    items = (rn.StageNoise.passive("cable", 290.0), rn.StageNoise.active_nf("RF amp", 6.0),
             rn.StageNoise.active_nf("mixer", 10.0), rn.StageNoise.active_nf("IF amp", 6.0))
    b = rn.noise_budget(ch, rn.NoiseConfig(1e6, 290.0, items))
    specs = (("passive", "cable", 290.0), ("nf", "RF amp", 6.0), ("nf", "mixer", 10.0), ("nf", "IF amp", 6.0))
    assert rel(b.noise_factor, d_friis(specs, [s.gain for s in ch.stages])) <= 64 * EPS
    assert f"{b.noise_factor:.7f}" == "5.3619706" and f"{b.noise_figure_db:.7f}" == "7.2932443"
    assert abs(b.noise_factor - 5.3629) > 5e-4                             # printed value differs: recorded, not "fixed"


# ----------------------------------------------------------------------------- T7 PSD conventions; B_n
def test_t7_one_sided_psd_and_noise_power():
    for T in (0.0, 1e-6, 2.725, 290.0, 1e9):
        assert rel(rn.thermal_psd_classical(T), DK * d(T)) <= 2 * EPS if T else rn.thermal_psd_classical(T) == 0.0
    b = rn.noise_budget(EX_CHAIN, _noise())
    Tsys = _d_sys(290.0)
    assert rel(b.input_noise_psd_w_hz, DK * Tsys) <= 64 * EPS              # one-sided kT_sys, not kT_sys/2 or 2kT_sys
    assert rel(b.input_noise_power_w, DK * Tsys * d(600e6)) <= 64 * EPS    # kills N = 2 kTB (N6)
    assert rel(b.output_noise_psd_w_hz, DK * Tsys * d(EX_CHAIN.total_gain)) <= 64 * EPS


def test_t7b_equivalent_noise_bandwidth_gaussian():
    s, fc = 7.0e6, 2.4e9
    f = np.linspace(fc - 12 * s, fc + 12 * s, 200001)
    H2 = 3.7 * np.exp(-((f - fc) ** 2) / (2 * s * s))
    Bn = rn.equivalent_noise_bandwidth(f, H2)
    assert abs(Bn / (s * math.sqrt(2 * math.pi)) - 1) <= 1e-9              # P26 (one-sided passband)
    # a real passband integrated over (-inf, inf) with its mirror image would give twice this width (not used)
    two_sided = 2 * np.trapezoid(H2, f) / H2.max() if hasattr(np, "trapezoid") else 2 * np.trapz(H2, f) / H2.max()
    assert abs(two_sided / Bn - 2) <= 1e-12
    for bad in ((f, -H2), (f[::-1], H2), (f[:5], H2[:4])):
        with pytest.raises(ValueError):
            rn.equivalent_noise_bandwidth(*bad)


# ----------------------------------------------------------------------------- T8 factor of two (peak envelope)
def test_t8_factor_of_two():
    b = rn.noise_budget(EX_CHAIN, _noise())
    N, R = b.output_noise_power_w, b.output_impedance_ohm
    assert R == 200.0
    assert b.output_envelope_mean_square_w == 2.0 * N                       # E|n_b|^2 = 2 N (P2); kills N5
    assert b.output_quadrature_variance_w == N
    assert rel(b.output_envelope_mean_square_v2, 2 * d(R) * d(N)) <= 4 * EPS
    assert rel(b.output_quadrature_variance_v2, d(R) * d(N)) <= 4 * EPS
    assert rel(b.output_noise_voltage_rms_v, (d(R) * d(N)).sqrt()) <= 4 * EPS
    assert b.input_envelope_mean_square_w == 2.0 * b.input_noise_power_w
    # passband power of a circular envelope: E[x^2] = s_I^2 cos^2 + s_Q^2 sin^2 averaged over phi (exact on the grid)
    phi = 2 * np.pi * np.arange(64) / 64
    sI = sQ = b.output_quadrature_variance_w
    Ex2 = np.mean(sI * np.cos(phi) ** 2 + sQ * np.sin(phi) ** 2)
    assert abs(Ex2 / N - 1) <= 8 * EPS
    assert abs(b.output_envelope_mean_square_w / 2 / N - 1) == 0.0
    # the power-normalized envelope would be 3.0103 dB lower: not this convention
    assert abs(10 * math.log10(b.output_envelope_mean_square_w / N) - 3.0102999566) <= 1e-9
    # P11 literals
    assert f"{b.output_envelope_mean_square_w:.7e}" == "3.8404422e-10"
    assert f"{b.output_envelope_mean_square_v2:.7e}" == "7.6808843e-08"
    assert f"{b.output_noise_voltage_rms_v * 1e3:.8f}" == "0.19597046"
    assert "2 k T_sys B_n G" in b.conventions["envelope"]


# ----------------------------------------------------------------------------- T9 per-stage output noise
def test_t9_stage_output_noise():
    b = rn.noise_budget(EX_CHAIN, _noise())
    acc, P = d(290.0), D(1)
    for k_, (s_, g_) in enumerate(zip(EX_SPECS, EX_GAINS)):
        acc += d_stage_te(s_, g_) / P
        P *= d(g_)
        assert rel(b.stage_output_noise_power_w[k_], DK * d(600e6) * acc * P) <= 64 * EPS
    assert rel(b.stage_output_noise_power_w[-1], d(b.output_noise_power_w)) <= 64 * EPS
    assert b.stage_output_noise_power_w.shape == (4,)


# ----------------------------------------------------------------------------- T10 antenna temperature enters once
@pytest.mark.parametrize("Ta", [0.0, 1e-6, 50.0, 290.0, 1000.0, 1e9])
def test_t10_system_temperature(Ta):
    b = rn.noise_budget(EX_CHAIN, _noise(Ta=Ta))
    exp = _d_sys(Ta)
    assert rel(b.system_noise_temperature_k, exp) <= 64 * EPS
    assert b.antenna_temperature_k == Ta
    assert rel(b.input_noise_power_w, DK * exp * d(600e6)) <= 64 * EPS


# ----------------------------------------------------------------------------- T11 EXAMPLE RF SNR (P11)
def test_t11_example_snr():
    cr = _cr()
    r = rn.rf_snr(cr, _noise())
    p = cr.port
    Nin = DK * _d_sys(290.0) * d(600e6)
    assert r.snr_defined and r.matched_source and r.snr_undefined_reason == ""
    assert rel(r.input_noise_power_w, Nin) <= 64 * EPS
    assert rel(r.output_noise_power_w, Nin * d(EX_CHAIN.total_gain)) <= 64 * EPS
    assert rel(r.snr_rf_coherent[0], d(p.coherent_available_power_w[0]) / Nin) <= 64 * EPS
    for i in range(2):
        assert rel(r.snr_rf_target[i, 0], d(p.available_power_w[i, 0]) / Nin) <= 64 * EPS
    assert rel(r.snr_rf_incoherent_sum[0], d(p.incoherent_available_power_w[0]) / Nin) <= 64 * EPS
    assert f"{float(r.snr_rf_coherent_db[0]):.6f}" == "35.643705"
    assert [f"{float(x):.6f}" for x in r.snr_rf_target_db[:, 0]] == ["39.223346", "35.351928"]
    assert f"{10 * math.log10(float(r.snr_rf_incoherent_sum[0])):.6f}" == "40.715753"
    assert f"{r.budget.system_noise_temperature_k:.6f}" == "462.505287"
    assert f"{r.input_noise_power_w:.7e}" == "3.8313448e-12"
    assert f"{r.output_noise_power_w:.7e}" == "1.9202211e-10"
    assert not bool(r.snr_out_of_domain[0])


# ----------------------------------------------------------------------------- T12 coherent vs incoherent
def test_t12_coherent_is_not_incoherent():
    r = rn.rf_snr(_cr(), _noise())
    dd = 10 * math.log10(float(r.snr_rf_coherent[0]) / float(r.snr_rf_incoherent_sum[0]))
    assert abs(dd - (-5.072048)) <= 1e-6                                   # P11; kills N11
    one = rn.rf_snr(_cr(_port(specs=(TS(8.0, 0.5),))), _noise())
    assert abs(float(one.snr_rf_coherent[0]) - float(one.snr_rf_incoherent_sum[0])) <= (
        float(one.snr_rf_coherent_error_bound[0]) + 16 * EPS * float(one.snr_rf_coherent[0]))
    assert one.snr_rf_target.shape == (1, 1)


# ----------------------------------------------------------------------------- T13 SNR against range (P12)
def test_t13_range_scaling():
    vals = {}
    for R in (7.0, 10.0, 70.0, 100.0):
        r = rn.rf_snr(_cr(_port(w=CW24, specs=(TS(R),))), _noise())
        assert not bool(r.out_of_domain_any[0]) and bool(r.domain_defined_all[0])
        assert r.domain_evaluated["far_field_tx"] and r.domain_evaluated["far_field_rx"]
        lam = D(299792458) / D("2.4e9")
        Pav = D("1.4365888667775937") * lam ** 2 * D(10) / ((4 * DPI) ** 3 * d(R) ** 4)
        exp = Pav / (DK * _d_sys(290.0) * d(600e6))
        assert rel(r.snr_rf_target[0, 0], exp) <= D("1e-12")
        vals[R] = float(r.snr_rf_target[0, 0])
    assert abs(vals[10.0] / vals[100.0] / 1e4 - 1) <= 1e-12                 # -40 dB per decade
    assert abs(vals[7.0] / vals[70.0] / 1e4 - 1) <= 1e-12
    assert [f"{10 * math.log10(vals[R]):.6f}" for R in (7.0, 10.0, 70.0, 100.0)] == \
        ["40.891784", "34.695706", "0.891784", "-5.304294"]


# ----------------------------------------------------------------------------- T14 mismatch refusal
@pytest.mark.parametrize("qm", [0.0, 0.5, 0.999999])
def test_t14_mismatch_refused(qm):
    r = rn.rf_snr(_cr(_port(ant=_ant(mismatch=qm))), _noise())
    assert not r.snr_defined and not r.matched_source
    assert "mismatch" in r.snr_undefined_reason
    for a in (r.snr_rf_coherent, r.snr_rf_coherent_db, r.snr_rf_target, r.snr_rf_target_db, r.snr_rf_incoherent_sum,
              r.snr_rf_coherent_error_bound):
        assert np.all(np.isnan(a))
    assert math.isnan(r.input_noise_power_w) and math.isnan(r.output_noise_power_w)
    ref = rn.noise_budget(EX_CHAIN, _noise())
    assert r.budget.noise_factor == ref.noise_factor                        # receiver-only quantity stays defined
    ok = rn.rf_snr(_cr(_port(ant=_ant(mismatch=1.0))), _noise())
    assert ok.snr_defined and np.all(np.isfinite(ok.snr_rf_coherent))


# ----------------------------------------------------------------------------- T15 limiting cases
def test_t15_limits_qp_zero_temperature_zero_bandwidth():
    z = rn.rf_snr(_cr(_port(ant=_ant(polarization=0.0))), _noise())        # P15
    assert z.snr_defined and np.all(z.snr_rf_coherent == 0.0) and np.all(z.snr_rf_target == 0.0)
    quiet = (("te", "LNA", 0.0), ("passive", "cable", 0.0), ("passive", "1:4 transformer", 0.0),
             ("passive", "phase stage", 0.0))
    q = rn.rf_snr(_cr(), _noise(Ta=0.0, specs=quiet))                     # P16: T_sys = 0
    assert q.budget.system_noise_temperature_k == 0.0 and q.output_noise_power_w == 0.0
    assert np.all(np.isposinf(q.snr_rf_coherent)) and np.all(np.isposinf(q.snr_rf_target))
    assert np.all(np.isnan(q.snr_rf_coherent_error_bound))
    q0 = rn.rf_snr(_cr(_port(ant=_ant(polarization=0.0))), _noise(Ta=0.0, specs=quiet))
    assert np.all(np.isnan(q0.snr_rf_coherent)) and np.all(np.isnan(q0.snr_rf_target))   # 0/0 undefined; kills N18
    b0 = rn.rf_snr(_cr(), _noise(B=0.0, fc=None))                          # B_n = 0
    assert b0.budget.input_noise_power_w == 0.0 and b0.budget.output_noise_power_w == 0.0
    assert not b0.snr_defined and "B_n = 0" in b0.snr_undefined_reason
    assert np.all(np.isnan(b0.snr_rf_coherent)) and np.all(np.isnan(b0.snr_rf_target))  # kills N17


# ----------------------------------------------------------------------------- T16 validation of the noise spec
def test_t16_spec_identity_order_and_inputs():
    good = _noise()
    rn.noise_budget(EX_CHAIN, good)
    swapped = (EX_SPECS[1], EX_SPECS[0]) + EX_SPECS[2:]
    with pytest.raises(ValueError):
        rn.noise_budget(EX_CHAIN, _noise(specs=swapped))                   # kills N14
    with pytest.raises(ValueError):
        rn.noise_budget(EX_CHAIN, _noise(specs=EX_SPECS[:3]))
    with pytest.raises(ValueError):
        rn.noise_budget(EX_CHAIN, _noise(specs=EX_SPECS + (("te", "extra", 1.0),)))
    renamed = (("nf", "lna", 2.0),) + EX_SPECS[1:]
    with pytest.raises(ValueError):
        rn.noise_budget(EX_CHAIN, _noise(specs=renamed))
    passive_lna = (("passive", "LNA", 290.0),) + EX_SPECS[1:]
    with pytest.raises(ValueError):
        rn.noise_budget(EX_CHAIN, _noise(specs=passive_lna))               # passive with G > 1; kills N23
    with pytest.raises((TypeError, ValueError)):
        rn.StageNoise("x", "active", noise_figure_db=2.0, noise_temperature_k=100.0)
    with pytest.raises((TypeError, ValueError)):
        rn.StageNoise("x", "active")
    with pytest.raises((TypeError, ValueError)):
        rn.StageNoise("x", "passive")
    with pytest.raises((TypeError, ValueError)):
        rn.StageNoise("x", "amplifier", noise_figure_db=2.0)
    with pytest.raises((TypeError, ValueError)):
        rn.StageNoise("x", "passive", noise_figure_db=2.0, physical_temperature_k=290.0)
    with pytest.raises(TypeError):
        rn.NoiseConfig()
    for kw in (dict(noise_bandwidth_hz=-1.0), dict(noise_bandwidth_hz=1e-4), dict(noise_bandwidth_hz=2e13),
               dict(noise_bandwidth_hz=float("nan")), dict(noise_bandwidth_hz=1e6, antenna_temperature_k=-1.0),
               dict(noise_bandwidth_hz=1e6, antenna_temperature_k=float("inf")),
               dict(noise_bandwidth_hz=1e6, antenna_temperature_k=1e-7),
               dict(noise_bandwidth_hz=1e9, passband_center_hz=4e8),
               dict(noise_bandwidth_hz=1e6, passband_center_hz=float("nan")),
               dict(noise_bandwidth_hz=1e6, stage_noise=("LNA",))):
        with pytest.raises((TypeError, ValueError)):
            rn.NoiseConfig(**kw)
    for bad in (-1.0, float("nan"), 1e-7, 2e9):
        with pytest.raises((TypeError, ValueError)):
            rn.StageNoise.passive("p", bad)
        with pytest.raises((TypeError, ValueError)):
            rn.StageNoise.active_te("p", bad)
    with pytest.raises(TypeError):
        rn.noise_budget("chain", good)
    with pytest.raises(TypeError):
        rn.noise_budget(EX_CHAIN, "noise")
    with pytest.raises(TypeError):
        rn.rf_snr(_port(), good)                                           # needs a 4.2 ChainResult


# ----------------------------------------------------------------------------- T17 Planck
@pytest.mark.parametrize("f,T,lit", [(2.6525e9, 290.0, "0.99978053"), (2.7e9, 290.0, "0.99977660"),
                                     (1e11, 50.0, "0.95277521"), (2.4e9, 2.725, "0.97901460"),
                                     (2.4e9, 1.0, "0.94351441")])
def test_t17_planck(f, T, lit):
    r = rn.planck_ratio(f, T)
    assert rel(r, d_planck_ratio(f, T)) <= D("1e-13")
    assert f"{r:.8f}" == lit
    assert rel(rn.thermal_psd_planck(T, f), d_planck_ratio(f, T) * DK * d(T)) <= D("1e-13")
    assert rn.planck_ratio(0.0, T) == 1.0 and rn.thermal_psd_planck(T, 0.0) == rn.thermal_psd_classical(T)
    assert rn.planck_ratio(f, 0.0) == 0.0 and rn.thermal_psd_planck(0.0, f) == 0.0


def test_t17b_planck_check_in_result():
    r = rn.rf_snr(_cr(), _noise())
    pc = r.planck_check
    assert pc["f_hz"] == 2.7e9 and pc["temperature_k"] == 290.0             # band upper edge; lowest physical T
    assert f"{pc['ratio']:.8f}" == "0.99977660"
    assert abs(pc["classical_relative_overestimate"] - 2.234463e-4) <= 1e-9
    r2 = rn.rf_snr(_cr(), _noise(Ta=50.0, fc=None))                        # no band: largest finite f_echo
    assert r2.planck_check["temperature_k"] == 50.0
    assert r2.planck_check["f_hz"] == float(np.nanmax(_cr().port.echo_frequency_hz))
    quiet = (("te", "LNA", 0.0), ("te", "cable", 0.0), ("te", "1:4 transformer", 0.0), ("te", "phase stage", 0.0))
    r3 = rn.rf_snr(_cr(), _noise(Ta=0.0, specs=quiet))
    assert r3.planck_check is None                                         # no positive physical temperature


# ----------------------------------------------------------------------------- T18 band containment
def test_t18_band_containment():
    for B, flag in ((100e6, True), (300e6, True), (600e6, False)):        # 300 MHz separates B_n/2 from B_n (N13)
        r = rn.rf_snr(_cr(), _noise(B=B))
        assert r.band_evaluated and r.domain_evaluated["noise_band"]
        assert bool(np.all(r.signal_outside_band)) is flag
        assert bool(r.snr_out_of_domain[0]) is flag
        assert r.signal_outside_band.shape == (2, 1)
    r = rn.rf_snr(_cr(), _noise(fc=None))
    assert not r.band_evaluated and not r.domain_evaluated["noise_band"]
    assert not np.any(r.signal_outside_band)


# ----------------------------------------------------------------------------- T19 copied validity flags
def test_t19_flags_copied_never_cleared():
    cr = _cr(_port(w=CW24, specs=(TS(1.5),)))                              # outside the TX far field
    assert bool(cr.out_of_domain_any[0])
    r = rn.rf_snr(cr, _noise())
    assert bool(r.out_of_domain_any[0]) and bool(r.snr_out_of_domain[0])   # kills N20
    assert np.array_equal(r.uncertain, cr.uncertain) and np.array_equal(r.domain_defined_all, cr.domain_defined_all)
    for k_ in cr.domain_evaluated:
        assert r.domain_evaluated[k_] == cr.domain_evaluated[k_]
    t = np.array([0.0031, 0.02, float("nan")])                              # 0.02: repetition boundary (uncertain)
    cr2 = _cr(_port(t=t))
    r2 = rn.rf_snr(cr2, _noise())
    assert np.array_equal(r2.uncertain, cr2.uncertain)
    assert np.isnan(r2.snr_rf_coherent[2]) and np.isnan(r2.snr_rf_coherent_error_bound[2])
    assert np.all(np.isnan(r2.snr_rf_coherent_error_bound[np.asarray(cr2.uncertain)]))


# ----------------------------------------------------------------------------- T20 equality with 4.2 outputs
def test_t20_output_ratio_equals_input_ratio():
    cr = _cr()
    r = rn.rf_snr(cr, _noise())
    out = np.asarray(cr.target_output_power_w) / r.output_noise_power_w
    assert np.all(np.abs(out / r.snr_rf_target - 1) <= 16 * EPS)          # kills N12
    assert abs(r.output_noise_power_w / r.input_noise_power_w / EX_CHAIN.total_gain - 1) <= 8 * EPS   # P4


# ----------------------------------------------------------------------------- T21 numerical bounds (Decimal)
@pytest.mark.parametrize("seed", range(40))
def test_t21_bounds_hold_on_adversarial_chains(seed):
    rng = np.random.default_rng(seed)
    M = int(rng.integers(0, 7))
    gdb, cum = [], 0.0
    for _ in range(M):
        g = float(rng.choice([rng.uniform(-300, 300), rng.uniform(-3, 0), -1e-9, 0.0]))
        if abs(cum + g) > 600:
            g = 0.0
        cum += g
        gdb.append(g)
    names = [f"s{i}" for i in range(M)]
    ch = _chain_of(gdb, names)
    specs = []
    for s in ch.stages:
        r_ = rng.uniform()
        T_ = float(rng.choice([0.0, 1e-6, rng.uniform(1, 1e3), 1e9]))
        if s.gain <= 1.0 and r_ < 0.4:
            specs.append(("passive", s.name, T_))
        elif r_ < 0.75:
            specs.append(("nf", s.name, float(rng.choice([0.0, 1e-9, 1e-6, rng.uniform(0, 30), 100.0]))))
        else:
            specs.append(("te", s.name, T_))
    Ta = float(rng.choice([0.0, 1e-6, 290.0, 1e9]))
    B = float(rng.choice([0.0, 1e-3, 1e6, 1e13]))
    b = rn.noise_budget(ch, _noise(B=B, Ta=Ta, specs=specs, fc=None))
    g = [s.gain for s in ch.stages]
    Te = d_cascade_te(specs, g)
    Ts = d(Ta) + Te
    Gt = D(1)
    for x in g:
        Gt *= d(x)
    for val, exact, eta in ((b.receiver_noise_temperature_k, Te, b.receiver_noise_temperature_rel_bound),
                            (b.system_noise_temperature_k, Ts, b.system_noise_temperature_rel_bound),
                            (b.input_noise_power_w, DK * Ts * d(B), b.input_noise_rel_bound),
                            (b.output_noise_power_w, DK * Ts * d(B) * Gt, b.output_noise_rel_bound)):
        assert math.isfinite(val) and val >= 0.0
        if exact == 0:
            assert val == 0.0
        else:
            assert val >= 2.2250738585072014e-308                          # normal float, no underflow
            assert rel(val, exact) <= d(eta), (val, exact, eta)
        assert 0.0 <= eta <= 1e-10


# ----------------------------------------------------------------------------- T22 SNR bound and its NaN guard
def test_t22_snr_bound_and_guard():
    cr = _cr()
    r = rn.rf_snr(cr, _noise())
    Nin = DK * _d_sys(290.0) * d(600e6)
    e = float(r.snr_rf_coherent_error_bound[0])
    assert math.isfinite(e) and e >= U * float(r.snr_rf_coherent[0])
    assert abs(d(r.snr_rf_coherent[0]) - d(cr.port.coherent_available_power_w[0]) / Nin) <= d(e)
    # inherited bound dominates (~1e-5 relative here)
    assert e / float(r.snr_rf_coherent[0]) < 1e-4
    p = cr.port
    tiny = dataclasses.replace(p, available_phasor=np.asarray(p.available_phasor) * 1e-155,
                               coherent_available_power_w=np.asarray(p.coherent_available_power_w) * 1e-310)
    crt = dataclasses.replace(cr, port=tiny)
    rt = rn.rf_snr(crt, _noise())
    assert float(rt.signal_power_coherent_w[0]) != 0.0
    assert np.isnan(rt.snr_rf_coherent_error_bound[0])                    # subnormal-small power: bound refused; kills N24


# ----------------------------------------------------------------------------- T23 antenna efficiency bookkeeping
def test_t23_antenna_port_temperature_and_double_counting():
    assert rel(rn.antenna_port_temperature(50.0, 0.8, 290.0), D(98)) <= 4 * EPS          # P22
    assert rn.antenna_port_temperature(50.0, 1.0, 290.0) == 50.0
    assert rn.antenna_port_temperature(50.0, 0.0, 290.0) == 290.0
    assert abs(rn.antenna_port_temperature(290.0, 0.37, 290.0) - 290.0) <= 4 * EPS * 290.0
    for bad in ((50.0, 1.1, 290.0), (50.0, -0.1, 290.0), (-1.0, 0.5, 290.0), (50.0, 0.5, float("nan"))):
        with pytest.raises((TypeError, ValueError)):
            rn.antenna_port_temperature(*bad)
    # P25: (a) G_r = e_r D = 10, T_a from e_r; (b) G_r = D = 12.5, T_a = T_ext, ohmic loss as first passive stage
    Text, er, Tp = 50.0, 0.8, 290.0
    a = rn.rf_snr(_cr(_port(ant=_ant(10.0))), _noise(Ta=rn.antenna_port_temperature(Text, er, Tp)))
    chain_b = rc.ReceiverChainConfig(50.0, (rc.RxStage("antenna loss", er),) + EX_CHAIN.stages)
    b = rn.rf_snr(rc.receive_chain(_port(ant=_ant(12.5)), chain_b),
                  _noise(Ta=Text, specs=(("passive", "antenna loss", Tp),) + EX_SPECS))
    assert np.all(np.abs(b.snr_rf_target / a.snr_rf_target - 1) <= 1e-13)
    assert np.all(np.abs(b.snr_rf_coherent / a.snr_rf_coherent - 1) <= 1e-13)


# ----------------------------------------------------------------------------- T24 metadata and provenance
def test_t24_metadata_labels_provenance_read_only():
    cr = _cr()
    snap = {k_: np.array(getattr(cr.port, k_), copy=True) for k_ in ("available_power_w", "available_phasor")}
    r = rn.rf_snr(cr, _noise())
    for k_, v_ in snap.items():
        assert np.array_equal(np.asarray(getattr(cr.port, k_)), v_, equal_nan=True)
    assert r.label == "SYNTHETIC" and r.budget.label == "SYNTHETIC"
    for word in ("NOT", "mixer", "detection"):
        assert word in r.scope
    assert "matched" in r.budget.scope
    assert r.provenance.get("fingerprint") and r.budget.provenance.get("fingerprint")
    for key in ("snr_rf_coherent", "input_noise_power_w", "system_noise_temperature_k", "noise_bandwidth_hz"):
        assert key in r.units or key in r.budget.units
    assert "B_n" in r.conventions["noise_bandwidth"] and "IF" in r.conventions["noise_bandwidth"]
    assert "q_m" in r.conventions["mismatch"]
    assert "classical" in r.conventions["planck"]
    for a in (r.snr_rf_coherent, r.snr_rf_target, r.signal_outside_band, r.budget.stage_noise_temperature_k):
        assert not a.flags.writeable
    assert rn.BOLTZMANN_J_PER_K == 1.380649e-23 and rn.PLANCK_J_S == 6.62607015e-34 and rn.T0_K == 290.0


# ----------------------------------------------------------------------------- T25 accepted modules unchanged
STAGE_FILES = {"stage-3-complete": ["fmcwsim/waveform.py", "fmcwsim/antenna.py", "fmcwsim/transmitter.py",
                                    "fmcwsim/tx_chain.py", "fmcwsim/target.py", "fmcwsim/radar_equation.py",
                                    "fmcwsim/moving_target.py", "fmcwsim/multi_target.py",
                                    "fmcwsim/moving_scene.py", "fmcwsim/stage3.py"],
               "840b891": ["fmcwsim/receiver.py"],
               "2d65664": ["fmcwsim/rx_chain.py"]}


@pytest.mark.parametrize("ref", sorted(STAGE_FILES))
def test_t25_accepted_modules_unchanged(ref):
    root = Path(__file__).resolve().parents[1]
    if subprocess.run(["git", "rev-parse", "--verify", "-q", ref], cwd=root, capture_output=True).returncode != 0:
        pytest.skip(f"{ref} not present in this checkout")
    dd = subprocess.run(["git", "diff", "--quiet", ref, "--"] + STAGE_FILES[ref], cwd=root)
    assert dd.returncode == 0, f"modules changed since {ref}"


# ----------------------------------------------------------------------------- T26 no noise samples (P-04)
def test_t26_no_sample_generation():
    src = inspect.getsource(rn)
    assert "random" not in src and "rng" not in src
    assert not [n for n in dir(rn) if "sample" in n.lower() and callable(getattr(rn, n))]


# ----------------------------------------------------------------------------- T27 numerical domain extremes
def test_t27_extremes_stay_normal_and_finite():
    hi = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("pad", -300.0), rc.RxStage.from_db("pad2", -300.0),
                                       rc.RxStage.from_db("amp", 300.0), rc.RxStage.from_db("amp2", 300.0)))
    b = rn.noise_budget(hi, rn.NoiseConfig(1e13, 1e9, (rn.StageNoise.passive("pad", 1e9),
                                                       rn.StageNoise.passive("pad2", 1e9),
                                                       rn.StageNoise.active_nf("amp", 100.0),
                                                       rn.StageNoise.active_te("amp2", 1e9))))
    for v in (b.receiver_noise_temperature_k, b.input_noise_power_w, b.output_noise_power_w, b.noise_figure_db):
        assert math.isfinite(v) and v > 0
    lo = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("pad", -300.0), rc.RxStage.from_db("pad2", -300.0)))
    b = rn.noise_budget(lo, rn.NoiseConfig(1e-3, 1e-6, (rn.StageNoise.active_te("pad", 0.0),
                                                        rn.StageNoise.active_te("pad2", 0.0))))
    assert b.output_noise_power_w >= 2.2250738585072014e-308
    assert rel(b.output_noise_power_w, DK * d(1e-6) * d(1e-3) * d(lo.stages[0].gain) * d(lo.stages[1].gain)) <= \
        d(b.output_noise_rel_bound)


# ----------------------------------------------------------------------------- T28 bandwidth scaling (P3, P13)
def test_t28_bandwidth_scaling():
    a = rn.rf_snr(_cr(), _noise(B=600e6, fc=None))
    b = rn.rf_snr(_cr(), _noise(B=1200e6, fc=None))
    assert abs(b.input_noise_power_w / a.input_noise_power_w - 2) <= 8 * EPS
    assert np.all(np.abs(b.snr_rf_coherent / a.snr_rf_coherent - 0.5) <= 8 * EPS)
    c = rn.rf_snr(_cr(), _noise(B=6e9, fc=None))
    assert np.all(np.abs(10 * np.log10(c.snr_rf_target / a.snr_rf_target) + 10.0) <= 1e-12)


# ----------------------------------------------------------------------------- T29 gain scaling (P4)
def test_t29_output_noise_scales_with_gain_input_noise_does_not():
    base = rn.noise_budget(EX_CHAIN, _noise())
    ch2 = rc.ReceiverChainConfig(50.0, EX_CHAIN.stages + (rc.RxStage.from_db("post", 30.0),))
    b2 = rn.noise_budget(ch2, _noise(specs=EX_SPECS + (("te", "post", 0.0),)))
    assert b2.input_noise_power_w == base.input_noise_power_w
    assert abs(b2.output_noise_power_w / base.output_noise_power_w / ch2.stages[-1].gain - 1) <= 8 * EPS
    assert abs(base.output_noise_power_w / base.input_noise_power_w / EX_CHAIN.total_gain - 1) <= 8 * EPS


# ----------------------------------------------------------------------------- T30 kT0 (P1)
def test_t30_kT0():
    v = rn.thermal_psd_classical(rn.T0_K)
    assert rel(v, D("4.00388210e-21")) <= 2 * EPS
    assert f"{10 * math.log10(v / 1e-3):.5f}" == "-173.97519"
    assert rn.thermal_psd_classical(0.0) == 0.0
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError)):
            rn.thermal_psd_classical(bad)
