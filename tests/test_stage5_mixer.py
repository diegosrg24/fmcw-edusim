"""Increment 5.1: ideal real mixer (record docs/reviews/5.1_ideal_real_mixer_validation.md).

PRE-REGISTERED (committed before fmcwsim/mixer.py exists). T1-T32 map to predictions P1-P30 of the record (section 8).
Oracles, none sharing code with fmcwsim.mixer:
  O1 direct product of real RF and LO waveforms built from the exact rational phase oracle of 3.3 (M3._cyc/_kin);
  O2 exact difference phase (Fraction) at full scale; O3 closed-form stationary sawtooth (Decimal);
  O4 Stage 4 limiting case; O5 numerical instantaneous frequency; O6 exact power cases.
Every number is SYNTHETIC (EXAMPLE parameters).
"""
import cmath
import dataclasses
import math
import subprocess
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

import test_nb_b2_moving_target as M3
import test_nb_b3_receive_antenna as R41
import test_nb_b3_rx_noise as T43
from fmcwsim import mixer as mx
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import waveform as wf

getcontext().prec = 50
EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
TS = s3.TargetSpec
C0 = M3.C0
SAW, TRI, SFCW, CW, SAW_IDLE = M3.SAW, M3.TRI, M3.SFCW, M3.CW, M3.SAW_IDLE
TH_TX = M3.TXC.phase_rad                    # 0.7 rad EXAMPLE TX phase
EX_CHAIN = T43.EX_CHAIN                     # R_M = 200 ohm, Theta = pi/3, G = 17 dB
THETA = EX_CHAIN.total_insertion_phase_rad
ROOT = Path(__file__).resolve().parents[1]

# educationally scaled configurations (audio-range carrier, scaled propagation speed): O1 / O6 only
C_S = 1000.0
SAW_S = wf.make_waveform(wf.example_scaled("sawtooth"))     # 1 kHz + 4 kHz in 10 ms, idle 2.25 ms
TRI_S = wf.make_waveform(wf.example_scaled("triangle"))
CW_S = wf.example_cw_scaled()                               # 1 kHz
SFCW_S = wf.example_sfcw_scaled()                           # 1 kHz + 8 x 500 Hz, 2.5 ms steps
SAW_HI = wf.SawtoothFMCW(50e3, 2e3, 10e-3)                  # test-only scaled chirp with f_sum >> beat (T23)
ANT_S = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_gain")
ANT_F = rx.ReceiveAntennaConfig(10.0, 2.4e9, "constant_gain")

MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)          # g = 0.5
CONV = mx.example_conversion_gain_mixer()                                        # -6 dB, 50 ohm (ASSUMED)


def _cfg(w, specs, ant=ANT_F, chain=EX_CHAIN, **kw3):
    return s4.Stage4Config(stage3=s3.Stage3Config(w, M3.TXC, M3.ANT, M3.A_IN, tuple(specs), **kw3),
                           antenna=ant, chain=chain, noise=None)


def _r4(w, specs, t, ant=ANT_F, chain=EX_CHAIN, **kw3):
    return s4.simulate(_cfg(w, specs, ant, chain, **kw3), np.asarray(t, dtype=float))


def _mix(w, specs, t, mixer=MULT, ant=ANT_F, chain=EX_CHAIN, strict=True, **kw3):
    r4 = _r4(w, specs, t, ant, chain, **kw3)
    return r4, mx.mix_real(r4, mixer, total_output_strict=strict)


def _model(w, phase_model):
    if phase_model is not None:
        return phase_model
    return "continuous" if isinstance(w, wf.SteppedFrequencyWaveform) else "vco"


def _trep(w):
    return None if isinstance(w, wf.CWWaveform) else w.T_rep


def _frac(x):
    return x - math.floor(x)


def _cyc_pair(w, t, spec, c, model, delay_model="exact"):
    """Exact (cyc(t), cyc(t - tau), tau) as Fractions (3.3 oracle)."""
    tau = M3._kin(spec.range_m, spec.velocity_mps, spec.t_ref_s, c, t, delay_model, _trep(w))
    tF = F(t)
    return M3._cyc(w, tF, model), M3._cyc(w, tF - tau, model), tau


def _beta_exact(w, t, spec, c, model, theta_lo, delay_model="exact"):
    a, b, _ = _cyc_pair(w, t, spec, c, model, delay_model)
    return TWO_PI * float(a - b) - cmath.phase(spec.reflection) + THETA + theta_lo


def _g(r):
    return r.voltage_conversion


# ============================================================================ T1-T3 configuration (P30)
def test_t1_config_validation():
    with pytest.raises(ValueError):
        mx.MixerConfig("multiplier", k_m_per_v=2.0)                                  # A_LO missing
    with pytest.raises(ValueError):
        mx.MixerConfig("multiplier", lo_amplitude_v=1.0)                             # k_m missing
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mx.MixerConfig("multiplier", k_m_per_v=bad, lo_amplitude_v=1.0)
        with pytest.raises(ValueError):
            mx.MixerConfig("multiplier", k_m_per_v=1.0, lo_amplitude_v=bad)
    with pytest.raises(ValueError):
        mx.MixerConfig("multiplier", k_m_per_v=1.0, lo_amplitude_v=1.0, conversion_gain_db=-6.0)
    with pytest.raises(ValueError):                                                  # Q3: rho = 1 enforced
        mx.MixerConfig("multiplier", k_m_per_v=1.0, lo_amplitude_v=1.0, sum_to_difference_ratio=0.5)
    mx.MixerConfig("multiplier", k_m_per_v=1.0, lo_amplitude_v=1.0, sum_to_difference_ratio=1.0)
    with pytest.raises(ValueError):
        mx.MixerConfig("conversion_gain")                                            # G_c missing
    with pytest.raises(ValueError):
        mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, k_m_per_v=1.0)
    with pytest.raises(ValueError):
        mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, lo_amplitude_v=1.0)
    for bad in (float("nan"), float("inf"), 301.0, -301.0):
        with pytest.raises(ValueError):
            mx.MixerConfig("conversion_gain", conversion_gain_db=bad)
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, sum_to_difference_ratio=bad)
    for bad in (0.0, 1e-10, 2e12, float("nan")):
        with pytest.raises(ValueError):
            mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, if_impedance_ohm=bad)
    for bad in (7.0, -7.0, float("nan")):
        with pytest.raises(ValueError):
            mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, lo_phase_rad=bad)
    for bad in (0.0, -1e-3, float("nan")):
        with pytest.raises(ValueError):
            mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, sum_phase_tolerance_rad=bad)
    with pytest.raises(ValueError):
        mx.MixerConfig("switching", conversion_gain_db=-6.0)
    with pytest.raises(TypeError):
        mx.mix_real("not a result", MULT)
    r4 = _r4(CW, [TS(10.0)], [0.0031])
    with pytest.raises(TypeError):
        mx.mix_real(r4, "not a mixer")


def test_t2_model_kinds_and_example():
    assert MULT.model_kind == "ideal_multiplier"
    assert CONV.model == "conversion_gain" and CONV.conversion_gain_db == -6.0 and CONV.if_impedance_ohm == 50.0
    assert CONV.lo_phase_rad == 0.0 and CONV.model_kind == "fixed_conversion"
    ph = mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, sum_to_difference_ratio=0.5)
    assert ph.model_kind == "phenomenological_sum_level"
    assert "ASSUMED" in (mx.example_conversion_gain_mixer.__doc__ or "")
    with pytest.raises(dataclasses.FrozenInstanceError):
        MULT.lo_phase_rad = 1.0


def test_t3_labels_and_scope():
    r4, r = _mix(SAW, [TS(10.0, 0.5)], [0.0031, 0.0123])
    assert r.label == "SYNTHETIC" and r.stage4 is r4
    s = r.scope.lower()
    assert "not filtered" in s and "single real channel" in s
    assert r.beat_sign_observable is False


# ============================================================================ T4 conversion (P1)
def test_t4_conversion_parameters_decimal():
    r4, r = _mix(SAW, [TS(10.0)], [0.0031])
    assert r.rf_impedance_ohm == 200.0 and r.if_impedance_ohm == 50.0
    g = D(2) * D("0.5") / 2
    assert D(_g(r)) == g
    assert abs(D(r.conversion_gain) - g * g * D(200) / D(50)) <= 4 * D(EPS)
    rc_ = mx.mix_real(r4, CONV)
    gc = D(10) ** (D(-6) / D(10))
    g2 = (gc * D(50) / D(200)).sqrt()
    assert abs(D(rc_.voltage_conversion) / g2 - 1) <= 8 * D(EPS)
    assert abs(D(rc_.conversion_gain) / gc - 1) <= 8 * D(EPS)
    assert rc_.lo_amplitude_v is None and rc_.k_m_per_v is None
    r2 = mx.mix_real(r4, mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=1.0))
    assert np.allclose(r2.difference_v, 2 * r.difference_v, rtol=8 * EPS, atol=0)
    # the ratio is R_IF / R_RF, not its inverse: R_M = 200 ohm, R_IF = 50 ohm
    assert abs(rc_.voltage_conversion - math.sqrt(10 ** -0.6 / 4)) <= 8 * EPS


# ============================================================================ T5 sum amplitude (P2)
def test_t5_sum_amplitude_models():
    t = [0.0031, 0.0123]
    r4, r = _mix(SAW, [TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))], t)
    assert np.allclose(r.target_sum_amplitude_v, _g(r) * r4.chain_result.target_output_voltage_peak_v, rtol=8 * EPS)
    assert np.allclose(r.target_sum_amplitude_v, np.abs(r.target_difference_envelope_v), rtol=16 * EPS)
    ph = mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, sum_to_difference_ratio=0.5)
    rp = mx.mix_real(r4, ph)
    rf = mx.mix_real(r4, CONV)
    assert rp.model_kind == "phenomenological_sum_level"
    assert np.allclose(rp.target_sum_amplitude_v, 0.5 * rf.target_sum_amplitude_v, rtol=8 * EPS)
    assert np.allclose(rp.difference_v, rf.difference_v, rtol=0, atol=0)


# ============================================================================ T6 reconstruction (P3)
RECON = [
    (CW, None, [TS(10.0)], ANT_F),
    (SAW, "vco", [TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))], ANT_F),
    (SAW, "reset", [TS(9.0, 0.0, np.exp(2.1j))], ANT_F),
    (TRI, "vco", [TS(9.0, 0.2), TS(12.0, 0.0, -0.5)], ANT_F),
    (SFCW, "coherent", [TS(8.0), TS(12.0, 0.0, -0.5)], ANT_F),
    (SFCW, "continuous", [TS(8.0, 0.4)], rx.ReceiveAntennaConfig(10.0, 2.4e9, "constant_gain", mismatch=0.7,
                                                                  polarization=0.6)),
    (CW, None, [TS(10.0, 0.0, 1.0), TS(10.0, 0.0, -1.0)], ANT_F),                    # deep cancellation
]


@pytest.mark.parametrize("w,pm,specs,ant", RECON)
def test_t6_per_target_reconstruction(w, pm, specs, ant):
    kw = {} if pm is None else {"phase_model": pm}
    t = np.array([0.0031, 0.0123, 1.2345, 19.876543])     # PRC-1: was 987.6543 s (moving targets past the radar)
    r4 = _r4(w, specs, t, ant=ant, **kw)
    ph, res, tol = mx.reconstruct_target_phasors(r4)
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v)
    L = np.asarray(r4.stage3.phase_lags_rad)
    N, M = len(specs), len(EX_CHAIN.stages)
    tol_exp = 16 * EPS * np.sum(V * (N + M + 4 + np.abs(L) + abs(THETA)), axis=0)
    assert np.all(np.isfinite(res))
    assert np.all(res <= tol) and np.all(tol <= tol_exp * (1 + 1e-12))
    assert np.all(np.abs(np.sum(ph, axis=0) - r4.output_voltage_phasor_v) <= tol_exp)
    assert np.allclose(np.abs(ph), V, rtol=8 * EPS, atol=0)
    d_ang = np.angle(ph * np.exp(1j * (L + THETA)))
    assert np.all(np.abs(d_ang) <= 16 * EPS * (1 + np.abs(L) + abs(THETA)))
    r = mx.mix_real(r4, MULT)
    assert r.reconstruction_ok is True
    assert np.array_equal(r.reconstruction_residual_v, res) and np.array_equal(r.target_rf_phasor_v, ph)


# ============================================================================ T7 Stage 4 limiting case (P4)
@pytest.mark.parametrize("theta_lo", [0.0, 0.9, -2.5, 2 * math.pi])
def test_t7_stage4_limiting_case(theta_lo):
    t = [0.0031, 0.0123, 5.5003]                          # PRC-2: was 5.5 s (on a repetition boundary: masked NaN)
    m = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=theta_lo)
    r4, r = _mix(SAW, [TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))], t, mixer=m)
    v = np.asarray(r4.output_voltage_phasor_v)
    oracle = 0.5 * np.exp(-1j * theta_lo) * v
    e = r.difference_error_bound_v
    assert np.all(np.abs(r.difference_envelope_v - oracle) <= e)
    assert np.all(np.abs(r.difference_v - oracle.real) <= e)
    m2 = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5,
                        lo_phase_rad=theta_lo - math.pi if theta_lo > 0 else theta_lo + math.pi)
    r2 = mx.mix_real(r4, m2)
    assert np.all(np.abs(r2.difference_v + r.difference_v) <= e + r2.difference_error_bound_v)


# ============================================================================ T8 direct product (P5, O1)
def _o1(w, specs, t, pm=None, mixer=MULT, c=C_S):
    """Oracle k_m v_RF v_LO with V_i from Stage 4 and exact rational phases."""
    kw = {"c": c}
    if pm is not None:
        kw["phase_model"] = pm
    r4, r = _mix(w, specs, t, mixer=mixer, ant=ANT_S, **kw)
    model = _model(w, pm)
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v)
    out = np.zeros(len(t))
    vrf = np.zeros(len(t))
    for j, tj in enumerate(t):
        acc = 0.0
        for i, sp in enumerate(specs):
            a, b, _ = _cyc_pair(w, tj, sp, c, model)
            ph_echo = TWO_PI * _frac(b) + TH_TX + cmath.phase(sp.reflection) - THETA
            acc += V[i][j] * math.cos(ph_echo)
        a = M3._cyc(w, F(tj), model)
        vlo = mixer.lo_amplitude_v * math.cos(TWO_PI * _frac(a) + TH_TX + mixer.lo_phase_rad)
        vrf[j] = acc
        out[j] = mixer.k_m_per_v * acc * vlo
    return r4, r, out, V


O1_CASES = [
    (SAW_S, "vco", [TS(1.0)]),
    (SAW_S, "reset", [TS(1.2, 0.0, np.exp(0.8j))]),
    (TRI_S, "vco", [TS(0.9, 0.3)]),
    (CW_S, None, [TS(1.0, -0.4)]),
    (SFCW_S, "continuous", [TS(1.1)]),
    (SFCW_S, "coherent", [TS(1.1, 0.2)]),
    (SAW_S, "vco", [TS(0.8, 0.2), TS(1.3, -0.1, -0.6)]),
]


@pytest.mark.parametrize("w,pm,specs", O1_CASES)
def test_t8_direct_product(w, pm, specs):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 1201)                 # one repetition: same-rep and cross-boundary
    r4, r, o, V = _o1(w, specs, t, pm)
    assert r.total_output_evaluated is True
    ok = np.isfinite(r.total_v)
    assert ok.mean() >= 0.9
    tol = r.total_error_bound_v + 16 * EPS * MULT.k_m_per_v * MULT.lo_amplitude_v * np.sum(V, axis=0) * (1 + TWO_PI)
    assert np.all(np.abs(r.total_v[ok] - o[ok]) <= tol[ok])
    assert np.any(np.any(r.in_transition, axis=0)[ok]) or isinstance(w, wf.CWWaveform)
    assert np.allclose(r.difference_v + r.sum_v, r.total_v, rtol=0, atol=4 * EPS * np.nanmax(np.abs(r.total_v)),
                       equal_nan=True)


# ============================================================================ T9 exact difference phase (P6, O2)
@pytest.mark.parametrize("w,pm", [(SAW, "vco"), (SAW, "reset"), (TRI, "vco"), (SFCW, "continuous"),
                                  (SFCW, "coherent"), (CW, None)])
def test_t9_exact_difference_phase(w, pm):
    specs = [TS(10.0, 0.0, np.exp(0.4j)), TS(13.7, 0.0, -0.8)]
    T = w.T_rep if math.isfinite(w.T_rep) else 0.02
    Tb = w.T_step if isinstance(w, wf.SteppedFrequencyWaveform) else T
    tau0 = 2 * 10.0 / C0
    same = [0.0031, 12.34567, 987.6543]
    cross = [float(n * Tb + 0.5 * tau0) for n in (1, 617, 49383)]           # t and t - tau across a boundary
    t = np.array(same + cross)
    kw = {} if pm is None else {"phase_model": pm}
    r4, r = _mix(w, specs, t, **kw)
    assert np.all(np.isfinite(r.difference_v))
    model = _model(w, pm)
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v)
    g = _g(r)
    o = np.zeros(len(t))
    tol_o = np.zeros(len(t))
    for j, tj in enumerate(t):
        for i, sp in enumerate(specs):
            b = _beta_exact(w, float(tj), sp, C0, model, 0.0)
            o[j] += g * V[i][j] * math.cos(b)
            tol_o[j] += g * V[i][j] * 4 * EPS * (1 + abs(b))
    assert np.all(np.abs(r.difference_v - o) <= r.difference_error_bound_v + tol_o)
    if not isinstance(w, wf.CWWaveform):
        assert np.any(r.in_transition[:, 3:]) and not np.any(r.in_transition[:, :3])


# ============================================================================ T10 closed form (P7, O3)
def test_t10_closed_form_stationary_sawtooth():
    R, gam = 10.0, np.exp(0.4j)
    t = np.array([0.0031, 0.0123, 20.0071])
    r4, r = _mix(SAW, [TS(R, 0.0, gam)], t)
    cfg = SAW.cfg
    f0, S = D(cfg.f0), D(cfg.B) / D(cfg.Tc)
    tau = 2 * D(R) / D(C0)
    PI = D("3.14159265358979323846264338327950288419716939937510")
    Vt = r4.chain_result.target_output_voltage_peak_v[0]          # PRC-6: per-instant amplitude (was the array)
    for j, tj in enumerate(t):
        V = Vt[j]
        x = D(float(tj)) - D(math.floor(float(F(tj) / F(cfg.T_rep)))) * D(cfg.T_rep)
        assert x > tau
        L = 2 * PI * (f0 * tau + S * x * tau - S * tau * tau / 2)
        beta = float(L) - cmath.phase(gam) + THETA
        tol_l = 16 * EPS * TWO_PI * SAW.f_max * (SAW.T_rep + float(tau)) + TWO_PI * float(S * tau) * 2 * EPS * tj
        assert abs(r.target_difference_v[0][j] - _g(r) * V * math.cos(beta)) <= _g(r) * V * (tol_l + 8 * EPS * abs(beta))
        tol_f = float(S) * 64 * EPS * max(tj, SAW.T_rep + float(tau)) + 16 * EPS * SAW.f_max
        assert abs(r.beat_frequency_hz[0][j] - (-float(S * tau))) <= tol_f
        assert abs(r.observed_frequency_hz[0][j] - float(S * tau)) <= tol_f


# ============================================================================ T11 sign relations (P8)
def test_t11_sign_relations():
    t = np.array([0.0031, 0.0123, 5.5003, 20.0 + 3e-8])         # PRC-2: was 5.5 s (triangle apex: masked)
    r4, r = _mix(TRI, [TS(8.0, 0.5), TS(10.0, -0.3)], t)
    df = np.asarray(r4.stage3.frequency_offsets_hz)
    assert np.array_equal(r.frequency_difference_hz, df)
    assert np.array_equal(r.beat_frequency_hz, -df)
    assert np.array_equal(r.observed_frequency_hz, np.abs(df))
    assert r.beat_sign_observable is False
    beta = np.linspace(-50, 50, 101)                                 # cos(beta) = cos(-beta): real channel blind to sign
    assert np.array_equal(np.real(np.exp(1j * beta)), np.real(np.exp(-1j * beta)))


# ============================================================================ T12 CW Doppler (P9)
@pytest.mark.parametrize("v", [-1.5, 1.5, 0.0])
def test_t12_cw_doppler(v):
    t = np.array([0.0031, 1.25])
    r4, r = _mix(CW, [TS(10.0, v)], t)
    f = CW.f0
    fD = float(-2 * F(v) / (F(C0) + F(v)) * F(f))
    assert np.all(np.abs(r.doppler_frequency_hz[0] - fD) <= 16 * EPS * f)
    assert np.all(np.abs(r.beat_frequency_hz[0] - fD) <= 16 * EPS * f)
    if v < 0:
        assert np.all(r.beat_frequency_hz[0] > 0)
    elif v > 0:
        assert np.all(r.beat_frequency_hz[0] < 0)
    else:
        assert np.all(r.beat_frequency_hz[0] == 0) and np.all(r.difference_is_dc[0])
        assert abs(r.difference_v[0] - r.difference_v[1]) <= r.difference_error_bound_v[0] + r.difference_error_bound_v[1]
    assert np.all(np.abs(r.observed_frequency_hz[0] - abs(fD)) <= 16 * EPS * f)


def _ftol(w, t):
    S = abs(w.cfg.slope) if isinstance(w, wf.LinearFMWaveform) else 0.0
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0
    return S * 64 * EPS * max(abs(t), T + 1e-6) + 16 * EPS * w.f_max * 2


# ============================================================================ T13 sawtooth moving (P10)
@pytest.mark.parametrize("v", [-3.0, 3.0])
def test_t13_sawtooth_moving_signs(v):
    t = np.array([0.0031, 0.0123])
    r4, r = _mix(SAW, [TS(10.0, v)], t)
    S = SAW.cfg.slope
    for j, tj in enumerate(t):
        lag, f_echo, off, tau, _ = M3._oracle(SAW, float(tj), 10.0, v)
        assert abs(r.beat_frequency_hz[0][j] - (-off)) <= _ftol(SAW, tj)
        fD = r.doppler_frequency_hz[0][j]
        assert (fD > 0) == (v < 0)
        assert abs(r.beat_frequency_hz[0][j] - (-S * tau + fD)) <= _ftol(SAW, tj) + abs(S) * 8 * EPS * tau


# ============================================================================ T14 triangle (P11)
@pytest.mark.parametrize("v", [0.0, -2.0])
def test_t14_triangle_up_down(v):
    Tc = TRI.cfg.Tc
    t = np.array([0.0031, Tc + 0.0047])
    r4, r = _mix(TRI, [TS(10.0, v)], t)
    S = abs(TRI.cfg.slope)
    tau = np.asarray(r4.stage3.delays_s)[0]
    fD = r.doppler_frequency_hz[0]
    assert abs(r.beat_frequency_hz[0][0] - (-S * tau[0] + fD[0])) <= _ftol(TRI, t[0]) + S * 8 * EPS * tau[0]
    assert abs(r.beat_frequency_hz[0][1] - (S * tau[1] + fD[1])) <= _ftol(TRI, t[1]) + S * 8 * EPS * tau[1]
    for j, tj in enumerate(t):
        assert abs(r.beat_frequency_hz[0][j] + M3._oracle(TRI, float(tj), 10.0, v)[2]) <= _ftol(TRI, tj)


# ============================================================================ T15 SFCW (P12)
@pytest.mark.parametrize("pm", ["continuous", "coherent"])
def test_t15_sfcw_steps_and_reset(pm):
    tau = 2 * 10.0 / C0
    T, N, df = SFCW.T_step, SFCW.N, SFCW.df
    t = np.array([float(37 * T + 0.5 * T), float(37 * T + 0.5 * tau), float(5 * N * T + 0.5 * tau)])
    r4, r = _mix(SFCW, [TS(10.0)], t, phase_model=pm)
    tol = 16 * EPS * SFCW.f_max * 2
    assert abs(r.beat_frequency_hz[0][0]) <= tol and r.difference_is_dc[0][0] and not r.in_transition[0][0]
    assert abs(r.beat_frequency_hz[0][1] - (-df)) <= tol and r.in_transition[0][1]
    assert abs(r.beat_frequency_hz[0][2] - (N - 1) * df) <= tol and r.in_transition[0][2]
    assert not r.difference_is_dc[0][1] and not r.difference_is_dc[0][2]


# ============================================================================ T16 sawtooth reset (P13)
def test_t16_sawtooth_reset_window():
    tau = 2 * 10.0 / C0
    Tr, B, S = SAW.T_rep, SAW.cfg.B, SAW.cfg.slope
    t = np.array([float(7 * Tr + 0.5 * tau), float(7 * Tr + 2.0 * tau)])
    r4, r = _mix(SAW, [TS(10.0)], t)
    assert r.in_transition[0][0] and not r.in_transition[0][1]
    assert abs(r.beat_frequency_hz[0][0] - (B - S * tau)) <= _ftol(SAW, t[0]) + 16 * EPS * B
    assert abs(r.beat_frequency_hz[0][1] - (-S * tau)) <= _ftol(SAW, t[1])


# ============================================================================ T17 triangle apex (P14)
def test_t17_triangle_turnaround_zero_crossing():
    tau = 2 * 10.0 / C0
    Tc, Tr, S = TRI.cfg.Tc, TRI.T_rep, abs(TRI.cfg.slope)
    t = np.array([float(3 * Tr + Tc + 0.5 * tau), float(3 * Tr + Tc + 0.25 * tau)])
    r4, r = _mix(TRI, [TS(10.0)], t)
    tol = _ftol(TRI, t[0]) + S * 8 * EPS * tau
    assert abs(r.frequency_difference_hz[0][0]) <= tol and abs(r.observed_frequency_hz[0][0]) <= tol
    assert abs(r.frequency_difference_hz[0][1] - S * tau / 2) <= tol
    assert np.all(r.in_transition[0])
    f_tx = np.asarray(r4.stage3.tx_frequency_hz)
    assert abs(f_tx[0] - TRI.f_max) <= S * tau                     # carrier ~ f_max, not zero
    assert abs(r.target_sum_frequency_hz[0][0] - 2 * TRI.f_max) <= 2 * S * tau
    assert r.target_sum_frequency_hz[0][0] > 1e9 * r.observed_frequency_hz[0][0] + 1e9


# ============================================================================ T18 instantaneous frequency (P15, O5)
@pytest.mark.parametrize("v", [0.0, -3.0])
def test_t18_numerical_instantaneous_frequency(v):
    t0, h = 0.0031, 1e-5
    t = np.array([t0 - h, t0, t0 + h])
    r4, r = _mix(SAW, [TS(10.0, v)], t)
    ang = np.unwrap(np.angle(r.target_difference_envelope_v[0]))
    f_num = (ang[2] - ang[0]) / (TWO_PI * 2 * h)
    tau = float(np.asarray(r4.stage3.delays_s)[0][1])
    TOL = 16 * EPS * TWO_PI * SAW.f_max * (SAW.T_rep + tau) + TWO_PI * abs(r.frequency_difference_hz[0][1]) * 2 * EPS * (t0 + h)
    assert abs(f_num - r.beat_frequency_hz[0][1]) <= 4 * TOL / (TWO_PI * 2 * h) + 1e-12 * abs(r.beat_frequency_hz[0][1])


# ============================================================================ T19 DC power (P16)
def test_t19_dc_power_stationary_cw():
    t = np.array([0.0031])
    r4 = _r4(CW, [TS(10.0)], t)
    L = float(np.asarray(r4.stage3.phase_lags_rad)[0][0])
    vals = []
    M = 7
    for k in range(M):
        th = math.remainder(-(L + THETA) + TWO_PI * k / M, TWO_PI)
        r = mx.mix_real(r4, mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, lo_phase_rad=th))
        assert r.difference_is_dc[0][0]
        tone = r.target_difference_tone_power_w[0][0]
        V = r4.chain_result.target_output_voltage_peak_v[0][0]
        assert abs(tone / (r.conversion_gain * r4.chain_result.target_output_power_w[0][0]) - 1) <= 16 * EPS
        beta = L + THETA + th
        dc = r.target_difference_dc_power_w[0][0]
        assert abs(dc - (_g(r) * V * math.cos(beta)) ** 2 / 50.0) <= 64 * EPS * tone * (1 + abs(beta))
        assert abs(dc - 2 * math.cos(beta) ** 2 * tone) <= 64 * EPS * tone * (1 + abs(beta))
        assert r.target_difference_average_power_w[0][0] == dc
        assert abs(r.difference_instantaneous_power_w[0] - dc) <= 64 * EPS * tone * (1 + abs(beta))
        vals.append(dc / tone)
    assert abs(vals[0] - 2.0) <= 1e-9                                   # beta = 0: +3.01 dB above the tone value
    assert abs(sum(vals) / M - 1.0) <= 1e-12                            # average over the phase = tone power


# ============================================================================ T20 nonzero beat (P17)
def test_t20_nonzero_beat_window_average():
    Tr = SAW_S.T_rep
    t0 = 2 * Tr + 3e-3
    W = 5e-3                                                            # 4 beat periods of 800 Hz
    t = np.linspace(t0, t0 + W, 4001)
    ant = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")     # PRC-3: P17 presupposes constant V
    r4, r = _mix(SAW_S, [TS(1.0)], t, ant=ant, c=C_S)
    Vt = r4.chain_result.target_output_voltage_peak_v[0]
    assert np.all(np.abs(Vt / Vt[0] - 1) <= 64 * EPS)
    assert not np.any(r.in_transition)
    assert abs(r.observed_frequency_hz[0][0] - 800.0) <= 1e-6
    avg = np.trapezoid(r.difference_v ** 2, t) / W / r.if_impedance_ohm
    tone = r.target_difference_tone_power_w[0][0]
    assert abs(avg / tone - 1) <= 1e-9
    assert np.all(r.target_difference_average_power_w[0] == r.target_difference_tone_power_w[0])
    assert not np.any(r.difference_is_dc) and np.all(np.isnan(r.target_difference_dc_power_w))


# ============================================================================ T21 near-zero beat, finite window (P18)
@pytest.mark.parametrize("v,W", [(1e-4, 1.0), (1.0, 1.0)])
def test_t21_finite_window_formula(v, W):
    t1 = 0.0031
    t = np.linspace(t1, t1 + W, 20001)
    r4 = _r4(CW, [TS(10.0, v)], t[:1])
    L = float(np.asarray(r4.stage3.phase_lags_rad)[0][0])
    th = math.remainder(-(L + THETA), TWO_PI)                        # beta(t1) ~ 0
    m = mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, lo_phase_rad=th)
    r4, r = _mix(CW, [TS(10.0, v)], t, mixer=m)
    p1 = _beta_exact(CW, float(t[0]), TS(10.0, v), C0, "vco", th)
    p2 = _beta_exact(CW, float(t[-1]), TS(10.0, v), C0, "vco", th)
    V = r4.chain_result.target_output_voltage_peak_v[0][0]
    A2 = (_g(r) * V) ** 2 / 50.0
    exact = A2 * (0.5 + (math.sin(2 * p2) - math.sin(2 * p1)) / (4 * (p2 - p1)))
    Vt = np.asarray(r4.chain_result.target_output_voltage_peak_v[0])
    vn = r.difference_v * (V / Vt)                                    # PRC-4: amplitude held at V(t1)
    avg = np.trapezoid(vn ** 2, t) / W / 50.0
    raw = np.trapezoid(r.difference_v ** 2, t) / W / 50.0
    assert abs(raw - avg) <= A2 * float(np.max(np.abs((Vt / V) ** 2 - 1))) * (1 + 1e-12)
    h = t[1] - t[0]
    quad = (W * h * h / 12) * A2 * 2 * (TWO_PI * abs(r.observed_frequency_hz[0][0])) ** 2 / W
    assert abs(avg - exact) <= quad + 1e-9 * A2
    tone = r.target_difference_tone_power_w[0][0]
    if v == 1e-4:
        assert abs(r.observed_frequency_hz[0][0]) * W < 0.01 and avg / tone > 1.9   # near-zero beat: ~ 2x the tone value
        assert not r.difference_is_dc[0][0]


# ============================================================================ T22 carrier-averaged, stationary CW (P19)
@pytest.mark.parametrize("theta_lo", [0.0, 0.7, 1.9, -2.2])
def test_t22_carrier_average_stationary_cw(theta_lo):
    m = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=theta_lo)
    t = np.linspace(0.02, 0.03, 8001)                                 # 20 periods of the 2 kHz sum term
    r4, r, o, V = _o1(CW_S, [TS(1.0)], t, mixer=m)
    avg = np.trapezoid(o ** 2, t) / 0.01 / r.if_impedance_ohm
    assert np.all(r.difference_is_dc[0])
    P = r.carrier_averaged_power_w
    assert np.all(np.abs(P - avg) <= 1e-9 * avg)
    beta = float(np.angle(r.target_difference_envelope_v[0][0]) * -1)
    tone = r.target_difference_tone_power_w[0][0]
    assert abs(P[0] - tone * (2 * math.cos(beta) ** 2 + 1)) <= 1e-12 * tone


# ============================================================================ T23 carrier-averaged with a beat (P20)
def test_t23_carrier_average_with_beat():
    W = 1e-3
    t = np.linspace(0.0021, 0.0021 + W, 4001)
    r4, r, o, V = _o1(SAW_HI, [TS(0.05)], t)
    avg = np.trapezoid(o ** 2, t) / W / r.if_impedance_ohm
    j = len(t) // 2
    g, R = _g(r), r.if_impedance_ohm
    A = g * abs(r4.output_voltage_phasor_v[j])
    fs_min = float(np.nanmin(r.target_sum_frequency_hz))
    bound = (0.5 * A * A + 2 * abs(r.difference_v[j]) * A) / (math.pi * fs_min * W * R) \
        + A * A * TWO_PI * float(np.nanmax(r.observed_frequency_hz)) * W / R
    assert abs(avg - r.carrier_averaged_power_w[j]) <= bound


# ============================================================================ T24 coherent targets (P21)
def test_t24_coherent_targets_and_cancellation():
    t = np.array([0.0031, 0.0123])
    r4, r = _mix(SAW, [TS(10.0), TS(10.0, 0.0, np.exp(0.6j))], t)
    assert np.all(np.abs(np.sum(r.target_difference_v, axis=0) - r.difference_v)
                  <= r.difference_error_bound_v + _g(r) * r.reconstruction_tolerance_v)
    tone = np.sum(r.target_difference_tone_power_w, axis=0)
    coh = 0.5 * (_g(r) * np.abs(r4.output_voltage_phasor_v)) ** 2 / r.if_impedance_ohm
    assert np.all(np.abs(coh / tone - 1) > 0.01)                      # tone powers are not additive
    r4c, rc_ = _mix(CW, [TS(10.0, 0.0, 1.0), TS(10.0, 0.0, -1.0)], [0.0031])
    assert abs(rc_.difference_v[0]) <= rc_.difference_error_bound_v[0]
    assert rc_.carrier_averaged_power_w[0] <= (rc_.difference_error_bound_v[0] ** 2
                                               + 0.5 * rc_.sum_amplitude_error_bound_v[0] ** 2) / 50.0


# ============================================================================ T25 zero targets (P22)
def test_t25_zero_targets():
    t = np.array([0.0031, 0.0123])
    r4, r = _mix(SAW, [], t)
    assert r.target_difference_v.shape == (0, 2) and r.frequency_difference_hz.shape == (0, 2)
    assert np.all(r.difference_v == 0) and np.all(r.sum_amplitude_v == 0)
    assert np.all(r.carrier_averaged_power_w == 0) and r.reconstruction_ok is True


# ============================================================================ T26 masks (P23)
@pytest.mark.parametrize("w", [SAW, SFCW])
def test_t26_masks_propagate(w):
    spec = TS(10.0)
    tu = R41._uncertain_instants(w, spec, 50)
    ant = rx.ReceiveAntennaConfig(10.0, 2.4e9, "constant_gain", mismatch=0.6)
    r4, r = _mix(w, [spec], tu, ant=ant)
    u = r4.uncertain
    assert np.any(u) and not u[-1]
    assert np.array_equal(r.uncertain, u)
    assert np.array_equal(r.domain_defined_all, r4.domain_defined_all)
    assert np.array_equal(r.out_of_domain_any, r4.out_of_domain_any) and r.domain_evaluated == r4.domain_evaluated
    for f in ("difference_v", "sum_amplitude_v", "carrier_averaged_power_w"):
        assert np.all(np.isnan(getattr(r, f)[u])), f
    assert np.all(np.isnan(r.target_difference_v[0][u])) and np.all(np.isnan(r.beat_frequency_hz[0][u]))
    assert np.all(np.isfinite(r.difference_v[~u]))                   # q_m = 0.6: voltages defined
    assert not any("snr" in f.name for f in dataclasses.fields(r))


# ============================================================================ T27 sum phase domain (P24)
@pytest.mark.parametrize("w,pm", [(CW, None), (SAW, "vco"), (SFCW, "coherent")])
def test_t27_sum_phase_domain(w, pm):
    spec = TS(10.0, 0.0, np.exp(0.4j))
    t = np.array([0.0031, 0.5003, 2.0003, 1.0e4 + 0.0031])      # PRC-5: were 0.5, 2.0, 1e4 s (boundaries: masked)
    kw = {} if pm is None else {"phase_model": pm}
    r4, r = _mix(w, [spec], t, **kw)
    model = _model(w, pm)
    est = r.sum_phase_error_estimate_rad
    assert r.sum_phase_defined[0] and not r.sum_phase_defined[-1]
    assert np.isnan(r.target_sum_phase_rad[0][-1]) and np.isfinite(r.target_sum_amplitude_v[0][-1])
    assert np.isfinite(r.target_sum_frequency_hz[0][-1])
    assert np.all(np.isnan(r.sum_v[~r.sum_phase_defined])) and np.all(np.isnan(r.total_v[~r.sum_phase_defined]))
    assert np.all(est[r.sum_phase_defined] <= MULT.sum_phase_tolerance_rad)
    for j, tj in enumerate(t):
        if not r.sum_phase_defined[j]:
            continue
        a, b, _ = _cyc_pair(w, float(tj), spec, C0, model)
        ex = TWO_PI * _frac(a + b) + 2 * TH_TX + cmath.phase(spec.reflection) - THETA
        err = abs(math.remainder(r.target_sum_phase_rad[0][j] - ex, TWO_PI))
        assert err <= est[j] + 16 * EPS * TWO_PI
    # the TX-phase estimate (6.2) bounds the actual TX phase error, up to large |t|
    tt = np.array([0.0031, 3.7000311, 123.4560311, 9876.5000311])   # PRC-7: were on SFCW step boundaries
    r4b = _r4(w, [spec], tt, **kw)
    e_phi = mx.tx_phase_error_estimate(r4b)
    phi = r4b.stage3.config.build_chain().transmitter.phase(tt, **r4b.stage3.config.generator_kwargs())
    for j, tj in enumerate(tt):
        exact = TWO_PI * M3._cyc(w, F(float(tj)), model)
        err = abs(float(F(float(phi[j])) - F(TH_TX) - F(exact)))
        assert err <= e_phi[j]


# ============================================================================ T28 RF-scale on a beat-rate grid (P25)
def test_t28_guard_full_scale_on_coarse_grid():
    t = 0.001 + 1e-6 * np.arange(100)
    r4, r = _mix(SAW, [TS(10.0)], t)
    assert r.total_output_evaluated is False
    assert np.all(np.isnan(r.total_v)) and np.all(np.isnan(r.sum_v))
    assert np.all(np.isfinite(r.difference_v)) and np.all(np.isfinite(r.sum_amplitude_v))
    assert "sum" in r.total_output_note.lower()
    ru = mx.mix_real(r4, MULT, total_output_strict=False)
    assert ru.total_output_evaluated is True and "UNGUARDED" in ru.total_output_note
    r1 = mx.mix_real(_r4(SAW, [TS(10.0)], [0.001]), MULT)
    assert r1.total_output_evaluated is True and np.isfinite(r1.total_v[0])


# ============================================================================ T29 transition indicator (P26)
def _label(w, t):
    t = F(t)
    if isinstance(w, wf.SteppedFrequencyWaveform):
        return (math.floor(t / F(w.T_step)),)
    Tr, Tc = F(w.T_rep), F(w.cfg.Tc)
    n = math.floor(t / Tr)
    return n, int(t - n * Tr >= Tc)


@pytest.mark.parametrize("w", [SAW_IDLE, TRI, SFCW])
def test_t29_transition_matches_exact_classification(w):
    R = 10.0
    tau = F(2) * F(R) / F(C0)
    Tb = w.T_step if isinstance(w, wf.SteppedFrequencyWaveform) else w.T_rep
    Tc = None if isinstance(w, wf.SteppedFrequencyWaveform) else w.cfg.Tc
    base = [F(11) * F(Tb)] + ([F(11) * F(Tb) + F(Tc)] if Tc is not None else [])
    t = []
    for b in base:
        for fr in (F(1, 10), F(1, 2), F(9, 10), F(3, 2), F(3)):
            t.append(float(b + fr * tau))
    t = np.array(t)
    r4, r = _mix(w, [TS(R)], t)
    for j, tj in enumerate(t):
        exp = _label(w, F(float(tj))) != _label(w, F(float(tj)) - tau)
        assert bool(r.in_transition[0][j]) == exp, (j, tj)


# ============================================================================ T30 accepted modules unchanged (P27)
def test_t30_stage1_4_modules_unchanged():
    files = subprocess.run(["git", "ls-tree", "--name-only", "stage-4-complete", "fmcwsim/"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split()
    assert "fmcwsim/stage4.py" in files and "fmcwsim/mixer.py" not in files
    p = subprocess.run(["git", "diff", "--quiet", "stage-4-complete", "--", *files], cwd=ROOT)
    assert p.returncode == 0


# ============================================================================ T31 immutability and kinds (P28)
def test_t31_frozen_readonly_kinds():
    r4, r = _mix(SAW, [TS(8.0, 0.5), TS(10.0)], [0.0031, 0.0123])
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.difference_v = None
    for f in dataclasses.fields(r):
        x = getattr(r, f.name)
        if isinstance(x, np.ndarray):
            assert not x.flags.writeable, f.name
    phys = [k for k, v in r.kinds.items() if v == "physical_real"]
    rep = [k for k, v in r.kinds.items() if v == "representation"]
    assert {"difference_v", "target_difference_v", "sum_v", "total_v"} <= set(phys)
    assert {"difference_envelope_v", "target_difference_envelope_v", "target_rf_phasor_v"} <= set(rep)
    for k in phys:
        assert np.isrealobj(getattr(r, k)), k
    for k in rep:
        assert np.iscomplexobj(getattr(r, k)), k
    assert set(r.kinds) <= set(r.units)


# ============================================================================ T32 sum frequency (P29)
def test_t32_sum_frequency():
    t = np.array([0.0031, 0.0123])
    r4, r = _mix(SAW, [TS(10.0, -2.0)], t)
    f = np.asarray(r4.stage3.tx_frequency_hz)
    fe = np.asarray(r4.echo_frequency_hz)
    assert np.allclose(r.target_sum_frequency_hz, f + fe, rtol=4 * EPS, atol=0)
    assert np.allclose(r.target_sum_frequency_hz, 2 * f - r.frequency_difference_hz, rtol=8 * EPS, atol=0)
    assert np.all(r.target_sum_frequency_hz > 1e3 * r.observed_frequency_hz)


# ############################################################################ RESOLUTION TESTS (not pre-registered)
# Added after the independent review docs/reviews/5.1_review.md; see docs/reviews/5.1_resolution.md. No test above
# was changed for the resolution.

# ============================================================================ T33 corrected window bound (3.4') (R5.1-01)
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")     # V independent of f (PRC-3): V_dot = 0


def _bound_34p(g, rho, sumV, D, fmin, Fdot, W, R):
    """Record (3.4') (resolution R5.1-01): |<p>_W - P(3.3)(t_mid)| for a window free of segment boundaries of t and
    t - tau_i; sumV = max sum_i V_i, D = max sum_i (|V_i'| + 2 pi |Delta f_i| V_i), fmin = min_i f_sum,i, Fdot =
    max_i |d f_sum,i / dt| over the window."""
    slow = (2 + rho ** 2) * g * g * sumV * D * W / 4
    cross = 2 * rho * (g * sumV) ** 2 * (1 / (math.pi * fmin * W) + Fdot / (TWO_PI * fmin ** 2)) \
        + 2 * rho * g * g * sumV * D / (TWO_PI * fmin)
    double = 0.5 * rho ** 2 * (g * sumV) ** 2 * (1 / (TWO_PI * fmin * W) + 2 * Fdot / (TWO_PI * 4 * fmin ** 2)) \
        + rho ** 2 * g * g * sumV * D / (2 * TWO_PI * fmin)
    return (slow + cross + double) / R


@pytest.mark.parametrize("R2,W,where", [(0.30, 1e-3, "null"), (0.30, 4e-4, "null"), (0.10, 1e-3, "min"),
                                         (0.30, 1e-3, "peak")])
def test_t33_window_bound_two_targets(R2, W, where):
    """'null': deep coherent null (|v~| < 1e-3 sum V_i) where the pre-registered (3.4) must fail; 'min': shallow
    minimum (beat difference 20 Hz over the 5.8 ms search span); 'peak': envelope maximum."""
    specs = [TS(0.05), TS(R2, 0.0, 1.0, rcs_ref_m2=(R2 / 0.05) ** 4)]           # equal amplitudes, different beats
    kw = dict(ant=ANT_SA, c=C_S)
    tt = np.linspace(0.0021, 0.0079, 20001)
    r4s = _r4(SAW_HI, specs, tt, **kw)
    v = np.abs(np.asarray(r4s.chain_result.output_voltage_phasor_v))
    tm = float(tt[int(np.nanargmax(v)) if where == "peak" else int(np.nanargmin(v))])
    t = np.linspace(tm - W / 2, tm + W / 2, 8001)
    r4, r = _mix(SAW_HI, specs, t, **kw)
    assert np.all(np.isfinite(r.total_v)) and not np.any(r.in_transition)
    Vt = np.asarray(r4.chain_result.target_output_voltage_peak_v)
    assert np.all(np.abs(Vt / Vt[:, :1] - 1) <= 64 * EPS)                       # V constant over the window
    avg = np.trapezoid(r.total_v ** 2, t) / W / r.if_impedance_ohm          # total_v = direct product (T8)
    j = len(t) // 2
    g, R = _g(r), r.if_impedance_ohm
    sumV = float(np.max(np.sum(Vt, axis=0)))
    D = float(np.max(np.sum(TWO_PI * np.abs(r.frequency_difference_hz) * Vt, axis=0)))
    fmin = float(np.min(r.target_sum_frequency_hz))
    Fdot = 2 * SAW_HI.bandwidth / SAW_HI.cfg.Tc * (1 + 1e-9)               # d(f_TX + f_echo)/dt = 2S (stationary)
    dev = abs(avg - float(r.carrier_averaged_power_w[j]))
    assert dev <= _bound_34p(g, 1.0, sumV, D, fmin, Fdot, W, R)
    if where == "null":                                                     # the pre-registered (3.4) fails here
        A = g * abs(r4.chain_result.output_voltage_phasor_v[j])
        b34 = (0.5 * A * A + 2 * abs(r.difference_v[j]) * A) / (math.pi * fmin * W * R) \
            + A * A * TWO_PI * float(np.max(r.observed_frequency_hz)) * W / R
        assert A / (g * sumV) < 1e-3 and dev > 1e3 * b34


# ============================================================================ T34 guard frequency f_max + f_hi (R5.1-04 R1/R3)
@pytest.mark.parametrize("v,h_refused,h_evaluated", [(0.0, 70e-6, 45e-6), (200.0, 45e-6, 38e-6)])
def test_t34_guard_threshold_between_carrier_and_sum(v, h_refused, h_evaluated):
    """Scaled sawtooth (f_max 5 kHz): the sum term reaches f_max + f_hi (10 kHz stationary; 12.5 kHz receding at c/5).
    A grid that resolves f_max but not f_max + f_hi must be refused."""
    spec = TS(1.0, v)
    f_hi = SAW_S.f_max * (C_S + abs(v)) / (C_S - abs(v))
    for h, ok in ((h_refused, False), (h_evaluated, True)):
        assert (h < 1 / (2 * (SAW_S.f_max + f_hi))) == ok and h < 1 / (2 * SAW_S.f_max)       # premise
        t = 0.0021 + h * np.arange(60)
        r4, r = _mix(SAW_S, [spec], t, ant=ANT_S, c=C_S)
        assert r.total_output_evaluated is ok
        assert np.all(np.isfinite(r.total_v)) if ok else np.all(np.isnan(r.total_v))


# ============================================================================ T35 reconstruction can fail (R5.1-04 R6)
def test_t35_reconstruction_flag_detects_an_inconsistent_stage4_result():
    r4, r = _mix(SAW, [TS(10.0), TS(12.0, 0.0, np.exp(0.3j))], [0.0031, 0.0123])
    assert r.reconstruction_ok is True
    cr = r4.chain_result
    bad = dataclasses.replace(cr, output_voltage_phasor_v=np.asarray(cr.output_voltage_phasor_v) * (1 + 1e-9))
    rb = mx.mix_real(dataclasses.replace(r4, chain_result=bad), MULT)
    assert rb.reconstruction_ok is False and np.any(rb.reconstruction_residual_v > rb.reconstruction_tolerance_v)


# ============================================================================ T36 exclude_uncertain=False (R5.1-05)
@pytest.mark.parametrize("w", [SAW, SFCW])
def test_t36_uncertain_instants_masked_without_stage4_exclusion(w):
    spec = TS(10.0)
    tu = R41._uncertain_instants(w, spec, 50)
    r4 = s4.simulate(_cfg(w, [spec]), tu, exclude_uncertain=False)
    u = np.asarray(r4.uncertain)
    assert np.any(u) and np.any(np.isfinite(np.asarray(r4.chain_result.output_voltage_phasor_v)[u]))   # premise
    r = mx.mix_real(r4, MULT, total_output_strict=False)
    keep = ("t_s", "reconstruction_residual_v", "reconstruction_tolerance_v", "sum_phase_error_estimate_rad",
            "uncertain", "domain_defined_all", "out_of_domain_any", "in_transition")      # RR5.1-02
    rd = mx.mix_real(s4.simulate(_cfg(w, [spec]), tu), MULT, total_output_strict=False)     # default exclusion
    assert np.array_equal(rd.in_transition, mx.mix_real(r4, MULT, total_output_strict=False).in_transition)
    for f in dataclasses.fields(r):
        x = getattr(r, f.name)
        if not isinstance(x, np.ndarray) or f.name in keep:
            continue
        xu = x[..., u]
        assert (not np.any(xu)) if x.dtype == bool else np.all(np.isnan(xu)), f.name
    assert np.all(np.isfinite(r.difference_v[~u]))


# ============================================================================ T37 validation and labels (R5.1-06, R5.1-07)
def test_t37_overflow_underflow_tolerance_cap_and_estimate_labels():
    for k, a in ((1e200, 1e200), (1e154, 1e154), (1e-170, 1e-170)):
        with pytest.raises(ValueError):
            mx.MixerConfig("multiplier", k_m_per_v=k, lo_amplitude_v=a)
    for tol in (0.2, 3.0, 100.0):
        with pytest.raises(ValueError):
            mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, sum_phase_tolerance_rad=tol)
    assert mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, sum_phase_tolerance_rad=0.1)
    r4 = _r4(SAW, [TS(10.0)], [0.0031])
    m = mx.MixerConfig("multiplier", k_m_per_v=2e150, lo_amplitude_v=1.0, if_impedance_ohm=1e-9)   # G_c overflows
    with pytest.raises(ValueError):
        mx.mix_real(r4, m)
    r = mx.mix_real(r4, MULT)
    for k in ("sum_phase_error_estimate_rad", "sum_error_bound_v", "total_error_bound_v"):
        assert r.kinds[k] == "estimate", k
    assert r.kinds["difference_error_bound_v"] == "bound" and r.kinds["sum_amplitude_error_bound_v"] == "bound"
    assert "analytic" not in r.units["difference_envelope_v"].replace("not the analytic", "")


# ============================================================================ T38 per-target difference (R5.1-08, P6 amended)
@pytest.mark.parametrize("w,pm", [(SAW, "vco"), (TRI, None), (SFCW, "coherent"), (CW, None)])
def test_t38_per_target_difference_exact_oracle(w, pm):
    """Each target_difference_v is within the coherent e_diff of g V_i cos(beta_i exact): e_v~ is a sum of
    non-negative per-target terms (Stage 3 error_bound), so it bounds every target (record addendum, P6)."""
    specs = [TS(10.0), TS(14.0, 0.0, np.exp(0.6j)), TS(7.0, -0.2, 0.8)]
    t = np.array([0.0031, 0.0123, 1.0031, 19.8765])
    kw = {} if pm is None else {"phase_model": pm}
    r4, r = _mix(w, specs, t, **kw)
    model = _model(w, pm)
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v)
    for i, sp in enumerate(specs):
        for j, tj in enumerate(t):
            ex = _g(r) * V[i][j] * math.cos(_beta_exact(w, float(tj), sp, C0, model, 0.0))
            assert abs(r.target_difference_v[i][j] - ex) <= r.difference_error_bound_v[j], (i, j)


# ############################################################################ RE-REVIEW TESTS (not pre-registered)
# Added after the focused re-review docs/reviews/5.1_rereview.md (RR5.1-01/03/05/06); see docs/reviews/5.1_resolution.md.

# ============================================================================ T39 (3.4'') with V_dot != 0 and rho != 1 (RR5.1-01/06)
def _bound_34pp(g, rho, sumV, D, Vd, fmin, Fdot, W, R):
    """Record (3.4'') (re-review RR5.1-01): as (3.4') with sumV = sum_i max V_i, D = sum_i max(|V_i'| + 2 pi |Delta f_i|
    V_i), Vd = sum_i max |V_i'|, and the cross-term amplitude rate 2 rho g^2 sumV (D + Vd)."""
    slow = (2 + rho ** 2) * g * g * sumV * D * W / 4
    cross = 2 * rho * (g * sumV) ** 2 * (1 / (math.pi * fmin * W) + Fdot / (TWO_PI * fmin ** 2)) \
        + 2 * rho * g * g * sumV * (D + Vd) / (TWO_PI * fmin)
    double = 0.5 * rho ** 2 * (g * sumV) ** 2 * (1 / (TWO_PI * fmin * W) + 2 * Fdot / (TWO_PI * 4 * fmin ** 2)) \
        + rho ** 2 * g * g * sumV * D / (2 * TWO_PI * fmin)
    return (slow + cross + double) / R


@pytest.mark.parametrize("rho", [0.25, 4.0])
@pytest.mark.parametrize("W,where", [(1e-3, "null"), (4e-4, "null"), (1e-3, "peak")])
def test_t39_window_bound_varying_amplitude_rho(rho, W, where):
    """Three targets, constant-gain antenna law (V varies with the swept frequency), conversion-gain model with a
    phenomenological rho != 1. V_dot from the computed V (central differences) with a 1 % margin."""
    specs = [TS(0.05), TS(0.30, 0.0, 1.0, rcs_ref_m2=(0.30 / 0.05) ** 4),
             TS(0.17, 0.0, np.exp(0.7j), rcs_ref_m2=0.5 * (0.17 / 0.05) ** 4)]
    m = mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, sum_to_difference_ratio=rho)
    kw = dict(ant=ANT_S, c=C_S)
    tt = np.linspace(0.0021, 0.0079, 20001)
    v = np.abs(np.asarray(_r4(SAW_HI, specs, tt, **kw).chain_result.output_voltage_phasor_v))
    tm = float(tt[int(np.nanargmax(v)) if where == "peak" else int(np.nanargmin(v))])
    t = np.linspace(tm - W / 2, tm + W / 2, 8001)
    r4, r = _mix(SAW_HI, specs, t, mixer=m, **kw)
    assert np.all(np.isfinite(r.total_v)) and not np.any(r.in_transition)
    Vt = np.asarray(r4.chain_result.target_output_voltage_peak_v)
    Vdot = np.abs(np.gradient(Vt, t, axis=1))
    assert np.max(Vdot) > 0                                                    # premise: V varies
    avg = np.trapezoid(r.total_v ** 2, t) / W / r.if_impedance_ohm
    j = len(t) // 2
    g, R = _g(r), r.if_impedance_ohm
    sumV = float(np.sum(np.max(Vt, axis=1)))
    Vd = 1.01 * float(np.sum(np.max(Vdot, axis=1)))
    D = float(np.sum(np.max(1.01 * Vdot + TWO_PI * np.abs(r.frequency_difference_hz) * Vt, axis=1)))
    fmin = float(np.min(r.target_sum_frequency_hz))
    Fdot = 2 * SAW_HI.bandwidth / SAW_HI.cfg.Tc * (1 + 1e-9)
    assert abs(avg - float(r.carrier_averaged_power_w[j])) <= _bound_34pp(g, rho, sumV, D, Vd, fmin, Fdot, W, R)


# ============================================================================ T40 sum-phase domain boundary (RR5.1-03, R2)
def test_t40_sum_phase_domain_boundary_full_scale_cw():
    """CW 2.1475 GHz, tolerance 1e-3 rad: 3 e_phi = 48 eps 2 pi f |t| (T_rep = 0, tau << t), so the certified domain is
    |t| <= 1e-3 / (48 eps 2 pi f) = 6.95 s (record section 11.3, R5.1-02)."""
    t_max = 1e-3 / (48 * EPS * TWO_PI * CW.f0)
    assert 6.9 < t_max < 7.0
    t = np.array([1.0031, 6.5031, 7.0031, 12.0031])
    r4, r = _mix(CW, [TS(10.0, 0.0, np.exp(0.4j))], t)
    assert r.sum_phase_defined.tolist() == [True, True, False, False]


# ============================================================================ T41 full-scale sum voltage vs exact (RR5.1-03, R5)
def test_t41_full_scale_sum_voltage_exact_oracle():
    """sum_v at RF scale (single instants: evaluated analytically) against g V cos(exact sum phase) from the rational
    phase of the 3.3 oracle; the error must lie within sum_error_bound_v (estimate, record (6.3))."""
    spec = TS(10.0, 0.0, np.exp(0.4j))
    for tj in (1.0031, 3.0031, 6.5031):
        r4, r = _mix(CW, [spec], [tj])
        assert r.total_output_evaluated and r.sum_phase_defined[0]
        V = float(r4.chain_result.target_output_voltage_peak_v[0][0])
        a, b, _ = _cyc_pair(CW, tj, spec, C0, "vco")
        ex = TWO_PI * _frac(a + b) + 2 * TH_TX + cmath.phase(spec.reflection) - THETA
        err = abs(float(r.sum_v[0]) - _g(r) * V * math.cos(ex))
        assert err <= float(r.sum_error_bound_v[0])


# ============================================================================ T42 residual validation (RR5.1-05)
def test_t42_subnormal_gain_and_rho_cap_refused():
    with pytest.raises(ValueError):
        mx.MixerConfig("multiplier", k_m_per_v=2e-160, lo_amplitude_v=1.0)            # g^2 subnormal
    for rho in (1e200, 1.0e3 * 1.0000001):
        with pytest.raises(ValueError):
            mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, sum_to_difference_ratio=rho)
    assert mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, sum_to_difference_ratio=1.0e3)
    r4 = _r4(SAW, [TS(10.0)], [0.0031])
    with pytest.raises(ValueError):                                                     # multiplier G_c beyond 300 dB
        mx.mix_real(r4, mx.MixerConfig("multiplier", k_m_per_v=2e140, lo_amplitude_v=1.0))
