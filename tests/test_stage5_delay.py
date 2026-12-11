"""Increment 5.3: exact receiver-path and LO-path delays (record docs/reviews/5.3_delay_validation.md).

PRE-REGISTERED (committed before fmcwsim/mixer_delay.py exists). T1-T22, T-SC and T-A3 map to predictions P1-P20 and
oracles O1-O8 of the record (sections 7-8). Oracles, none sharing code with fmcwsim.mixer_delay:
  O1 closed-form stationary chirp (2.9)-(2.10), checked exactly against O3 in rationals;
  O2 direct product k_m v_RF(t) v_LO(t) with exact rational phases at t - tau_rx - tau_i and t - tau_lo (scaled);
  O3 exact rational cycle counts of the 3.3 oracle (M3._cyc, M3._kin, M3._freq) at the exact real instants;
  O4 central-difference derivative of the delayed envelope phase; O5 common-delay translation (5.1 at t - delta);
  O6 zero-delay regression against mixer.mix_real / iq.mix_iq; O7 Stage 3 stationary target at c D / 2 (plan A3);
  O8 the rejected shortcut L_i(t) + 2 pi f_echo tau_rx as a failing negative control.
Every number is SYNTHETIC (EXAMPLE parameters).
"""
import cmath
import dataclasses
import math
import subprocess
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

import test_nb_b2_moving_target as M3
import test_nb_b3_receive_antenna as R41
import test_stage5_mixer as T51
from fmcwsim import iq
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import receiver as rx
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
TS = s3.TargetSpec
C0 = M3.C0
SAW, TRI, SFCW, CW, SAW_IDLE = M3.SAW, M3.TRI, M3.SFCW, M3.CW, M3.SAW_IDLE
TH_TX, THETA = T51.TH_TX, T51.THETA
ROOT = Path(__file__).resolve().parents[1]
C_S = T51.C_S
SAW_S, TRI_S, CW_S, SFCW_S = T51.SAW_S, T51.TRI_S, T51.CW_S, T51.SFCW_S
ANT_F, ANT_S = T51.ANT_F, T51.ANT_S
MULT, CONV = T51.MULT, T51.CONV                           # g = 0.5 multiplier; -6 dB, 50 ohm (ASSUMED)
IMB = iq.IQConfig(gain_error=0.04, phase_error_rad=0.07, dc_offset_i_v=0.013, dc_offset_q_v=-0.021)
IDEAL = iq.IQConfig()
SFCW_C = wf.SteppedFrequencyWaveform(1.0e3, 510.0, 8, 2.5e-3)   # df T_rep = 10.2 (non-integer): amendment A2, R5.3D-02
DC = md.DelayConfig
BASELINE = "ba88056"                                       # 5.2 closure (record section 0)


# ============================================================================ helpers (independent of the module)
def _cfg(w, specs, ant=ANT_F, c=None, pm=None, **kw):
    if c is not None:
        kw["c"] = c
    if pm is not None:
        kw["phase_model"] = pm
    return T51._cfg(w, specs, ant=ant, **kw)


def _run(w, specs, t, delays, ant=ANT_F, mixer=MULT, c=None, pm=None, strict=True, **kw):
    cfg = _cfg(w, specs, ant, c, pm, **kw)
    return cfg, md.mix_real_delayed(cfg, np.asarray(t, dtype=float), mixer, delays, total_output_strict=strict)


def _trep(w):
    return None if isinstance(w, wf.CWWaveform) else w.T_rep


def _tau(w, spec, c, u, delay_model="exact"):
    """Exact round-trip delay (Fraction) of the wave received at the antenna-port instant u (Fraction)."""
    return M3._kin(spec.range_m, spec.velocity_mps, spec.t_ref_s, c, u, delay_model, _trep(w))


def _phi_exact(w, t, spec, c, model, rx_s, lo_s, theta_lo=0.0):
    """O3: Phi_i = LO phase - RF phase (mod 2 pi) from exact cycle counts; z_i is proportional to exp(-j Phi_i)."""
    tF = F(t)
    u = tF - F(rx_s)
    tau = _tau(w, spec, c, u)
    d = M3._cyc(w, tF - F(lo_s), model) - M3._cyc(w, u - tau, model)
    d -= math.floor(d)
    return TWO_PI * float(d) - cmath.phase(spec.reflection) + THETA + theta_lo, tau


def _fb_exact(w, t, spec, c, rx_s, lo_s):
    """(2.12)-(2.14): f_RF(t) - f_LO(t) from exact rationals (beat, echo x conj(LO) convention)."""
    tF = F(t)
    u = tF - F(rx_s)
    tau = _tau(w, spec, c, u)
    k = 1 - M3._dtau(spec.velocity_mps, c, "exact")
    return float(k * M3._freq(w, u - tau) - M3._freq(w, tF - F(lo_s)))


def _err(a, b):
    return abs(math.remainder(a - b, TWO_PI))


def _e_s3(w, tau, t):
    """Accepted Stage 3 lag accuracy for a delay tau (written here, as 5.1 T10)."""
    S = abs(w.cfg.slope) if isinstance(w, wf.LinearFMWaveform) else 0.0
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0
    return 16 * EPS * TWO_PI * w.f_max * (T + tau) + TWO_PI * S * tau * 2 * EPS * abs(t)


def _phase_of(r, i, j):
    return -float(np.angle(r.target_difference_envelope_v[i][j]))


# ============================================================================ T1 zero delay = 5.1 / 5.2 (P1, O6)
FIELDS_51 = ("difference_v", "difference_envelope_v", "target_difference_envelope_v", "target_difference_v",
             "sum_amplitude_v", "target_sum_amplitude_v", "target_sum_frequency_hz", "target_sum_phase_rad",
             "sum_phase_defined", "sum_v", "total_v", "frequency_difference_hz", "beat_frequency_hz",
             "doppler_frequency_hz", "observed_frequency_hz", "difference_is_dc", "in_transition",
             "target_difference_tone_power_w", "target_difference_dc_power_w", "target_difference_average_power_w",
             "difference_instantaneous_power_w", "carrier_averaged_power_w", "uncertain", "domain_defined_all",
             "out_of_domain_any")
FIELDS_52 = ("i_difference_v", "q_difference_v", "complex_difference_v", "desired_component_v", "image_component_v",
             "dc_component_v", "target_desired_component_v", "target_image_component_v", "i_sum_v", "q_sum_v",
             "i_total_v", "q_total_v", "target_i_tone_power_w", "target_q_tone_power_w", "frequency_difference_hz",
             "target_desired_frequency_hz", "target_image_frequency_hz", "uncertain", "in_transition")
ZERO_CASES = [
    (CW, None, [TS(10.0)]),
    (SAW, "vco", [TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))]),
    (SAW, "reset", [TS(9.0, 0.0, np.exp(2.1j))]),
    (TRI, "vco", [TS(9.0, 0.2), TS(12.0, 0.0, -0.5)]),
    (SFCW, "coherent", [TS(8.0), TS(12.0, 0.0, -0.5)]),
    (SFCW, "continuous", [TS(8.0, 0.4)]),
]


@pytest.mark.parametrize("w,pm,specs", ZERO_CASES)
def test_t1_zero_delay_reproduces_51_and_52(w, pm, specs):
    t = np.array([0.0031, 0.0123, 1.2345, 19.876543, 0.0])
    cfg = _cfg(w, specs, pm=pm)
    r4 = s4.simulate(cfg, t)
    r51 = mx.mix_real(r4, MULT)
    r = md.mix_real_delayed(cfg, t, MULT, DC())
    for f in FIELDS_51:
        assert np.array_equal(getattr(r, f), getattr(r51, f), equal_nan=True), f
    e, e51 = r.difference_error_bound_v, r51.difference_error_bound_v           # amendment A3 (R5.3D-03): NaN at t = 0
    ok = np.isfinite(e51)
    assert np.array_equal(np.isnan(e), np.isnan(e51)) and np.all(e[ok] >= e51[ok])
    assert np.array_equal(r.rf_instant_s, t) and np.all(r.rf_instant_rounding_s == 0.0)
    for cfg_iq in (IDEAL, IMB):
        q51 = iq.mix_iq(r4, MULT, cfg_iq)
        q = md.mix_iq_delayed(cfg, t, MULT, cfg_iq, DC())
        for f in FIELDS_52:
            assert np.array_equal(getattr(q, f), getattr(q51, f), equal_nan=True), f
        for f in ("coefficient_a", "coefficient_b", "coefficient_c_v", "image_to_signal_ratio"):
            assert getattr(q, f) == getattr(q51, f), f


# ============================================================================ T2 common delay = translation (P2, O5)
@pytest.mark.parametrize("w,c,specs,ant,delta", [
    (SAW_S, C_S, [TS(1.0), TS(1.3, 0.2, -0.6)], ANT_S, 2.0 ** -11),     # PRC-1: was v = -0.2 (R < 0 at 10 s)
    (TRI_S, C_S, [TS(0.9, 0.3)], ANT_S, 3.0 * 2.0 ** -12),
    (SFCW_S, C_S, [TS(0.2)], ANT_S, 2.0 ** -12),
    (SAW, None, [TS(10.0, 0.5)], ANT_F, 2.0 ** -27),
])
def test_t2_common_delay_is_a_record_time_translation(w, c, specs, ant, delta):
    t0 = np.array([130, 1611, 40961]) * 2.0 ** -12 if c is not None else np.array([25, 506]) * 2.0 ** -11
    t = t0 + delta
    assert np.array_equal(t - delta, t0)                                # exactly representable translation
    cfg, r = _run(w, specs, t, DC(delta, delta), ant=ant, c=c)
    r51 = mx.mix_real(s4.simulate(cfg, t0), MULT)
    assert np.array_equal(r.rf_instant_s, t0) and np.all(r.rf_instant_rounding_s == 0.0)
    for f in ("difference_v", "difference_envelope_v", "target_difference_envelope_v", "frequency_difference_hz",
              "beat_frequency_hz", "doppler_frequency_hz", "in_transition", "uncertain", "sum_amplitude_v"):
        assert np.array_equal(getattr(r, f), getattr(r51, f), equal_nan=True), f
    ok = r.sum_phase_defined & r51.sum_phase_defined
    assert np.array_equal(r.target_sum_phase_rad[:, ok], r51.target_sum_phase_rad[:, ok])
    assert np.all(r.hardware_phase_rad == 0.0)
    assert np.all(r.record_time_shift_s == delta) and np.all(r.hardware_differential_delay_s == 0.0)
    # general (non-representable) t: still the 5.1 output at fl(t - delta), bit for bit
    tg = t0 + 0.1234567e-3
    _, rg = _run(w, specs, tg, DC(delta, delta), ant=ant, c=c)
    r51g = mx.mix_real(s4.simulate(cfg, tg - delta), MULT)
    assert np.array_equal(rg.difference_v, r51g.difference_v, equal_nan=True)
    assert np.array_equal(rg.frequency_difference_hz, r51g.frequency_difference_hz, equal_nan=True)
    # the zero-delay output at the SAME TX-referenced instant differs: observable against a TX timing reference
    r0 = mx.mix_real(s4.simulate(cfg, t), MULT)
    if isinstance(w, wf.LinearFMWaveform):                              # SFCW within a step: constant phase
        assert np.max(np.abs(np.angle(r.target_difference_envelope_v * np.conj(r0.target_difference_envelope_v)))) > 1e-6


# ============================================================================ T3 stationary CW (P3, O3)
@pytest.mark.parametrize("w,c,R,ant,delays,theta_lo", [
    (CW_S, C_S, 1.0, ANT_S, (0.7e-3, 0.2e-3), 0.4),
    (CW_S, C_S, 1.0, ANT_S, (0.2e-3, 0.7e-3), -1.1),
    (CW, None, 10.0, ANT_F, (12e-9, 5e-9), 0.0),
    (CW, None, 10.0, ANT_F, (0.0, 90e-9), 2.0),
])
def test_t3_stationary_cw(w, c, R, ant, delays, theta_lo):
    m = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=theta_lo)
    spec = TS(R, 0.0, np.exp(0.4j))
    t = np.array([0.0031, 0.75, 123.456])
    cc = C0 if c is None else c
    cfg, r = _run(w, [spec], t, DC(*delays), ant=ant, mixer=m, c=c)
    assert np.all(r.frequency_difference_hz == 0.0) and np.all(r.difference_is_dc)
    for j, tj in enumerate(t):
        ex, tau = _phi_exact(w, float(tj), spec, cc, "vco", delays[0], delays[1], theta_lo)
        # closed form: 2 pi f0 (tau_rx - tau_lo + tau_i) - arg Gamma + Theta + theta_LO
        cf = F(w.f0) * (F(delays[0]) - F(delays[1]) + tau)
        cf = TWO_PI * float(cf - math.floor(cf)) - cmath.phase(spec.reflection) + THETA + theta_lo
        assert _err(ex, cf) <= 1e-12
        assert _err(_phase_of(r, 0, j), ex) <= 1e-9


# ============================================================================ T4 moving CW (P4)
@pytest.mark.parametrize("v", [-0.5, 0.5])
def test_t4_moving_cw_doppler_sign(v):
    spec = TS(1.0, v)
    t = np.array([0.0031, 0.0517, 0.2003])
    cfg, r = _run(CW_S, [spec], t, DC(0.6e-3, 0.15e-3), ant=ANT_S, c=C_S)
    fD = float(-2 * F(v) / (F(C_S) + F(v)) * F(CW_S.f0))
    for j, tj in enumerate(t):
        fb = _fb_exact(CW_S, float(tj), spec, C_S, 0.6e-3, 0.15e-3)
        assert abs(fb - fD) <= 1e-12 * abs(fD)
        assert abs(r.beat_frequency_hz[0][j] - fb) <= 1e-9 * abs(fb)
        assert abs(r.doppler_frequency_hz[0][j] - fD) <= 1e-9 * abs(fD)
    assert np.all(r.beat_frequency_hz[0] > 0) == (v < 0) and np.all(r.beat_frequency_hz[0] < 0) == (v > 0)
    assert not np.any(r.difference_is_dc)


# ============================================================================ T5 / T9 / T10 / T11 stationary chirp (P5, P9-P11, O1)
CHIRP_CASES = [
    # (waveform, c, R, antenna, (tau_rx, tau_lo), phase model, instants: (repetition indices, local times))
    (SAW_S, C_S, 1.0, ANT_S, (0.5e-3, 0.25e-3), "vco", ((2, 81), (4.0e-3, 6.5e-3, 9.5e-3))),      # P9
    (SAW_S, C_S, 1.0, ANT_S, (0.25e-3, 0.5e-3), "reset", ((2, 81), (4.0e-3, 6.5e-3, 9.5e-3))),
    (SAW_S, C_S, 0.25, ANT_S, (0.1e-3, 1.2e-3), "vco", ((3, 50), (2.5e-3, 6.0e-3, 9.9e-3))),       # P10: D < 0
    (SAW_S, C_S, 1.0, ANT_S, (0.6e-3, 0.0), "vco", ((2,), (4.0e-3, 9.5e-3))),
    (TRI_S, C_S, 1.0, ANT_S, (0.5e-3, 0.2e-3), "vco", ((1, 40), (4.0e-3, 8.0e-3, 14.0e-3, 18.0e-3))),
    (SAW, None, 10.0, ANT_F, (12e-9, 5e-9), "vco", ((1, 49), (0.0031, 0.0123, 0.0189))),
    (SAW, None, 10.0, ANT_F, (5e-9, 90e-9), "reset", ((1, 49), (0.0031, 0.0189))),               # P10 full scale
    (SAW, None, 10.0, ANT_F, (50e-9, 20e-9), "vco", ((1, 49), (0.0031, 0.0123))),                # P11 comparable
    (TRI, None, 10.0, ANT_F, (12e-9, 5e-9), "vco", ((1,), (0.0031, 0.0251))),
]


@pytest.mark.parametrize("w,c,R,ant,delays,pm,inst", CHIRP_CASES)
def test_t5_closed_form_stationary_chirp(w, c, R, ant, delays, pm, inst):
    spec = TS(R, 0.0, np.exp(0.4j))
    cc = F(C0 if c is None else c)
    reps, xs = inst
    t = np.array([float(n * w.T_rep + x) for n in reps for x in xs])
    cfg, r = _run(w, [spec], t, DC(*delays), ant=ant, c=c, pm=pm)
    cfgw = w.cfg
    f0, B, Tc = F(cfgw.f0), F(cfgw.B), F(cfgw.Tc)
    a, tau = F(delays[1]), 2 * F(R) / cc
    b = F(delays[0]) + tau
    D = b - a
    for j, tj in enumerate(t):
        tF = F(tj)
        n = math.floor(tF / F(w.T_rep))
        x = tF - n * F(w.T_rep)
        up = x < Tc
        S = B / Tc if up else -B / Tc
        xs_ = x if up else x - Tc
        assert xs_ - max(a, b) >= 0 and (xs_ < Tc)                     # validity of (2.9): one linear segment
        f_t = (f0 + S * x) if up else (f0 + B + S * xs_)
        cyc_cf = f_t * D + S / 2 * (a * a - b * b)                     # (2.9) in cycles
        cyc_o3 = M3._cyc(w, tF - a, pm) - M3._cyc(w, tF - b, pm)
        assert cyc_cf == cyc_o3                                         # O1 = O3 exactly (derivation check)
        ex = TWO_PI * float(cyc_cf - math.floor(cyc_cf)) - cmath.phase(spec.reflection) + THETA
        if c is None:
            tol = sum(_e_s3(w, float(d), tj) for d in (tau, F(delays[0]), a)) + 8 * EPS * abs(ex) + 1e-12
        else:
            tol = 1e-9
        assert _err(_phase_of(r, 0, j), ex) <= tol, (j, tj)
        fb = -float(S * D)                                              # (2.10)
        ftol = 3 * T51._ftol(w, tj) + 1e-6 * abs(fb)
        assert abs(r.beat_frequency_hz[0][j] - fb) <= ftol
        assert abs(r.differential_delay_s[0][j] - float(D)) <= 8 * EPS * float(b + a)
        assert (np.sign(r.beat_frequency_hz[0][j]) == np.sign(fb)) or fb == 0.0
    assert not np.any(r.in_transition) and not np.any(r.uncertain)


# ============================================================================ T6 moving sawtooth (P6, O4)
@pytest.mark.parametrize("v", [-0.3, 0.3])
def test_t6_moving_sawtooth_retarded_frequency(v):
    spec = TS(1.0, v)
    delays = (0.5e-3, 0.2e-3)
    t0s = [float(2 * SAW_S.T_rep + x) for x in (4.0e-3, 7.5e-3)]
    h = 1e-6
    S = SAW_S.cfg.slope
    for t0 in t0s:
        t = np.array([t0 - h, t0, t0 + h])
        cfg, r = _run(SAW_S, [spec], t, DC(*delays), ant=ANT_S, c=C_S)
        fb = _fb_exact(SAW_S, t0, spec, C_S, *delays)
        tol = 1e-6 * abs(fb) + 1e-3
        assert abs(r.beat_frequency_hz[0][1] - fb) <= tol                                  # (2.12)-(2.14)
        u = F(t0) - F(delays[0])
        tau = _tau(SAW_S, spec, C_S, u)
        Di = float(tau + F(delays[0]) - F(delays[1]))
        assert abs(r.differential_delay_s[0][1] - Di) <= 1e-12 * Di
        assert abs(r.beat_frequency_hz[0][1] - (-S * Di + r.doppler_frequency_hz[0][1])) <= tol   # (2.16)
        assert (r.doppler_frequency_hz[0][1] > 0) == (v < 0)
        ang = np.unwrap(np.angle(r.target_difference_envelope_v[0]))
        f_num = (ang[2] - ang[0]) / (TWO_PI * 2 * h)                                       # O4
        assert abs(f_num - r.beat_frequency_hz[0][1]) <= tol
        r51 = mx.mix_real(s4.simulate(cfg, t), MULT)                                       # zero-delay formula differs
        assert abs(r51.beat_frequency_hz[0][1] - fb) > 10.0


# ============================================================================ T7 triangle slopes (P7)
def test_t7_triangle_up_and_down_slopes():
    spec = TS(1.0)
    delays = (0.5e-3, 0.2e-3)
    Tc = TRI_S.cfg.Tc
    S = abs(TRI_S.cfg.slope)
    D = 2 * 1.0 / C_S + delays[0] - delays[1]
    t = np.array([float(3 * TRI_S.T_rep + x) for x in (4e-3, 8e-3, Tc + 4e-3, Tc + 8e-3)])
    cfg, r = _run(TRI_S, [spec], t, DC(*delays), ant=ANT_S, c=C_S)
    assert np.all(np.abs(r.beat_frequency_hz[0][:2] - (-S * D)) <= 1e-6 * S * D)
    assert np.all(np.abs(r.beat_frequency_hz[0][2:] - (S * D)) <= 1e-6 * S * D)
    for j, tj in enumerate(t):
        ex, _ = _phi_exact(TRI_S, float(tj), spec, C_S, "vco", *delays)
        assert _err(_phase_of(r, 0, j), ex) <= 1e-9


# ============================================================================ T8 SFCW (P8, O2/O3)
@pytest.mark.parametrize("pm", ["continuous", "coherent"])
def test_t8_sfcw_steps(pm):
    spec = TS(0.2, 0.0, np.exp(-0.7j))
    delays = (0.3e-3, 0.1e-3)
    T, df, N = SFCW_S.T_step, SFCW_S.df, SFCW_S.N
    D = F(2) * F(0.2) / F(C_S) + F(delays[0]) - F(delays[1])
    steps = (3, 13, 401)
    within = [float(j * T + u) for j in steps for u in (0.9e-3, 1.7e-3, 2.4e-3)]
    across = [float(j * T + u) for j in steps for u in (0.05e-3, 0.35e-3, 0.65e-3)]
    t = np.array(within + across)
    cfg, r = _run(SFCW_S, [spec], t, DC(*delays), ant=ANT_S, c=C_S, pm=pm)
    for j, tj in enumerate(t):
        ex, _ = _phi_exact(SFCW_S, float(tj), spec, C_S, pm, *delays)
        assert _err(_phase_of(r, 0, j), ex) <= 1e-9, (j, tj)
        fb = _fb_exact(SFCW_S, float(tj), spec, C_S, *delays)
        assert abs(r.beat_frequency_hz[0][j] - fb) <= 16 * EPS * SFCW_S.f_max * 2
        if j < len(within):
            k = math.floor(F(tj) / F(T)) % N
            fk = F(SFCW_S.f0) + k * F(df)
            cyc = fk * D
            cf = TWO_PI * float(cyc - math.floor(cyc)) - cmath.phase(spec.reflection) + THETA
            assert _err(ex, cf) <= 1e-12                               # both conventions: 2 pi f_k D_i within a step
            assert r.beat_frequency_hz[0][j] == 0.0 and r.difference_is_dc[0][j]
            assert not r.in_transition[0][j]
    assert np.any(r.in_transition[0][len(within):])


# ============================================================================ T8b SFCW 'coherent' correction (A2, R5.3D-02)
@pytest.mark.parametrize("delays", [(0.3e-3, 0.1e-3), (0.1e-3, 0.3e-3)])
def test_t8b_sfcw_coherent_correction_non_integer_df_trep(delays):
    """Exactly one of x - tau_rx, x - tau_lo crosses a step (u = 0.2 ms), at repetitions n not in 5Z, including the
    repetition reset (k = 0: the crossing path lands in step N - 1 of the previous repetition)."""
    spec = TS(0.2)
    T, Tr = SFCW_C.T_step, SFCW_C.T_rep
    t = np.array([float(n * Tr + k * T + 0.2e-3) for n in (1, 3, 7) for k in (0, 3)])
    for tj in t:                                                   # premise: the correction is not a multiple of 2 pi
        n = math.floor(F(tj) / F(Tr))
        assert (F(SFCW_C.df) * n * F(Tr)) % 1 != 0
    cfg = _cfg(SFCW_C, [spec], ant=ANT_S, c=C_S, pm="coherent")
    for D in delays:
        fp = md.fixed_delay_phase(cfg.stage3, D, t)
        for j, tj in enumerate(t):
            tF = F(float(tj))
            o3 = TWO_PI * float(M3._cyc(SFCW_C, tF, "coherent") - M3._cyc(SFCW_C, tF - F(D), "coherent"))
            assert _err(fp.psi_rad[j], o3) <= 1e-9, (D, j, tj)
    r = md.mix_real_delayed(cfg, t, MULT, DC(*delays))
    for j, tj in enumerate(t):
        ex, _ = _phi_exact(SFCW_C, float(tj), spec, C_S, "coherent", *delays)
        assert _err(_phase_of(r, 0, j), ex) <= 1e-9, (j, tj)


# ============================================================================ O2 direct product (P2, P8, P12, P20)
def _o2(w, specs, t, delays, cfg, mixer, c, model):
    # amendment A11 (R5.3D-11): amplitudes from an independent Stage 4 call at t - tau_rx, not the module's result
    V = np.asarray(s4.simulate(cfg, np.asarray(t, dtype=float) - delays[0]).chain_result.target_output_voltage_peak_v)
    out = np.zeros(len(t))
    for j, tj in enumerate(t):
        tF = F(float(tj))
        u = tF - F(delays[0])
        acc = 0.0
        for i, sp in enumerate(specs):
            tau = _tau(w, sp, c, u)
            cy = M3._cyc(w, u - tau, model)
            acc += V[i][j] * math.cos(TWO_PI * float(cy - math.floor(cy)) + TH_TX + cmath.phase(sp.reflection) - THETA)
        cl = M3._cyc(w, tF - F(delays[1]), model)
        vlo = mixer.lo_amplitude_v * math.cos(TWO_PI * float(cl - math.floor(cl)) + TH_TX + mixer.lo_phase_rad)
        out[j] = mixer.k_m_per_v * acc * vlo
    return out, V


O2_CASES = [
    (SAW_S, "vco", [TS(1.0)], (0.5e-3, 0.2e-3)),
    (SAW_S, "reset", [TS(1.2, 0.0, np.exp(0.8j))], (0.2e-3, 0.9e-3)),
    (TRI_S, "vco", [TS(0.9, 0.3)], (0.4e-3, 0.1e-3)),
    (CW_S, None, [TS(1.0, -0.4)], (0.3e-3, 0.8e-3)),
    (SFCW_S, "continuous", [TS(0.2)], (0.3e-3, 0.1e-3)),
    (SFCW_S, "coherent", [TS(0.2, 0.2)], (0.3e-3, 0.1e-3)),
    (SFCW_S, "reset", [TS(0.2)], (0.3e-3, 0.1e-3)),                              # amendment A12 (R5.3D-12)
    (SFCW_C, "coherent", [TS(0.2)], (0.3e-3, 0.1e-3)),                           # amendment A2 (R5.3D-02)
    (SAW_S, "vco", [TS(0.8, 0.2), TS(1.3, -0.1, -0.6)], (0.37e-3, 0.37e-3)),
]


@pytest.mark.parametrize("w,pm,specs,delays", O2_CASES)
def test_t20_direct_product_and_sum(w, pm, specs, delays):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 801)
    cfg, r = _run(w, specs, t, DC(*delays), ant=ANT_S, c=C_S, pm=pm)
    model = T51._model(w, pm)
    o, V = _o2(w, specs, t, delays, cfg, MULT, C_S, model)
    assert r.total_output_evaluated is True
    ok = np.isfinite(r.total_v)
    assert ok.mean() >= 0.9
    g = MULT.k_m_per_v * MULT.lo_amplitude_v / 2
    tol = 1e-9 * g * np.sum(V, axis=0)
    assert np.all(np.abs(r.total_v[ok] - o[ok]) <= tol[ok])
    assert np.allclose(r.difference_v + r.sum_v, r.total_v, rtol=0, atol=4 * EPS * np.nanmax(np.abs(r.total_v)),
                       equal_nan=True)
    assert np.any(np.any(r.in_transition, axis=0)[ok]) or isinstance(w, wf.CWWaveform)
    # sum component (P20): phase RF + LO and frequency f_RF + f_LO
    for j in range(0, len(t), 80):
        if not r.sum_phase_defined[j]:
            continue
        tF = F(float(t[j]))
        u = tF - F(delays[0])
        for i, sp in enumerate(specs):
            tau = _tau(w, sp, C_S, u)
            s = M3._cyc(w, u - tau, model) + M3._cyc(w, tF - F(delays[1]), model)
            ex = TWO_PI * float(s - math.floor(s)) + 2 * TH_TX + cmath.phase(sp.reflection) - THETA
            err = _err(r.target_sum_phase_rad[i][j], ex)
            assert err <= 1e-9                                       # fixed tolerance (amendment A11, R5.3D-11)
            assert err <= r.sum_phase_error_estimate_rad[j] + 16 * EPS * TWO_PI     # estimate validity (separate)
            k = 1 - M3._dtau(sp.velocity_mps, C_S, "exact")
            fs = float(k * M3._freq(w, u - tau) + M3._freq(w, tF - F(delays[1])))
            assert abs(r.target_sum_frequency_hz[i][j] - fs) <= 2 * T51._ftol(w, float(t[j])) + 1e-9 * fs
    # PRC-2: the delayed mask contains the 5.1 mask at u_hat plus the delay boundary terms (record 4.3)
    u = r.uncertain
    assert np.all(u[np.asarray(r.zero_delay_reference.uncertain)])
    assert np.array_equal(r.sum_amplitude_v[~u], r.zero_delay_reference.sum_amplitude_v[~u], equal_nan=True)
    assert np.all(np.isnan(r.sum_amplitude_v[u]))


# ============================================================================ T-SC shortcut negative control (P11, O8)
def test_tsc_shortcut_fails():
    spec = TS(1.0)
    rx_s = 0.5e-3
    S = SAW_S.cfg.slope
    t = np.array([float(2 * SAW_S.T_rep + x) for x in (4.0e-3, 6.5e-3, 9.5e-3)])
    cfg, r = _run(SAW_S, [spec], t, DC(rx_s, 0.0), ant=ANT_S, c=C_S)
    r51 = mx.mix_real(s4.simulate(cfg, t), MULT)
    fe = np.asarray(r51.stage4.echo_frequency_hz)[0]
    expected = -math.pi * S * rx_s ** 2                                       # (2.11), -0.314 rad
    for j in range(len(t)):
        phi_sc = -float(np.angle(r51.target_difference_envelope_v[0][j])) + TWO_PI * fe[j] * rx_s
        dev = math.remainder(_phase_of(r, 0, j) - phi_sc, TWO_PI)
        assert abs(dev - expected) <= 1e-6 * abs(expected)
        assert abs(dev) > 0.3                                                 # the shortcut is wrong
    # inside a transition (RF instant in the idle segment, t - tau_i already on the new ramp): not even (2.11)
    tau = 2 * 1.0 / C_S
    tt = np.array([float(5 * SAW_S.T_rep + tau + 0.5 * rx_s)])
    cfg, rt = _run(SAW_S, [spec], tt, DC(rx_s, 0.0), ant=ANT_S, c=C_S)
    r51t = mx.mix_real(s4.simulate(cfg, tt), MULT)
    assert rt.in_transition[0][0] and not r51t.in_transition[0][0]
    ex, _ = _phi_exact(SAW_S, float(tt[0]), spec, C_S, "vco", rx_s, 0.0)
    assert _err(_phase_of(rt, 0, 0), ex) <= 1e-9
    phi_sc = -float(np.angle(r51t.target_difference_envelope_v[0][0])) + TWO_PI * float(r51t.stage4.echo_frequency_hz[0][0]) * rx_s
    assert abs(math.remainder(ex - phi_sc - expected, TWO_PI)) > 0.01


# ============================================================================ T12 zero and multiple targets (P12)
def test_t12_zero_and_multiple_targets():
    t = np.array([0.0031, 0.0123])
    _, r = _run(SAW, [], t, DC(12e-9, 5e-9))
    assert r.target_difference_v.shape == (0, 2) and r.frequency_difference_hz.shape == (0, 2)
    assert np.all(r.difference_v == 0) and np.all(r.sum_amplitude_v == 0)
    _, r2 = _run(SAW, [TS(10.0), TS(10.0, 0.0, np.exp(0.6j)), TS(14.0, 0.3)], t, DC(12e-9, 5e-9))
    g = r2.voltage_conversion
    assert np.all(np.abs(np.sum(r2.target_difference_v, axis=0) - r2.difference_v)
                  <= r2.difference_error_bound_v + g * r2.zero_delay_reference.reconstruction_tolerance_v)


# ============================================================================ T13 cancellation, retarded amplitude (P13)
def test_t13_cancellation_and_retarded_amplitude():
    t = np.array([0.0031, 0.75])
    _, r = _run(CW, [TS(10.0, 0.0, 1.0), TS(10.0, 0.0, -1.0)], t, DC(12e-9, 5e-9))
    assert np.all(np.abs(r.difference_v) <= r.difference_error_bound_v)
    spec = TS(1.0, -3.0)
    rx_s = 2.0e-3
    t = np.array([0.0031, 0.0517])
    cfg, r = _run(CW_S, [spec], t, DC(rx_s, 0.0), ant=ANT_S, c=C_S)
    g = r.voltage_conversion
    V_u = np.asarray(s4.simulate(cfg, t - rx_s).chain_result.target_output_voltage_peak_v)[0]
    V_t = np.asarray(s4.simulate(cfg, t).chain_result.target_output_voltage_peak_v)[0]
    A = np.abs(r.target_difference_envelope_v[0])
    assert np.allclose(A, g * V_u, rtol=1e-12, atol=0)
    assert np.all(np.abs(V_u / V_t - 1) > 1e-3)                            # retardation matters (|v| tau_rx / R)


# ============================================================================ T14 transition classification (P10, P14)
@pytest.mark.parametrize("w", [SAW_IDLE, TRI, SFCW])
@pytest.mark.parametrize("delays", [(30e-9, 10e-9), (10e-9, 120e-9)])
def test_t14_transition_matches_exact_classification(w, delays):
    R = 10.0
    tau = F(2) * F(R) / F(C0)
    a, b = F(delays[1]), F(delays[0]) + tau
    lo_, hi_ = min(a, b), max(a, b)
    Tb = w.T_step if isinstance(w, wf.SteppedFrequencyWaveform) else w.T_rep
    Tc = None if isinstance(w, wf.SteppedFrequencyWaveform) else w.cfg.Tc
    base = [F(11) * F(Tb)] + ([F(11) * F(Tb) + F(Tc)] if Tc is not None else [])
    t = []
    for B in base:
        t.append(float(B + F(1, 2) * lo_))
        for fr in (F(-1, 2), F(1, 10), F(1, 2), F(9, 10), F(3, 2)):
            t.append(float(B + lo_ + fr * (hi_ - lo_)))
    t = np.array(t)
    _, r = _run(w, [TS(R)], t, DC(*delays))
    assert not np.any(r.uncertain)
    for j, tj in enumerate(t):
        tF = F(float(tj))
        exp = T51._label(w, tF - a) != T51._label(w, tF - b)
        assert bool(r.in_transition[0][j]) == exp, (j, tj)
    assert np.any(r.in_transition) and not np.all(r.in_transition)


# ============================================================================ T15 long absolute time (P15)
def test_t15_long_absolute_time_full_scale():
    spec = TS(10.0, 0.0, np.exp(0.4j))
    # r = (t - tau_rx) - fl(t - tau_rx) depends on the bits of tau_rx below ulp(t):
    # 12.3e-9 gives |r| = 6e-15 near 1e3 s; 12.30004e-9 gives |r| = 3.4e-14 (amendment A1, R5.3D-01)
    delays = (12.30004e-9, 4.1e-9)
    cand = [float(50000 * SAW.T_rep + x) for x in np.linspace(0.0011, 0.0189, 41)]
    sel = []
    for tj in cand:
        u = np.float64(tj) - np.float64(delays[0])
        rr = F(tj) - F(delays[0]) - F(float(u))
        if abs(float(rr)) > EPS * tj / 8:
            sel.append(tj)
    assert len(sel) >= 5
    t = np.array(sel[:8])
    _, r = _run(SAW, [spec], t, DC(*delays))
    for j, tj in enumerate(t):
        rr = F(float(tj)) - F(delays[0]) - F(float(r.rf_instant_s[j]))
        assert F(float(r.rf_instant_rounding_s[j])) == rr                   # exact residual (TwoSum)
        ex, _ = _phi_exact(SAW, float(tj), spec, C0, "vco", *delays)
        assert _err(_phase_of(r, 0, j), ex) <= 1e-5, (j, tj)


# ============================================================================ T16 masks (P16)
def test_t16_uncertainty_masks():
    w, R = SAW_IDLE, 10.0
    rx_s, lo_s = 2.0 ** -25, 2.0 ** -26
    B = 11 * w.T_rep
    tau_f = 2 * R / C0
    pts = [B, B + lo_s, B + rx_s, B + rx_s + tau_f, B + w.cfg.Tc + lo_s, B + 0.37e-6, B + 3.1e-3]
    spec = TS(R)
    tu = R41._uncertain_instants(w, spec, 50)
    t = np.concatenate([np.array(pts), np.asarray(tu, dtype=float) + rx_s])
    ant = rx.ReceiveAntennaConfig(10.0, 2.4e9, "constant_gain", mismatch=0.6)
    _, r = _run(w, [spec], t, DC(rx_s, lo_s), ant=ant)
    u = r.uncertain
    assert np.all(u[:5]) and not u[5] and not u[6]
    assert np.all(u[r.stage4.uncertain]) and np.any(r.stage4.uncertain[len(pts):])
    for f in ("difference_v", "sum_amplitude_v", "carrier_averaged_power_w", "hardware_phase_rad"):
        assert np.all(np.isnan(getattr(r, f)[u])), f
    assert np.all(np.isnan(r.target_difference_v[0][u])) and np.all(np.isnan(r.beat_frequency_hz[0][u]))
    assert not np.any(r.difference_is_dc[0][u])
    assert np.all(np.isfinite(r.difference_v[~u]))


# ============================================================================ T17 invalid delays (P17)
def test_t17_invalid_delays_refused():
    for bad in (-1e-9, float("nan"), float("inf"), -float("inf"), md.DELAY_MAX_S * 1.0000001, 2.0):
        with pytest.raises(ValueError):
            DC(bad, 0.0)
        with pytest.raises(ValueError):
            DC(0.0, bad)
    for bad in (True, "1e-9", None, 1j):
        with pytest.raises(TypeError):
            DC(bad, 0.0)
        with pytest.raises(TypeError):
            DC(0.0, bad)
    ok = DC(0.0, md.DELAY_MAX_S)
    assert ok.hardware_differential_delay_s == -md.DELAY_MAX_S and ok.common_delay_s == 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        ok.rx_delay_s = 1.0
    cfg = _cfg(SAW, [TS(10.0)])
    with pytest.raises(TypeError):
        md.mix_real_delayed(cfg, np.array([0.0031]), MULT, (1e-9, 0.0))
    with pytest.raises(TypeError):
        md.mix_real_delayed(cfg, np.array([0.0031]), "not a mixer", DC())
    with pytest.raises(TypeError):
        md.mix_real_delayed("not a config", np.array([0.0031]), MULT, DC())
    with pytest.raises(TypeError):
        md.mix_iq_delayed(cfg, np.array([0.0031]), MULT, "not iq", DC())


# ============================================================================ T18 bounds and kinds (P18)
def test_t18_bound_validity_tightness_and_kinds():
    spec = TS(10.0, 0.0, np.exp(0.4j))
    delays = (12e-9, 5e-9)
    t = np.array([float(n * SAW.T_rep + x) for n in (1, 49, 50000) for x in (0.0031, 0.0123, 0.0189)])
    _, r = _run(SAW, [spec], t, DC(*delays))
    g = r.voltage_conversion
    V = np.asarray(r.stage4.chain_result.target_output_voltage_peak_v)[0]
    for j, tj in enumerate(t):
        ex, _ = _phi_exact(SAW, float(tj), spec, C0, "vco", *delays)
        o = g * V[j] * math.cos(ex)
        assert abs(r.difference_v[j] - o) <= r.difference_error_bound_v[j] + 4 * EPS * g * V[j]
    assert np.all(r.difference_error_bound_v <= 1e-5 * g * V + 1e-12)
    assert np.all(r.difference_error_bound_v >= r.zero_delay_reference.difference_error_bound_v)
    k = r.kinds
    assert k["difference_error_bound_v"] == "bound"
    for f in ("sum_error_bound_v", "total_error_bound_v", "sum_phase_error_estimate_rad"):
        assert k[f] == "estimate", f
    assert k["hardware_phase_rad"] == "descriptor"


# ============================================================================ T19 powers (P19)
def test_t19_powers_and_iq_branch_ratio():
    spec = TS(1.0)
    delays = (0.6e-3, 0.15e-3)
    t = np.array([0.0031, 0.2003])
    cfg, r = _run(CW_S, [spec], t, DC(*delays), ant=ANT_S, c=C_S, mixer=CONV)
    g = r.voltage_conversion
    V = np.asarray(r.stage4.chain_result.target_output_voltage_peak_v)[0]
    tone = r.target_difference_tone_power_w[0]
    assert np.allclose(tone, (g * V) ** 2 / (2 * 50.0), rtol=16 * EPS, atol=0)
    assert r.rf_impedance_ohm == r.zero_delay_reference.rf_impedance_ohm and r.if_impedance_ohm == 50.0
    assert np.all(r.difference_is_dc[0])
    for j, tj in enumerate(t):
        ex, _ = _phi_exact(CW_S, float(tj), spec, C_S, "vco", *delays)
        dc = (g * V[j] * math.cos(ex)) ** 2 / 50.0
        assert abs(r.target_difference_dc_power_w[0][j] - dc) <= 1e-8 * tone[j]
    for cfg_iq in (IDEAL, IMB):
        q = md.mix_iq_delayed(cfg, t, CONV, cfg_iq, DC(*delays))
        ratio = q.target_q_tone_power_w / q.target_i_tone_power_w
        assert np.allclose(ratio, (1 + cfg_iq.gain_error) ** 2, rtol=16 * EPS, atol=0)
        assert np.allclose(q.target_i_tone_power_w, tone, rtol=16 * EPS, atol=0)
        assert np.allclose(q.desired_component_v, q.coefficient_a * r.difference_envelope_v, rtol=0,
                           atol=8 * EPS * abs(q.coefficient_a) * np.max(np.abs(r.difference_envelope_v)))
    qi = md.mix_iq_delayed(cfg, t, CONV, IDEAL, DC(*delays))
    assert np.allclose(qi.complex_difference_v, r.difference_envelope_v, rtol=0,
                       atol=4 * EPS * np.max(np.abs(r.difference_envelope_v)))


# ============================================================================ T-A3 fixed-delay lag (O3, O7)
@pytest.mark.parametrize("w,pm", [(SAW, "vco"), (SAW, "reset"), (TRI, "vco"), (SFCW, "continuous"),
                                  (SFCW, "coherent"), (CW, None)])
def test_ta3_fixed_delay_phase(w, pm):
    D = 37.3e-9
    t = np.array([0.0031, 0.0123, 12.34567, 987.6543])
    model = T51._model(w, pm)
    cfg = _cfg(w, [TS(C0 * D / 2)], pm=pm)
    fp = md.fixed_delay_phase(cfg.stage3, D, t)
    lag = np.asarray(s4.simulate(cfg, t).stage3.phase_lags_rad)[0]           # O7: stationary target at c D / 2
    for j, tj in enumerate(t):
        tF = F(float(tj))
        o3 = TWO_PI * float(M3._cyc(w, tF, model) - M3._cyc(w, tF - F(D), model))
        coh = 8 * EPS * TWO_PI * w.bandwidth * abs(tj) if isinstance(w, wf.SteppedFrequencyWaveform) else 0.0
        tol = _e_s3(w, D, tj) + coh + 8 * EPS * abs(o3) + 1e-12
        assert _err(fp.psi_rad[j], o3) <= tol, (j, tj)
        assert _err(fp.psi_rad[j], o3) <= fp.error_bound_rad[j]
        assert _err(fp.psi_rad[j], lag[j]) <= 2 * tol + TWO_PI * w.f_max * 4 * EPS * D
        fo = float(M3._freq(w, tF) - M3._freq(w, tF - F(D)))
        assert abs(fp.frequency_offset_hz[j] - fo) <= 2 * T51._ftol(w, float(tj))
    assert not np.any(fp.uncertain)


# ============================================================================ T21 accepted modules unchanged
def test_t21_accepted_modules_unchanged():
    files = subprocess.run(["git", "ls-tree", "--name-only", "stage-4-complete", "fmcwsim/"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split()
    assert "fmcwsim/stage4.py" in files and "fmcwsim/mixer_delay.py" not in files
    assert subprocess.run(["git", "diff", "--quiet", "stage-4-complete", "--", *files], cwd=ROOT).returncode == 0
    p = subprocess.run(["git", "diff", "--quiet", BASELINE, "--", "fmcwsim/mixer.py", "fmcwsim/iq.py",
                        "fmcwsim/__init__.py"], cwd=ROOT)
    assert p.returncode == 0


# ============================================================================ T22 labels, immutability, kinds
def test_t22_labels_readonly_kinds():
    _, r = _run(SAW, [TS(8.0, 0.5), TS(10.0)], [0.0031, 0.0123], DC(12e-9, 5e-9))
    assert r.label == "SYNTHETIC"
    s = r.scope.lower()
    assert "not filtered" in s and "sum" in s
    planes = " ".join(r.reference_planes.values()).lower() if isinstance(r.reference_planes, dict) \
        else str(r.reference_planes).lower()
    assert "antenna" in planes and "lo" in planes
    assert r.rx_delay_s == 12e-9 and r.lo_delay_s == 5e-9
    assert np.all(r.record_time_shift_s == 5e-9) and np.all(r.hardware_differential_delay_s == 12e-9 - 5e-9)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.difference_v = None
    for f in dataclasses.fields(r):
        x = getattr(r, f.name)
        if isinstance(x, np.ndarray):
            assert not x.flags.writeable, f.name
    phys = [k for k, v in r.kinds.items() if v == "physical_real"]
    rep = [k for k, v in r.kinds.items() if v == "representation"]
    assert {"difference_v", "target_difference_v", "sum_v", "total_v"} <= set(phys)
    assert {"difference_envelope_v", "target_difference_envelope_v"} <= set(rep)
    for k in phys:
        assert np.isrealobj(getattr(r, k)), k
    for k in rep:
        assert np.iscomplexobj(getattr(r, k)), k
    assert set(r.kinds) <= set(r.units)


# ============================================================================ post-review tests (record section 10.6)
# Added after the independent code review docs/reviews/5.3_code_review.md (R5.3C-01..04). They are NOT pre-registered;
# they were written by the author together with the corrections and are NOT independently re-reviewed.
def _cfg_tx(w, specs, theta_tx, phi0, pm=None, c=C_S, ant=ANT_S):
    txc = dataclasses.replace(M3.TXC, phase_rad=theta_tx)
    kw = {"c": c, "phi0": phi0}
    if pm is not None:
        kw["phase_model"] = pm
    return s4.Stage4Config(stage3=s3.Stage3Config(w, txc, M3.ANT, M3.A_IN, tuple(specs), **kw), antenna=ant,
                           chain=T51.EX_CHAIN, noise=None)


@pytest.mark.parametrize("phi0,theta_tx", [(0.0, 0.7), (1e3, 0.0), (0.0, 1e4), (1e6, 1e6)])
@pytest.mark.parametrize("w,D,delays", [(CW_S, 1e-9, (1e-9, 0.4e-9)), (SAW_S, 1e-4, (1e-4, 0.3e-4)),
                                        (SFCW_S, 1e-4, (1e-4, 0.3e-4))])
def test_tr1_lag_bounds_include_phase_offset_rounding(phi0, theta_tx, w, D, delays):
    """R5.3C-01: psi_D and Delta bounds hold against exact rationals with non-zero phi0 and theta_TX."""
    cfg = _cfg_tx(w, [TS(0.3)], theta_tx, phi0)
    model = T51._model(w, None)
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.array([2 * T + 0.37e-3, 3 * T + 1.1e-3, 7.3 * T + 0.2e-3])
    fp = md.fixed_delay_phase(cfg.stage3, D, t)
    r = md.mix_real_delayed(cfg, t, MULT, DC(*delays))
    for j, tj in enumerate(t):
        tF = F(float(tj))
        o3 = TWO_PI * float(M3._cyc(w, tF, model) - M3._cyc(w, tF - F(D), model))
        if not fp.uncertain[j]:
            assert _err(fp.psi_rad[j], o3) <= fp.error_bound_rad[j], (j, tj)
        if not r.uncertain[j]:
            dex = TWO_PI * float(M3._cyc(w, tF - F(delays[1]), model) - M3._cyc(w, tF - F(delays[0]), model))
            assert _err(r.hardware_phase_rad[j], dex) <= r.hardware_phase_error_bound_rad[j], (j, tj)


def _o2_iq(w, specs, t, delays, cfg, mixer, iqc, c, model):
    """O2 for both branches: LO_I = A cos(phase(t - tau_lo) + theta_LO), LO_Q = -A sin(... + phi_e) (5.2)."""
    V = np.asarray(s4.simulate(cfg, np.asarray(t, dtype=float) - delays[0]).chain_result.target_output_voltage_peak_v)
    oi, oq = np.zeros(len(t)), np.zeros(len(t))
    for j, tj in enumerate(t):
        tF = F(float(tj))
        u = tF - F(delays[0])
        acc = 0.0
        for i, sp in enumerate(specs):
            cy = M3._cyc(w, u - _tau(w, sp, c, u), model)
            acc += V[i][j] * math.cos(TWO_PI * float(cy - math.floor(cy)) + TH_TX + cmath.phase(sp.reflection) - THETA)
        cl = M3._cyc(w, tF - F(delays[1]), model)
        ph = TWO_PI * float(cl - math.floor(cl)) + TH_TX + mixer.lo_phase_rad
        oi[j] = mixer.k_m_per_v * acc * mixer.lo_amplitude_v * math.cos(ph) + iqc.dc_offset_i_v
        oq[j] = (1 + iqc.gain_error) * mixer.k_m_per_v * acc * (-mixer.lo_amplitude_v * math.sin(ph + iqc.phase_error_rad)) \
            + iqc.dc_offset_q_v
    return oi, oq, V


@pytest.mark.parametrize("w,pm,specs,delays", [
    (SAW_S, "vco", [TS(0.8, 0.2), TS(1.3, -0.1, -0.6)], (0.37e-3, 0.12e-3)),
    (TRI_S, "vco", [TS(0.6, 0.3)], (0.1e-3, 1.6e-3)),                  # D < 0 on both ramps
    (SFCW_S, "coherent", [TS(0.2, 0.2)], (0.3e-3, 0.1e-3)),
])
def test_tr2_iq_direct_product_with_delays_and_imbalance(w, pm, specs, delays):
    """R5.3C-04 item 3: delayed I/Q totals against an independent two-branch direct product."""
    T = w.T_rep
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 401)
    cfg = _cfg(w, specs, ANT_S, C_S, pm)
    q = md.mix_iq_delayed(cfg, t, MULT, IMB, DC(*delays))
    oi, oq, V = _o2_iq(w, specs, t, delays, cfg, MULT, IMB, C_S, T51._model(w, pm))
    assert q.total_output_evaluated is True
    g = MULT.k_m_per_v * MULT.lo_amplitude_v / 2
    tol = 1e-9 * g * np.sum(V, axis=0)
    for x, o in ((q.i_total_v, oi), (q.q_total_v, oq)):
        ok = np.isfinite(x)
        assert ok.mean() >= 0.9
        assert np.all(np.abs(x[ok] - o[ok]) <= tol[ok])


def test_tr3_rf_instant_input_rule():
    """R5.3C-02: rf_instant applies the Stage 1 time rule (no strings, no booleans)."""
    for bad in ("0.5", True, np.array(["1.0"])):
        with pytest.raises((TypeError, ValueError)):
            md.rf_instant(bad, 1e-3)
    u, r = md.rf_instant(np.array([0.5]), 1e-3)
    assert u[0] == 0.5 - 1e-3


def test_tr4_zero_delay_bounds_and_non_finite_instants():
    """R5.3C-03: zero delays give the 5.1 difference bound bit for bit; the lag bound is NaN at non-finite t."""
    t = np.array([0.0031, np.nan, 0.0123, np.inf])
    cfg = _cfg(SAW_S, [TS(1.0, 0.2)], ANT_S, C_S)
    r = md.mix_real_delayed(cfg, t, MULT, DC())
    r51 = mx.mix_real(s4.simulate(cfg, t), MULT)
    assert np.array_equal(r.difference_error_bound_v, r51.difference_error_bound_v, equal_nan=True)
    assert np.array_equal(r.sum_amplitude_error_bound_v, r51.sum_amplitude_error_bound_v, equal_nan=True)
    assert np.array_equal(np.isnan(r.hardware_phase_error_bound_rad), ~np.isfinite(t))
    rd = md.mix_real_delayed(cfg, t, MULT, DC(0.2e-3, 0.0))
    assert np.array_equal(np.isnan(rd.hardware_phase_error_bound_rad), ~np.isfinite(t))
    # scalar instant = one-element array (review probe 3, now a test)
    rs = md.mix_real_delayed(cfg, 0.0031, MULT, DC(0.2e-3, 0.1e-3))
    ra = md.mix_real_delayed(cfg, np.array([0.0031]), MULT, DC(0.2e-3, 0.1e-3))
    assert float(rs.difference_v) == float(ra.difference_v[0])
