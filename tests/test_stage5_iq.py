"""Increment 5.2: ideal quadrature mixing, I/Q imbalance, image components, DC offsets
(record docs/reviews/5.2_iq_mixer_validation.md).

PRE-REGISTERED (committed before fmcwsim/iq.py exists). T1-T23 map to predictions P1-P29 of the record (section 8).
Oracles, none sharing code with fmcwsim.iq or fmcwsim.mixer:
  O1 direct product of the real RF voltage with two real LO waveforms (exact rational phases of 3.3);
  O2 exact difference phase (Fraction) at full scale; O3 Richards (3.34)-(3.41) and Fig. 3.19 written here;
  O4 signed tone projections over integer beat periods; O5 the accepted 5.1 real mixer as the I channel.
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
from fmcwsim import receiver as rx
from fmcwsim import stage3 as s3
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
TS = s3.TargetSpec
C0 = M3.C0
SAW, TRI, SFCW, CW = M3.SAW, M3.TRI, M3.SFCW, M3.CW
TH_TX, THETA = T51.TH_TX, T51.THETA
ROOT = Path(__file__).resolve().parents[1]
C_S = T51.C_S
SAW_S, TRI_S, CW_S, SFCW_S = T51.SAW_S, T51.TRI_S, T51.CW_S, T51.SFCW_S
ANT_F, ANT_S = T51.ANT_F, T51.ANT_S
ANT_FA = rx.ReceiveAntennaConfig(10.0, 2.4e9, "constant_aperture")     # V independent of f (constant amplitude)
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
MULT = T51.MULT                                                       # g = 0.5, multiplier
CONV = T51.CONV                                                       # -6 dB, 50 ohm (ASSUMED)

IMB = iq.IQConfig(gain_error=0.04, phase_error_rad=0.07, dc_offset_i_v=0.013, dc_offset_q_v=-0.021)
IDEAL = iq.IQConfig()


def _mixiq(w, specs, t, cfg=IMB, mixer=MULT, ant=ANT_F, strict=True, **kw3):
    r4 = T51._r4(w, specs, t, ant, T51.EX_CHAIN, **kw3)
    return r4, iq.mix_iq(r4, mixer, cfg, total_output_strict=strict)


def _ab(eps, phi):
    """Richards (3.34)-(3.36) written independently: a = (alpha + beta)/2, b = (alpha - beta)/2."""
    alpha = complex(1.0, -(1.0 + eps) * math.sin(phi))
    beta = (1.0 + eps) * math.cos(phi)
    return (alpha + beta) / 2.0, (alpha - beta) / 2.0


def _pr_richards(eps, phi):
    """Richards (3.37), written as printed."""
    num = (1 - (1 + eps) * math.cos(phi)) ** 2 + ((1 + eps) * math.sin(phi)) ** 2
    den = (1 + (1 + eps) * math.cos(phi)) ** 2 + ((1 + eps) * math.sin(phi)) ** 2
    return num / den


# ============================================================================ T1 configuration (P1, P6)
def test_t1_config_validation():
    c = iq.IQConfig()
    assert c.is_ideal_quadrature and c.gain_mismatch_db == 0.0
    assert not IMB.is_ideal_quadrature
    assert abs(IMB.gain_mismatch_db - 20 * math.log10(1.04)) <= 1e-12
    for bad in (-1.0, -1.5, float("nan"), float("inf"), 10 ** (40.0001 / 20) - 1, 10 ** (-40.0001 / 20) - 1):
        with pytest.raises(ValueError):
            iq.IQConfig(gain_error=bad)
    iq.IQConfig(gain_error=10 ** (39.999 / 20) - 1)
    for bad in (math.pi / 2, -math.pi / 2, 2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            iq.IQConfig(phase_error_rad=bad)
    iq.IQConfig(phase_error_rad=1.5707)
    for k in ("dc_offset_i_v", "dc_offset_q_v"):
        iq.IQConfig(**{k: 1e3})
        iq.IQConfig(**{k: -1e3})
        for bad in (1000.0001, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                iq.IQConfig(**{k: bad})
    for k in ("gain_error", "phase_error_rad", "dc_offset_i_v", "dc_offset_q_v"):
        with pytest.raises(TypeError):
            iq.IQConfig(**{k: True})
        with pytest.raises(TypeError):
            iq.IQConfig(**{k: "0.1"})
    for k_db in (0.1, -0.3, 1.0, 0.0):
        e = iq.gain_error_from_db(k_db)
        assert abs(20 * math.log10(1 + e) - k_db) <= 1e-12
    r4 = T51._r4(SAW, [TS(10.0)], [0.0031])
    with pytest.raises(TypeError):
        iq.mix_iq(r4, MULT, None)
    with pytest.raises(TypeError):
        iq.mix_iq(r4, None, IDEAL)
    with pytest.raises(TypeError):
        iq.mix_iq(None, MULT, IDEAL)


# ============================================================================ T2 coefficients and ratios (P2, P3)
GRID = [(0.0, 0.0), (0.04, 0.0), (0.0, 0.07), (0.04, 0.07), (-0.2, -0.3), (0.5, 1.2), (-0.6, 1.5), (3.0, -0.9)]


@pytest.mark.parametrize("eps,phi", GRID)
def test_t2_coefficients_and_image_ratio(eps, phi):
    a, b, c = iq.iq_coefficients(eps, phi, 0.013, -0.021)
    at, bt = _ab(eps, phi)
    sc = 8 * EPS * (2 + abs(eps))
    assert abs(a - at) <= sc and abs(b - bt) <= sc
    assert c == complex(0.013, -0.021)
    assert abs((abs(a) ** 2 - abs(b) ** 2) - (1 + eps) * math.cos(phi)) <= 4 * sc * (2 + abs(eps))
    assert abs((abs(a) ** 2 + abs(b) ** 2) - (1 + (1 + eps) ** 2) / 2) <= 4 * sc * (2 + abs(eps))
    r = iq.image_ratio(eps, phi)
    assert r.a == a and r.b == b
    if eps == 0.0 and phi == 0.0:
        assert r.b == 0 and r.image_to_signal_ratio == 0.0 and r.image_free is True
        assert r.image_to_signal_ratio_db == -math.inf and r.image_rejection_ratio_db == math.inf
        return
    pr = _pr_richards(eps, phi)
    assert abs(r.image_to_signal_ratio / pr - 1) <= 1e-12
    assert r.image_free is False
    assert abs(r.image_to_signal_ratio_db - 10 * math.log10(pr)) <= 1e-10
    assert r.image_rejection_ratio_db == -r.image_to_signal_ratio_db
    assert r.image_to_signal_ratio < 1 and r.image_to_signal_ratio_db < 0       # |phi| < pi/2, 1 + eps > 0


def test_t2b_limits_and_stable_b():
    a, b, _ = iq.iq_coefficients(1e-9, 0.0)
    assert abs(abs(b) / 0.5e-9 - 1) <= 1e-6
    a, b, _ = iq.iq_coefficients(0.0, 1e-9)
    assert abs(abs(b) / 0.5e-9 - 1) <= 1e-6 and b.imag < 0
    r = iq.image_ratio(-1.0, 0.0)                                       # Q discarded: the real channel
    assert abs(r.a - 0.5) <= EPS and abs(r.b - 0.5) <= EPS
    assert abs(r.image_to_signal_ratio - 1.0) <= 4 * EPS and abs(r.image_to_signal_ratio_db) <= 1e-12
    r = iq.image_ratio(0.0, math.pi)                                    # a ~ 0 (outside IQConfig)
    # PRC-1: was "== math.inf"; fl(pi) != pi, so the exact a for this input is ~ -6e-17 j, not 0 (record 10.3)
    assert abs(r.a) <= 4 * EPS and r.image_to_signal_ratio >= 1e30 and r.image_rejection_ratio_db <= -300
    for bad in ((-1.0001, 0.0), (0.0, 3.2), (float("nan"), 0.0), (0.0, float("inf"))):
        with pytest.raises(ValueError):
            iq.image_ratio(*bad)
    r1, r2 = iq.image_ratio(0.04, 0.07), iq.image_ratio(0.04, -0.07)   # |b| even in phi, b itself is not
    assert abs(r1.image_to_signal_ratio - r2.image_to_signal_ratio) <= 1e-15
    assert abs(r1.b - r2.b) > 1e-3


# ============================================================================ T3 Richards' numbers (P4)
def test_t3_richards_printed_values():
    k = 0.1
    eps = 10 ** (k / 20) - 1
    exact = 20 * math.log10(eps / (2 + eps))                            # (3.38) exact
    approx = 20 * math.log10(10 ** (k / 20) - 1) - 6.02                 # (3.39)
    r = iq.image_ratio(iq.gain_error_from_db(k), 0.0)
    assert abs(r.image_to_signal_ratio_db - exact) <= 1e-9
    assert abs(exact - (-44.80)) <= 0.005 and abs(approx - (-44.75)) <= 0.005
    assert abs(exact - (-44.7)) <= 0.1 and abs(approx - (-44.7)) <= 0.1
    assert abs(r.image_rejection_ratio_db - 44.80) <= 0.005               # IRR = -ISR in dB
    phi = math.radians(1.0)
    exact = 10 * math.log10((1 - math.cos(phi)) / (1 + math.cos(phi)))   # (3.40) exact
    approx = 20 * math.log10(phi) - 6.02                                # (3.41)
    r = iq.image_ratio(0.0, phi)
    assert abs(r.image_to_signal_ratio_db - exact) <= 1e-9
    assert abs(exact - (-41.18)) <= 0.005 and abs(approx - (-41.18)) <= 0.005
    assert abs(exact - (-41.2)) <= 0.05
    assert abs(20 * math.log10(2) - 6.02) <= 0.0006                     # the 6.02 dB term is the 1/2 of a and b
    for e in (1e-4, 1e-3, 0.01, 0.05):
        isr = iq.image_ratio(e, 0.0).image_to_signal_ratio
        assert abs(isr / (e * e / (2 + e) ** 2) - 1) <= 1e-12
        assert abs(isr / (e * e / 4) - 1) <= 2 * e
    for p in (1e-4, 1e-3, 0.01, 0.1):
        isr = iq.image_ratio(0.0, p).image_to_signal_ratio
        assert abs(isr / ((2 * math.sin(p / 2) ** 2) / (1 + math.cos(p))) - 1) <= 1e-9   # 1 - cos p without cancellation
        assert abs(isr / (p * p / 4) - 1) <= p * p / 4


# ============================================================================ T4 Fig. 3.19 (P5, figure read)
@pytest.mark.parametrize("contour_db,k_read,deg_read", [(-30.0, 0.55, 3.6), (-40.0, 0.17, 1.15), (-50.0, 0.055, 0.36)])
def test_t4_figure_3_19_contours(contour_db, k_read, deg_read):
    r = 10 ** (contour_db / 20)                                         # |b|/|a|
    eps = 2 * r / (1 - r)                                               # phi = 0: eps/(2 + eps) = r
    assert abs(20 * math.log10(1 + eps) - k_read) <= 0.03
    assert abs(iq.image_ratio(eps, 0.0).image_to_signal_ratio_db - contour_db) <= 1e-9
    phi = 2 * math.atan(r)                                              # eps = 0: tan(phi/2) = r
    assert abs(math.degrees(phi) - deg_read) <= 0.1
    assert abs(iq.image_ratio(0.0, phi).image_to_signal_ratio_db - contour_db) <= 1e-9
    if contour_db == -30.0:                                             # interior point read on the -30 dB contour
        isr = iq.image_ratio(iq.gain_error_from_db(0.30), math.radians(3.0)).image_to_signal_ratio_db
        assert abs(isr - contour_db) <= 0.5


# ============================================================================ T5 5.1 limiting case (P7, P29, O5)
@pytest.mark.parametrize("theta_lo", [0.0, 0.9, -2.4])
def test_t5_ideal_limit_and_branches(theta_lo):
    m = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=theta_lo)
    t = [0.0031, 0.0123, 5.5003]
    r4 = T51._r4(SAW, [TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))], t)
    r = iq.mix_iq(r4, m, IDEAL)
    ref = mx.mix_real(r4, m)
    for f in ("difference_v", "sum_v", "total_v", "difference_envelope_v", "target_difference_envelope_v",
              "difference_error_bound_v", "target_sum_phase_rad"):
        assert np.array_equal(getattr(r.i_branch, f), getattr(ref, f), equal_nan=True), f
    assert np.array_equal(r.i_difference_v, ref.difference_v, equal_nan=True)
    e = r.complex_difference_error_bound_v
    assert np.all(np.abs(r.complex_difference_v - ref.difference_envelope_v) <= e)
    assert np.all(np.abs(r.q_difference_v - ref.difference_envelope_v.imag) <= r.q_difference_error_bound_v
                  + ref.difference_error_bound_v)
    assert np.array_equal(r.ideal_complex_difference_v, ref.difference_envelope_v, equal_nan=True)
    assert r.q_lo_phase_rad == math.remainder(theta_lo + math.pi / 2 + 0.0, TWO_PI)
    assert r.q_branch_reference.lo_phase_rad == r.q_lo_phase_rad
    r2 = iq.mix_iq(r4, m, IMB)
    assert r2.q_lo_phase_rad == math.remainder(theta_lo + math.pi / 2 + IMB.phase_error_rad, TWO_PI)
    q = r2.q_branch_reference.difference_v * (1 + IMB.gain_error)
    assert np.all(np.abs(r2.q_difference_v - q) <= 4 * EPS * np.abs(q))
    assert np.array_equal(r2.i_difference_v, ref.difference_v, equal_nan=True)   # imbalance only in Q


# ============================================================================ T6 direct product (P8, O1)
def _o1_iq(w, specs, t, cfg, pm=None, mixer=MULT, c=C_S):
    """Oracle: k_m v_RF LO_I + gamma and (1 + eps) k_m v_RF LO_Q + kappa, exact rational phases."""
    kw = {"c": c}
    if pm is not None:
        kw["phase_model"] = pm
    r4, r = _mixiq(w, specs, t, cfg, mixer, ANT_S, **kw)
    model = T51._model(w, pm)
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v)
    oi, oq = np.zeros(len(t)), np.zeros(len(t))
    for j, tj in enumerate(t):
        acc = 0.0
        for i, sp in enumerate(specs):
            a, b, _ = T51._cyc_pair(w, tj, sp, c, model)
            acc += V[i][j] * math.cos(TWO_PI * T51._frac(b) + TH_TX + cmath.phase(sp.reflection) - THETA)
        ph = TWO_PI * T51._frac(M3._cyc(w, F(tj), model)) + TH_TX + mixer.lo_phase_rad
        lo_i = mixer.lo_amplitude_v * math.cos(ph)
        lo_q = -mixer.lo_amplitude_v * math.sin(ph + cfg.phase_error_rad)
        oi[j] = mixer.k_m_per_v * acc * lo_i + cfg.dc_offset_i_v
        oq[j] = (1 + cfg.gain_error) * mixer.k_m_per_v * acc * lo_q + cfg.dc_offset_q_v
    return r4, r, oi, oq, V


@pytest.mark.parametrize("w,pm,specs", T51.O1_CASES)
def test_t6_direct_product_two_los(w, pm, specs):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 801)
    r4, r, oi, oq, V = _o1_iq(w, specs, t, IMB, pm)
    assert r.total_output_evaluated is True
    for tot, o, eb, gain, off in ((r.i_total_v, oi, r.i_total_error_bound_v, 1.0, IMB.dc_offset_i_v),
                                  (r.q_total_v, oq, r.q_total_error_bound_v, 1 + IMB.gain_error, IMB.dc_offset_q_v)):
        ok = np.isfinite(tot)
        assert ok.mean() >= 0.9
        tol = eb + gain * 16 * EPS * MULT.k_m_per_v * MULT.lo_amplitude_v * np.sum(V, axis=0) * (1 + TWO_PI) \
            + 4 * EPS * abs(off)
        assert np.all(np.abs(tot[ok] - o[ok]) <= tol[ok])
    fin = np.isfinite(r.q_total_v)
    assert np.allclose(r.q_difference_v[fin] + r.q_sum_v[fin] + IMB.dc_offset_q_v, r.q_total_v[fin], rtol=0,
                       atol=8 * EPS * (np.nanmax(np.abs(r.q_total_v)) + 1))


# ============================================================================ T7 exact difference phase (P9, O2)
@pytest.mark.parametrize("w,pm", [(SAW, "vco"), (SAW, "reset"), (TRI, "vco"), (SFCW, "continuous"),
                                  (SFCW, "coherent"), (CW, None)])
def test_t7_exact_difference_phase_full_scale(w, pm):
    specs = [TS(10.0, 0.0, np.exp(0.4j)), TS(13.7, 0.0, -0.8)]
    T = w.T_rep if math.isfinite(w.T_rep) else 0.02
    Tb = w.T_step if isinstance(w, wf.SteppedFrequencyWaveform) else T
    tau0 = 2 * 10.0 / C0
    t = np.array([0.0031, 12.34567, 987.6543] + [float(n * Tb + 0.5 * tau0) for n in (1, 617, 49383)])
    kw = {} if pm is None else {"phase_model": pm}
    r4, r = _mixiq(w, specs, t, **kw)
    assert np.all(np.isfinite(r.i_difference_v)) and np.all(np.isfinite(r.q_difference_v))
    model = T51._model(w, pm)
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v)
    g, e, p = r.voltage_conversion, IMB.gain_error, IMB.phase_error_rad
    oi, oq, tol = np.zeros(len(t)), np.zeros(len(t)), np.zeros(len(t))
    for j, tj in enumerate(t):
        for i, sp in enumerate(specs):
            b = T51._beta_exact(w, float(tj), sp, C0, model, 0.0)
            oi[j] += g * V[i][j] * math.cos(b)
            oq[j] += -(1 + e) * g * V[i][j] * math.sin(b + p)
            tol[j] += (1 + e) * g * V[i][j] * 4 * EPS * (2 + abs(b) + abs(p))
    assert np.all(np.abs(r.i_difference_v - oi) <= r.i_difference_error_bound_v + tol)
    assert np.all(np.abs(r.q_difference_v - oq) <= r.q_difference_error_bound_v + tol)


# ============================================================================ T8 widely-linear identity (P10)
def test_t8_widely_linear_representation():
    t = np.array([0.0031, 0.0123, 7.77, 987.6543])
    # PRC-2: the second target was TS(10.0, -0.3, ...): it reaches the radar before t = 987.6543 s (Stage 3 refuses)
    r4, r = _mixiq(SAW, [TS(8.0, 0.5), TS(10.0, -0.003, np.exp(0.3j)), TS(13.0, 1.1, -0.4)], t)
    a, b = _ab(IMB.gain_error, IMB.phase_error_rad)
    c = complex(IMB.dc_offset_i_v, IMB.dc_offset_q_v)
    z0 = r.i_branch.difference_envelope_v
    e0 = r.i_branch.difference_error_bound_v
    sc = 8 * EPS * (np.abs(z0) + abs(c))
    assert np.all(np.abs(r.complex_difference_v - (a * z0 + b * np.conj(z0) + c))
                  <= r.complex_difference_error_bound_v + (abs(a) + abs(b)) * e0 + sc)
    assert np.all(np.abs(r.desired_component_v - a * z0) <= r.desired_component_error_bound_v + sc)
    assert np.all(np.abs(r.image_component_v - b * np.conj(z0)) <= r.image_component_error_bound_v + sc)
    assert r.dc_component_v == c and r.coefficient_c_v == c
    assert abs(r.coefficient_a - a) <= 8 * EPS * 3 and abs(r.coefficient_b - b) <= 8 * EPS * 3
    rt = r.i_branch.reconstruction_tolerance_v * r.voltage_conversion
    for f_t, f_s, k in (("target_desired_component_v", "desired_component_v", abs(a)),
                        ("target_image_component_v", "image_component_v", abs(b))):
        s = np.sum(getattr(r, f_t), axis=0)
        assert np.all(np.abs(s - getattr(r, f_s)) <= k * (e0 + rt) + sc + getattr(r, f_s.replace("_v", "_error_bound_v")))
    assert np.allclose(r.ideal_complex_difference_v, z0, rtol=0, atol=0, equal_nan=True)


# ============================================================================ T9 signed tone projections (P11, O4)
def _projections(z, t, f_b, t0):
    ph = np.exp(-1j * TWO_PI * f_b * (t - t0))
    return np.mean(z * ph), np.mean(z * np.conj(ph)), np.mean(z)


#   PRC-3 (relabelled TD-1 after review R5.2-01: a tolerance deviation from the pre-registration, record 10.6).
#   The desired-line (relative 1e-9) and ISR (1e-6 dB) assertions are the pre-registered ones at every scale. Only the
#   image-line assertion deviates, and only at full scale, where the accepted 5.1/Stage 3 envelope z0 wobbles about
#   its ideal line by ~1e-8-1e-7 relative. Its tolerance is derived from that inherited mechanism and computed from
#   the 5.1 output alone (never from an iq.py bound): writing z0 = w(t) e^{j 2 pi f_b (t - t0)}, the image projection
#   of a z0 over K whole periods at Np = 7 samples/period is a mean(w e^{j 4 pi f_b (t-t0)}) = a mean((w - W) e^{...})
#   (the W term vanishes analytically; numerically ~1e-14 relative, far below 1e-9), so |leak| <= |a| D with D = max|w - mean(w)|; likewise the b conj(z0) term moves
#   by <= |b| D. The DC projection mean(z) has the same leakage (a mean(w e^{j 2 pi f_b (t-t0)})), so it uses the
#   same derived tolerance at full scale (the review listed only the image line; TRI ideal measures 4.9e-9 gV there).
#   Scaled-carrier cases (c = 1000 m/s, 1 kHz carrier) keep the pre-registered 1e-9 gV unchanged.
T9_CASES = [(SAW, False, False), (TRI, True, False), (SAW_S, False, True), (TRI_S, True, True)]


@pytest.mark.parametrize("w,down,scaled", T9_CASES)
@pytest.mark.parametrize("cfg", [IDEAL, IMB, iq.IQConfig(gain_error=0.05, phase_error_rad=math.radians(3.0))])
def test_t9_signed_projections(w, down, scaled, cfg):
    R, c_, ant = (1.0, C_S, ANT_SA) if scaled else (10.0, C0, ANT_FA)
    tau = F(2) * F(R) / F(c_)
    S = F(w.cfg.B) / F(w.cfg.Tc)
    f_b = float(S * tau) if down else -float(S * tau)                  # exact signed beat, stationary target
    K, Np = (4, 7) if scaled else (8, 7)
    t0 = 2 * w.T_rep + (w.cfg.Tc if down else 0.0) + (2.5e-3 if scaled else 1e-3)
    t = t0 + np.arange(K * Np) / (Np * abs(f_b))
    kw = {"c": C_S} if scaled else {}
    r4, r = _mixiq(w, [TS(R, 0.0, np.exp(0.4j))], t, cfg, ant=ant, **kw)
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v)[0]
    assert np.all(np.abs(V / V[0] - 1) <= 64 * EPS) and not np.any(r.in_transition)
    gV = r.voltage_conversion * V[0]
    pd, pi_, p0 = _projections(r.complex_difference_v, t, f_b, t0)
    a, b = _ab(cfg.gain_error, cfg.phase_error_rad)
    c = complex(cfg.dc_offset_i_v, cfg.dc_offset_q_v)
    w_ = np.asarray(r.i_branch.difference_envelope_v) * np.exp(-1j * TWO_PI * f_b * (t - t0))   # 5.1 output only
    D = float(np.max(np.abs(w_ - np.mean(w_))))
    assert scaled or D <= 1e-6 * gV                                     # inherited wobble is small (sanity, not tol)
    tol_i = 1e-9 * gV + (0.0 if scaled else (abs(a) + abs(b)) * D)
    assert abs(abs(pd) / (abs(a) * gV) - 1) <= 1e-9                     # pre-registered
    assert abs(abs(pi_) - abs(b) * gV) <= tol_i
    assert abs(p0 - c) <= tol_i + 1e-12                                 # TD-1: same inherited leakage (DC line)
    if cfg.is_ideal_quadrature:
        assert abs(pi_) <= tol_i and r.image_free
    else:
        meas = 20 * math.log10(abs(pi_) / abs(pd))
        assert abs(meas - 10 * math.log10(_pr_richards(cfg.gain_error, cfg.phase_error_rad))) <= 1e-6   # pre-registered
        assert abs(meas - r.image_to_signal_ratio_db) <= 1e-6
    assert np.all(r.target_desired_frequency_hz[0] * f_b > 0)
    assert np.all(np.abs(r.target_desired_frequency_hz[0] - f_b) <= 1e-6 * abs(f_b))
    assert np.all(np.abs(r.target_image_frequency_hz[0] + f_b) <= 1e-6 * abs(f_b))


# ============================================================================ T10 CW Doppler sign (P12)
@pytest.mark.parametrize("v", [-1.5, 1.5])
def test_t10_cw_doppler_sign_ideal_vs_real(v):
    f = F(CW.f0)
    fD = float(-2 * F(v) / (F(C0) + F(v)) * f)
    Np, K = 9, 4
    t = 0.0031 + np.arange(K * Np) / (Np * abs(fD))
    r4, r = _mixiq(CW, [TS(100.0, v)], t, IDEAL)
    pp, pm_, _ = _projections(r.complex_difference_v, t, fD, t[0])     # line at +f_D (desired for v < 0) and -f_D
    assert 20 * math.log10(abs(pp) / abs(pm_)) >= 40.0
    assert np.all(np.sign(r.target_desired_frequency_hz[0]) == np.sign(fD))
    assert (fD > 0) == (v < 0)
    ip, im, _ = _projections(r.i_difference_v.astype(complex), t, fD, t[0])
    assert abs(abs(ip) - abs(im)) <= 1e-12 * abs(ip)                    # real channel: Hermitian, no sign
    assert r.i_branch.beat_sign_observable is False


# ============================================================================ T11 signed frequency fields (P13, P23)
def test_t11_signed_frequency_fields():
    tau = 2 * 10.0 / C0
    cases = [
        (SAW, [0.0031], {}, -1),                                        # up-ramp: f_b = -S tau
        (SAW, [float(7 * SAW.T_rep + 0.5 * tau)], {}, +1),              # reset window: f_b = B - S tau > 0
        (TRI, [0.0031], {}, -1),                                        # up
        (TRI, [TRI.cfg.Tc + 0.0047], {}, +1),                           # down
        (SFCW, [float(37 * SFCW.T_step + 0.5 * tau)], {"phase_model": "continuous"}, -1),     # step: -delta f
        (SFCW, [float(5 * SFCW.N * SFCW.T_step + 0.5 * tau)], {"phase_model": "coherent"}, +1),  # reset
    ]
    for w, t, kw, sgn in cases:
        r4, r = _mixiq(w, [TS(10.0)], t, **kw)
        df = np.asarray(r4.stage3.frequency_offsets_hz)
        assert np.array_equal(r.frequency_difference_hz, df)
        assert np.array_equal(r.target_desired_frequency_hz, -df) and np.array_equal(r.target_image_frequency_hz, df)
        assert np.array_equal(r.observed_real_frequency_hz, np.abs(df))
        assert np.sign(r.target_desired_frequency_hz[0][0]) == sgn
        assert r.target_image_separable[0][0]
        assert np.array_equal(r.in_transition, r.i_branch.in_transition)
    r4, r = _mixiq(SAW, [TS(10.0)], [float(7 * SAW.T_rep + 0.5 * tau)])
    S, B = SAW.cfg.slope, SAW.cfg.B
    assert abs(r.target_desired_frequency_hz[0][0] - (B - S * tau)) <= T51._ftol(SAW, 7 * SAW.T_rep) + 16 * EPS * B
    assert r.in_transition[0][0]
    for w, t, kw in ((CW, [0.0031, 1.25], {}), (SFCW, [float(37 * SFCW.T_step + 0.5 * SFCW.T_step)], {})):
        r4, r = _mixiq(w, [TS(10.0)], t, **kw)
        assert np.all(r.target_desired_frequency_hz[0] == 0) and not np.any(r.target_image_separable)
        assert np.all(r.difference_is_dc[0])
    spec = TS(10.0)
    tu = R41._uncertain_instants(SAW, spec, 20)
    r4, r = _mixiq(SAW, [spec], tu)
    u = r4.uncertain
    assert np.any(u) and not np.any(r.target_image_separable[0][u])


# ============================================================================ T12 gain only, phase only (P14)
def test_t12_gain_only_and_phase_only():
    t = np.array([0.0031, 0.0123])
    r4 = T51._r4(CW, [TS(10.0)], t)
    L = float(np.asarray(r4.stage3.phase_lags_rad)[0][0])
    m = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=math.remainder(-(L + THETA), TWO_PI))
    r0 = iq.mix_iq(r4, m, IDEAL)                                        # beta ~ 0: I ~ +gV, Q ~ 0
    rg = iq.mix_iq(r4, m, iq.IQConfig(gain_error=0.1))
    assert np.array_equal(rg.i_difference_v, r0.i_difference_v)
    assert np.all(np.abs(rg.q_difference_v - 1.1 * r0.q_difference_v) <= rg.q_difference_error_bound_v
                  + 1.1 * r0.q_difference_error_bound_v)
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v)[0]
    g = r0.voltage_conversion
    beta = -np.angle(r0.ideal_complex_difference_v)                     # z0 = gV e^{-j beta}
    qs = []
    assert np.all(np.abs(beta) <= 1e-6)
    for p in (0.2, -0.2):
        rp = iq.mix_iq(r4, m, iq.IQConfig(phase_error_rad=p))
        o = -g * V * np.sin(beta + p)
        assert np.all(np.abs(rp.q_difference_v - o) <= rp.q_difference_error_bound_v + 16 * EPS * g * V * (1 + np.abs(beta)))
        assert np.array_equal(rp.i_difference_v, r0.i_difference_v)
        qs.append(rp.q_difference_v)
    assert np.all(qs[0] < -0.19 * g * V) and np.all(qs[1] > 0.19 * g * V)   # Q = -gV sin(phi_e): the sign matters


# ============================================================================ T13 DC offsets (P15)
def test_t13_dc_offsets():
    cfg = iq.IQConfig(dc_offset_i_v=0.031, dc_offset_q_v=-0.017)
    t = np.linspace(0.02, 0.03, 1601)
    r4, r = _mixiq(CW_S, [TS(1.0, -0.2)], t, cfg, ant=ANT_S, c=C_S)
    fin = np.isfinite(r.i_total_v) & np.isfinite(r.q_total_v)
    assert fin.mean() >= 0.9
    # PRC-4: the rounding allowance was 8 eps (|i_total| + |q_total| + 0.05); the subtraction cancels components of
    # ~5 V, so the allowance must scale with the components themselves
    sc = 8 * EPS * (np.abs(r.i_total_v) + np.abs(r.q_total_v) + 0.05 + np.abs(r.i_difference_v) + np.abs(r.i_sum_v)
                    + np.abs(r.q_difference_v) + np.abs(r.q_sum_v))
    assert np.all(np.abs(r.i_total_v - r.i_difference_v - r.i_sum_v - 0.031)[fin] <= sc[fin])
    assert np.all(np.abs(r.q_total_v - r.q_difference_v - r.q_sum_v + 0.017)[fin] <= sc[fin])
    z0 = r.ideal_complex_difference_v
    assert np.all(np.abs(r.complex_difference_v - z0 - complex(0.031, -0.017)) <= r.complex_difference_error_bound_v
                  + r.i_branch.difference_error_bound_v + 8 * EPS * (np.abs(z0) + 0.05))
    assert r.image_free and r.image_to_signal_ratio == 0.0
    r2 = iq.mix_iq(r4, MULT, iq.IQConfig(gain_error=0.04, phase_error_rad=0.07, dc_offset_i_v=0.031,
                                        dc_offset_q_v=-0.017))
    r3 = iq.mix_iq(r4, MULT, iq.IQConfig(gain_error=0.04, phase_error_rad=0.07))
    assert r2.image_to_signal_ratio == r3.image_to_signal_ratio
    assert np.array_equal(r2.desired_component_v, r3.desired_component_v)
    assert np.array_equal(r2.image_component_v, r3.image_component_v)
    assert abs(r2.dc_offset_i_power_w / (0.031 ** 2 / r2.if_impedance_ohm) - 1) <= 4 * EPS
    assert abs(r2.dc_offset_q_power_w / (0.017 ** 2 / r2.if_impedance_ohm) - 1) <= 4 * EPS


# ============================================================================ T14 powers (P16)
def test_t14_branch_powers():
    Tr = SAW_S.T_rep
    t0, W = 2 * Tr + 3e-3, 5e-3                                         # 4 beat periods of 800 Hz
    t = np.linspace(t0, t0 + W, 4001)
    r4, r = _mixiq(SAW_S, [TS(1.0)], t, IMB, ant=ANT_SA, c=C_S)
    pi_, pq = r.target_i_tone_power_w, r.target_q_tone_power_w
    assert np.all(np.abs(pq - (1 + IMB.gain_error) ** 2 * pi_) <= 8 * EPS * pq)
    a, b = _ab(IMB.gain_error, IMB.phase_error_rad)
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v)
    gv2 = (r.voltage_conversion * V) ** 2 / r.if_impedance_ohm
    assert np.all(np.abs((pi_ + pq) - (abs(a) ** 2 + abs(b) ** 2) * gv2) <= 1e-13 * gv2)        # (3.10)
    avg = np.trapezoid(r.q_difference_v ** 2, t) / W / r.if_impedance_ohm
    assert abs(avg / pq[0][0] - 1) <= 1e-9
    avg_i = np.trapezoid(r.i_difference_v ** 2, t) / W / r.if_impedance_ohm
    assert abs(avg_i / pi_[0][0] - 1) <= 1e-9


# ============================================================================ T15 sum terms in both branches (P17, P27)
@pytest.mark.parametrize("mixer,rho", [(MULT, 1.0), (mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0,
                                                                        sum_to_difference_ratio=0.5), 0.5)])
def test_t15_sum_terms_kept(mixer, rho):
    t = np.linspace(0.02, 0.03, 801)
    r4, r = _mixiq(CW_S, [TS(1.0, -0.2)], t, IMB, mixer=mixer, ant=ANT_S, c=C_S)
    assert r.total_output_evaluated is True
    for s in (r.i_sum_v, r.q_sum_v):
        fin = np.isfinite(s)
        assert fin.mean() >= 0.9 and np.max(np.abs(s[fin])) > 0.1 * np.nanmax(r.i_sum_amplitude_v)
    av = np.abs(np.asarray(r4.output_voltage_phasor_v))
    g = r.voltage_conversion
    assert np.allclose(r.i_sum_amplitude_v, rho * g * av, rtol=8 * EPS, atol=0)
    assert np.allclose(r.q_sum_amplitude_v, (1 + IMB.gain_error) * rho * g * av, rtol=16 * EPS, atol=0)
    both = r.i_sum_phase_defined & r.q_sum_phase_defined
    assert np.any(both)
    d = r.q_target_sum_phase_rad[0] - r.i_target_sum_phase_rad[0]
    err = np.abs(np.remainder(d - (math.pi / 2 + IMB.phase_error_rad) + math.pi, TWO_PI) - math.pi)
    tol = r.i_sum_phase_error_estimate_rad + r.q_sum_phase_error_estimate_rad + 16 * EPS * TWO_PI
    assert np.all(err[both] <= tol[both])
    assert np.array_equal(r.target_sum_frequency_hz, r.i_branch.target_sum_frequency_hz, equal_nan=True)


# ============================================================================ T16 guard and sum-phase domain (P18, P19)
def test_t16_guard_and_sum_phase_domain():
    t = 0.001 + 1e-6 * np.arange(100)
    r4, r = _mixiq(SAW, [TS(10.0)], t)
    assert r.total_output_evaluated is False
    for f in ("i_total_v", "q_total_v", "i_sum_v", "q_sum_v"):
        assert np.all(np.isnan(getattr(r, f))), f
    for f in ("i_difference_v", "q_difference_v", "complex_difference_v", "desired_component_v",
              "image_component_v", "i_sum_amplitude_v", "q_sum_amplitude_v"):
        assert np.all(np.isfinite(getattr(r, f))), f
    assert np.all(np.isfinite(r.target_sum_frequency_hz)) and np.all(np.isfinite(r.target_desired_frequency_hz))
    t = np.array([0.0031, 0.5003, 1.0e4 + 0.0031])
    r4, r = _mixiq(CW, [TS(10.0, 0.0, np.exp(0.4j))], t)
    for d, ph in ((r.i_sum_phase_defined, r.i_target_sum_phase_rad), (r.q_sum_phase_defined, r.q_target_sum_phase_rad)):
        assert d[0] and not d[-1] and np.isnan(ph[0][-1])
    assert np.all(r.q_sum_phase_error_estimate_rad >= r.i_sum_phase_error_estimate_rad)
    assert np.all(np.isfinite(r.q_sum_amplitude_v))


# ============================================================================ T17 deep coherent cancellation (P20)
def test_t17_deep_cancellation():
    r4, r = _mixiq(CW, [TS(10.0, 0.0, 1.0), TS(10.0, 0.0, -1.0)], [0.0031, 0.7])
    e0 = r.i_branch.difference_error_bound_v
    assert np.all(np.abs(r.ideal_complex_difference_v) <= e0)
    assert np.all(np.abs(r.desired_component_v) <= r.desired_component_error_bound_v + abs(r.coefficient_a) * e0)
    assert np.all(np.abs(r.image_component_v) <= r.image_component_error_bound_v + abs(r.coefficient_b) * e0)
    assert np.all(np.abs(r.complex_difference_v - r.coefficient_c_v) <= r.complex_difference_error_bound_v)


# ============================================================================ T18 zero targets (P21)
def test_t18_zero_targets():
    t = np.array([0.0031, 0.0123])
    r4, r = _mixiq(SAW, [], t)
    assert r.target_desired_component_v.shape == (0, 2) and r.target_image_frequency_hz.shape == (0, 2)
    assert np.all(r.i_difference_v == 0) and np.all(r.q_difference_v == 0)
    assert np.all(r.complex_difference_v == r.coefficient_c_v)


# ============================================================================ T19 masks (P22)
@pytest.mark.parametrize("w", [SAW, SFCW])
def test_t19_masks_propagate(w):
    spec = TS(10.0)
    tu = R41._uncertain_instants(w, spec, 50)
    ant = rx.ReceiveAntennaConfig(10.0, 2.4e9, "constant_gain", mismatch=0.6)
    r4, r = _mixiq(w, [spec], tu, ant=ant)
    u = r4.uncertain
    assert np.any(u) and not u[-1]
    assert np.array_equal(r.uncertain, u) and np.array_equal(r.domain_defined_all, r4.domain_defined_all)
    assert np.array_equal(r.out_of_domain_any, r4.out_of_domain_any) and r.domain_evaluated == r4.domain_evaluated
    assert np.array_equal(r.in_transition, r.i_branch.in_transition)
    for f in ("i_difference_v", "q_difference_v", "complex_difference_v", "desired_component_v", "image_component_v",
              "i_sum_amplitude_v", "q_sum_amplitude_v", "i_total_v", "q_total_v"):
        assert np.all(np.isnan(getattr(r, f)[u])), f
    for f in ("target_desired_component_v", "target_image_component_v", "target_desired_frequency_hz",
              "target_image_frequency_hz", "target_i_tone_power_w", "target_q_tone_power_w"):
        assert np.all(np.isnan(getattr(r, f)[0][u])), f
    assert not np.any(r.target_image_separable[0][u]) and not np.any(r.q_sum_phase_defined[u])
    assert np.all(np.isfinite(r.complex_difference_v[~u]))
    assert not any("snr" in f.name or "noise" in f.name for f in dataclasses.fields(r))


# ============================================================================ T20 kinds, labels, immutability (P24)
def test_t20_kinds_labels_frozen():
    r4, r = _mixiq(SAW, [TS(8.0, 0.5), TS(10.0)], [0.0031, 0.0123])
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.complex_difference_v = None
    for f in dataclasses.fields(r):
        x = getattr(r, f.name)
        if isinstance(x, np.ndarray):
            assert not x.flags.writeable, f.name
    k = r.kinds
    phys = {"i_difference_v", "q_difference_v", "i_sum_v", "q_sum_v", "i_total_v", "q_total_v"}
    rep = {"complex_difference_v", "ideal_complex_difference_v", "desired_component_v", "image_component_v",
           "dc_component_v", "target_desired_component_v", "target_image_component_v"}
    assert all(k[f] == "physical_real" for f in phys) and all(k[f] == "representation" for f in rep)
    for f in phys:
        assert np.isrealobj(getattr(r, f)), f
    for f in rep:
        assert np.iscomplexobj(getattr(r, f)), f
    assert k["i_difference_error_bound_v"] == "bound" and k["q_difference_error_bound_v"] == "bound"
    assert k["complex_difference_error_bound_v"] == "bound"
    for f in ("i_total_error_bound_v", "q_total_error_bound_v", "i_sum_error_bound_v", "q_sum_error_bound_v",
              "i_sum_phase_error_estimate_rad", "q_sum_phase_error_estimate_rad"):
        assert k[f] == "estimate", f
    assert set(k) <= set(r.units)
    assert r.label == "SYNTHETIC"
    s = r.scope.lower()
    assert "not filtered" in s and "no noise" in s and "no correction" in s
    assert isinstance(r.i_branch, mx.MixerResult) and isinstance(r.q_branch_reference, mx.MixerResult)
    assert r.stage4 is r4


# ============================================================================ T21 frozen modules (P25)
def test_t21_accepted_modules_unchanged():
    files = subprocess.run(["git", "ls-tree", "--name-only", "stage-4-complete", "fmcwsim/"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split()
    assert "fmcwsim/__init__.py" in files and "fmcwsim/iq.py" not in files
    assert subprocess.run(["git", "diff", "--quiet", "stage-4-complete", "--", *files], cwd=ROOT).returncode == 0
    assert subprocess.run(["git", "diff", "--quiet", "182e3ab", "--", "fmcwsim/mixer.py"], cwd=ROOT).returncode == 0


# ============================================================================ T22 beat-sign status (P26)
def test_t22_beat_sign_status():
    r4 = T51._r4(SAW, [TS(10.0)], [0.0031])
    r0 = iq.mix_iq(r4, MULT, IDEAL)
    r1 = iq.mix_iq(r4, MULT, IMB)
    assert r0.image_free is True and r0.beat_sign_status.startswith("unambiguous")
    assert r1.image_free is False and r1.beat_sign_status.startswith("desired exceeds image")
    rc = iq.mix_iq(r4, MULT, iq.IQConfig(dc_offset_i_v=0.1))
    assert rc.image_free is True
    assert r1.i_branch.beat_sign_observable is False
    # R5.2-11 (post-review addition): a DC offset is a false line at 0 Hz, stated in the status
    assert rc.beat_sign_status.startswith("unambiguous") and "DC offset line at 0 Hz" in rc.beat_sign_status
    assert "DC offset" not in r0.beat_sign_status
    assert "DC offset line at 0 Hz" in r1.beat_sign_status         # IMB has gamma, kappa != 0
    assert "DC offset line at 0 Hz" in iq.mix_iq(r4, MULT, iq.IQConfig(dc_offset_q_v=-0.1)).beat_sign_status  # kappa only


# ============================================================================ T23 LO phase wrapping (P28)
def test_t23_lo_phase_wrap():
    t = [0.0031, 0.0123]
    r4 = T51._r4(SAW, [TS(10.0, 0.0, np.exp(0.3j))], t)
    m1 = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=TWO_PI - 0.1)
    m2 = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=-0.1)
    cfg = iq.IQConfig(gain_error=0.02, phase_error_rad=1.4)
    r1, r2 = iq.mix_iq(r4, m1, cfg), iq.mix_iq(r4, m2, cfg)
    assert abs(r1.q_lo_phase_rad) <= math.pi and r1.q_lo_phase_rad == math.remainder(TWO_PI - 0.1 + math.pi / 2 + 1.4,
                                                                                       TWO_PI)
    av = np.abs(np.asarray(r4.output_voltage_phasor_v))
    extra = r1.voltage_conversion * av * 64 * EPS * TWO_PI
    assert np.all(np.abs(r1.complex_difference_v - r2.complex_difference_v)
                  <= r1.complex_difference_error_bound_v + r2.complex_difference_error_bound_v + extra)


# ============================================================================ post-review additions (R5.2-02, R5.2-05)
#   Added after the independent review (docs/reviews/5.2_review.md); no pre-registered assertion is changed here.
#   The ceilings are written from record section 4 (and 10.6 for (4.3)), not read from the module's output.
_SAFE = 1.0 + 2.0 ** -40


@pytest.mark.parametrize("w,scaled", [(SAW, False), (TRI, False), (SAW_S, True)])
@pytest.mark.parametrize("cfg", [IDEAL, IMB])
def test_r52_02_bound_tightness_and_kinds(w, scaled, cfg):
    R, c_, ant = (1.0, C_S, ANT_SA) if scaled else (10.0, C0, ANT_FA)
    kw = {"c": C_S} if scaled else {}
    t = np.array([0.0031, 0.0123, 0.0207])
    r4, r = _mixiq(w, [TS(R, 0.0, np.exp(0.4j)), TS(R + 0.7, 0.0, -0.5)], t, cfg, ant=ant, **kw)
    k = 1.0 + cfg.gain_error
    g = r.voltage_conversion
    av = np.abs(np.asarray(r4.chain_result.output_voltage_phasor_v))
    dth = 4 * EPS * (abs(r.mixer.lo_phase_rad) + abs(cfg.phase_error_rad) + TWO_PI)
    ri, rq = r.i_branch, r.q_branch_reference
    # the I branch is the 5.1 branch: its bounds are passed through unchanged
    assert np.array_equal(r.i_difference_error_bound_v, ri.difference_error_bound_v, equal_nan=True)
    assert np.array_equal(r.i_sum_error_bound_v, ri.sum_error_bound_v, equal_nan=True)
    assert np.array_equal(r.i_sum_phase_error_estimate_rad, ri.sum_phase_error_estimate_rad, equal_nan=True)
    # Q difference (4.1): floor k e_Qref, ceiling k e_Qref + k g |v| dth + 2 eps |Q| (times the safety factor)
    e_qr = np.asarray(rq.difference_error_bound_v)
    q = np.abs(r.q_difference_v)
    assert np.all(r.q_difference_error_bound_v >= k * e_qr)
    assert np.all(r.q_difference_error_bound_v <= _SAFE * (k * (e_qr + g * av * dth) + 2 * EPS * q) * (1 + 4 * EPS))
    # complex difference (4.2): floor max(e_I, e_Q), ceiling e_I + e_Q + 2 eps (|I| + |gamma| + |Q| + |kappa|)
    e_i, e_q = r.i_difference_error_bound_v, r.q_difference_error_bound_v
    ii = np.abs(r.i_difference_v)
    gk = abs(cfg.dc_offset_i_v) + abs(cfg.dc_offset_q_v)
    assert np.all(r.complex_difference_error_bound_v >= np.maximum(e_i, e_q))
    assert np.all(r.complex_difference_error_bound_v <= (e_i + e_q + 2 * EPS * (ii + q + gk)) * (1 + 4 * EPS))
    # desired / image (4.3 with the R5.2-08 factor)
    z0 = np.abs(ri.difference_envelope_v)
    a, b = _ab(cfg.gain_error, cfg.phase_error_rad)
    for f, m in (("desired_component_error_bound_v", abs(a)), ("image_component_error_bound_v", abs(b))):
        x = getattr(r, f)
        base = m * (e_i + 4 * EPS * z0)
        # floor raised after re-review RR5.2 (NOTE): the R5.2-08 factor (>= 1 + 2^-40) must be present
        assert np.all(x >= base * (1 + 2.0 ** -41)) and np.all(x <= _SAFE * (1 + 4 * EPS) * base * (1 + 8 * EPS)), f
    # Q sum (estimate): k e_Qref,sum <= e_Q,sum where a sum value exists (the 5.1 sampling guard refuses the sum value
    # on sparse grids such as this one; then both are NaN and T15/T16 carry the sum checks)
    d = np.isfinite(r.q_sum_error_bound_v)
    assert np.all(r.q_sum_error_bound_v[d] >= k * np.asarray(rq.sum_error_bound_v)[d])
    # absolute ceilings, pre-stated relative to g|v| (no regression may make a bound vacuous)
    gv = g * av
    assert np.all(r.complex_difference_error_bound_v <= 1e-5 * gv + 1e-12)
    assert np.all(r.desired_component_error_bound_v <= 1e-5 * gv + 1e-12)
    # kinds of every bound field
    for f in ("i_difference_error_bound_v", "q_difference_error_bound_v", "complex_difference_error_bound_v",
              "desired_component_error_bound_v", "image_component_error_bound_v"):
        assert r.kinds[f] == "bound", f


@pytest.mark.parametrize("mixer,rho", [(MULT, 1.0), (mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0,
                                                                        sum_to_difference_ratio=0.5), 0.5)])
def test_rr52_01_q_sum_and_total_bounds(mixer, rho):
    """Re-review RR5.2-01: the Q-sum check of test_r52_02 was empty (sum refused on that grid). Here the T15 grid,
    where the sum is evaluated, carries floors and ceilings of the Q sum/total estimates written from record section 4."""
    t = np.linspace(0.02, 0.03, 801)
    r4, r = _mixiq(CW_S, [TS(1.0, -0.2)], t, IMB, mixer=mixer, ant=ANT_S, c=C_S)
    rq = r.q_branch_reference
    k = 1.0 + IMB.gain_error
    g = r.voltage_conversion
    av = np.abs(np.asarray(r4.chain_result.output_voltage_phasor_v))
    dth = 4 * EPS * (abs(r.mixer.lo_phase_rad) + abs(IMB.phase_error_rad) + TWO_PI)
    for fv, fe, fr, m in (("q_sum_v", "q_sum_error_bound_v", "sum_error_bound_v", rho),
                          ("q_total_v", "q_total_error_bound_v", "total_error_bound_v", 1.0 + rho)):
        e = np.asarray(getattr(r, fe))
        fin = np.isfinite(e)
        assert fin.mean() >= 0.9, fe                                   # the check is not empty
        er = np.asarray(getattr(rq, fr))[fin]
        x = np.abs(np.asarray(getattr(r, fv))[fin])
        assert np.all(e[fin] >= k * er), fe
        assert np.all(e[fin] <= _SAFE * (k * (er + m * g * av[fin] * dth) + 2 * EPS * x) * (1 + 4 * EPS)), fe
        assert np.all(e[fin] <= 1e-5 * (1 + rho) * k * g * av[fin] + 1e-12), fe
    est, est_r = np.asarray(r.q_sum_phase_error_estimate_rad), np.asarray(rq.sum_phase_error_estimate_rad)
    fin = np.isfinite(est)
    assert fin.mean() >= 0.9
    assert np.all(est[fin] >= est_r[fin]) and np.all(est[fin] <= est_r[fin] + dth * (1 + 4 * EPS) + 4 * EPS * est_r[fin])


@pytest.mark.parametrize("v", [-1.5, 1.5, -1e-3])
def test_r52_05_separable_small_nonzero_beat(v):
    t = np.array([0.0031, 0.0123, 1.25])
    r4, r = _mixiq(CW, [TS(100.0, v)], t, IMB)
    df = np.asarray(r.frequency_difference_hz)[0]
    assert np.all(df != 0) and np.all(np.abs(df) < 30.0)                # 24 Hz and ~0.016 Hz CW Doppler beats
    assert np.all(r.target_image_separable[0])                          # necessary condition only (UNITS text)
    assert "NECESSARY, not sufficient" in r.units["target_image_separable"]
