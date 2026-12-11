"""Increment 5.4: coherent TX-RX coupling, LO self-mixing and post-mixer feedthrough
(record docs/reviews/5.4_leakage_validation.md).

PRE-REGISTERED (committed before fmcwsim/mixer_leakage.py exists). T1-T21 and T1B map to predictions P1-P20 and
oracles L1-L7 of the record (sections 7-8). None of the oracles shares code with fmcwsim.mixer_leakage:
  L1 exact rational leakage phase 2 pi [cyc(t - tau_lo) - cyc(t - tau_L)] + theta_LO - alpha (M3._cyc);
  L2 direct product k_m v_RF,tot(t) v_LO(t) with exact rational phases, targets from an independent Stage 4 call;
  L3 closed-form CW; L4 closed-form chirp (2.10); L5 the accepted 5.3 result; L6 the 5.2 widely linear form;
  L7 direct per-branch I/Q product including post-mixer feedthrough.
Every leakage amplitude, phase, delay and feedthrough ratio is an ASSUMED educational value; the laboratory values are
UNKNOWN. Every number is SYNTHETIC.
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
import test_stage5_delay as T53
import test_stage5_mixer as T51
from fmcwsim import iq
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import stage4 as s4
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
TS = T53.TS
TH_TX, THETA = T51.TH_TX, T51.THETA
ROOT = Path(__file__).resolve().parents[1]
C_S = T51.C_S
SAW_S, TRI_S, CW_S, SFCW_S = T51.SAW_S, T51.TRI_S, T51.CW_S, T51.SFCW_S
SAW, CW = M3.SAW, M3.CW
ANT_F, ANT_S = T51.ANT_F, T51.ANT_S
MULT, CONV = T51.MULT, T51.CONV                            # g = 0.5 multiplier (A_LO = 0.5 V); conversion-gain model
G = MULT.k_m_per_v * MULT.lo_amplitude_v / 2
IMB, IDEAL = T53.IMB, T53.IDEAL
DC = md.DelayConfig
LP, FP, LC = ml.LeakagePath, ml.FeedthroughPath, ml.LeakageConfig
BASELINE = "57026e7"                                       # 5.3 closure (record section 0)
R_IF = MULT.if_impedance_ohm


# ============================================================================ helpers (independent of the module)
def _cfg(w, specs, ant=ANT_S, c=C_S, pm=None):
    return T53._cfg(w, specs, ant, c, pm)


def _model(w, pm=None):
    return T51._model(w, pm)


CONVR = dataclasses.replace(CONV, sum_to_difference_ratio=0.37)   # amendment A1 (R5.4D-01): rho != 1


def _tauL(path, lo_s):
    """(2.1): C1 delay is the configured total delay; C2 delay is fl(tau_lo + d) (amendment A7, R5.4D-07)."""
    return path.delay_s if path.mechanism == "tx_rx_coupling" else float(lo_s + path.delay_s)


def _alpha(path, mixer, iqc=None):
    """Absolute leakage phase at P_RF (relative to phi_TX). C1: alpha. C2 (amendment A3, R5.4D-03): the copy of the
    named LO port wave shifted by chi, alpha = theta_port + chi; theta_q = theta_LO + pi/2 + phi_e."""
    if path.mechanism == "tx_rx_coupling":
        return path.phase_rad
    th = mixer.lo_phase_rad
    if path.lo_port == "q":
        th = th + math.pi / 2 + (0.0 if iqc is None else iqc.phase_error_rad)
    return th + path.phase_rad


def _phiL_exact(w, t, tauL, lo_s, alpha, theta_lo, model):
    """L1: Phi_L = LO phase - leakage RF phase (mod 2 pi) from exact cycle counts (phi0 and theta_TX cancel)."""
    tF = F(float(t))
    d = M3._cyc(w, tF - F(lo_s), model) - M3._cyc(w, tF - F(tauL), model)
    d -= math.floor(d)
    return TWO_PI * float(d) + theta_lo - alpha


def _rf_cycles(w, x, model):
    c = M3._cyc(w, x, model)
    return TWO_PI * float(c - math.floor(c))


def _err(a, b):
    return abs(math.remainder(a - b, TWO_PI))


def _flat_any(x, n):
    x = np.asarray(x)
    return x.reshape(-1, n).any(axis=0) if x.ndim > 1 else x.astype(bool)


def _direct(w, specs, t, delays, cfg, mixer, c, model, paths, feeds=(), iqc=None):
    """L2 / L7: direct products with exact rational phases. Returns (i, q, scale); q is None for a real mixer.
    Targets: amplitudes from an independent Stage 4 call at t - tau_rx (as 5.3 O2). Leakage: V cos(phi(t - tau_L)
    + alpha) at the mixer RF input. Feedthrough after the multiplication, not scaled by (1 + eps)."""
    n = len(t)
    V = np.asarray(s4.simulate(cfg, np.asarray(t, dtype=float) - delays[0]).chain_result.target_output_voltage_peak_v)
    V = V.reshape(len(specs), n)
    eps_g = 0.0 if iqc is None else iqc.gain_error
    phe = 0.0 if iqc is None else iqc.phase_error_rad
    oi, oq = np.zeros(n), np.zeros(n)
    for j, tj in enumerate(t):
        tF = F(float(tj))
        u = tF - F(delays[0])
        comps = []                                         # (amplitude, RF phase) at the mixer RF input
        for i, sp in enumerate(specs):
            tau = T53._tau(w, sp, c, u)
            comps.append((V[i][j], _rf_cycles(w, u - tau, model) + TH_TX + cmath.phase(sp.reflection) - THETA))
        for p in paths:
            comps.append((p.amplitude_v, _rf_cycles(w, tF - F(_tauL(p, delays[1])), model) + TH_TX
                          + _alpha(p, mixer, iqc)))
        vrf = sum(a * math.cos(ph) for a, ph in comps)
        ph_lo = _rf_cycles(w, tF - F(delays[1]), model) + TH_TX + mixer.lo_phase_rad
        A = mixer.lo_amplitude_v
        fi = fq = 0.0
        for f in feeds:
            if f.source == "lo":
                fi += f.voltage_ratio * A * math.cos(ph_lo + f.phase_rad)
                fq += f.voltage_ratio * A * math.cos(ph_lo + math.pi / 2 + phe + f.phase_rad)
            else:
                s = sum(a * math.cos(ph + f.phase_rad) for a, ph in comps)
                fi += f.voltage_ratio * s
                fq += f.voltage_ratio * s
        oi[j] = mixer.k_m_per_v * vrf * A * math.cos(ph_lo) + fi
        oq[j] = (1 + eps_g) * mixer.k_m_per_v * vrf * (-A * math.sin(ph_lo + phe)) + fq
        if iqc is not None:
            oi[j] += iqc.dc_offset_i_v
            oq[j] += iqc.dc_offset_q_v
    g = mixer.k_m_per_v * mixer.lo_amplitude_v / 2
    sv = np.sum(V, axis=0) + sum(p.amplitude_v for p in paths)
    scale = g * sv + sum(f.voltage_ratio * (mixer.lo_amplitude_v + sv) for f in feeds)
    return oi, (oq if iqc is not None else None), scale


def _ab(iqc):
    """5.2 coefficients written here (Richards (3.34)-(3.36))."""
    k, pe = 1 + iqc.gain_error, iqc.phase_error_rad
    return (1 + k * cmath.exp(-1j * pe)) / 2, (1 - k * cmath.exp(1j * pe)) / 2


# ============================================================================ T1 zero leakage = 5.3 (P1, L5)
FIELDS_REAL = ("difference_v", "difference_envelope_v", "sum_amplitude_v", "sum_v", "total_v",
               "difference_instantaneous_power_w", "carrier_averaged_power_w", "uncertain", "domain_defined_all",
               "out_of_domain_any")
FIELDS_IQ = ("i_difference_v", "q_difference_v", "complex_difference_v", "desired_component_v", "image_component_v",
             "dc_component_v", "i_sum_v", "q_sum_v", "i_total_v", "q_total_v", "uncertain")


@pytest.mark.parametrize("w,pm,specs,delays", [
    (SAW_S, "vco", [TS(1.0, 0.2), TS(1.3, 0.0, -0.6)], (0.37e-3, 0.12e-3)),
    (CW_S, None, [TS(1.0)], (0.0, 0.0)),
    (SFCW_S, "coherent", [TS(0.2)], (0.3e-3, 0.1e-3)),
])
def test_t1_empty_leakage_reproduces_53(w, pm, specs, delays):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 301)
    cfg = _cfg(w, specs, pm=pm)
    r53 = md.mix_real_delayed(cfg, t, MULT, DC(*delays))
    r = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), LC())
    for f in FIELDS_REAL:
        assert np.array_equal(getattr(r, f), getattr(r53, f), equal_nan=True), f
    assert np.array_equal(r.targets.difference_v, r53.difference_v, equal_nan=True)
    assert r.leakage_difference_v.shape == (0, len(t))
    for iqc in (IDEAL, IMB):
        q53 = md.mix_iq_delayed(cfg, t, MULT, iqc, DC(*delays))
        q = ml.mix_iq_leakage(cfg, t, MULT, iqc, DC(*delays), LC())
        for f in FIELDS_IQ:
            assert np.array_equal(getattr(q, f), getattr(q53, f), equal_nan=True), f


# T1B (carry-forward of the 5.3 lag bound) is in tests/test_stage5_leakage_t1b.py so that it runs before
# fmcwsim/mixer_leakage.py exists (amendment A8, R5.4D-08).


# ============================================================================ T2 leakage alone (P2, L1, L3, L4)
@pytest.mark.parametrize("w,pm,path,delays", [
    (CW_S, None, LP("tx_rx_coupling", 0.02, 0.4, 0.7e-3), (0.0, 0.2e-3)),
    (SAW_S, "vco", LP("tx_rx_coupling", 0.03, -1.1, 0.5e-3), (0.2e-3, 0.1e-3)),
    (TRI_S, "vco", LP("lo_self_mixing", 0.01, 2.0, 0.3e-3), (0.0, 0.4e-3)),
    (SFCW_S, "coherent", LP("tx_rx_coupling", 0.02, 0.0, 0.3e-3), (0.1e-3, 0.1e-3)),
    (SFCW_S, "reset", LP("lo_self_mixing", 0.02, -0.5, 0.2e-3), (0.0, 0.1e-3)),
])
def test_t2_leakage_alone_without_targets(w, pm, path, delays):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 401)
    cfg = _cfg(w, [], pm=pm)
    r = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), LC((path,)))
    model = _model(w, pm)
    tauL = _tauL(path, delays[1])
    assert r.leakage_delay_s[0] == tauL
    ok = ~r.leakage_uncertain[0]
    assert ok.mean() >= 0.9
    for j in np.flatnonzero(ok):
        ex = _phiL_exact(w, t[j], tauL, delays[1], _alpha(path, MULT), MULT.lo_phase_rad, model)
        assert _err(r.leakage_phase_rad[0][j], ex) <= 1e-9
        assert abs(r.leakage_difference_v[0][j] - G * path.amplitude_v * math.cos(ex)) <= 1e-9 * G * path.amplitude_v
        assert abs(r.leakage_difference_v[0][j] - G * path.amplitude_v * math.cos(ex)) \
            <= r.leakage_difference_error_bound_v[0][j] + 8 * EPS * G * path.amplitude_v * abs(ex)   # A10 (R5.4D-10)
    # the scene has no target but the mixer output is not silent (A10)
    assert np.nanmax(np.abs(r.leakage_difference_v[0])) >= 0.5 * G * path.amplitude_v
    assert np.nanmax(np.abs(r.difference_v)) >= 0.5 * G * path.amplitude_v
    assert np.array_equal(r.difference_v[ok], r.leakage_difference_v[0][ok])
    # direct product of the complete unfiltered output (L2)
    o, _, scale = _direct(w, [], t, delays, cfg, MULT, C_S, model, [path])
    fin = np.isfinite(r.total_v)
    assert fin.mean() >= 0.9
    assert np.all(np.abs(r.total_v[fin] - o[fin]) <= 1e-9 * scale[fin])


# ============================================================================ T3 linearity in amplitude (P3)
def test_t3_amplitude_linearity_and_quadratic_power():
    t = np.linspace(0.025, 0.036, 201)
    cfg = _cfg(SAW_S, [])
    r1 = ml.mix_real_leakage(cfg, t, MULT, DC(0.0, 0.1e-3), LC((LP("tx_rx_coupling", 0.01, 0.3, 0.4e-3),)))
    r2 = ml.mix_real_leakage(cfg, t, MULT, DC(0.0, 0.1e-3), LC((LP("tx_rx_coupling", 0.02, 0.3, 0.4e-3),)))
    ok = np.isfinite(r1.leakage_difference_v[0])
    a, b = r1.leakage_difference_v[0][ok], r2.leakage_difference_v[0][ok]
    assert np.all(np.abs(b - 2 * a) <= 4 * EPS * np.abs(b) + 1e-300)
    p1, p2 = r1.difference_instantaneous_power_w[ok], r2.difference_instantaneous_power_w[ok]
    assert np.all(np.abs(p2 - 4 * p1) <= 8 * EPS * p2 + 1e-300)
    q1, q2 = r1.leakage_difference_tone_power_w[0], r2.leakage_difference_tone_power_w[0]
    # R5.4C-02: the tone power is NaN exactly at the leakage-uncertain instants and finite elsewhere
    assert np.array_equal(np.isnan(q1), r1.leakage_uncertain[0])
    assert np.array_equal(np.isnan(q2), r2.leakage_uncertain[0])
    assert np.allclose(q2[ok], 4 * q1[ok], rtol=4 * EPS, atol=0)


# ============================================================================ T4 CW: phase-dependent DC (P4, L3, D2)
@pytest.mark.parametrize("w,ant,c,tauL,lo", [(CW_S, ANT_S, C_S, 0.7e-3, 0.2e-3), (CW, ANT_F, None, 3.1e-9, 1.2e-9)])
@pytest.mark.parametrize("alpha", [0.0, 0.9, -2.5, math.pi / 2, 3.0])
def test_t4_cw_dc_value_depends_on_phase(w, ant, c, tauL, lo, alpha):
    t = np.array([0.0123, 0.4567, 3.21, 17.0])
    cfg = T53._cfg(w, [], ant, c, None)
    path = LP("tx_rx_coupling", 0.05, alpha, tauL)
    r = ml.mix_real_leakage(cfg, t, MULT, DC(0.0, lo), LC((path,)))
    f0 = M3._freq(w, F(0))
    d = f0 * (F(tauL) - F(lo))
    ex = TWO_PI * float(d - math.floor(d)) + MULT.lo_phase_rad - alpha
    v = G * 0.05 * math.cos(ex)
    assert np.all(r.leakage_difference_is_dc[0])
    assert np.all(r.leakage_frequency_difference_hz[0] == 0.0)
    assert np.all(np.abs(r.leakage_difference_v[0] - v) <= 1e-12 * G * 0.05 + r.leakage_difference_error_bound_v[0])
    # DC power: physical DC (g V cos Phi)^2 / R_IF, not the sinusoidal (g V)^2 / (2 R_IF)  (P10, L-M7)
    assert np.allclose(r.leakage_difference_dc_power_w[0], v * v / R_IF, rtol=1e-9, atol=1e-12 * (G * 0.05) ** 2 / R_IF)
    # tone-equivalent power is reported at DC too (5.1 convention; A15, R5.4D-15)
    assert np.allclose(r.leakage_difference_tone_power_w[0], (G * 0.05) ** 2 / (2 * R_IF), rtol=4 * EPS, atol=0)
    # I/Q keeps the magnitude g V for every phase, also where the I branch DC vanishes
    q = ml.mix_iq_leakage(cfg, t, MULT, IDEAL, DC(0.0, lo), LC((path,)))
    zl = q.leakage_ideal_complex_difference_v[0]
    assert np.allclose(np.abs(zl), G * 0.05, rtol=1e-12, atol=0)
    assert np.allclose(q.leakage_i_difference_v[0], v, rtol=0, atol=1e-11 * G * 0.05)
    assert np.allclose(q.leakage_q_difference_v[0], -G * 0.05 * math.sin(ex), rtol=0, atol=1e-11 * G * 0.05)


def test_t4b_zero_real_branch_with_quadrature_information():
    """tau_L = tau_lo, alpha = -pi/2: Phi_L = theta_LO + pi/2, so the I branch DC is ~0 while Q carries g V."""
    t = np.array([0.011, 0.023, 0.5 + 1.3e-3])                  # A2 (R5.4D-02): 0.5 is a ramp end of SAW_S
    path = LP("lo_self_mixing", 0.08, -math.pi / 2, 0.0)         # chi = -pi/2 relative to the I-port LO wave
    q = ml.mix_iq_leakage(_cfg(SAW_S, []), t, MULT, IDEAL, DC(0.0, 0.3e-3), LC((path,)))
    assert not np.any(q.leakage_uncertain[0])
    assert np.all(np.abs(q.leakage_i_difference_v[0]) <= 1e-15 * G * 0.08 * 10)
    assert np.allclose(q.leakage_q_difference_v[0], -G * 0.08, rtol=4 * EPS, atol=0)


@pytest.mark.parametrize("theta_lo", [0.0, 0.8, -2.9])
def test_t4c_self_mixing_dc_is_independent_of_theta_lo(theta_lo):
    """A3 (R5.4D-03): a copy of the LO port wave shifted by chi gives g V cos(-chi) at d = 0, whatever theta_LO;
    a C1 path with fixed absolute alpha does depend on theta_LO. lo_port='q' copies the Q-branch LO wave."""
    t = np.array([0.011, 0.023])
    m = dataclasses.replace(MULT, lo_phase_rad=theta_lo)
    paths = (LP("lo_self_mixing", 0.04, 0.6, 0.0, "self"), LP("tx_rx_coupling", 0.04, 0.6, 0.2e-3, "c1"))
    r = ml.mix_real_leakage(_cfg(CW_S, []), t, m, DC(0.0, 0.2e-3), LC(paths))
    assert np.allclose(r.leakage_difference_v[0], G * 0.04 * math.cos(0.6), rtol=4 * EPS, atol=0)
    assert np.allclose(r.leakage_difference_v[1], G * 0.04 * math.cos(theta_lo - 0.6), rtol=1e-12, atol=1e-15)
    pq = LP("lo_self_mixing", 0.04, 0.6, 0.0, "selfq", lo_port="q")
    q = ml.mix_iq_leakage(_cfg(CW_S, []), t, m, IMB, DC(0.0, 0.2e-3), LC((pq,)))
    pe, k = IMB.phase_error_rad, 1 + IMB.gain_error
    assert np.allclose(q.leakage_i_difference_v[0], G * 0.04 * math.cos(-math.pi / 2 - pe - 0.6), rtol=1e-12, atol=1e-15)
    assert np.allclose(q.leakage_q_difference_v[0], k * G * 0.04 * math.cos(-0.6), rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError):
        ml.mix_real_leakage(_cfg(CW_S, []), t, m, DC(), LC((pq,)))      # a real mixer has no Q port


# ============================================================================ T5 chirp beat vs differential delay (P5, L4, D1)
@pytest.mark.parametrize("w,tauL,lo", [(SAW_S, 0.5e-3, 0.1e-3), (SAW_S, 0.1e-3, 0.6e-3), (TRI_S, 0.8e-3, 0.2e-3)])
def test_t5_chirp_beat_is_minus_slope_times_differential_delay(w, tauL, lo):
    T, Tc = w.T_rep, w.cfg.Tc
    t = 2 * T + np.linspace(1.5e-3, Tc - 1e-4, 97)              # both instants on the first (up) ramp
    path = LP("tx_rx_coupling", 0.02, 0.6, tauL)
    r = ml.mix_real_leakage(_cfg(w, []), t, MULT, DC(0.0, lo), LC((path,)))
    S = w.cfg.slope
    fb = -S * (tauL - lo)
    assert not np.any(r.leakage_in_transition[0])
    assert np.allclose(r.leakage_beat_frequency_hz[0], fb, rtol=1e-9, atol=0)
    assert np.allclose(r.leakage_frequency_difference_hz[0], -fb, rtol=1e-9, atol=0)
    assert np.sign(r.leakage_beat_frequency_hz[0][0]) == (-1 if tauL > lo else 1)
    assert r.leakage_differential_delay_s[0] == tauL - lo
    for j in range(0, len(t), 8):
        loc = F(float(t[j])) - 2 * F(T)                           # (2.10), exact rationals, local time
        f_t = F(w.cfg.f0) + F(S) * loc
        ex = TWO_PI * float(f_t * (F(tauL) - F(lo)) - F(S) / 2 * (F(tauL) ** 2 - F(lo) ** 2)) + MULT.lo_phase_rad - 0.6
        assert _err(r.leakage_phase_rad[0][j], ex) <= 1e-9


# ============================================================================ T6 equal delays: exact DC (P6)
@pytest.mark.parametrize("w,pm", [(SAW_S, "vco"), (TRI_S, "vco"), (SFCW_S, "coherent"), (SFCW_S, "reset"), (CW_S, None)])
def test_t6_equal_delays_give_exact_dc_for_every_waveform(w, pm):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.linspace(2 * T, 4 * T, 513)
    for lo in (0.0, 0.37e-3):
        paths = (LP("lo_self_mixing", 0.04, 1.3, 0.0, "self"), LP("tx_rx_coupling", 0.01, -0.2, lo, "coupling"))
        r = ml.mix_real_leakage(_cfg(w, [], pm=pm), t, MULT, DC(0.0, lo), LC(paths))
        for k, p in enumerate(paths):
            ph = r.leakage_phase_rad[k]
            ok = np.isfinite(ph)
            assert ok.mean() >= 0.95
            assert np.all(ph[ok] == MULT.lo_phase_rad - p.phase_rad)
            assert not np.any(r.leakage_in_transition[k])
            assert np.all(r.leakage_difference_is_dc[k][ok])
            exv = G * p.amplitude_v * math.cos(MULT.lo_phase_rad - p.phase_rad)
            assert np.allclose(r.leakage_difference_v[k][ok], exv, rtol=2 * EPS, atol=0)          # A9 (R5.4D-09)


# ============================================================================ T7 transitions (P7)
def _seg(w, x):
    """Exact segment label of the instant x (Fraction): (repetition, ramp or step)."""
    T = F(w.T_rep)
    k = math.floor(x / T)
    loc = x - k * T
    if isinstance(w, wf.SteppedFrequencyWaveform):
        return k, math.floor(loc / F(w.T_step))
    return k, loc < F(w.cfg.Tc)


@pytest.mark.parametrize("w,pm,tauL,lo", [(SAW_S, "vco", 0.9e-3, 0.1e-3), (TRI_S, "vco", 0.2e-3, 1.1e-3),
                                          (SFCW_S, "coherent", 0.4e-3, 0.1e-3), (SFCW_S, "continuous", 0.1e-3, 0.5e-3)])
def test_t7_transitions_follow_exact_segment_labels(w, pm, tauL, lo):
    T = w.T_rep
    t = np.linspace(2 * T + 1e-6, 3 * T - 1e-6, 1201)
    path = LP("tx_rx_coupling", 0.02, 0.1, tauL)
    r = ml.mix_real_leakage(_cfg(w, [], pm=pm), t, MULT, DC(0.0, lo), LC((path,)))
    model = _model(w, pm)
    n_tr = 0
    for j, tj in enumerate(t):
        if r.leakage_uncertain[0][j]:
            continue
        tF = F(float(tj))
        tr = _seg(w, tF - F(tauL)) != _seg(w, tF - F(lo))
        assert bool(r.leakage_in_transition[0][j]) == tr, (j, tj)
        n_tr += tr
        ex = _phiL_exact(w, tj, tauL, lo, _alpha(path, MULT), MULT.lo_phase_rad, model)
        assert _err(r.leakage_phase_rad[0][j], ex) <= 1e-9
    assert n_tr > 0


# ============================================================================ T8 coherent composition (P8, L2)
@pytest.mark.parametrize("w,pm,specs,delays,paths", [
    (SAW_S, "vco", [TS(0.8, 0.2), TS(1.3, -0.1, -0.6)], (0.37e-3, 0.12e-3),
     (LP("tx_rx_coupling", 0.004, 0.5, 0.2e-3), LP("lo_self_mixing", 0.002, -1.4, 0.05e-3))),
    (TRI_S, "vco", [TS(0.6, 0.3)], (0.1e-3, 0.6e-3), (LP("tx_rx_coupling", 0.003, 2.2, 0.9e-3),)),
    (SFCW_S, "coherent", [TS(0.2, 0.2)], (0.3e-3, 0.1e-3), (LP("lo_self_mixing", 0.003, 0.0, 0.0),)),
    (CW_S, None, [TS(1.0, -0.4)], (0.3e-3, 0.8e-3), (LP("tx_rx_coupling", 0.005, 1.0, 0.1e-3),)),
])
@pytest.mark.parametrize("feeds", [(), (FP("lo", 0.01, 0.4), FP("rf", 0.05, -0.7))])         # A11a (R5.4D-11)
def test_t8_coherent_total_equals_direct_product(w, pm, specs, delays, paths, feeds):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 801)
    cfg = _cfg(w, specs, pm=pm)
    r = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), LC(paths, feeds))
    o, _, scale = _direct(w, specs, t, delays, cfg, MULT, C_S, _model(w, pm), paths, feeds)
    assert r.total_output_evaluated is True
    ok = np.isfinite(r.total_v)
    assert ok.mean() >= 0.85
    assert np.all(np.abs(r.total_v[ok] - o[ok]) <= 1e-9 * scale[ok])
    # componentwise superposition of voltages (2.12); every part stays accessible
    okd = np.isfinite(r.difference_v)
    lk = np.sum(r.leakage_difference_v, axis=0)
    assert np.allclose(r.difference_v[okd], r.targets.difference_v[okd] + lk[okd], rtol=0,
                       atol=8 * EPS * np.nanmax(np.abs(r.difference_v)))
    parts = r.difference_v + r.sum_v + np.sum(r.feedthrough_v, axis=0)
    assert np.allclose(parts, r.total_v, rtol=0, atol=8 * EPS * np.nanmax(np.abs(r.total_v)), equal_nan=True)


@pytest.mark.parametrize("sense", ["reinforce", "cancel"])
def test_t8b_target_and_leakage_reinforce_or_cancel(sense):
    """A stationary CW target and a C2 path with equal delays: both DC; alpha chosen from the target's own phase."""
    t = np.array([0.0123, 0.0456, 0.0789])
    cfg = _cfg(CW_S, [TS(1.0)])
    r0 = ml.mix_real_leakage(cfg, t, MULT, DC(0.0, 0.0), LC())
    zt = r0.targets.difference_envelope_v[0]
    phiT = -cmath.phase(zt)
    VL = abs(zt) / G
    alpha = math.remainder(MULT.lo_phase_rad - phiT - (math.pi if sense == "cancel" else 0.0), TWO_PI)
    r = ml.mix_real_leakage(cfg, t, MULT, DC(0.0, 0.0), LC((LP("lo_self_mixing", VL, alpha, 0.0),)))
    if sense == "cancel":
        assert np.all(np.abs(r.difference_v) <= r.difference_error_bound_v + 1e-12 * abs(zt))
        assert np.all(np.abs(r.difference_v) < 1e-9 * abs(zt))
    else:
        assert np.allclose(r.difference_v, 2 * r0.difference_v, rtol=1e-12, atol=0)


# ============================================================================ T9 two paths interfere (P9)
@pytest.mark.parametrize("d_alpha", [0.0, math.pi, 1.0, 2.5])
def test_t9_two_leakage_paths_interfere_coherently(d_alpha):
    t = np.array([0.0123, 0.0456])
    p1 = LP("lo_self_mixing", 0.03, 0.4, 0.0, "a")
    p2 = LP("lo_self_mixing", 0.02, math.remainder(0.4 + d_alpha, TWO_PI), 0.0, "b")
    q = ml.mix_iq_leakage(_cfg(CW_S, []), t, MULT, IDEAL, DC(0.0, 0.2e-3), LC((p1, p2)))
    z = q.complex_difference_v
    exp = G * abs(0.03 + 0.02 * cmath.exp(-1j * d_alpha))           # same Phi except alpha: |z1 + z2|
    assert np.allclose(np.abs(z), exp, rtol=1e-12, atol=1e-15 * G)
    assert np.all(np.abs(np.abs(z) - G * math.hypot(0.03, 0.02)) > 1e-3 * G)       # not the incoherent sum (L-M5)
    r = ml.mix_real_leakage(_cfg(CW_S, []), t, MULT, DC(0.0, 0.2e-3), LC((p1, p2)))
    pw = r.difference_instantaneous_power_w
    assert np.allclose(pw, r.difference_v ** 2 / R_IF, rtol=4 * EPS, atol=0)                          # (2.13)
    # sum envelope (2.14)-(2.15): both tau_L = tau_lo, so S_1 + S_2 = rho g e^{j(theta - 2 psi_lo)} (V1 e^{j a1} + V2 ...)
    rho = r.targets.sum_to_difference_ratio
    es = rho * G * abs(0.03 * cmath.exp(1j * p1.phase_rad) + 0.02 * cmath.exp(1j * p2.phase_rad))
    ok = np.isfinite(r.sum_amplitude_v)
    assert ok.all() and np.allclose(r.sum_amplitude_v, es, rtol=1e-12, atol=1e-15 * G)


# ============================================================================ T10 powers (P10)
def test_t10_combined_powers_from_combined_voltages():
    t = np.linspace(0.025, 0.036, 301)
    cfg = _cfg(SAW_S, [TS(0.8, 0.2)])
    # PRC-1 (post-implementation fixture correction, record 11): amplitudes 3 mV / 2 mV were ~1e3 x below the target
    # difference voltage (~9 V), so the coherent cross term could not reach the pre-registered 1e-3 threshold
    paths = (LP("tx_rx_coupling", 3.0, 0.5, 0.2e-3), LP("lo_self_mixing", 2.0, 1.0, 0.0))
    r = ml.mix_real_leakage(cfg, t, MULT, DC(0.1e-3, 0.1e-3), LC(paths))
    ok = np.isfinite(r.difference_v)
    assert np.allclose(r.difference_instantaneous_power_w[ok], r.difference_v[ok] ** 2 / R_IF, rtol=4 * EPS, atol=0)
    oks = ok & np.isfinite(r.sum_amplitude_v)
    exp = (r.difference_v[oks] ** 2 + 0.5 * r.sum_amplitude_v[oks] ** 2) / R_IF
    assert np.allclose(r.carrier_averaged_power_w[oks], exp, rtol=8 * EPS, atol=0)
    # not the incoherent power sum (L-M5)
    inc = r.targets.difference_instantaneous_power_w[ok] + np.sum(r.leakage_difference_v[:, ok] ** 2, axis=0) / R_IF
    assert np.max(np.abs(r.difference_instantaneous_power_w[ok] - inc)) > 1e-3 * np.max(inc)
    # tone power of each leakage line: (g V)^2 / (2 R_IF)
    for k, p in enumerate(paths):
        assert np.all(r.leakage_difference_tone_power_w[k] == (G * p.amplitude_v) ** 2 / (2 * R_IF))
        assert np.all(np.isnan(r.leakage_difference_dc_power_w[k][~r.leakage_difference_is_dc[k]]))


@pytest.mark.parametrize("feeds", [(), (FP("lo", 0.03, 0.4),), (FP("lo", 0.03, 0.4), FP("rf", 0.2, -1.1))])
def test_t10b_carrier_averaged_power_includes_feedthrough(feeds):
    """A5 (R5.4D-05): in CW every envelope is constant; the uniform average of the direct product squared over an
    integer number of carrier periods (64 samples per period, harmonics <= 3 f0) equals [d^2 + |S|^2/2 + |F|^2/2]/R_IF."""
    f0 = float(M3._freq(CW_S, F(0)))
    n_per, n_cyc = 64, 20
    t = 0.02 + np.arange(n_per * n_cyc) / (n_per * f0)
    specs = [TS(1.0, 0.0, np.exp(0.4j))]
    paths = (LP("tx_rx_coupling", 0.004, 0.5, 0.2e-3), LP("lo_self_mixing", 0.003, -1.0, 0.0))
    delays = (0.1e-3, 0.3e-3)
    cfg = _cfg(CW_S, specs)
    r = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), LC(paths, feeds))
    o, _, scale = _direct(CW_S, specs, t, delays, cfg, MULT, C_S, _model(CW_S), paths, feeds)
    brute = float(np.mean(o * o)) / R_IF
    p = r.carrier_averaged_power_w
    assert np.all(np.isfinite(p))
    assert np.allclose(p, brute, rtol=1e-9, atol=0)
    if feeds:                                                     # the feedthrough term is not omitted (L-M18)
        # PRC-2 (record 11): the pre-registered 1e-3 relative threshold ignored that |F|^2/2 is ~2.6e-6 of the target
        # power in this fixture; the term is checked against its own size, well above the 1e-9 brute-force tolerance
        r0 = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), LC(paths))
        assert np.all(p - r0.carrier_averaged_power_w > 1e-6 * p)


# ============================================================================ T11 no RCS, no range law, no tau_rx (P11)
def test_t11_leakage_is_not_a_target_and_ignores_tau_rx():
    t = np.linspace(0.025, 0.036, 151)
    path = LP("tx_rx_coupling", 0.01, 0.3, 0.4e-3)
    ref = ml.mix_real_leakage(_cfg(SAW_S, []), t, MULT, DC(0.0, 0.1e-3), LC((path,)))
    for specs, rxd in (([TS(0.5)], 0.0), ([TS(1.5, 0.3, -0.2)], 0.0), ([], 0.3e-3), ([TS(0.9)], 0.7e-3)):
        r = ml.mix_real_leakage(_cfg(SAW_S, specs), t, MULT, DC(rxd, 0.1e-3), LC((path,)))
        ok = ~ref.leakage_uncertain[0] & ~r.leakage_uncertain[0]
        assert np.array_equal(r.leakage_difference_v[0][ok], ref.leakage_difference_v[0][ok])
        assert r.leakage_delay_s[0] == 0.4e-3                     # tau_rx is not added (L-M3)
    # no radar-equation parameter exists (A15: a keyword check would be vacuous, so the field set is checked)
    assert {f.name for f in dataclasses.fields(LP)} == {"mechanism", "amplitude_v", "phase_rad", "delay_s", "name",
                                                       "lo_port"}


# ============================================================================ T12 I/Q pre-mixer leakage (P12, L6)
@pytest.mark.parametrize("w,specs,paths,delays", [
    (SAW_S, [TS(0.8, 0.2)], (LP("tx_rx_coupling", 0.004, 0.5, 0.2e-3), LP("lo_self_mixing", 0.002, -1.4, 0.0)),
     (0.1e-3, 0.12e-3)),
    (CW_S, [], (LP("lo_self_mixing", 0.01, 0.8, 0.0),), (0.0, 0.3e-3)),
])
def test_t12_iq_widely_linear_form_includes_leakage(w, specs, paths, delays):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 401)
    cfg = _cfg(w, specs)
    q = ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(*delays), LC(paths))
    a, b = _ab(IMB)
    c = IMB.dc_offset_i_v + 1j * IMB.dc_offset_q_v
    z0 = q.targets.ideal_complex_difference_v + np.sum(q.leakage_ideal_complex_difference_v, axis=0)
    ok = np.isfinite(q.complex_difference_v)
    assert ok.mean() >= 0.9
    scale = G * (0.01 + sum(p.amplitude_v for p in paths) + np.nanmax(np.abs(q.targets.ideal_complex_difference_v)))
    assert np.all(np.abs(q.complex_difference_v[ok] - (a * z0[ok] + b * np.conj(z0[ok]) + c)) <= 1e-12 * scale)
    for k in range(len(paths)):
        zl = q.leakage_ideal_complex_difference_v[k]
        okk = np.isfinite(zl)
        assert np.allclose(q.leakage_desired_component_v[k][okk], a * zl[okk], rtol=0, atol=1e-14 * scale)
        assert np.allclose(q.leakage_image_component_v[k][okk], b * np.conj(zl[okk]), rtol=0, atol=1e-14 * scale)
    img = q.targets.image_component_v + np.sum(q.leakage_image_component_v, axis=0)                 # L-M11
    assert np.allclose(q.image_component_v[ok], img[ok], rtol=0, atol=1e-13 * scale)
    # A11c (R5.4D-11): desired line at f_b,L, image line at -f_b,L
    okf = np.isfinite(q.leakage_beat_frequency_hz)
    assert np.array_equal(q.leakage_desired_frequency_hz[okf], q.leakage_beat_frequency_hz[okf])
    assert np.array_equal(q.leakage_image_frequency_hz[okf], -q.leakage_beat_frequency_hz[okf])
    # the Q branch of a leakage line: -(1 + eps) g V sin(Phi_L + phi_e) (L-M8, L-M10)
    for k, p in enumerate(paths):
        ph = q.leakage_phase_rad[k]
        okk = np.isfinite(ph)
        exq = -(1 + IMB.gain_error) * G * p.amplitude_v * np.sin(ph[okk] + IMB.phase_error_rad)
        assert np.allclose(q.leakage_q_difference_v[k][okk], exq, rtol=0, atol=1e-13 * G * p.amplitude_v)


# ============================================================================ T13 I/Q post-mixer feedthrough (P13, L7)
@pytest.mark.parametrize("feeds", [(FP("lo", 0.01, 0.4),), (FP("rf", 0.05, 0.0),), (FP("rf", 0.03, -0.9), FP("lo", 0.002))])
def test_t13_iq_feedthrough_matches_direct_branches(feeds):
    w, specs, delays = SAW_S, [TS(0.8, 0.2)], (0.2e-3, 0.1e-3)
    paths = (LP("tx_rx_coupling", 0.004, 0.5, 0.3e-3),)
    T = w.T_rep
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 801)
    cfg = _cfg(w, specs)
    q = ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(*delays), LC(paths, feeds))
    oi, oq, scale = _direct(w, specs, t, delays, cfg, MULT, C_S, _model(w), paths, feeds, IMB)
    assert q.total_output_evaluated is True
    for x, o in ((q.i_total_v, oi), (q.q_total_v, oq)):
        ok = np.isfinite(x)
        assert ok.mean() >= 0.85
        assert np.all(np.abs(x[ok] - o[ok]) <= 1e-9 * scale[ok])
    # the feedthrough is not part of the difference components and not transformed by (a, b)
    q0 = ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(*delays), LC(paths))
    assert np.array_equal(q.complex_difference_v, q0.complex_difference_v, equal_nan=True)
    assert np.array_equal(q.desired_component_v, q0.desired_component_v, equal_nan=True)


# ============================================================================ T14 feedthrough is never DC (P14)
def test_t14_feedthrough_is_rf_scale_and_refused_on_beat_grids():
    f0 = float(M3._freq(CW_S, F(0)))
    n_per, n_cyc = 64, 10
    t = 0.02 + np.arange(n_per * n_cyc) / (n_per * f0)              # integer number of LO periods
    r = ml.mix_real_leakage(_cfg(CW_S, []), t, MULT, DC(0.0, 0.1e-3), LC((), (FP("lo", 0.02, 0.3),)))
    v = r.feedthrough_v[0]
    assert np.all(np.isfinite(v))
    assert abs(np.mean(v)) <= 1e-9 * 0.02 * MULT.lo_amplitude_v
    assert np.allclose(r.feedthrough_amplitude_v[0], 0.02 * MULT.lo_amplitude_v, rtol=2 * EPS, atol=0)
    assert np.all(r.feedthrough_frequency_hz[0] == f0)
    assert np.all(r.difference_v == 0.0)                             # nothing in the difference (beat) band
    # A11d (R5.4D-11): RF feedthrough amplitude is a_F |E_RF(t)|; it is multi-tone, so its frequency field is NaN
    p = LP("tx_rx_coupling", 0.01, 0.3, 0.2e-3)
    rr = ml.mix_real_leakage(_cfg(CW_S, []), t, MULT, DC(0.0, 0.1e-3), LC((p,), (FP("rf", 0.5),)))
    assert np.allclose(rr.feedthrough_amplitude_v[0], 0.5 * 0.01, rtol=4 * EPS, atol=0)
    assert np.all(np.isnan(rr.feedthrough_frequency_hz[0]))
    assert abs(np.mean(rr.feedthrough_v[0])) <= 1e-9 * 0.5 * 0.01
    # full-scale carrier on a beat-rate grid: refused (NaN), descriptors kept (L-M14)
    tb = np.linspace(0.001, 0.002, 50)
    rb = ml.mix_real_leakage(T53._cfg(CW, [], ANT_F, None, None), tb, MULT, DC(0.0, 1e-9), LC((), (FP("lo", 0.02),)))
    assert rb.total_output_evaluated is False
    assert np.all(np.isnan(rb.feedthrough_v[0])) and np.all(np.isnan(rb.total_v))
    assert np.allclose(rb.feedthrough_amplitude_v[0], 0.02 * MULT.lo_amplitude_v, rtol=2 * EPS, atol=0)
    assert np.all(np.isfinite(rb.feedthrough_frequency_hz[0]))


# ============================================================================ T15 leakage sum term (P15)
@pytest.mark.parametrize("mixer", [MULT, CONVR])                  # A1 (R5.4D-01): rho = 0.37
def test_t15_leakage_sum_component(mixer):
    w = SAW_S
    T = w.T_rep
    t = np.linspace(2 * T + 1e-5, 3 * T - 1e-5, 801)
    path = LP("tx_rx_coupling", 0.01, 0.7, 0.4e-3)
    lo = 0.1e-3
    r = ml.mix_real_leakage(_cfg(w, []), t, mixer, DC(0.0, lo), LC((path,)))
    g, rho = r.targets.voltage_conversion, r.targets.sum_to_difference_ratio
    assert np.allclose(r.leakage_sum_amplitude_v[0], rho * g * 0.01, rtol=4 * EPS, atol=0)
    model = _model(w)
    n_ok = 0
    for j in range(0, len(t), 40):
        if not np.isfinite(r.leakage_sum_phase_rad[0][j]):
            continue
        tF = F(float(t[j]))
        s = M3._cyc(w, tF - F(0.4e-3), model) + M3._cyc(w, tF - F(lo), model)
        ex = TWO_PI * float(s - math.floor(s)) + 2 * TH_TX + 0.7 + mixer.lo_phase_rad
        assert _err(r.leakage_sum_phase_rad[0][j], ex) <= 1e-9
        fs = float(M3._freq(w, tF - F(0.4e-3)) + M3._freq(w, tF - F(lo)))
        assert abs(r.leakage_sum_frequency_hz[0][j] - fs) <= 1e-9 * fs
        n_ok += 1
    assert n_ok >= 15
    ok = np.isfinite(r.total_v)
    assert np.allclose(r.total_v[ok], r.difference_v[ok] + r.sum_v[ok], rtol=0, atol=8 * EPS * 0.01 * g * (1 + rho))
    assert np.any(np.abs(r.leakage_sum_v[0][ok]) > 0.5 * rho * g * 0.01)                           # L-M12
    assert np.nanmax(np.abs(r.leakage_sum_v[0])) <= rho * g * 0.01 * (1 + 1e-12)                  # rho scales the sum


# ============================================================================ T16 masks (P16)
def test_t16_leakage_masks_near_boundaries():
    w = SAW_S
    T = w.T_rep
    tauL, lo = 0.4e-3, 0.1e-3
    t = np.array([2 * T + tauL, 2 * T + lo, 2 * T + w.cfg.Tc + tauL, 2 * T + 3e-3, 3 * T + lo])
    cfg = _cfg(w, [TS(0.8)])
    r = ml.mix_real_leakage(cfg, t, MULT, DC(0.0, lo), LC((LP("tx_rx_coupling", 0.01, 0.0, tauL),)))
    fl, fo = md.fixed_delay_phase(cfg.stage3, tauL, t), md.fixed_delay_phase(cfg.stage3, lo, t)
    exp = fl.uncertain | fo.uncertain
    assert np.array_equal(r.leakage_uncertain[0], exp)
    assert exp.sum() >= 3 and not exp[3]
    assert np.all(np.isnan(r.leakage_difference_v[0][exp]))
    unc = r.uncertain
    assert np.all(unc[exp]) and np.all(unc[_flat_any(r.targets.uncertain, len(t))])
    assert np.all(np.isnan(r.difference_v[unc]))
    assert np.array_equal(r.domain_defined_all, r.targets.domain_defined_all)
    assert np.array_equal(r.out_of_domain_any, r.targets.out_of_domain_any)
    # A11b (R5.4D-11): the same masks in I/Q
    q = ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(0.0, lo), LC((LP("tx_rx_coupling", 0.01, 0.0, tauL),)))
    assert np.array_equal(q.leakage_uncertain[0], exp)
    assert np.all(q.uncertain[exp]) and np.all(q.uncertain[_flat_any(q.targets.uncertain, len(t))])
    for f in ("i_difference_v", "q_difference_v", "complex_difference_v"):
        assert np.all(np.isnan(getattr(q, f)[q.uncertain])), f
    assert np.all(np.isnan(q.leakage_i_difference_v[0][exp])) and np.all(np.isnan(q.leakage_q_difference_v[0][exp]))


# ============================================================================ T17 bound validity (P17)
@pytest.mark.parametrize("phi0,theta_tx", [(0.0, 0.7), (1e6, 1e6)])
@pytest.mark.parametrize("w,ant,c,tauL,lo", [(SAW_S, ANT_S, C_S, 0.5e-3, 0.1e-3), (CW, ANT_F, None, 3.1e-9, 1.2e-9),
                                             (SAW, ANT_F, None, 4.0e-8, 1.0e-9)])
def test_t17_difference_bound_against_exact_rationals(phi0, theta_tx, w, ant, c, tauL, lo):
    cfg = T53._cfg_tx(w, [], theta_tx, phi0, c=c if c is not None else M3.C0, ant=ant)
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    t = np.array([2 * T + 0.37e-3, 3 * T + 1.1e-3, 1e3 + 0.41e-3, 0.5 + 1.3e-3])     # A2: 0.5 was a boundary
    path = LP("tx_rx_coupling", 0.02, -0.8, tauL)
    r = ml.mix_real_leakage(cfg, t, MULT, DC(0.0, lo), LC((path,)))
    model = _model(w)
    assert r.kinds["leakage_difference_error_bound_v"] == "bound"
    assert np.sum(~r.leakage_uncertain[0]) >= 3
    for j, tj in enumerate(t):
        if r.leakage_uncertain[0][j]:
            continue
        ex = _phiL_exact(w, tj, tauL, lo, -0.8, MULT.lo_phase_rad, model)
        assert _err(r.leakage_phase_rad[0][j], ex) <= r.leakage_phase_error_bound_rad[0][j], (j, tj)
        assert abs(r.leakage_difference_v[0][j] - G * 0.02 * math.cos(ex)) <= r.leakage_difference_error_bound_v[0][j]


# ============================================================================ T18 self-mixing DC vs configured offset (P18)
def test_t18_self_mixing_dc_is_separate_from_configured_offsets():
    t = np.array([0.0123, 0.0456])
    path = LP("lo_self_mixing", 0.02, 0.9, 0.0)
    q = ml.mix_iq_leakage(_cfg(CW_S, []), t, MULT, IMB, DC(0.0, 0.0), LC((path,)))
    c = IMB.dc_offset_i_v + 1j * IMB.dc_offset_q_v
    assert q.dc_component_v == c                                    # configured, unchanged
    zl = q.leakage_complex_difference_v[0]                          # derived, excludes c, passes through (a, b)
    a, b = _ab(IMB)
    z0 = G * 0.02 * cmath.exp(-1j * (-0.9))                         # C2, I port, d = 0: Phi_L = -chi (A3)
    assert np.allclose(zl, a * z0 + b * np.conj(z0), rtol=0, atol=1e-14 * G * 0.02)
    assert np.allclose(q.complex_difference_v, zl + c, rtol=0, atol=1e-14 * G)


# ============================================================================ T19 conversion-gain model (P19)
def test_t19_conversion_gain_model():
    t = np.array([0.0123, 0.0456])
    cfg = _cfg(CW_S, [])
    with pytest.raises(ValueError):
        ml.mix_real_leakage(cfg, t, CONV, DC(), LC((), (FP("lo", 0.01),)))
    lk = LC((LP("tx_rx_coupling", 0.01, 0.2, 0.3e-3),), (FP("rf", 0.02),))
    r = ml.mix_real_leakage(cfg, t, CONVR, DC(0.0, 0.1e-3), lk)                      # A1, A9 (R5.4D-01, -09)
    r1 = ml.mix_real_leakage(cfg, t, dataclasses.replace(CONVR, sum_to_difference_ratio=1.0), DC(0.0, 0.1e-3), lk)
    g, rho = r.targets.voltage_conversion, r.targets.sum_to_difference_ratio
    assert rho == 0.37
    f0 = M3._freq(CW_S, F(0))
    d = f0 * (F(0.3e-3) - F(0.1e-3))
    ex = TWO_PI * float(d - math.floor(d)) + CONVR.lo_phase_rad - 0.2
    assert np.allclose(r.leakage_difference_v[0], g * 0.01 * math.cos(ex), rtol=0, atol=4 * EPS * g * 0.01 * 8)
    assert np.allclose(r.leakage_sum_amplitude_v[0], rho * g * 0.01, rtol=4 * EPS, atol=0)
    # rho scales only the sum terms: not the difference and not the feedthrough (L-M22)
    assert np.array_equal(r.leakage_difference_v, r1.leakage_difference_v)
    assert np.array_equal(r.feedthrough_amplitude_v, r1.feedthrough_amplitude_v)
    assert np.allclose(r.leakage_sum_amplitude_v, 0.37 * r1.leakage_sum_amplitude_v, rtol=4 * EPS, atol=0)


# ============================================================================ T20 validation and labels (P20)
@pytest.mark.parametrize("bad", [
    lambda: LP("antenna", 0.01), lambda: LP("tx_rx_coupling", -0.01), lambda: LP("tx_rx_coupling", float("nan")),
    lambda: LP("tx_rx_coupling", 0.01, 7.0), lambda: LP("tx_rx_coupling", 0.01, 0.0, -1e-9),
    lambda: LP("tx_rx_coupling", 0.01, 0.0, md.DELAY_MAX_S * 2), lambda: LP("tx_rx_coupling", True),
    lambda: FP("if", 0.1), lambda: FP("lo", -0.1), lambda: FP("lo", 2e3), lambda: FP("rf", 0.1, 9.0),
    lambda: LC((LP("tx_rx_coupling", 0.01, name="x"), LP("lo_self_mixing", 0.01, name="x"))),
    lambda: LC((FP("lo", 0.1),)), lambda: LC((), (LP("tx_rx_coupling", 0.01),)),
    lambda: LP("lo_self_mixing", 0.01, lo_port="x"), lambda: LP("tx_rx_coupling", 0.01, lo_port="q"),
])
def test_t20_validation(bad):
    with pytest.raises((TypeError, ValueError)):
        bad()


def test_t20b_c2_total_delay_limit_and_types():
    cfg = _cfg(CW_S, [])
    with pytest.raises(ValueError):
        ml.mix_real_leakage(cfg, np.array([0.01]), MULT, DC(0.0, 0.9), LC((LP("lo_self_mixing", 0.01, 0.0, 0.2),)))
    with pytest.raises(TypeError):
        ml.mix_real_leakage(cfg, np.array([0.01]), MULT, DC(), {"paths": ()})


def test_t21_immutability_labels_kinds_and_accepted_modules_unchanged():
    t = np.linspace(0.025, 0.036, 101)
    cfg = _cfg(SAW_S, [TS(0.8)])
    lk = LC((LP("tx_rx_coupling", 0.01, 0.3, 0.4e-3),), (FP("lo", 0.01),))
    r = ml.mix_real_leakage(cfg, t, MULT, DC(0.1e-3, 0.1e-3), lk)
    q = ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(0.1e-3, 0.1e-3), lk)
    for res in (r, q):
        assert res.label == "SYNTHETIC"
        with pytest.raises(dataclasses.FrozenInstanceError):
            res.label = "MEASURED"
        assert set(res.kinds) <= set(res.units)
        assert "P_RF" in res.reference_planes and "P_IF" in res.reference_planes
    for f in ("difference_v", "total_v", "leakage_difference_v", "feedthrough_v", "uncertain"):
        assert not getattr(r, f).flags.writeable, f
    for f in ("complex_difference_v", "leakage_i_difference_v", "feedthrough_q_v"):
        assert not getattr(q, f).flags.writeable, f
    assert r.kinds["leakage_difference_error_bound_v"] == "bound"
    assert r.kinds["leakage_sum_phase_error_estimate_rad"] == "estimate"
    assert r.kinds["total_error_bound_v"] == "estimate" and r.kinds["feedthrough_error_estimate_v"] == "estimate"
    assert "ASSUMED" in r.provenance.get("leakage_parameters", "")
    with pytest.raises(dataclasses.FrozenInstanceError):
        lk.paths[0].amplitude_v = 1.0
    # accepted modules unchanged (record section 5)
    out = subprocess.run(["git", "diff", "--quiet", BASELINE, "--", "fmcwsim/mixer.py", "fmcwsim/iq.py",
                          "fmcwsim/mixer_delay.py", "fmcwsim/__init__.py"], cwd=ROOT)
    assert out.returncode == 0
    # 5.5 maintenance (docs/DECISIONS.md 2026-11-19): every file that EXISTED at stage-4-complete and was modified,
    # deleted, renamed or retyped must still be in the 5.4 allowlist; files ADDED later by authorized increments
    # (mixer_noise.py in 5.5) are outside the scope of this 5.4 check and are guarded by their own tests.
    out4 = subprocess.run(["git", "diff", "--name-only", "--diff-filter=CDMRTUXB", "stage-4-complete", "--",
                           "fmcwsim/"], cwd=ROOT, capture_output=True, text=True)
    assert out4.returncode == 0, out4.stderr
    changed = {Path(p).name for p in out4.stdout.split()}
    assert changed <= {"mixer.py", "iq.py", "mixer_delay.py", "mixer_leakage.py"}, changed
