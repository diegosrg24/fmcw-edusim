"""Increment 5.4 post-review tests (code review docs/reviews/5.4_code_review.md, findings R5.4C-01..05 and R5.4C-07;
record section 12). Written by the author AFTER the independent review; author-tested and NOT independently
re-reviewed. Oracles are the independent helpers of tests/test_stage5_leakage.py (L1 exact rational phases, L2/L7
direct products). Every leakage parameter is an ASSUMED educational value; every number is SYNTHETIC.
"""
import dataclasses
import math
from fractions import Fraction as F

import numpy as np
import pytest

import test_nb_b2_moving_target as M3
import test_stage5_leakage as L
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml

EPS, TWO_PI, G, R_IF = L.EPS, L.TWO_PI, L.G, L.R_IF
TS, DC, LP, FP, LC = L.TS, L.DC, L.LP, L.FP, L.LC
MULT, CONVR, IMB, IDEAL = L.MULT, L.CONVR, L.IMB, L.IDEAL
SAW_S, CW_S, CW = L.SAW_S, L.CW_S, L.CW


def _grid(w, n):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    return np.linspace(2 * T + 1e-5, 3 * T - 1e-5, n)


def _boundary_grid(w, rx, lo, tauL):
    """Instants on the segment boundaries seen through tau_rx, tau_lo and tau_L, plus interior instants."""
    T = w.T_rep
    return np.array([2 * T + rx, 2 * T + lo, 2 * T + tauL, 2 * T + w.cfg.Tc + tauL, 2 * T + 3e-3, 3 * T + lo,
                     2 * T + 4.1e-3, 3 * T + rx])


# ============================================================================ R5.4C-01 feedthrough masks
def test_r01_lo_feedthrough_follows_the_tau_lo_mask():
    w, rx, lo = SAW_S, 0.25e-3, 0.1e-3
    t = _boundary_grid(w, rx, lo, 0.4e-3)
    cfg = L._cfg(w, [TS(0.8)])
    r = ml.mix_real_leakage(cfg, t, MULT, DC(rx, lo), LC((), (FP("lo", 0.02, 0.3),)))
    exp = np.asarray(md.fixed_delay_phase(cfg.stage3, lo, t).uncertain, dtype=bool)
    assert exp.any() and not exp.all()
    assert np.array_equal(r.feedthrough_uncertain[0], exp)
    for f in ("feedthrough_v", "feedthrough_amplitude_v", "feedthrough_frequency_hz", "feedthrough_error_estimate_v"):
        assert np.all(np.isnan(getattr(r, f)[0][exp])), f
    assert np.all(np.isfinite(r.feedthrough_amplitude_v[0][~exp]))
    assert np.all(np.isfinite(r.feedthrough_frequency_hz[0][~exp]))


def test_r01_rf_feedthrough_follows_rx_target_and_leakage_masks():
    w, rx, lo, tauL = SAW_S, 0.25e-3, 0.1e-3, 0.4e-3
    t = _boundary_grid(w, rx, lo, tauL)
    cfg = L._cfg(w, [TS(0.8)])
    path = LP("tx_rx_coupling", 0.01, 0.3, tauL)
    r = ml.mix_real_leakage(cfg, t, MULT, DC(rx, lo), LC((path,), (FP("rf", 0.05, -0.4),)))
    n = len(t)
    exp = (np.asarray(md.fixed_delay_phase(cfg.stage3, rx, t).uncertain, dtype=bool)
           | L._flat_any(r.targets.uncertain, n) | r.leakage_uncertain[0])
    assert exp.any() and not exp.all()
    assert np.array_equal(r.feedthrough_uncertain[0], exp)
    assert np.all(np.isnan(r.feedthrough_v[0][exp])) and np.all(np.isnan(r.feedthrough_amplitude_v[0][exp]))
    assert np.all(np.isnan(r.total_v[exp]))
    # target-free RF feedthrough of a leakage path only: the tau_rx mask still applies (u = t - tau_rx is used)
    r2 = ml.mix_real_leakage(L._cfg(w, []), t, MULT, DC(rx, lo), LC((path,), (FP("rf", 0.05),)))
    assert np.all(r2.feedthrough_uncertain[0][np.asarray(md.fixed_delay_phase(cfg.stage3, rx, t).uncertain)])


def test_r01_iq_feedthrough_masks():
    w, rx, lo, tauL = SAW_S, 0.25e-3, 0.1e-3, 0.4e-3
    t = _boundary_grid(w, rx, lo, tauL)
    cfg = L._cfg(w, [TS(0.8)])
    lk = LC((LP("tx_rx_coupling", 0.01, 0.3, tauL),), (FP("lo", 0.02), FP("rf", 0.05)))
    q = ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(rx, lo), lk)
    r = ml.mix_real_leakage(cfg, t, MULT, DC(rx, lo), lk)
    assert np.array_equal(q.feedthrough_uncertain, r.feedthrough_uncertain)
    for k in range(2):
        m = q.feedthrough_uncertain[k]
        assert m.any()
        assert np.all(np.isnan(q.feedthrough_i_v[k][m])) and np.all(np.isnan(q.feedthrough_q_v[k][m]))
    assert np.all(np.isnan(q.i_total_v[np.any(q.feedthrough_uncertain, axis=0)]))


# ============================================================================ R5.4C-02 consistent per-path masks
def test_r02_per_path_descriptors_share_the_leakage_mask():
    w, lo, tauL = SAW_S, 0.1e-3, 0.4e-3
    t = _boundary_grid(w, 0.0, lo, tauL)
    r = ml.mix_real_leakage(L._cfg(w, []), t, MULT, DC(0.0, lo), LC((LP("tx_rx_coupling", 0.01, 0.0, tauL),)))
    m = r.leakage_uncertain[0]
    assert m.any() and not m.all()
    for f in ("leakage_phase_rad", "leakage_difference_v", "leakage_difference_tone_power_w", "leakage_sum_amplitude_v",
              "leakage_rf_frequency_hz", "leakage_frequency_difference_hz", "leakage_beat_frequency_hz",
              "leakage_sum_frequency_hz"):
        a = getattr(r, f)[0]
        assert np.array_equal(np.isnan(a), m), f
    assert np.array_equal(np.isnan(r.leakage_difference_envelope_v[0]), m)


# ============================================================================ R5.4C-03 feedthrough-only = 5.3 difference
@pytest.mark.parametrize("feeds", [(FP("lo", 0.02, 0.3),), (FP("rf", 0.05, -0.4),), (FP("lo", 0.01), FP("rf", 0.02))])
def test_r03_feedthrough_only_keeps_the_53_difference_bit_for_bit(feeds):
    w, delays = SAW_S, (0.25e-3, 0.1e-3)
    t = _grid(w, 401)
    cfg = L._cfg(w, [TS(0.8, 0.2), TS(1.3, 0.0, -0.6)])
    r53 = md.mix_real_delayed(cfg, t, MULT, DC(*delays))
    r = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), LC((), feeds))
    for f in ("difference_v", "difference_error_bound_v", "difference_envelope_v", "sum_amplitude_v", "sum_v",
              "difference_instantaneous_power_w", "uncertain"):
        assert np.array_equal(getattr(r, f), getattr(r53, f), equal_nan=True), f
    ok = np.isfinite(r.total_v)
    assert ok.mean() >= 0.85
    assert np.array_equal(r.total_v[ok], (np.asarray(r53.total_v) + r.feedthrough_total_v)[ok])
    q53 = md.mix_iq_delayed(cfg, t, MULT, IMB, DC(*delays))
    q = ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(*delays), LC((), feeds))
    for f in ("i_difference_v", "q_difference_v", "complex_difference_v", "desired_component_v", "image_component_v",
              "i_sum_v", "q_sum_v", "i_difference_error_bound_v", "uncertain"):
        assert np.array_equal(getattr(q, f), getattr(q53, f), equal_nan=True), f
    oki = np.isfinite(q.i_total_v)
    assert np.array_equal(q.i_total_v[oki], (np.asarray(q53.i_total_v) + np.sum(q.feedthrough_i_v, axis=0))[oki])
    okq = np.isfinite(q.q_total_v)
    assert np.array_equal(q.q_total_v[okq], (np.asarray(q53.q_total_v) + np.sum(q.feedthrough_q_v, axis=0))[okq])


# ============================================================================ R5.4C-04 kinds/units = result fields
def test_r04_kinds_and_units_describe_exactly_the_result_fields():
    t = _grid(SAW_S, 101)
    cfg = L._cfg(SAW_S, [TS(0.8)])
    lk = LC((LP("tx_rx_coupling", 0.01, 0.3, 0.4e-3),), (FP("lo", 0.01),))
    for res in (ml.mix_real_leakage(cfg, t, MULT, DC(0.1e-3, 0.1e-3), lk),
                ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(0.1e-3, 0.1e-3), lk)):
        names = {f.name for f in dataclasses.fields(res)}
        assert set(res.kinds) <= names, sorted(set(res.kinds) - names)
        assert set(res.units) <= names, sorted(set(res.units) - names)
        arrays = {n for n in names if isinstance(getattr(res, n), np.ndarray)}
        assert arrays <= set(res.kinds), sorted(arrays - set(res.kinds))
        assert set(res.kinds) <= set(res.units)
        assert res.kinds["t_s"] == "coordinate" and res.kinds["feedthrough_uncertain"] == "indicator"


# ============================================================================ R5.4C-05 untested fields and options
def test_r05_rf_frequency_and_difference_envelope_against_exact_values():
    w, lo, tauL = SAW_S, 0.1e-3, 0.4e-3
    t = _grid(w, 401)
    path = LP("tx_rx_coupling", 0.01, 0.7, tauL)
    r = ml.mix_real_leakage(L._cfg(w, []), t, MULT, DC(0.0, lo), LC((path,)))
    n_ok = 0
    for j in range(0, len(t), 20):
        if r.leakage_uncertain[0][j]:
            continue
        fx = float(M3._freq(w, F(float(t[j])) - F(tauL)))
        assert abs(r.leakage_rf_frequency_hz[0][j] - fx) <= 1e-9 * fx
        n_ok += 1
    assert n_ok >= 15
    ok = ~r.leakage_uncertain[0]
    env = r.leakage_difference_envelope_v[0][ok]
    assert np.allclose(env.real, r.leakage_difference_v[0][ok], rtol=0, atol=4 * EPS * G * 0.01)
    assert np.allclose(np.abs(env), G * 0.01, rtol=4 * EPS, atol=0)
    assert np.allclose(env, G * 0.01 * np.exp(-1j * r.leakage_phase_rad[0][ok]), rtol=0, atol=8 * EPS * G * 0.01)


def test_r05_combined_envelope_real_part_is_the_combined_difference():
    t = _grid(SAW_S, 401)
    cfg = L._cfg(SAW_S, [TS(0.8, 0.2)])
    paths = (LP("tx_rx_coupling", 3.0, 0.5, 0.2e-3), LP("lo_self_mixing", 2.0, 1.0, 0.0))
    r = ml.mix_real_leakage(cfg, t, MULT, DC(0.1e-3, 0.1e-3), LC(paths, (FP("lo", 0.01),)))
    ok = np.isfinite(r.difference_v)
    assert ok.mean() >= 0.85
    scale = np.nanmax(np.abs(r.difference_envelope_v))
    assert np.allclose(r.difference_envelope_v[ok].real, r.difference_v[ok], rtol=0, atol=16 * EPS * scale)
    z = r.targets.difference_envelope_v + np.sum(r.leakage_difference_envelope_v, axis=0)
    assert np.allclose(r.difference_envelope_v[ok], z[ok], rtol=0, atol=8 * EPS * scale)
    # feedthrough_total_v is the sum of the feedthrough paths
    assert np.array_equal(r.feedthrough_total_v, np.sum(r.feedthrough_v, axis=0), equal_nan=True)


@pytest.mark.parametrize("mixer", [MULT, CONVR])
def test_r05_sum_error_estimate_against_exact_rationals(mixer):
    w, lo, tauL, alpha = SAW_S, 0.1e-3, 0.4e-3, 0.7
    t = _grid(w, 801)
    path = LP("tx_rx_coupling", 0.01, alpha, tauL)
    r = ml.mix_real_leakage(L._cfg(w, []), t, mixer, DC(0.0, lo), LC((path,)))
    g, rho = r.targets.voltage_conversion, r.targets.sum_to_difference_ratio
    assert r.kinds["leakage_sum_error_estimate_v"] == "estimate"
    model = L._model(w)
    n_ok = 0
    for j in range(0, len(t), 25):
        if not np.isfinite(r.leakage_sum_v[0][j]):
            continue
        tF = F(float(t[j]))
        s = M3._cyc(w, tF - F(tauL), model) + M3._cyc(w, tF - F(lo), model)
        ex = TWO_PI * float(s - math.floor(s)) + 2 * L.TH_TX + alpha + mixer.lo_phase_rad
        assert abs(r.leakage_sum_v[0][j] - rho * g * 0.01 * math.cos(ex)) <= r.leakage_sum_error_estimate_v[0][j]
        n_ok += 1
    assert n_ok >= 20


def test_r05_iq_sum_branches_against_exact_rationals():
    w, lo, tauL, alpha = SAW_S, 0.1e-3, 0.4e-3, 0.7
    t = _grid(w, 801)
    path = LP("tx_rx_coupling", 0.01, alpha, tauL)
    q = ml.mix_iq_leakage(L._cfg(w, []), t, MULT, IMB, DC(0.0, lo), LC((path,)))
    rho = 1.0                                                     # multiplier model: |sum| = |difference|
    model = L._model(w)
    n_ok = 0
    for j in range(0, len(t), 25):
        if not (np.isfinite(q.leakage_i_sum_v[0][j]) and np.isfinite(q.leakage_q_sum_v[0][j])):
            continue
        tF = F(float(t[j]))
        s = M3._cyc(w, tF - F(tauL), model) + M3._cyc(w, tF - F(lo), model)
        base = TWO_PI * float(s - math.floor(s)) + 2 * L.TH_TX + alpha + MULT.lo_phase_rad
        exi = rho * G * 0.01 * math.cos(base)
        exq = (1 + IMB.gain_error) * rho * G * 0.01 * math.cos(base + math.pi / 2 + IMB.phase_error_rad)
        assert abs(q.leakage_i_sum_v[0][j] - exi) <= 1e-9 * G * 0.01
        assert abs(q.leakage_q_sum_v[0][j] - exq) <= 1e-9 * G * 0.01
        n_ok += 1
    assert n_ok >= 20


def test_r05_total_bound_against_the_direct_product_at_full_scale():
    w, delays = CW, (2.0e-9, 1.2e-9)
    f0 = float(M3._freq(CW, F(0)))
    t = 1e-3 + np.arange(16 * 6) / (16 * f0)                     # resolves the sum term (evaluated)
    cfg = L.T53._cfg(CW, [], L.ANT_F, None, None)
    paths = (LP("tx_rx_coupling", 0.02, 0.4, 3.1e-9),)
    feeds = (FP("lo", 0.01, 0.3), FP("rf", 0.05, -0.2))
    r = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), LC(paths, feeds))
    assert r.total_output_evaluated is True
    o, _, scale = L._direct(CW, [], t, delays, cfg, MULT, None, L._model(CW), paths, feeds)
    ok = np.isfinite(r.total_v)
    assert ok.mean() >= 0.9
    err = np.abs(r.total_v[ok] - o[ok])
    # oracle rounding: float(cos) of an exact phase, a few ulp of the scale
    assert np.all(err <= r.total_error_bound_v[ok] + 16 * EPS * scale[ok])
    # the bound is not vacuous at full scale (tightness itself is NOT tested; record section 12)
    assert np.all(r.total_error_bound_v[ok] < 1e-3 * scale[ok])


def test_r05_exclude_uncertain_false_is_passed_to_the_targets_only():
    w, delays = SAW_S, (0.25e-3, 0.1e-3)
    t = _boundary_grid(w, *delays, 0.4e-3)
    cfg = L._cfg(w, [TS(0.8)])
    lk = LC((LP("tx_rx_coupling", 0.01, 0.3, 0.4e-3),))
    r = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), lk, exclude_uncertain=False)
    r53 = md.mix_real_delayed(cfg, t, MULT, DC(*delays), exclude_uncertain=False)
    rt = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), lk)
    assert np.array_equal(r.targets.difference_v, r53.difference_v, equal_nan=True)
    assert np.array_equal(r.leakage_difference_v, rt.leakage_difference_v, equal_nan=True)
    assert np.array_equal(r.leakage_uncertain, rt.leakage_uncertain)
    q = ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(*delays), lk, exclude_uncertain=False)
    q53 = md.mix_iq_delayed(cfg, t, MULT, IMB, DC(*delays), exclude_uncertain=False)
    assert np.array_equal(q.targets.complex_difference_v, q53.complex_difference_v, equal_nan=True)


def test_r05_total_output_strict_false_evaluates_the_feedthrough_on_a_beat_grid():
    tb = np.linspace(0.001, 0.002, 50)
    cfg = L.T53._cfg(CW, [], L.ANT_F, None, None)
    feeds = (FP("lo", 0.02),)
    r = ml.mix_real_leakage(cfg, tb, MULT, DC(0.0, 1e-9), LC((), feeds), total_output_strict=False)
    assert r.total_output_evaluated is True and "UNGUARDED" in r.total_output_note
    o, _, scale = L._direct(CW, [], tb, (0.0, 1e-9), cfg, MULT, None, L._model(CW), [], feeds)
    ok = np.isfinite(r.feedthrough_v[0])
    assert ok.all()
    assert np.all(np.abs(r.feedthrough_v[0] - o) <= r.feedthrough_error_estimate_v[0] + 16 * EPS * scale)


def test_r05_scalar_and_non_finite_instants():
    w, delays = SAW_S, (0.25e-3, 0.1e-3)
    cfg = L._cfg(w, [TS(0.8)])
    lk = LC((LP("tx_rx_coupling", 0.01, 0.3, 0.4e-3),), (FP("lo", 0.01),))
    t = _grid(w, 41)
    r = ml.mix_real_leakage(cfg, t, MULT, DC(*delays), lk)
    j = 17
    rs = ml.mix_real_leakage(cfg, float(t[j]), MULT, DC(*delays), lk)
    assert rs.leakage_difference_v.shape == (1,) and np.ndim(rs.difference_v) == 0
    assert rs.leakage_difference_v[0] == r.leakage_difference_v[0][j]
    assert rs.difference_v == r.difference_v[j]
    tn = t.copy()
    tn[3], tn[9] = np.nan, np.inf
    rn = ml.mix_real_leakage(cfg, tn, MULT, DC(*delays), lk)
    bad = ~np.isfinite(tn)
    for f in ("difference_v", "total_v"):
        assert np.all(np.isnan(getattr(rn, f)[bad])), f
    assert np.all(np.isnan(rn.leakage_difference_v[0][bad])) and np.all(np.isnan(rn.feedthrough_v[0][bad]))
    good = ~bad
    assert np.array_equal(rn.leakage_difference_v[0][good], r.leakage_difference_v[0][good], equal_nan=True)


def test_r05_q_port_self_mixing_widely_linear_form_and_phase():
    w, delays = SAW_S, (0.1e-3, 0.12e-3)
    t = _grid(w, 401)
    cfg = L._cfg(w, [TS(0.8, 0.2)])
    path = LP("lo_self_mixing", 0.003, -0.6, 0.05e-3, lo_port="q")
    q = ml.mix_iq_leakage(cfg, t, MULT, IMB, DC(*delays), LC((path,)))
    a, b = L._ab(IMB)
    c = IMB.dc_offset_i_v + 1j * IMB.dc_offset_q_v
    z0 = q.targets.ideal_complex_difference_v + q.leakage_ideal_complex_difference_v[0]
    ok = np.isfinite(q.complex_difference_v)
    assert ok.mean() >= 0.85
    scale = G * (0.01 + 0.003 + np.nanmax(np.abs(q.targets.ideal_complex_difference_v)))
    assert np.all(np.abs(q.complex_difference_v[ok] - (a * z0[ok] + b * np.conj(z0[ok]) + c)) <= 1e-12 * scale)
    # Phi_L,I from exact rationals with alpha_eff = theta_LO + pi/2 + phi_e + chi (amendment A3)
    model = L._model(w)
    tauL = L._tauL(path, delays[1])
    al = L._alpha(path, MULT, IMB)
    n_ok = 0
    for j in range(0, len(t), 20):
        if q.leakage_uncertain[0][j]:
            continue
        ex = L._phiL_exact(w, t[j], tauL, delays[1], al, MULT.lo_phase_rad, model)
        assert L._err(q.leakage_phase_rad[0][j], ex) <= q.leakage_phase_error_bound_rad[0][j]
        n_ok += 1
    assert n_ok >= 15


# ============================================================================ R5.4C-07 rho does not scale feedthrough
def test_r07_rho_does_not_scale_the_feedthrough_voltage():
    f0 = float(M3._freq(CW_S, F(0)))
    t = 0.02 + np.arange(64 * 10) / (64 * f0)                     # evaluated grid
    lk = LC((LP("tx_rx_coupling", 0.01, 0.2, 0.3e-3),), (FP("rf", 0.02, 0.4),))
    cfg = L._cfg(CW_S, [])
    r = ml.mix_real_leakage(cfg, t, CONVR, DC(0.0, 0.1e-3), lk)
    r1 = ml.mix_real_leakage(cfg, t, dataclasses.replace(CONVR, sum_to_difference_ratio=1.0), DC(0.0, 0.1e-3), lk)
    assert r.total_output_evaluated is True
    assert np.all(np.isfinite(r.feedthrough_v[0]))
    assert np.array_equal(r.feedthrough_v, r1.feedthrough_v)
    assert np.max(np.abs(r.feedthrough_v[0])) > 0.5 * 0.02 * 0.01
    # the incoherent sum envelope would differ from |S_1 + S_2| (L-M18b): two paths with opposite sum phases
    p2 = LP("lo_self_mixing", 0.01, 0.2 + math.pi, 0.0)
    rr = ml.mix_real_leakage(cfg, t, CONVR, DC(0.0, 0.0), LC((LP("lo_self_mixing", 0.01, 0.2, 0.0), p2)))
    assert np.all(rr.sum_amplitude_v <= 1e-12 * rr.targets.voltage_conversion * 0.01)
