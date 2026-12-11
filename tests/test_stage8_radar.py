"""Stage 8, task C: fmcwsim/dsp_radar.py - the single source of the signed radar conventions. SYNTHETIC (EXAMPLE values).

Oracles, none sharing code with dsp_radar:
  O1 exact rationals (fractions.Fraction) written out in this file from the Stage 3.3 round-trip model
     (tau = 2 R(t)/(c+v), f_echo = kappa f(t_tx), f_b = f_echo - f_TX);
  O2 THE INDEPENDENT SIGNED TEST: the signed frequency of the Stage 5 I/Q output (iq.mix_iq(...).complex_difference_v) is
     measured as the least-squares slope of np.unwrap(np.angle(z)) versus time (not an FFT, not dsp_radar) and compared
     with O1 to a DERIVED tolerance; negative controls (flipped sign) must DISAGREE;
  O3 direct algebra on integers / floats typed independently of the module.
Tolerances are DERIVED (justification beside each) or labelled EMPIRICAL.
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest

import test_stage5_iq as T5
import test_nb_b2_moving_target as M3
from fmcwsim import dsp_radar as dr
from fmcwsim import iq
from fmcwsim import target as tg

EPS = float(np.finfo(float).eps)
C0 = 299_792_458.0
TS = T5.TS
SAW, TRI = T5.SAW, T5.TRI                      # 2.1475 GHz, 505 MHz, 20 ms (EXAMPLE lab-like values)
IDEAL = T5.IDEAL


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


# ============================================================================ elementary algebra (O1, O3)
def test_constants_and_tg02_values():
    assert dr.C0 == tg.C0 == C0
    assert dr.IQ_LINE_SIGN == +1
    f = 2.1475e9
    lam = dr.wavelength(f)
    # TG-02: f_D = -7.16329 Hz for v = +0.5 m/s (receding), +7.16329 Hz for v = -0.5 m/s
    exact = -2 * F(1, 2) * F(2_147_500_000) / F(C0)                    # exact rational, first-order Doppler
    assert dr.doppler_from_velocity(0.5, lam) == pytest.approx(float(exact), rel=16 * EPS)
    assert float(exact) == pytest.approx(-7.16329, abs=5e-6)           # printed to 6 significant digits in TG-02
    assert dr.doppler_from_velocity(-0.5, lam) == pytest.approx(+7.16329, abs=5e-6)
    assert dr.velocity_from_doppler(dr.doppler_from_velocity(0.5, lam), lam) == pytest.approx(0.5, rel=16 * EPS)
    # sign: receding -> negative Doppler, approaching -> positive
    assert dr.doppler_from_velocity(3.0, lam) < 0 < dr.doppler_from_velocity(-3.0, lam)


@pytest.mark.parametrize("v", [-30.0, -0.5, 0.5, 30.0, 299.0])
def test_exact_doppler_against_rationals(v):
    f = 2.1475e9
    ex = -(2 * F(v) / (F(C0) + F(v))) * F(f)
    assert dr.doppler_exact(v, f) == pytest.approx(float(ex), rel=16 * EPS)
    # first order differs from the exact value by the relative amount v/(c+v) (derived from the two formulas)
    first = dr.doppler_from_velocity(v, dr.wavelength(f))
    assert rel(first, dr.doppler_exact(v, f)) == pytest.approx(abs(v) / abs(C0 + v), rel=1e-9)


def test_beat_signs_four_cases():
    """f_b = -2 S R/c - 2 v/lambda: up/down ramp x receding/approaching (hand signs, independent of the code)."""
    R, S, lam = 10.0, 25.25e9, C0 / 2.1475e9
    stat = 2 * S * R / C0
    dop = 2 * 0.5 / lam
    assert dr.beat_frequency(R, 0.0, +S, lam) == pytest.approx(-stat, rel=16 * EPS)       # up ramp: negative
    assert dr.beat_frequency(R, 0.0, -S, lam) == pytest.approx(+stat, rel=16 * EPS)       # down ramp: positive
    assert dr.beat_frequency(R, +0.5, +S, lam) == pytest.approx(-stat - dop, rel=16 * EPS)   # receding up: more negative
    assert dr.beat_frequency(R, -0.5, +S, lam) == pytest.approx(-stat + dop, rel=16 * EPS)   # approaching up: less negative
    assert dr.beat_frequency(R, +0.5, -S, lam) == pytest.approx(+stat - dop, rel=16 * EPS)
    assert dr.beat_frequency(R, -0.5, -S, lam) == pytest.approx(+stat + dop, rel=16 * EPS)


def test_range_from_beat_signed_and_magnitude():
    S, R = 25.25e9, np.array([0.0, 1.0, 10.0, 1234.5])
    fb = -2 * S * R / C0
    assert np.allclose(dr.range_from_beat_signed(fb, S), R, rtol=16 * EPS, atol=0)
    assert np.allclose(dr.range_from_beat_signed(-fb, -S), R, rtol=16 * EPS, atol=0)         # down ramp
    assert np.allclose(dr.range_from_beat_magnitude(np.abs(fb), S), R, rtol=16 * EPS, atol=0)
    assert np.allclose(dr.range_from_beat_magnitude(np.abs(fb), -S), R, rtol=16 * EPS, atol=0)
    # a beat of the wrong sign gives a NEGATIVE signed range (not clipped); the magnitude form cannot see the sign
    assert dr.range_from_beat_signed(+100.0, S) < 0
    assert np.array_equal(dr.observed_real_frequency(np.array([-3.0, 3.0])), np.array([3.0, 3.0]))
    assert dr.iq_line_frequency(-7.0) == -7.0


def test_sawtooth_coupling_bias_sign_and_value():
    """R_apparent - R = -c f_D/(2 S) = + c v/(lambda S): a RECEDING target looks farther on an up-ramp."""
    S, lam, R = 25.25e9, C0 / 2.1475e9, 10.0
    for v in (+0.5, -0.5, 0.0):
        fD = -2 * v / lam
        fb = -2 * S * R / C0 + fD
        Rapp = float(dr.range_from_beat_signed(fb, S))
        bias = dr.range_doppler_coupling_bias(fD, S)
        assert Rapp - R == pytest.approx(bias, abs=1e-9)                                   # float rounding of the sum
        assert bias == pytest.approx(C0 * v / (lam * S), abs=1e-12)
        assert dr.apparent_range_sawtooth(R, fD, S) == pytest.approx(Rapp, abs=1e-9)
    assert dr.range_doppler_coupling_bias(-2 * 0.5 / lam, S) > 0 > dr.range_doppler_coupling_bias(+2 * 0.5 / lam, S)


# ============================================================================ triangle algebra and pairing
def _tri_beats(R, v, S, lam):
    """Independent hand construction with Fractions: f_up = -2SR/c + f_D, f_down = +2SR/c + f_D."""
    fD = -2 * F(v) / F(lam)
    a = 2 * F(S) * F(R) / F(C0)
    return float(-a + fD), float(a + fD), a, fD


@pytest.mark.parametrize("R,v", [(10.0, 0.5), (10.0, -0.5), (80.0, 7.0), (80.0, -7.0), (0.0, 3.0)])
def test_triangle_signed_exact(R, v):
    S, lam = 25.25e9, C0 / 2.1475e9
    fu, fdn, a, fD = _tri_beats(R, v, S, lam)
    e = dr.triangle_signed(fu, fdn, S, lam)
    tol = 16 * EPS * (abs(fu) + abs(fdn)) * C0 / (4 * S)
    assert e.range_m == pytest.approx(R, abs=max(tol, 1e-12)) and e.hypothesis == "signed"
    assert e.doppler_hz == pytest.approx(float(fD), abs=16 * EPS * (abs(fu) + abs(fdn)))
    assert e.velocity_mps == pytest.approx(v, abs=1e-9)
    with pytest.raises(dr.Stage8Refusal) as ei:
        dr.triangle_signed(fu, fdn, -S, lam)                  # the triangle takes the POSITIVE up-ramp slope
    assert ei.value.parameter == "slope_hz_per_s"


@pytest.mark.parametrize("R,v,regime", [(10.0, 0.5, "H1"), (10.0, -0.5, "H1"), (1e-4, -3.0, "H2"), (1e-4, 3.0, "H3"),
                                         (0.0, -3.0, "H2"), (0.0, 3.0, "H3")])
def test_triangle_magnitude_hypotheses_contain_truth(R, v, regime):
    """|f_up|, |f_down| of a real channel: the true hypothesis is H1 while 2SR/c > |f_D|, H2 if f_D > a, H3 if f_D < -a."""
    S, lam = 25.25e9, C0 / 2.1475e9
    fu, fdn, a, fD = _tri_beats(R, v, S, lam)
    truth = {"H1": a > abs(fD), "H2": fD > a, "H3": fD < -a}
    assert truth[regime] and sum(truth.values()) == 1
    hyps = dr.triangle_magnitude_hypotheses(abs(fu), abs(fdn), S, lam)
    names = {h.hypothesis for h in hyps}
    assert regime in names
    tr = [h for h in hyps if h.hypothesis == regime][0]
    assert tr.range_m == pytest.approx(R, abs=1e-6) and tr.velocity_mps == pytest.approx(v, abs=1e-9)
    # H1 alone is what `triangle_from_magnitudes` returns, with its hypothesis label (never silently the right one)
    h1 = dr.triangle_from_magnitudes(abs(fu), abs(fdn), S, lam)
    assert h1.hypothesis == "H1"
    if regime != "H1":
        assert abs(h1.range_m - R) > 1e-3 or abs(h1.velocity_mps - v) > 1e-3        # wrong when the hypothesis fails
    # every listed hypothesis reproduces the observed magnitudes (consistency of the algebra, hand-written)
    for h in hyps:
        aa = 2 * S * h.range_m / C0
        assert h.range_m >= 0
        got = sorted([abs(-aa + h.doppler_hz), abs(aa + h.doppler_hz)])
        assert got == pytest.approx(sorted([abs(fu), abs(fdn)]), rel=1e-9, abs=1e-6)
    # real-channel validity predicate matches the construction
    assert dr.triangle_magnitude_validity(R, float(fD), S) == truth["H1"]


def test_triangle_magnitude_impossible_sign_combination_not_listed():
    """f_up > 0 together with f_down < 0 would need f_D > a and f_D < -a: never produced as a hypothesis."""
    S, lam = 25.25e9, C0 / 2.1475e9
    for p, q in ((5.0, 5.0), (3.0, 8.0), (8.0, 3.0), (0.0, 0.0)):
        for h in dr.triangle_magnitude_hypotheses(p, q, S, lam):
            aa = 2 * S * h.range_m / C0
            fu_, fd_ = -aa + h.doppler_hz, aa + h.doppler_hz
            assert fd_ - fu_ == pytest.approx(2 * aa, abs=1e-6) and aa >= 0
            assert not (fu_ > 1e-9 and fd_ < -1e-9)


def test_pairing_all_candidates_and_rule_declaration():
    S, lam = 25.25e9, C0 / 2.1475e9
    targets = [(10.0, 0.5), (25.0, -2.0), (60.0, 4.0)]
    ups, dns = [], []
    for R, v in targets:
        fu, fdn, _, _ = _tri_beats(R, v, S, lam)
        ups.append(fu)
        dns.append(fdn)
    cands = dr.triangle_pairings(ups, dns, S, lam, form="signed")
    assert len(cands) == 9                                                # ALL N_up x N_down pairs, nothing chosen
    assert {(c.i_up, c.j_down) for c in cands} == {(i, j) for i in range(3) for j in range(3)}
    true_ids = {(i, i) for i in range(3)}
    for c in cands:
        if (c.i_up, c.j_down) in true_ids:
            R, v = targets[c.i_up]
            assert c.range_m == pytest.approx(R, abs=1e-6) and c.velocity_mps == pytest.approx(v, abs=1e-9)
    # without a declared rule: assignments are listed, unique is False even when only one exists
    rep0 = dr.consistent_assignments(cands, 3, 3)
    assert rep0.n_assignments >= 1 and rep0.unique is False and rep0.declared_rule is None
    # ghosts: 3! = 6 matchings among the physical candidates is the upper bound
    assert rep0.n_assignments <= 6
    # a declared rule (v_max) removes physically impossible ghosts; unique only when a single assignment survives
    cands_v = dr.triangle_pairings(ups, dns, S, lam, form="signed", v_max_mps=4.5, r_max_m=100.0)
    rep1 = dr.consistent_assignments(cands_v, 3, 3, declared_rule="r<=100 m, |v|<=4.5 m/s")
    assert rep1.n_assignments <= rep0.n_assignments
    assert rep1.unique == (rep1.n_assignments == 1) and rep1.declared_rule is not None
    assert tuple(i for i in range(3)) is not None
    # the true matching is always among the consistent assignments
    true_idx = tuple(next(c.index for c in cands_v if (c.i_up, c.j_down) == (i, i)) for i in range(3))
    assert true_idx in rep1.assignments


def test_declared_bounds_filter_candidates_but_keep_them_listed():
    """r_max_m and v_max_mps set `declared_ok` only; every candidate stays in the list with its numbers (nothing hidden)."""
    S, lam = 25.25e9, C0 / 2.1475e9
    tg_ = [(10.0, 0.5), (25.0, -2.0)]
    ups = [_tri_beats(R, v, S, lam)[0] for R, v in tg_]
    dns = [_tri_beats(R, v, S, lam)[1] for R, v in tg_]
    free = dr.triangle_pairings(ups, dns, S, lam)
    cut_r = dr.triangle_pairings(ups, dns, S, lam, r_max_m=15.0)
    cut_v = dr.triangle_pairings(ups, dns, S, lam, v_max_mps=1.0)
    assert len(cut_r) == len(cut_v) == len(free) == 4 and all(c.declared_ok for c in free if c.physical)
    for c in cut_r:
        assert c.declared_ok == (c.physical and c.range_m <= 15.0)
    for c in cut_v:
        assert c.declared_ok == (c.physical and abs(c.velocity_mps) <= 1.0)
    assert [c.range_m for c in cut_r] == [c.range_m for c in free]
    # the 25 m target cannot be assigned under r_max = 15 m, the 10 m target alone cannot cover both up peaks
    assert dr.consistent_assignments(cut_r, 2, 2, declared_rule="r<=15 m").n_assignments == 0
    with pytest.raises(dr.Stage8Refusal) as ei:
        dr.triangle_pairings(ups, dns, S, lam, r_max_m=-1.0)
    assert ei.value.parameter == "r_max_m"
    with pytest.raises(dr.Stage8Refusal) as ei:
        dr.triangle_pairings(ups, dns, S, lam, v_max_mps=0.0)
    assert ei.value.parameter == "v_max_mps"


def test_pairing_ambiguity_is_reported_not_resolved():
    """Two targets whose swapped pairing is also physical: both assignments survive, unique False even with a rule."""
    S, lam = 25.25e9, C0 / 2.1475e9
    ups, dns = [], []
    for R, v in ((20.0, 0.5), (20.2, 0.4)):
        fu, fdn, _, _ = _tri_beats(R, v, S, lam)
        ups.append(fu)
        dns.append(fdn)
    cands = dr.triangle_pairings(ups, dns, S, lam, form="signed", v_max_mps=5.0, r_max_m=100.0)
    rep = dr.consistent_assignments(cands, 2, 2, declared_rule="r<=100 m, |v|<=5 m/s")
    assert rep.n_assignments == 2 and rep.unique is False
    # a single target: one candidate, one assignment, but NO unique claim without a declared rule
    c1 = dr.triangle_pairings(ups[:1], dns[:1], S, lam)
    r1 = dr.consistent_assignments(c1, 1, 1)
    assert r1.n_assignments == 1 and r1.unique is False
    assert dr.consistent_assignments(dr.triangle_pairings(ups[:1], dns[:1], S, lam, r_max_m=50.0), 1, 1,
                                     declared_rule="r<=50 m").unique is True


def test_pairing_magnitude_form_lists_hypotheses_and_unequal_counts():
    S, lam = 25.25e9, C0 / 2.1475e9
    fu, fdn, _, _ = _tri_beats(10.0, 0.5, S, lam)
    cands = dr.triangle_pairings([abs(fu)], [abs(fdn), 1234.0], S, lam, form="magnitude")
    assert len(cands) >= 2 and {c.j_down for c in cands} == {0, 1}
    assert {c.hypothesis for c in cands} >= {"H1"}
    rep = dr.consistent_assignments(cands, 1, 2)
    assert rep.n_assignments == len(cands)                    # one up peak: every candidate is its own matching
    with pytest.raises(dr.Stage8Refusal) as ei:
        dr.triangle_pairings([-1.0], [1.0], S, lam, form="magnitude")
    assert ei.value.parameter == "up_hz"
    with pytest.raises(dr.Stage8Refusal) as ei:
        dr.triangle_pairings([1.0], [1.0], S, lam, form="polar")
    assert ei.value.parameter == "form"


# ============================================================================ resolution and limits
def test_resolution_formulas():
    S, B, Tc = 25.25e9, 505e6, 20e-3
    assert S == B / Tc
    assert dr.range_resolution(S, Tc) == pytest.approx(C0 / (2 * B), rel=16 * EPS)           # = c/(2B) at T_obs = T_c
    assert dr.range_resolution(-S, Tc / 4) == pytest.approx(4 * C0 / (2 * B), rel=16 * EPS)    # 1/T_obs spacing mapped
    assert dr.range_resolution_bandwidth(B) == pytest.approx(0.296824, abs=5e-7)              # EXAMPLE 505 MHz: 29.68 cm
    lam, M, T = C0 / 2.1475e9, 128, 20e-3
    assert dr.velocity_resolution(lam, M, T) == pytest.approx(lam / (2 * M * T), rel=16 * EPS)
    # consistency: a Doppler-bin spacing 1/(M T) is lambda/2 in velocity
    assert dr.velocity_resolution(lam, M, T) == pytest.approx(abs(dr.velocity_from_doppler(1 / (M * T), lam)), rel=16 * EPS)


def test_beat_band_and_max_range():
    fs, S = 1.0e6, 25.25e9
    assert tuple(dr.beat_band_hz(fs, iq=False)) == (0.0, fs / 2, False)
    assert tuple(dr.beat_band_hz(fs, iq=True)) == (-fs / 2, fs / 2, True)
    for sgn in (+1, -1):
        r = dr.max_range(fs, sgn * S, iq=True)
        assert r.range_m == pytest.approx(C0 * fs / (4 * S), rel=16 * EPS) and r.sign_observable is True
        assert dr.beat_frequency(r.range_m, 0.0, sgn * S, 0.1) == pytest.approx(-sgn * fs / 2, rel=1e-9)   # reaches the band edge
        assert dr.max_range(fs, sgn * S, iq=False).range_m == r.range_m                      # same number, no sign
    assert dr.max_range(fs, S, iq=False).sign_observable is False
    # with a Doppler shift the usable span moves: R_max = c (f_s/2 + sgn(S) f_D)/(2|S|)
    fD = 40e3
    r = dr.max_range(fs, S, iq=True, doppler_hz=fD).range_m
    assert -2 * S * r / C0 + fD == pytest.approx(-fs / 2, rel=1e-9)
    r = dr.max_range(fs, -S, iq=True, doppler_hz=fD).range_m
    assert +2 * S * r / C0 + fD == pytest.approx(+fs / 2, rel=1e-9)
    with pytest.raises(dr.Stage8Refusal) as ei:
        dr.max_range(fs, S, iq=True, doppler_hz=-0.6 * fs)
    assert ei.value.parameter == "doppler_hz"


def test_slow_time_and_doppler_nyquist():
    lam, T = C0 / 2.1475e9, 20e-3
    vmax = dr.doppler_nyquist_velocity(lam, T)
    assert vmax == pytest.approx(lam / (4 * T), rel=16 * EPS)
    assert dr.max_unambiguous_doppler_hz(T) == pytest.approx(25.0, rel=16 * EPS)
    assert abs(dr.velocity_from_doppler(dr.max_unambiguous_doppler_hz(T), lam)) == pytest.approx(vmax, rel=16 * EPS)
    # phase increment -4 pi v T / lambda; at v = +v_max (receding) it is -pi, at -v_max +pi
    assert dr.slow_time_phase_increment(vmax, T, lam) == pytest.approx(-math.pi, rel=1e-12)
    assert dr.slow_time_phase_increment(-vmax, T, lam) == pytest.approx(+math.pi, rel=1e-12)
    v = 0.5
    assert dr.slow_time_phase_increment(v, T, lam) == pytest.approx(-4 * math.pi * v * T / lam, rel=16 * EPS)
    assert dr.slow_time_phase_increment(v, T, lam) == pytest.approx(
        2 * math.pi * dr.doppler_from_velocity(v, lam) * T, rel=16 * EPS)                  # 2 pi f_D T_rep
    # inverse inside the unambiguous interval; refusal outside; aliases listed, none preferred
    assert dr.velocity_from_phase_increment(dr.slow_time_phase_increment(v, T, lam), T, lam) == pytest.approx(v, rel=1e-12)
    over = dr.slow_time_phase_increment(1.5 * vmax, T, lam)                                # |.| = 1.5 pi
    with pytest.raises(dr.Stage8Refusal) as ei:
        dr.velocity_from_phase_increment(over, T, lam)
    assert ei.value.parameter == "dphi_rad"
    w = dr.wrap_phase(over)
    assert w == pytest.approx(over + 2 * math.pi, rel=1e-12) and -math.pi < w <= math.pi
    va = dr.velocity_aliases(dr.velocity_from_phase_increment(w, T, lam), T, lam, k_max=1)
    assert len(va) == 3 and np.any(np.isclose(va, 1.5 * vmax, rtol=1e-9)) and np.allclose(np.diff(va), 2 * vmax)
    assert dr.wrap_phase(math.pi) == math.pi and dr.wrap_phase(-math.pi) == math.pi


def test_range_migration_indicator():
    lam, T, M = C0 / 2.1475e9, 20e-3, 128
    cell = C0 / (2 * 505e6)
    assert dr.range_migration_m(0.5, M, T) == pytest.approx(0.5 * M * T, rel=16 * EPS)
    assert dr.range_migration_m(-0.5, M, T) == dr.range_migration_m(0.5, M, T)             # magnitude
    assert dr.range_migration_ratio(0.5, M, T, cell) == pytest.approx(0.5 * 128 * 0.02 / cell, rel=16 * EPS)
    assert dr.range_migration_ratio(0.5, M, T, cell) > 1.0 > dr.range_migration_ratio(0.5, 8, T, cell)


# ============================================================================ refusals name the parameter
@pytest.mark.parametrize("call,param", [
    (lambda: dr.wavelength(0.0), "f_hz"),
    (lambda: dr.wavelength(float("nan")), "f_hz"),
    (lambda: dr.wavelength(True), "f_hz"),
    (lambda: dr.wavelength(1e9 + 1j), "f_hz"),
    (lambda: dr.wavelength(1e9, c=-1.0), "c_mps"),
    (lambda: dr.beat_frequency(10.0, 0.0, 0.0, 0.1), "slope_hz_per_s"),
    (lambda: dr.beat_frequency(-1.0, 0.0, 1e9, 0.1), "range_m"),
    (lambda: dr.beat_frequency_exact(10.0, C0, 2e9, 1e9), "velocity_mps"),
    (lambda: dr.doppler_exact(-C0, 2e9), "velocity_mps"),
    (lambda: dr.range_from_beat_magnitude(-1.0, 1e9), "f_b_abs_hz"),
    (lambda: dr.range_resolution(1e9, 0.0), "t_obs_s"),
    (lambda: dr.max_range(1e6, 1e9, iq="yes"), "iq"),
    (lambda: dr.velocity_aliases(1.0, 1e-2, 0.1, k_max=-1), "k_max"),
    (lambda: dr.range_migration_ratio(1.0, 10, 1e-2, 0.0), "range_cell_m"),
    (lambda: dr.consistent_assignments([], 0, 1), "n_up"),
])
def test_refusals_name_the_parameter(call, param):
    with pytest.raises(dr.Stage8Refusal) as ei:
        call()
    assert ei.value.parameter == param and isinstance(ei.value, ValueError)


# ============================================================================ THE INDEPENDENT SIGNED TEST (Stage 5 output)
def _frac_mean(t):
    return sum((F(float(x)) for x in t), F(0)) / len(t)


def _oracle_beat(w, n_rep, t_mid, R_ref, v, down):
    """O1: exact signed beat f_b = f_echo - f_TX [Hz] at the reception instant t_mid (Fraction), Stage 3.3 'exact' delay model.
    The waveform is a linear segment: up ramp f(t) = f0 + S x, down ramp f(t) = f0 + B - S (x - Tc), x = t - n T_rep."""
    cfg = w.cfg
    f0, B, Tc, Trep = F(cfg.f0), F(cfg.B), F(cfg.Tc), F(w.T_rep)
    S = B / Tc
    x = t_mid - n_rep * Trep
    s_sig = -S if down else S                                     # signed slope of the segment
    f_t = (f0 + B - S * (x - Tc)) if down else (f0 + S * x)       # transmit frequency at the reception instant
    c = F(C0)
    v = F(v)
    R_t = F(R_ref) + v * t_mid                                    # R(t) = R_ref + v (t - t_ref), t_ref = 0
    tau = 2 * R_t / (c + v)                                       # exact round-trip delay
    f_old = f_t - s_sig * tau                                     # transmit frequency at t - tau (same segment)
    kappa = (c - v) / (c + v)                                     # time-scale factor of the echo
    f_b = kappa * f_old - f_t
    return f_b, R_t, f_t, s_sig, tau, f_old


def _measure(w, R_ref, v, t_start, window_s=10.4e-3):
    """Signed frequency of the Stage 5 I/Q beat by the slope of the unwrapped phase (independent of the code under test).
    Sampling rate: 8 samples per period of the stationary beat 2 S R/c (plus 20 Hz for the Doppler), so the unwrapped
    phase step is < pi (no aliasing: an earlier draft at fs = 13.5 kHz aliased the 6.7 kHz beat of R = 40 m)."""
    fs = 8.0 * (2.0 * (w.cfg.B / w.cfg.Tc) * R_ref / C0 + 20.0)
    n = int(round(window_s * fs))
    t = t_start + np.arange(n) / fs
    r4, r = T5._mixiq(w, [TS(R_ref, v, np.exp(0.4j))], t, IDEAL)
    assert not np.any(r.in_transition) and not np.any(r4.uncertain)
    z = np.asarray(r.complex_difference_v)
    ph = np.unwrap(np.angle(z))
    tm = float(np.mean(t))
    dt = t - tm
    slope = float(np.sum(dt * (ph - ph.mean())) / np.sum(dt * dt)) / (2 * math.pi)      # least squares, closed form
    # DERIVED tolerance of the slope: a per-sample phase error d_k <= asin(e/|z|) <= (pi/2) e/|z| (e = Stage 5 complex
    # difference bound), and |sum dt_k d_k| / sum dt_k^2 <= max d * sum|dt_k| / sum dt_k^2. The phase of the exact
    # model is quadratic in t, so the symmetric least-squares slope equals the derivative at the window centre EXACTLY.
    e = float(np.max(np.asarray(r.complex_difference_error_bound_v)))
    dmax = (math.pi / 2) * e / float(np.min(np.abs(z)))
    tol = dmax * float(np.sum(np.abs(dt)) / np.sum(dt * dt)) / (2 * math.pi)
    return slope, tol, t, z


def _agrees(measured, predicted, tol):
    return abs(measured - predicted) <= tol


CASES = [   # (waveform, label, down ramp?, n_rep index, window start offset inside its ramp)
    (SAW, "sawtooth up", False),
    (TRI, "triangle up", False),
    (TRI, "triangle down", True),
]


@pytest.mark.parametrize("w,label,down", CASES, ids=[c[1] for c in CASES])
@pytest.mark.parametrize("v", [+0.5, -0.5, 0.0])
@pytest.mark.parametrize("R", [10.0, 40.0])
def test_signed_beat_of_stage5_output_matches_conventions(w, label, down, v, R):
    n_rep = 3
    t_start = n_rep * w.T_rep + (w.cfg.Tc if down else 0.0) + 2e-3          # 2 ms inside the segment, window 10.4 ms
    slope, tol, t, z = _measure(w, R, v, t_start)
    t_mid = _frac_mean(t)
    fb_ex, R_t, f_t, s_sig, tau, f_old = _oracle_beat(w, n_rep, t_mid, R, v, down)
    S = float(F(w.cfg.B) / F(w.cfg.Tc))
    assert float(s_sig) == (-S if down else S)

    # (1) the Stage 5 output follows the exact rational model: sign AND value, to the derived fit tolerance
    assert _agrees(slope, float(fb_ex), tol), (slope, float(fb_ex), tol)
    assert tol < 1e-2                                          # the test discriminates: Doppler is 7.16 Hz, tol << that

    # (2) the first-order convention of dsp_radar (instantaneous wavelength): the difference to the exact value is, for the
    #     closed form derived in the module docs, EXACTLY  2 f v^2/(c(c+v)) + 2 S R (3 c v + v^2)/(c (c+v)^2)  (algebra)
    lam_inst = dr.wavelength(float(f_t))
    first = float(dr.beat_frequency(float(R_t), v, float(s_sig), lam_inst))
    c_, v_ = F(C0), F(v)
    dev = 2 * f_t * v_ ** 2 / (c_ * (c_ + v_)) + 2 * s_sig * R_t * (3 * c_ * v_ + v_ ** 2) / (c_ * (c_ + v_) ** 2)
    assert float(fb_ex) - first == pytest.approx(float(dev), abs=64 * EPS * abs(first) + 1e-12)
    assert _agrees(slope, first, tol + abs(float(dev)) + 64 * EPS * abs(first))

    # (3) exact function of dsp_radar against the exact rational oracle
    ex_fn = float(dr.beat_frequency_exact(float(R_t), v, float(f_t), float(s_sig)))
    assert ex_fn == pytest.approx(float(fb_ex), rel=1e-9)               # float cancellation of kappa f - f: DERIVED below
    #     |kappa f_old - f_t| loses ~ eps f_t absolute: tolerance eps*f_t*4 on the absolute value
    assert abs(ex_fn - float(fb_ex)) <= 8 * EPS * float(f_t)

    # (4) the I/Q line is at +f_b (IQ_LINE_SIGN) and a REAL channel cannot see the sign
    assert dr.iq_line_frequency(slope) == dr.IQ_LINE_SIGN * slope
    assert np.sign(slope) == -np.sign(float(s_sig))          # |S tau| >= 1.6 kHz >> |f_D| <= 7.2 Hz: the ramp sign decides
    # (5) range from the signed beat: apparent range equals R + coupling bias (sawtooth/up ramp algebra), with signed S
    Rapp = float(dr.range_from_beat_signed(slope, float(s_sig)))
    fD_ex = float(-(2 * F(v) / (c_ + F(v))) * f_old)
    bias = float(dr.range_doppler_coupling_bias(fD_ex, float(s_sig)))
    # R_app = -c f_b/(2 S_sig), f_b = -S tau + f_D  =>  R_app = c tau/2 - c f_D/(2 S_sig) with tau the exact delay
    assert Rapp == pytest.approx(float(C0 * tau / 2) + bias, abs=C0 * tol / (2 * S) + 1e-9)

    # (6) NEGATIVE CONTROLS: flipped conventions must disagree with the measurement by far more than the tolerance
    st = float(s_sig * tau)                                  # S tau (signed slope times exact delay)
    wrong = [-float(fb_ex),                                  # overall sign of f_b flipped
             +st + float(fD_ex)]                             # slope sign flipped: f_b = +S tau + f_D
    if v != 0.0:
        wrong.append(-st - float(fD_ex))                     # Doppler sign flipped: f_b = -S tau - f_D
        wrong.append(first - 2 * (first - (-st)))            # the same flip written through the dsp_radar first-order value
        assert abs(slope - wrong[2]) > 1000 * tol            # the Doppler flip (14 Hz) is far above the fit tolerance
    for w_ in wrong:
        assert not _agrees(slope, w_, 100 * tol), (label, slope, w_)


def test_signed_negative_control_would_fail_if_stage5_convention_flipped():
    """If z were conjugated (the opposite quadrature convention) the measured sign would flip and the exact-oracle
    agreement would fail: this pins IQ_LINE_SIGN = +1 against the Stage 5 output."""
    w, v, R = SAW, 0.5, 10.0
    t_start = 3 * w.T_rep + 2e-3
    slope, tol, t, z = _measure(w, R, v, t_start)
    fb_ex = float(_oracle_beat(w, 3, _frac_mean(t), R, v, False)[0])
    assert _agrees(slope, fb_ex, tol)
    ph = np.unwrap(np.angle(np.conj(z)))                       # the opposite convention
    dt = t - t.mean()
    slope_conj = float(np.sum(dt * (ph - ph.mean())) / np.sum(dt * dt)) / (2 * math.pi)
    assert not _agrees(slope_conj, fb_ex, 100 * tol) and slope_conj == pytest.approx(-slope, rel=1e-12)


@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_signed_triangle_combination_on_stage5_output(v):
    """Up window and down window of the Stage 5 triangle: f_up < 0 < f_down for R > 0, and dsp_radar.triangle_signed
    recovers range and the SIGN of the Doppler. DERIVED tolerance: the two windows are 20 ms apart, so R(t) moves by
    v dt and the Doppler is taken at two different transmit frequencies (f_D = -2 v f/c); with f_D,d - f_D,u =
    -2 v (f_d - f_u)/c (|f_d - f_u| <= B) the triangle range differs from the mean window range by c |f_D,d - f_D,u|/(4 S)
    <= |v| B/(2 S) = |v| T_c/2, and the Doppler differs from the centre-carrier value by <= |v| B / c."""
    w, R, n_rep = TRI, 40.0, 3
    S = w.cfg.B / w.cfg.Tc
    t_up = n_rep * w.T_rep + 2e-3
    t_dn = n_rep * w.T_rep + w.cfg.Tc + 2e-3
    s_up, tol_u, tu, _ = _measure(w, R, v, t_up)
    s_dn, tol_d, td, _ = _measure(w, R, v, t_dn)
    assert s_up < 0 < s_dn
    lam_c = dr.wavelength(w.cfg.f0 + w.cfg.B / 2)
    e = dr.triangle_signed(s_up, s_dn, S, lam_c)
    R_mid = R + v * 0.5 * (float(tu.mean()) + float(td.mean()))
    assert abs(e.range_m - R_mid) <= abs(v) * w.cfg.Tc / 2 + C0 * (tol_u + tol_d) / (4 * S) + 1e-9
    assert np.sign(e.doppler_hz) == -np.sign(v)                              # approaching -> positive Doppler
    assert abs(e.doppler_hz - dr.doppler_from_velocity(v, lam_c)) <= abs(v) * w.cfg.B / C0 + (tol_u + tol_d) / 2 + 1e-6
    assert np.sign(e.velocity_mps) == np.sign(v)
    # magnitude form (real channel) under H1 gives the same numbers: both ramps have f_up < 0 < f_down here
    m = dr.triangle_from_magnitudes(abs(s_up), abs(s_dn), S, lam_c)
    assert m.range_m == pytest.approx(e.range_m, rel=1e-12) and m.doppler_hz == pytest.approx(e.doppler_hz, rel=1e-9, abs=1e-9)


def test_stage5_independent_check_is_not_circular():
    """The measurement helper uses only numpy; the module under test is not imported by it (static check of the source)."""
    import inspect
    src = inspect.getsource(_measure)
    assert "dr." not in src and "dsp_radar" not in src and "fft" not in src.lower()



# ============================================================================ FIX PASS R-02: triangle algebra of a MOVING target
@pytest.mark.parametrize("v", [+3.0, -3.0, 0.5])
@pytest.mark.parametrize("f0,B,tc", [(2.1475e9, 505e6, 20e-3), (1.0e3, 4.0e3, 10e-3)])
def test_r02_triangle_algebra_of_a_moving_target_carries_f0_over_fc(v, f0, B, tc):
    """First-order beats of a target at R at the up-window instant that has moved to R + v dt at the down window (dt = T_c, windows at the same relative
    position), typed independently: f_up = -S tau_u + f_D, f_down = +S tau_d + f_D, tau = 2R/c, f_D = -2 v / lambda, lambda = c / f_c, f_c = f0 + B/2.
    Then (f_up + f_down)/2 = f_D + S v dt / c = f_D (1 - lambda S dt/(2c)) = f_D f0/f_c EXACTLY (algebra: lambda S T_c/(2c) = B/(2 f_c)): the Doppler of the
    carrier f0, and v = -lambda f_D / 2 reads v f0/f_c (0.895 lab-like, 0.333 scaled scene); the range is the range at the MEAN time, R + v dt/2.
    The signed algebra itself is exact (R, f_D below equal the typed values); only the interpretation carries the factor."""
    c = C0 if f0 > 1e6 else 1000.0
    fc = f0 + B / 2.0
    lam = c / fc
    s = B / tc
    r0, dt = (40.0 if f0 > 1e6 else 1.0), tc
    f_d = -2.0 * v / lam
    f_up = -s * (2.0 * r0 / c) + f_d
    f_dn = +s * (2.0 * (r0 + v * dt) / c) + f_d
    e = dr.triangle_signed(f_up, f_dn, s, lam, c)
    assert e.range_m == pytest.approx(r0 + v * dt / 2.0, rel=1e-12)
    assert e.doppler_hz == pytest.approx(f_d * (1.0 - lam * s * dt / (2.0 * c)), rel=1e-12, abs=1e-12)
    assert e.doppler_hz == pytest.approx(f_d * f0 / fc, rel=1e-12, abs=1e-12) and e.velocity_mps == pytest.approx(v * f0 / fc, rel=1e-12)
    assert abs(e.velocity_mps - v) >= 0.05 * abs(v)                                                    # a visible 10 % (lab) / 67 % (scaled) effect
    doc = dr.triangle_signed.__doc__ + dr.__doc__
    assert "f_0 / f_c" in doc and "1 - lambda S dt / (2 c)" in doc and "TRIANGLE WITH MOTION" in doc
