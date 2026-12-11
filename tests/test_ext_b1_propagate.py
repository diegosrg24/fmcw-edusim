"""PB1 -- an oscillating target on a sawtooth / triangle / SFCW carrier THROUGH an IF chain (ext_if.propagate(..., oscillating_swept='derived')) against the
INDEPENDENT oracle of tests/test_ext_b1_common.py: the exact beat input from the retarded-time root (solved there), the exact LTI response of the scipy
analog designs (analytic state space, expm, input jumps exact). SYNTHETIC; every chain, scene and gain is an EXAMPLE, laboratory values UNKNOWN; only the
0.2 Hz oscillation frequency is the researcher's case.

Acceptance criterion of the module output (DERIVED, stated once): |y_module - y_exact| <= output_error_bound_v (the propagator's DERIVED_CONDITIONAL
bound, input-sample error EXCLUDED, NOT_EVALUATED by E3b) + h1 (h / refine)^2 K / 8 (the FOH error of the ORACLE grid with the declared curvature)
+ 1e-9 max|y| (EMPIRICAL: rounding of expm and of the E5 input samples, observed ~1e-12 max|y|). The bound must also be informative (not vacuous).
"""
import dataclasses
import math

import numpy as np
import pytest

import test_ext_b1_common as B
import test_ext_e5_common as C5
import test_ext_e6_common as E
from fmcwsim import ext_if as ei
from fmcwsim import ext_if_swept as ifs
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import motion_scene as ms
from fmcwsim import waveform as wf

EPS = B.EPS
LP4 = flt.design("butterworth", 4, 1500.0)
CH_LP = cas.IFChain(lpf=LP4)
CH_HP = cas.IFChain(hpf=flt.design("butterworth", 1, 100.0, kind="highpass"), lpf=flt.design("butterworth", 2, 1500.0), gain_v=2.0)
CH_3S = cas.IFChain(hpf=flt.design("butterworth", 1, 100.0, kind="highpass"), lpf=flt.design("butterworth", 2, 2000.0), gain_v=2.0,
                    post=(flt.design("bessel", 2, 3000.0),))
TOL = {"sawtooth": 0.5, "triangle": 0.2, "sfcw": 1.0}
REFINE = 4


def check_against_oracle(cfg, r, kind, model, chain, tol, *, branch=None, settling_policy="flag", frac_bound=0.2, **pkw):
    """Propagate and compare with the exact LTI response of the exact input. Returns (p, y_module, y_oracle, ok)."""
    p = ei.propagate(r, chain, output_tolerance_v=tol, oscillating_swept="derived", settling_policy=settling_policy, **pkw)
    scn = B.scene_of(cfg, r, kind, model)
    t = np.asarray(r.t_s)
    if branch is not None:
        scn = scn.branch(branch, cfg)
    bk = "real" if branch is None else branch
    o = p.outputs[bk]
    ch = p.chains[bk]
    J = B.jump_instants(scn, t[0], t[-1])
    nodes, jmp, idx = B.dense_nodes(t, REFINE, J)
    ul, ur = B.exact_input(scn, nodes, jmp)
    yo = B.oracle_response(ch, nodes, ul, ur, idx)
    ym = np.asarray(o.output_v)
    ok = ~np.asarray(o.masked)
    d = p.declared[bk]
    h = np.diff(t)
    foh_or = o.norms.h1_sp_upper * (h.max() / REFINE) ** 2 * np.max(d.curvature_v_per_s2) / 8.0
    dev = np.abs(ym[ok] - yo[ok])
    allow = np.asarray(o.output_error_bound_v)[ok] + foh_or + 1e-9 * np.max(np.abs(yo))
    assert ok.sum() >= 0.99 * t.size
    assert np.all(dev <= allow), (kind, model, float(np.max(dev - allow)))
    assert np.max(np.asarray(o.output_error_bound_v)[ok]) <= frac_bound * np.max(np.abs(yo[ok]))          # informative, not vacuous
    return p, ym, yo, ok


# ====================================================================================================== chains and families (sawtooth)
FAMILIES = {"rc": flt.design("rc", 1, 1500.0), "butterworth": LP4, "chebyshev1": flt.design("chebyshev1", 3, 1500.0, ripple_db=1.0),
            "bessel": flt.design("bessel", 4, 1500.0)}


@pytest.mark.parametrize("family", list(FAMILIES))
def test_sawtooth_with_idle_through_every_1_section_low_pass_family(family):
    cfg, r = B.run_scene("sawtooth", "vco")                                                     # example_scaled sawtooth: T_idle = 2.25 ms
    p, ym, yo, ok = check_against_oracle(cfg, r, "sawtooth", "vco", cas.IFChain(lpf=FAMILIES[family]), 2.0)
    assert p.bound_status == "DERIVED_CONDITIONAL" and p.waveform_kind == "sawtooth" and p.label == "SYNTHETIC"
    assert p.declared["real"].terms["input_error_bound_v"].startswith("NOT_EVALUATED by E3b")
    assert p.declared["real"].oscillating_rows[0]["waveform"] == "sawtooth"


@pytest.mark.parametrize("kind,model", [("sawtooth", "vco"), ("triangle", "vco"), ("sfcw", "coherent")])
@pytest.mark.parametrize("chain", [CH_HP, CH_3S], ids=["hp-gain-lp", "three-sections"])
def test_ac_coupled_and_three_section_chains_from_rest(kind, model, chain):
    cfg, r = B.run_scene(kind, model)
    p, ym, yo, ok = check_against_oracle(cfg, r, kind, model, chain, 2.0 * TOL[kind])
    o = p.outputs["real"]
    assert o.initial_state_mode == "rest" and bool(o.warm_up[0])                                         # start-up transient flagged by the accepted indicator
    assert np.max(np.abs(yo[:20])) > 0.0                                                                   # and the exact response is not zero there


def test_sawtooth_without_idle_time():
    wave = wf.make_waveform(wf.ChirpConfig(f0=1.0e3, B=4.0e3, Tc=10.0e-3, T_idle=0.0, waveform="sawtooth", K_v=1.0e3, V0=0.0))
    cfg, r = B.run_scene("sawtooth", "vco", wave=wave)
    assert cfg.scene.waveform.cfg.T_idle == 0.0
    check_against_oracle(cfg, r, "sawtooth", "vco", CH_LP, 1.0)


def test_sawtooth_reset_phase_model_has_a_phase_jump_at_every_boundary():
    cfg, r = B.run_scene("sawtooth", "reset")
    p, ym, yo, ok = check_against_oracle(cfg, r, "sawtooth", "reset", CH_LP, 1.0)
    assert p.outputs["real"].cell_counts["split"] >= 4


@pytest.mark.parametrize("model", ["continuous", "coherent", "reset"])
def test_sfcw_three_phase_models_with_a_dwell_that_makes_them_differ(model):
    wave = wf.example_sfcw_scaled(2.5e-3)                                                       # f0 T = 2.5, df T = 1.25: the three conventions differ
    cfg, r = B.run_scene("sfcw", model, wave=wave, n=14000)
    p, ym, yo, ok = check_against_oracle(cfg, r, "sfcw", model, CH_LP, 2.0)
    assert p.waveform_kind == "sfcw" and set(p.dwells) == {"real"} and len(p.dwells["real"]) >= 8


def test_the_three_sfcw_conventions_give_different_inputs_here():
    ys = []
    for model in ("continuous", "coherent", "reset"):
        cfg, r = B.run_scene("sfcw", model, wave=wf.example_sfcw_scaled(2.5e-3), n=3000)
        ys.append(np.asarray(r.if_signal_v))
    assert min(np.max(np.abs(ys[i] - ys[j])) for i, j in ((0, 1), (0, 2), (1, 2))) > 0.1 * np.max(np.abs(ys[0]))


# ====================================================================================================== amplitude of the oscillation, acceleration
@pytest.mark.parametrize("kind,model", [("sawtooth", "vco"), ("triangle", "vco"), ("sfcw", "coherent")])
@pytest.mark.parametrize("name,spec,tol", [("small", dict(R=0.5, x=0.01, f=0.2, ph=0.3), 2.0), ("large", dict(R=0.5, x=0.4, f=0.2, ph=0.3), 4.0)],
                         ids=["excursion-0.13rad", "excursion-5rad"])
def test_phase_excursion_small_and_large_relative_to_pi(kind, model, name, spec, tol):
    cfg, r = B.run_scene(kind, model, spec=B.osc_spec(**spec))
    p, ym, yo, ok = check_against_oracle(cfg, r, kind, model, CH_LP, tol)
    lam = B.C_S / 1.0e3
    assert (4.0 * math.pi * spec["x"] / lam < 1.0) == (name == "small")


@pytest.mark.parametrize("kind,model,tol", [("sawtooth", "vco", 4.0), ("triangle", "vco", 4.0), ("sfcw", "coherent", 4.0)])
def test_accelerated_scaled_case_with_large_beta(kind, model, tol):
    """beta_max = |v|max / c = 0.30 (120 Hz, 0.4 m: |v|max = 302 m/s, |a|max = 2.3e5 m/s^2 at c = 1000 m/s): the (1 - beta)^-1..-5 factors are exercised."""
    cfg, r = B.run_scene(kind, model, spec=B.osc_spec(0.5, 0.4, 120.0, 0.7))
    scn = B.scene_of(cfg, r, kind, model)
    assert scn.o.beta_m > 0.3
    # |y| reaches ~200 V near the closest range (R_lo = 0.1 m); the bound is checked relative to it
    check_against_oracle(cfg, r, kind, model, CH_LP, tol, frac_bound=0.2)


@pytest.mark.parametrize("kind,model,tol", [("sawtooth", "vco", 2.0), ("triangle", "vco", 2.0), ("sfcw", "coherent", 4.0)])
def test_constant_gain_antenna_adds_the_frequency_factor_to_the_amplitude_rate(kind, model, tol):
    from fmcwsim import receiver as rx
    ant = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_gain")
    cfg, r = B.run_scene(kind, model, ant=ant)
    p, ym, yo, ok = check_against_oracle(cfg, r, kind, model, CH_LP, tol)
    row = p.declared["real"].oscillating_rows[0]
    assert row["p"] == 1 and row["r"] > 0.04
    if kind != "sfcw":
        assert row["g1"] > 100.0 and row["r"] > 100.0                                          # p g1 ~ (S kappa^2) / (kappa f_min) ~ 400 / s (a chirp changes f_echo)


# ====================================================================================================== I/Q
@pytest.mark.parametrize("kind,model", [("sawtooth", "vco"), ("triangle", "vco"), ("sfcw", "coherent")])
def test_iq_branches_each_equal_the_exact_response_with_mismatched_chains(kind, model):
    cfg, r = B.run_scene(kind, model, iq=C5.IQ_BAD)
    t = np.asarray(r.t_s)
    p = ei.propagate(r, CH_LP, chain_q=CH_HP, output_tolerance_v=2.0 * TOL[kind], oscillating_swept="derived", settling_policy="flag")
    assert set(p.outputs) == {"I", "Q"} and p.bound_status == "DERIVED_CONDITIONAL"
    base = B.scene_of(cfg, r, kind, model)
    ys = {}
    for bk in ("I", "Q"):
        scn = base.branch(bk, cfg)
        # the independent branch description reproduces the E5 branch samples (I: + gamma, Q: (1 + eps), LO phase theta_LO + pi/2 + phi_e, + kappa)
        e5 = np.asarray(r.i_signal_v if bk == "I" else r.q_signal_v)
        ok5 = np.isfinite(e5)
        assert np.max(np.abs(scn.u(t)[ok5] - e5[ok5])) <= 1e-9 * np.max(np.abs(e5[ok5]))
        o = p.outputs[bk]
        J = B.jump_instants(scn, t[0], t[-1])
        nodes, jmp, idx = B.dense_nodes(t, REFINE, J)
        ul, ur = B.exact_input(scn, nodes, jmp)
        yo = B.oracle_response(p.chains[bk], nodes, ul, ur, idx)
        ok = ~np.asarray(o.masked)
        foh = o.norms.h1_sp_upper * (np.diff(t).max() / REFINE) ** 2 * np.max(p.declared[bk].curvature_v_per_s2) / 8.0
        assert np.all(np.abs(np.asarray(o.output_v)[ok] - yo[ok]) <= np.asarray(o.output_error_bound_v)[ok] + foh + 1e-9 * np.max(np.abs(yo)))
        ys[bk] = np.asarray(o.output_v)
        d = p.declared[bk]
        assert d.offset_v == (C5.IQ_BAD.dc_offset_i_v if bk == "I" else C5.IQ_BAD.dc_offset_q_v)
    # I and Q declared sups differ by the gain error on the oscillating row (k = 1 + eps on Q)
    A = p.declared["I"].oscillating_rows[0]["A_hat"]
    assert p.declared["I"].input_sup_v == pytest.approx(A + abs(C5.IQ_BAD.dc_offset_i_v), rel=1e-12)
    assert p.declared["Q"].input_sup_v == pytest.approx((1.0 + C5.IQ_BAD.gain_error) * A + abs(C5.IQ_BAD.dc_offset_q_v), rel=1e-12)
    ch = p.channels()
    ok = ~ch.masked
    assert np.allclose(ch.output_z_v[ok], ys["I"][ok] + 1j * ys["Q"][ok], rtol=0.0, atol=0.0)


# ====================================================================================================== masked transition samples, start-up transient
def aligned_wave():
    return wf.make_waveform(wf.ChirpConfig(f0=1.0e3, B=4.0e3, Tc=10.0e-3, T_idle=0.0, waveform="sawtooth", K_v=1.0e3, V0=0.0))


def test_samples_on_a_segment_boundary_are_masked_never_interpolated():
    """No delays and a grid that puts samples ON the repetition boundaries: E3b / E5 mark them uncertain (NaN); the propagator bridges them with the
    declared hold / cut rule, masks the output there (NaN), and the remaining outputs still enclose the exact response."""
    n = 4097
    dt = 0.01 / 2048.0
    cfg = B.scaled_cfg("sawtooth", [B.osc_spec()], wave=aligned_wave(), delays=False)
    r = em.simulate(cfg, dt * np.arange(n))
    unc = np.asarray(r.uncertain)
    assert unc.sum() >= 2 and np.all(np.isnan(np.asarray(r.if_signal_v)[unc]))
    p, ym, yo, ok = check_against_oracle(cfg, r, "sawtooth", "vco", CH_LP, 2.0)
    o = p.outputs["real"]
    assert np.array_equal(np.asarray(o.masked), unc) and np.all(np.isnan(ym[unc])) and o.cell_counts["bridge"] >= 1
    assert np.all(np.isfinite(ym[~unc]))                                                      # masked stays masked; nothing else is lost


def test_startup_transient_warm_up_marks_where_the_rest_start_differs_from_the_steady_response():
    """The 'rest' start is the response to an input that is ZERO before t_0; warm_up = t < t_0 + tau_mem with U tail(tau_mem) <= eps. The oracle
    started 60 ms EARLIER on the same exact input (steady state at t_0) differs from the rest-start output by <= eps + the bounds outside warm_up."""
    cfg, r = B.run_scene("triangle", "vco")
    eps = 0.05
    CH_HP = cas.IFChain(hpf=flt.design("butterworth", 1, 300.0, kind="highpass"), lpf=flt.design("butterworth", 2, 1500.0), gain_v=2.0)   # tau_hp = 0.53 ms
    p = ei.propagate(r, CH_HP, output_tolerance_v=0.5, oscillating_swept="derived", warm_up_epsilon_v=eps)
    scn = B.scene_of(cfg, r, "triangle", "vco")
    t = np.asarray(r.t_s)
    h = t[1] - t[0]
    pre = np.arange(int(0.06 / (h * 2.0)), 0, -1) * (-h * 2.0) + t[0]                         # 60 ms at half the record step, ending before t_0
    tt = np.concatenate([pre, t])
    J = B.jump_instants(scn, tt[0], tt[-1])
    nodes, jmp, idx = B.dense_nodes(tt, 2, J)
    ul, ur = B.exact_input(scn, nodes, jmp)
    y_steady = B.oracle_response(CH_HP, nodes, ul, ur, idx)[pre.size:]
    o = p.outputs["real"]
    ym = np.asarray(o.output_v)
    ok = ~np.asarray(o.masked)
    warm = np.asarray(o.warm_up)
    assert warm[0] and not warm[-1] and 3 < warm.sum() < 0.7 * t.size
    foh = o.norms.h1_sp_upper * (h / 2.0) ** 2 * np.max(p.declared["real"].curvature_v_per_s2) / 8.0
    far = ok & ~warm
    assert np.all(np.abs(ym[far] - y_steady[far]) <= eps + np.asarray(o.output_error_bound_v)[far] + foh + 1e-9 * np.max(np.abs(y_steady)))
    near = ok & warm
    assert np.max(np.abs(ym[near] - y_steady[near])) > eps                                    # the transient is real and large at the start (not vacuous)


# ====================================================================================================== lab-class (2.1475 GHz, 505 MHz, 20 ms; 0.2 Hz, 3 mm at 1.5 m)
def test_lab_class_sawtooth_difference_channel_through_a_low_pass():
    """Lab-class sweep with the researcher's 0.2 Hz oscillation (EXAMPLE 1.5 m / 3 mm): beat |S D| ~ 252.7 Hz. The RF-rate carrier is never sampled: the
    exact beat is the repetition-local difference formulation (same-segment quadratic phase difference) in the oracle. 0.5 s at 40 kHz (20000 samples)."""
    cfg = C5.cfgx(C5.SAW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "vco", mixer=C5.MIX_MULT)
    t = 0.0123 + np.arange(20000) / 40000.0                                                    # 0.5 s; the grid is ALIGNED with the 20 ms repetitions
    r = em.simulate(cfg, t)
    assert r.uncertain.sum() >= 10                                                             # samples on the boundaries are masked (bridged by the propagator)
    assert np.nanmin(r.beat_frequency_hz) < -252.0 and np.nanmax(r.beat_frequency_hz) > -253.5
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 1000.0))
    p, ym, yo, ok = check_against_oracle(cfg, r, "sawtooth", "vco", chain, 0.1, frac_bound=0.3)
    d = p.declared["real"]
    row = d.oscillating_rows[0]
    assert row["omega_out"] / B.TWO_PI == pytest.approx(253.0, abs=1.0) and row["D_max_s"] < 1.1e-8
    assert len(row["transitions"]) >= 24 and p.bound_status == "DERIVED_CONDITIONAL"
    assert p.outputs["real"].cell_counts["bridge"] >= 10                                       # the masked boundary samples are bridged with the OUT Lipschitz (run-span rule)
    assert np.nanmax(np.abs(p.outputs["real"].output_v)) > 0.05                                # a real signal, not noise floor


def test_lab_class_sfcw_coherent_dwell_staircase_through_a_low_pass():
    """Lab-class SFCW (f0 = 2.1475 GHz, df = 5.05 MHz, N = 100, T_step = 0.2 ms), 'coherent': the per-dwell level is cos(2 pi f_k D(t) + const) with D from
    the retarded time (Doppler of the 0.2 Hz motion only); 40 kHz sampling, 0.2 s. The dwell is NOT settled by the chain (flagged, never refused here)."""
    cfg = C5.cfgx(C5.SFCW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "coherent", mixer=C5.MIX_MULT)
    t = 0.01237 + np.arange(8000) / 40000.0                                                    # not aligned with the 0.2 ms dwells (no masked samples)
    r = em.simulate(cfg, t)
    assert r.uncertain.sum() == 0
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 4000.0))
    # the E5 samples of a 'coherent' SFCW at 2.1 GHz carry the Stage 1 phase rounding ~ eps |phi| ~ 5e-8 rad (|phi| ~ 2.5e8 rad within a repetition): the
    # input-sample error is NOT_EVALUATED by E3b, so the accepted propagator REFUSES the record (declared curvature contradicted by the noise-like second
    # difference) unless the caller ASSUMES a bound. Here the assumption is EMPIRICAL: twice the largest |E5 sample - exact input| observed against
    # the oracle (whose same-dwell phase f_k D is exact), i.e. an assumed input-sample error, labelled as such by the module.
    with pytest.raises(ValueError) as ex0:
        ei.propagate(r, chain, output_tolerance_v=0.5, oscillating_swept="derived", settling_policy="flag")
    assert ex0.value.details["reason"] == "declaration_contradicted" and ex0.value.details["argument"] == "curvature_v_per_s2"
    scn0 = B.scene_of(cfg, r, "sfcw", "coherent")
    u5 = np.asarray(r.if_signal_v)
    fin = np.isfinite(u5)
    e_obs = float(np.max(np.abs(scn0.u(t)[fin] - u5[fin])))
    assert 1e-10 < e_obs < 1e-6                                                                # the rounding noise of the E5 input is real and small
    e_in = 2.0 * e_obs
    p, ym, yo, ok = check_against_oracle(cfg, r, "sfcw", "coherent", chain, 0.5, frac_bound=0.5, input_error_bound_v=e_in)
    assert "caller's ASSUMED value" in p.declared["real"].terms["input_error_bound_v"] and p.declared["real"].input_error_bound_v == e_in
    # settling guard of the dwell: a 100 Hz chain (tau = 1.6 ms >> 20 us = 10 % of the dwell) is REFUSED by name, 'flag' lets it through
    slow = cas.IFChain(lpf=flt.design("butterworth", 2, 100.0))
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.propagate(r, slow, output_tolerance_v=0.01, oscillating_swept="derived", input_error_bound_v=e_in)
    assert ex.value.parameter == "settling"


# ====================================================================================================== SFCW dwell records and settling guard
def test_sfcw_dwell_records_have_no_dc_prediction_for_an_oscillating_row_and_settling_is_guarded():
    cfg, r = B.run_scene("sfcw", "coherent", wave=wf.example_sfcw_scaled(2.5e-3), n=14000)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.propagate(r, CH_LP, output_tolerance_v=2.0, oscillating_swept="derived")           # slow chain: t_set > 0.1 T_step
    assert ex.value.parameter == "settling"
    fast = cas.IFChain(lpf=E.LP_FAST)                                                          # 100 kHz, order 3
    p = ei.propagate(r, fast, output_tolerance_v=2.0, oscillating_swept="derived")
    assert p.settling_short is True and p.settling_time_s <= 0.1 * 2.5e-3
    recs = p.dwells["real"]
    settled = [d for d in recs if d.settled]
    assert len(settled) >= 8
    scn = B.scene_of(cfg, r, "sfcw", "coherent")
    o = p.outputs["real"]
    t = np.asarray(r.t_s)
    for d in settled:
        assert d.dc_level is False and math.isnan(d.predicted_output_v) and d.branch == "real"
        # the dwell window excludes the transition intervals of the OSCILLATING row (longest piece of the LO dwell minus the merged intervals)
        assert not any(z > d.window_start_s and a < d.window_end_s for a, z in p.declared["real"].oscillating_rows[0]["transitions"])
        k = int(np.argmin(np.abs(t - d.level_instant_s)))
        assert np.asarray(o.output_v)[k] == d.output_v and np.asarray(p.declared["real"].u_v)[k] == d.level_v
        # PB1-R1 (fix pass): the constant-level settling bound is NOT derived for a drifting (Doppler-modulated) level: NOT_EVALUATED (NaN), with the reason;
        # the earlier EMPIRICAL slack '+ 0.05 |level| + 0.05' hid that the field was a bound outside its derivation (see the next test)
        assert math.isnan(d.settling_bound_v) and d.settling_bound_note.startswith("NOT_EVALUATED") and "Doppler-modulated" in d.settling_bound_note
        assert math.isfinite(d.output_error_bound_v) and math.isfinite(d.output_v) and math.isfinite(d.level_v)
        # what IS bounded: the propagator output at the level instant against the exact LTI response of the exact input (E6 DERIVED_CONDITIONAL bound)
        # is covered by check_against_oracle in the other tests of this file; the dwell level itself is the declared input at that instant
        ex_level = float(scn.u(np.array([t[k]]))[0])
        assert math.isfinite(ex_level)


def test_constant_level_settling_bound_is_not_a_bound_for_a_drifting_dwell_level_and_stays_finite_for_a_static_scene():
    """Why PB1-R1 sets settling_bound_v to NaN for an oscillating row (DERIVED argument + counter-example against the independent oracle):
    |y - H(0) b| <= output_error_bound + 2 U tail(t_level - t_window_start) presumes an input equal to a constant b after the window start. For the
    oscillating scene below (80 Hz, 20 cm, scaled c = 1000 m/s, so f_D varies over the dwell) the independent exact level (B.scene_of) drifts inside the
    dwell and the chain lags it by group delay x level' (not a settling transient): the constant-level formula, evaluated here from the accepted
    chain norms as it WOULD be, is violated in at least one settled dwell. (A violation is the evidence that the field must not be reported as a bound.)
    The same field of a STATIC scene (constant level; the E6 meaning) stays finite and carries the DERIVED note."""
    import cmath
    wave = wf.example_sfcw_scaled(2.5e-3)
    cfg, r = B.run_scene("sfcw", "coherent", wave=wave, spec=B.osc_spec(0.8, 0.2, 80.0, 0.4, 0.7 * cmath.exp(0.5j), 2.0), n=28000, dt=E.DT / 2)
    fast = cas.IFChain(lpf=E.LP_FAST)
    p = ei.propagate(r, fast, output_tolerance_v=20.0, oscillating_swept="derived", noise="exclude")
    o = p.outputs["real"]
    scn = B.scene_of(cfg, r, "sfcw", "coherent")
    t = np.asarray(r.t_s)
    H0 = float(cas.chain_response(fast, [0.0]).h[0].real)
    U = p.declared["real"].input_sup_v
    settled = [d for d in p.dwells["real"] if d.settled]
    assert len(settled) >= 8
    worst = 0.0
    for d in settled:
        assert math.isnan(d.settling_bound_v) and d.settling_bound_note.startswith("NOT_EVALUATED")
        k = int(np.argmin(np.abs(t - d.level_instant_s)))
        err = abs(d.output_v - H0 * float(scn.u(np.array([t[k]]))[0]))
        formula = d.output_error_bound_v + 2.0 * U * float(o.norms.tail(d.level_instant_s - d.window_start_s))
        worst = max(worst, err - formula)
    assert worst > 0.0, "the constant-level formula was not violated: the NaN of PB1-R1 would no longer be justified by this scene (re-examine)"
    # static scene: the accepted meaning of the field (constant level), finite and derived
    cfg0, r0 = B.run_scene("sfcw", "coherent", wave=wave, specs=[C5.MS(C5.CV(0.6, 0.0), 0.7, 1.0)], n=14000)
    p0 = ei.propagate(r0, fast, output_tolerance_v=2.0, settling_policy="flag")
    st = [d for d in p0.dwells["real"] if d.settled]
    assert len(st) >= 8
    assert all(math.isfinite(d.settling_bound_v) and d.settling_bound_note.startswith("DERIVED") and d.dc_level for d in st)


def test_periodic_start_of_an_oscillating_swept_scene_is_refused_by_name_and_never_flagged_as_verified():
    """PB1-R2 / PB1-D7: initial_state='periodic' presumes a T-periodic input; an oscillating sawtooth / triangle / SFCW row is periodic only if the
    oscillation period is a multiple of the repetition period (40 Hz -> 25 ms = 2.04 T_rep here: it is NOT), and the periodic seam of a chirped
    carrier has no derivation / oracle: REFUSED with parameter 'initial_state' on every swept waveform. 'rest' still works; without the opt-in the
    E6 refusal ('waveform') comes first."""
    for kind in ("sawtooth", "triangle"):
        cfg, r = B.run_scene(kind, spec=B.osc_spec(0.8, 0.2, 40.0, 0.4), n=4000)
        chain = cas.IFChain(lpf=flt.design("butterworth", 2, 5000.0))
        with pytest.raises(ei.ExtIFRefusal) as ex:
            ei.propagate(r, chain, output_tolerance_v=1.0e4, oscillating_swept="derived", initial_state="periodic", period_s=12.25e-3, settling_policy="flag")
        assert ex.value.parameter == "initial_state" and "PB1-D7" in str(ex.value)
        with pytest.raises(ei.ExtIFRefusal) as ex2:
            ei.propagate(r, chain, output_tolerance_v=1.0e4, initial_state="periodic", period_s=12.25e-3)
        assert ex2.value.parameter == "waveform"
        p = ei.propagate(r, chain, output_tolerance_v=1.0e4, oscillating_swept="derived", settling_policy="flag")
        assert p.bound_status == "DERIVED_CONDITIONAL"
    cfg, r = B.run_scene("sfcw", "coherent", wave=wf.example_sfcw_scaled(2.5e-3), n=14000)
    with pytest.raises(ei.ExtIFRefusal) as ex3:
        ei.propagate(r, cas.IFChain(lpf=E.LP_FAST), output_tolerance_v=2.0, oscillating_swept="derived", initial_state="periodic", period_s=1.0)
    assert ex3.value.parameter == "initial_state"
    # the oscillating CW row (0.2 Hz, T = 5 s: exactly periodic, verified E6 start) is NOT refused, and its bound status is unchanged by PB1
    case, cfgc, rc = E.lab_result(T=15.0, dt=0.025, phase_rad=0.8, range_mean_m=150.0, A_in=1.0e4)
    pc = ei.propagate(rc, cas.IFChain(lpf=E.LP2), output_tolerance_v=1e-4, initial_state="periodic", period_s=5.0)
    assert pc.waveform_kind == "cw" and pc.bound_status == "DERIVED_CONDITIONAL"


# ====================================================================================================== noise
def test_noise_realization_is_filtered_by_linearity_never_certified_and_excluded_on_request():
    from fmcwsim import receiver as rx
    sc = ms.MotionSceneConfig(E.scaled_waveform("sawtooth"), C5.TXC, C5.ANT, 0.3, (B.osc_spec(),), phase_model="vco", c=B.C_S)
    mk = lambda seed: em.ExtendedMixerConfig(sc, rx.ReceiveAntennaConfig(10.0, 3000.0, "constant_aperture"), C5.MIX_MULT, chain=C5.EX_CHAIN,
                                             stage4_noise=C5.noise_cfg(400.0, fc=3000.0), noise=em.NoiseInsertion("rf", seed, stage4_budget=True))
    t = C5.uniform_t(2 ** 13, 4.0e4)
    r = em.simulate(mk(7), t)
    assert r.if_noise_v is not None and np.max(np.abs(r.if_noise_v)) > 0.0
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 5000.0))
    pf = ei.propagate(r, chain, output_tolerance_v=50.0, oscillating_swept="derived", settling_policy="flag", noise="filter")
    px = ei.propagate(r, chain, output_tolerance_v=50.0, oscillating_swept="derived", settling_policy="flag", noise="exclude")
    of, ox = pf.outputs["real"], px.outputs["real"]
    # the SIGNAL output and its bound do not depend on the noise policy (the noise is a separate realization)
    assert np.array_equal(np.asarray(of.output_v), np.asarray(ox.output_v), equal_nan=True)
    assert np.array_equal(np.asarray(of.output_error_bound_v), np.asarray(ox.output_error_bound_v))
    assert pf.noise_status.startswith("NOT_CERTIFIED") and px.noise_status.startswith("EXCLUDED") and pf.e5_noise_present
    tot, sig, nz = np.asarray(pf.total_output["real"]), np.asarray(of.output_v), np.asarray(pf.noise_output["real"])
    fin = np.isfinite(tot)
    assert fin.sum() > 0.9 * t.size and np.allclose(tot[fin], sig[fin] + nz[fin], rtol=0.0, atol=4.0 * EPS * np.max(np.abs(tot[fin])))
    assert np.max(np.abs(nz[np.isfinite(nz)])) > 0.0
    # the noisy view is the E5 total input; the default view is the noise-free signal and says so; the excluded run refuses the noisy view
    assert pf.channels(noise=True).noise_included and not pf.channels().noise_included and pf.channels().noise_omitted
    assert np.allclose(pf.channels(noise=True).input_v[np.isfinite(pf.channels(noise=True).input_v)], np.asarray(r.if_v)[np.isfinite(pf.channels(noise=True).input_v)],
                       rtol=0.0, atol=4.0 * EPS * np.nanmax(np.abs(r.if_v)))      # nanmax: r.if_v has NaN at uncertain samples (a NaN atol made this check exact-equality-only)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        px.channels(noise=True)
    assert ex.value.parameter == "noise"
    # the bound of the signal output still encloses the exact response in the noisy scene
    scn = B.scene_of(mk(7), r, "sawtooth", "vco")
    J = B.jump_instants(scn, t[0], t[-1])
    nodes, jmp, idx = B.dense_nodes(t, 4, J)
    ul, ur = B.exact_input(scn, nodes, jmp)
    yo = B.oracle_response(chain, nodes, ul, ur, idx)
    ok = ~np.asarray(of.masked)
    foh = of.norms.h1_sp_upper * (np.diff(t).max() / 4.0) ** 2 * np.max(pf.declared["real"].curvature_v_per_s2) / 8.0
    assert np.all(np.abs(sig[ok] - yo[ok]) <= np.asarray(of.output_error_bound_v)[ok] + foh + 1e-9 * np.max(np.abs(yo)))


# ====================================================================================================== estimator rule and result pattern
def test_estimator_input_is_the_signal_only_view_and_never_holds_the_trajectory():
    cfg, r = B.run_scene("sawtooth", "vco")
    p = ei.propagate(r, CH_LP, output_tolerance_v=1.0, oscillating_swept="derived")
    ch = p.channels()
    ms.reject_ground_truth(ch)                                                                 # the accepted shallow guard accepts the signal-only view
    names = {f.name for f in dataclasses.fields(ch)}
    assert not names & {"scene", "config", "trajectory", "targets", "ground_truth", "displacement_m", "velocity_mps"}
    # an estimate from the view equals the estimate from a view rebuilt from bare arrays: it cannot depend on any simulation object
    bare = dataclasses.replace(ch, chain_description=tuple(ch.chain_description))
    w = (0.004, 0.0095)
    e1 = ei.estimate_beat(ch, window_s=w, f_bracket_hz=(300.0, 700.0))
    e2 = ei.estimate_beat(bare, window_s=w, f_bracket_hz=(300.0, 700.0))
    assert e1.f_hz == e2.f_hz
    # and it recovers the exact mean beat of the oracle in that window to the resolution 1 / T_obs
    scn = B.scene_of(cfg, r, "sawtooth", "vco")
    tt = np.linspace(w[0], w[1], 2001)
    D, t_lo, t_tx, fe, Rr, same = scn.parts(tt)
    f_exact = float(np.mean(np.abs(scn.w.freq(t_lo) - fe)))
    assert abs(e1.f_hz - f_exact) <= 1.0 / (w[1] - w[0])


def test_results_are_read_only_labelled_and_state_their_basis():
    cfg, r = B.run_scene("triangle", "vco")
    p = ei.propagate(r, CH_LP, output_tolerance_v=1.0, oscillating_swept="derived")
    d = p.declared["real"]
    assert p.label == "SYNTHETIC" and d.label == "SYNTHETIC" and d.status == "DERIVED_CONDITIONAL"
    for a in (d.t_s, d.u_v, d.input_lipschitz_v_per_s, d.curvature_v_per_s2, d.uncertain):
        assert not a.flags.writeable
    assert "PB1" in d.derivation and d.rows[-1] == "d:osc0"
    assert "ext_if_swept" in d.terms["input_sup_v"] and d.terms["boundaries"].find("forward retarded-time") >= 0
    assert "EXCLUDES the input-sample error" in p.bound_terms["output_error_bound_v"]
    row = d.oscillating_rows[0]
    assert isinstance(row["transitions"], tuple) and all(len(x) == 2 for x in row["transitions"])
    assert ifs.BASIS.startswith("DERIVED_CONDITIONAL") and ifs.describe()["mode_default"] == "refuse"
    # the caller may add an ASSUMED input-sample error: it enters the declared input, the status stays conditional
    p2 = ei.propagate(r, CH_LP, output_tolerance_v=1.0, oscillating_swept="derived", input_error_bound_v=1e-9)
    assert p2.declared["real"].input_error_bound_v == 1e-9 and p2.bound_status == "DERIVED_CONDITIONAL"


