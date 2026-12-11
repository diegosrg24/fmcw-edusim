"""PB6b -- the PERIODIC START of an oscillating swept / stepped scene through the IF chain (ext_if.propagate(..., oscillating_swept='derived',
initial_state='periodic', period_s=T_p)) against the INDEPENDENT oracle of tests/test_ext_b6b_common.py: the exact beat input (retarded-time root solved in the
oracle), the exact LTI response of the scipy analog designs started in the PERIODIC STEADY STATE x_0 = (I - expm(A T_p))^-1 x_rest(T_p) (jumps exact).
SYNTHETIC; every chain, scene and gain is an EXAMPLE; laboratory values UNKNOWN; only the 0.2 Hz oscillation is the researcher's case.

Acceptance criterion (DERIVED, stated once in test_ext_b6b_common.check_periodic): |y_module - y_exact| <= output_error_bound_v (the accepted periodic-start bound,
DERIVED_CONDITIONAL: input-sample error EXCLUDED, NOT_EVALUATED by E3b) + h1 (h / refine)^2 K / 8 (the FOH error of the ORACLE grid) + 1e-9 max|y| (EMPIRICAL:
rounding of expm and of the E5 samples); the bound must be informative (<= frac_bound max|y|).
"""
import dataclasses
import math

import numpy as np
import pytest

import test_ext_b1_common as B
import test_ext_b6b_common as K
import test_ext_e5_common as C5
from fmcwsim import ext_if as ei
from fmcwsim import ext_if_swept as ifs
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import motion_scene as ms

EPS = B.EPS


# ====================================================================================================== waveforms, chains
@pytest.mark.parametrize("chain,name", [(K.CH_LP, "lowpass4"), (K.CH_HP, "hpf-gain-lpf"), (K.CH_3S, "three-sections")])
def test_sawtooth_with_idle_through_one_and_three_section_chains(chain, name):
    cfg, r, T_p, kind, model = K.case("saw_idle", N=1, M=1)
    c = K.check_periodic(cfg, r, kind, model, chain, T_p, 50.0, frac_bound=0.35)
    p = c["p"]
    assert p.bound_status == "DERIVED_CONDITIONAL" and p.waveform_kind == "sawtooth" and p.label == "SYNTHETIC"
    assert isinstance(p.periodic_start, ifs.PeriodicStart) and p.periodic_start.n_repetitions == 1
    assert p.declared["real"].terms["input_error_bound_v"].startswith("NOT_EVALUATED by E3b")
    assert c["o"].periodic_details["period_s"] == pytest.approx(T_p, rel=1e-14)
    # the exact steady state is T_p-periodic: the oracle response over the second period repeats the first (rounding only)
    yo, m = c["yo"], c["m"]
    assert np.max(np.abs(yo[m:2 * m] - yo[:m])) <= 1e-9 * np.max(np.abs(yo))


def test_the_periodic_start_is_not_the_rest_start_and_needs_no_warm_up():
    """The AC-coupled chain has a start-up transient from rest (exact response from rest differs from the steady state by a large fraction of the peak at
    the first samples); the periodic start is the steady state itself: warm_up is False everywhere and the first sample equals the oracle's steady state."""
    cfg, r, T_p, kind, model = K.case("saw_idle", N=1, M=1)
    c = K.check_periodic(cfg, r, kind, model, K.CH_HP, T_p, 50.0, frac_bound=0.35)
    rest = ei.propagate(r, K.CH_HP, output_tolerance_v=50.0, oscillating_swept="derived")
    assert rest.periodic_start is None and rest.outputs["real"].initial_state_mode == "rest" and rest.outputs["real"].warm_up[0]
    ok = c["ok"]
    yr = np.asarray(rest.outputs["real"].output_v)
    assert np.max(np.abs(yr[:200][ok[:200]] - c["yo"][:200][ok[:200]])) > 0.2 * np.max(np.abs(c["yo"]))      # the rest start is far from the steady state
    assert np.max(np.abs(c["ym"][:200][ok[:200]] - c["yo"][:200][ok[:200]])) <= 0.35 * np.max(np.abs(c["yo"]))
    assert not np.any(c["o"].warm_up)


def test_sawtooth_with_idle_three_repetitions_two_oscillations():
    """f_m T_rep = 2/3: the oscillation period is 1.5 T_rep; T_p = 3 T_rep = 2 T_m is the common period (M = 2): neither the repetition nor the oscillation
    alone is a period of the input."""
    cfg, r, T_p, kind, model = K.case("saw_idle", N=3, M=2, n_periods=1)
    c = K.check_periodic(cfg, r, kind, model, K.CH_HP, T_p, 50.0, frac_bound=0.5)
    v = c["p"].periodic_start
    assert v.n_repetitions == 3 and v.oscillation[0]["cycles"] == 2
    # the input is NOT T_rep-periodic: the periodic start with T_rep is refused (C2: f_m T_rep = 2/3)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ei.propagate(r, K.CH_HP, output_tolerance_v=50.0, oscillating_swept="derived", initial_state="periodic", period_s=T_p / 3.0)
    assert ex.value.condition == "oscillation_commensurate" and ex.value.parameter == "initial_state"
    # a multiple of the common period is accepted too (6 T_rep = 4 oscillations; the record contains t_0 + 6 T_rep only if long enough)
    cfg2, r2, T2, _, _ = K.case("saw_idle", N=3, M=2, n_periods=2)
    p6 = ei.propagate(r2, K.CH_HP, output_tolerance_v=50.0, oscillating_swept="derived", initial_state="periodic", period_s=2.0 * T2)
    assert p6.periodic_start.n_repetitions == 6 and p6.periodic_start.oscillation[0]["cycles"] == 4


@pytest.mark.parametrize("name,N,M,chain,tol,fb", [("saw_noidle", 1, 1, K.CH_HP, 50.0, 0.4), ("saw_reset", 1, 1, K.CH_LP, 50.0, 0.4),
                                                  ("triangle", 1, 1, K.CH_HP, 50.0, 0.4), ("triangle", 2, 3, K.CH_3S, 50.0, 0.5)])
def test_sawtooth_without_idle_reset_phase_and_triangle(name, N, M, chain, tol, fb):
    cfg, r, T_p, kind, model = K.case(name, N=N, M=M, n_periods=2 if N == 1 else 1)
    c = K.check_periodic(cfg, r, kind, model, chain, T_p, tol, frac_bound=fb)
    assert c["p"].periodic_start.phase_model == model and c["p"].periodic_start.waveform_kind == kind
    if name == "saw_reset":
        assert c["o"].cell_counts["split"] >= 2                                               # a phase jump at every boundary: split cells in the past copies too


@pytest.mark.parametrize("name,chain,tol,fb", [("sfcw_coherent", K.CH_LP, 100.0, 0.5), ("sfcw_continuous", K.CH_HP, 100.0, 0.5), ("sfcw_reset", K.CH_3S, 100.0, 0.6)])
def test_sfcw_three_phase_models_one_repetition(name, chain, tol, fb):
    cfg, r, T_p, kind, model = K.case(name, N=1, M=1, n_periods=2)
    c = K.check_periodic(cfg, r, kind, model, chain, T_p, tol, frac_bound=fb)
    p = c["p"]
    assert p.waveform_kind == "sfcw" and p.periodic_start.phase_model == model and len(p.dwells["real"]) >= 8
    assert all(math.isnan(d.settling_bound_v) and not d.dc_level for d in p.dwells["real"])      # PB1-D8 unchanged for the periodic start


def test_sfcw_coherent_with_a_period_of_five_repetitions_makes_the_step_phase_an_integer():
    """df T_rep = 9.2 (not an integer) but df (5 T_rep) = 46: the periodic start with T_p = 5 T_rep is accepted and verified; with T_p = T_rep it is refused (C4)."""
    cfg, r, T_p, kind, model = K.case("sfcw_coherent_2p3", N=5, M=1, n_periods=1)
    c = K.check_periodic(cfg, r, kind, model, K.CH_LP, T_p, 100.0, frac_bound=0.5)
    assert c["p"].periodic_start.sfcw_step_cycles == pytest.approx(46.0)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived", initial_state="periodic", period_s=T_p / 5.0, settling_policy="flag")
    assert ex.value.condition == "oscillation_commensurate"         # f_m T_rep = 1/5 here; C2 fails first
    cfg2, r2, T2, _, _ = K.case("sfcw_coherent_2p3", N=1, M=1, n_periods=1)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ei.propagate(r2, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived", initial_state="periodic", period_s=T2, settling_policy="flag")
    assert ex.value.condition == "sfcw_coherent_phase"


# ====================================================================================================== amplitude of the oscillation, antenna law
@pytest.mark.parametrize("name", ["saw_idle", "triangle", "sfcw_coherent"])
def test_large_phase_excursion_and_large_beta(name):
    """x_r = 0.4 m at R = 0.5 m: the phase excursion is 4 pi x_r / lambda ~ 5 rad (> pi) and R_lo = 0.1 m (amplitude varies 25x over the period)."""
    cfg, r, T_p, kind, model = K.case(name, N=1, M=1, x=0.4, n_periods=2)
    scn = B.scene_of(cfg, r, kind, model)
    assert 4.0 * math.pi * 0.4 / (B.C_S / 1.0e3) > math.pi
    K.check_periodic(cfg, r, kind, model, K.CH_LP, T_p, 400.0, frac_bound=0.5)


@pytest.mark.parametrize("name", ["saw_idle", "sfcw_continuous"])
def test_constant_gain_antenna_adds_the_frequency_factor(name):
    from fmcwsim import receiver as rx
    ant = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_gain")
    cfg, r, T_p, kind, model = K.case(name, N=1, M=1, ant=ant, n_periods=2)
    c = K.check_periodic(cfg, r, kind, model, K.CH_LP, T_p, 100.0, frac_bound=0.5)
    assert c["p"].declared["real"].oscillating_rows[0]["p"] == 1


# ====================================================================================================== I/Q
@pytest.mark.parametrize("name,N,M", [("saw_idle", 1, 1), ("triangle", 1, 1), ("sfcw_coherent", 1, 1)])
def test_iq_branches_each_start_in_their_own_periodic_steady_state(name, N, M):
    """I and Q through DIFFERENT chains (I: low-pass, Q: AC-coupled with gain), the accepted 5.2 mismatch (gain error, phase error, DC offsets): each branch
    against its own oracle; the offsets are constant and so periodic."""
    cfg, r, T_p, kind, model = K.case(name, N=N, M=M, iq=C5.IQ_BAD, n_periods=2)
    res = {}
    for bk in ("I", "Q"):
        res[bk] = K.check_periodic(cfg, r, kind, model, K.CH_LP, T_p, 100.0, branch=bk, frac_bound=0.6, chain_q=K.CH_HP)
    assert res["I"]["p"].architecture == "iq" and set(res["I"]["p"].outputs) == {"I", "Q"} and res["I"]["p"].periodic_start.grid_index > 0
    assert set(res["I"]["p"].periodic_start.record_defect_v) == {"I", "Q"}
    ch = res["I"]["p"].channels()
    assert not np.any(ch.warm_up)


# ====================================================================================================== heterogeneous scenes
def test_heterogeneous_scene_two_oscillations_a_static_target_and_a_zero_velocity_target():
    """Two oscillating targets (f_m T_p = 1 and 2 over the same period), a static target and a constant-velocity target with v = 0: the sum is T_p-periodic."""
    T_rep = 5 * 2.0 ** -9
    extra = [B.osc_spec(R=0.8, x=0.02, f=2.0 / T_rep, ph=1.1, refl=0.6), C5.MS(C5.STATIC(0.65), 0.5, 1.0), C5.MS(C5.CV(0.9, 0.0), 0.4, 1.0)]
    cfg, r, T_p, kind, model = K.case("saw_idle", N=1, M=1, extra_specs=extra, n_periods=2)
    c = K.check_periodic(cfg, r, kind, model, K.CH_HP, T_p, 100.0, multi=True, frac_bound=0.5)
    v = c["p"].periodic_start
    assert [o["cycles"] for o in v.oscillation] == [1, 2] and v.static_rows == 2
    assert len(c["p"].declared["real"].oscillating_rows) == 2


def test_a_moving_target_in_the_scene_refuses_the_periodic_start_but_not_the_rest_start():
    cfg, r, T_p, kind, model = K.case("saw_idle", extra_specs=[C5.MS(C5.CV(0.6, 0.3), 0.7, 1.0)], n_periods=2)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived", initial_state="periodic", period_s=T_p)
    assert ex.value.parameter == "initial_state" and ex.value.condition == "no_moving_row" and "PB1-D7" in str(ex.value)
    p = ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived")
    assert p.periodic_start is None and p.outputs["real"].initial_state_mode == "rest"


# ====================================================================================================== the lab-class sweep, 0.2 Hz
def test_lab_class_sawtooth_researchers_0p2_hz_five_second_period():
    """Lab-class sweep (2.1475 GHz, 505 MHz, 20 ms, EXAMPLE 1.5 m / 3 mm) with the researcher's 0.2 Hz oscillation: f_m T_rep = 1/250, T_p = 5 s = 250
    repetitions = ONE oscillation. The RF carrier is never sampled (difference-channel / repetition-local formulation in E5 and in the oracle). Record: 5 s at
    13 kHz = 65001 samples (<= 2^16: one full oscillation period is needed for the periodic start, so the record cannot be shorter), 260 samples per
    repetition, not aligned with the boundaries (no masked sample)."""
    cfg = C5.cfgx(C5.SAW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "vco", mixer=C5.MIX_MULT)
    t = 0.0123 + np.arange(65001) / 13000.0
    r = em.simulate(cfg, t)
    assert r.uncertain.sum() == 0
    common = ifs.common_period(r)
    assert common.n_repetitions == 250 and common.period_s == pytest.approx(5.0, rel=1e-14)
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 1000.0))
    c = K.check_periodic(cfg, r, "sawtooth", "vco", chain, common.period_s, 5.0, frac_bound=0.5, refine=2)
    p = c["p"]
    assert p.periodic_start.n_repetitions == 250 and p.periodic_start.oscillation[0]["cycles"] == 1 and p.bound_status == "DERIVED_CONDITIONAL"
    assert np.nanmax(np.abs(p.outputs["real"].output_v)) > 0.05
    # the researcher's frequency: the record holds exactly one oscillation period and a periodic extension of it
    assert p.periodic_start.oscillation[0]["frequency_hz"] == pytest.approx(0.2) and p.periodic_start.record_pairs["real"] == 1


# ====================================================================================================== views and estimator rule
def test_signal_only_view_of_a_periodic_result_carries_no_ground_truth_and_estimates_do_not_depend_on_it():
    cfg, r, T_p, kind, model = K.case("saw_idle", N=1, M=1, n_periods=2)
    p = ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived", initial_state="periodic", period_s=T_p)
    ch = p.channels()
    ms.reject_ground_truth(ch)
    names = {f.name for f in dataclasses.fields(ch)}
    assert not names & {"scene", "config", "trajectory", "targets", "ground_truth", "displacement_m", "velocity_mps", "periodic_start"}
    bare = dataclasses.replace(ch, chain_description=tuple(ch.chain_description))
    e1 = ei.estimate_beat(ch, f_bracket_hz=(300.0, 700.0))
    e2 = ei.estimate_beat(bare, f_bracket_hz=(300.0, 700.0))
    assert e1.f_hz == e2.f_hz
    assert not np.any(ch.warm_up) and ch.output_v.shape == r.t_s.shape
    # the verdict is a separate object: altering it (or the E5 ground truth objects) does not change the filtered samples
    p2 = ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived", initial_state="periodic", period_s=T_p)
    assert np.array_equal(np.asarray(p.outputs["real"].output_v), np.asarray(p2.outputs["real"].output_v), equal_nan=True)


def test_defaults_and_other_modes_are_unchanged_by_the_periodic_route():
    """'rest' (default) is bit-identical with and without the module's new code path (no verdict, same outputs); the CW periodic start is the E6 one; a static
    swept scene with the periodic start is not an oscillating swept scene (no verdict, no refusal): all as before PB6b."""
    cfg, r, T_p, kind, model = K.case("saw_idle", N=1, M=1, n_periods=2)
    a = ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived")
    b = ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived", initial_state="rest")
    assert a.periodic_start is None and b.periodic_start is None
    assert np.array_equal(np.asarray(a.outputs["real"].output_v), np.asarray(b.outputs["real"].output_v), equal_nan=True)
    with pytest.raises(ei.ExtIFRefusal) as ex:                                              # without the opt-in the E6 refusal still comes first
        ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, initial_state="periodic", period_s=T_p)
    assert ex.value.parameter == "waveform"
    cfg_s = B.scaled_cfg("sawtooth", [C5.MS(C5.STATIC(0.9), 1.0, 1.0)], wave=K.WAVES["saw_idle"][0](), model="vco")
    rs = em.simulate(cfg_s, K.T0 + 2.0 ** -17 * np.arange(2561))
    ps = ei.propagate(rs, K.CH_LP, output_tolerance_v=100.0, initial_state="periodic", period_s=5 * 2.0 ** -9)
    assert ps.periodic_start is None and ps.outputs["real"].initial_state_mode == "periodic"
    # the oscillating CW row keeps the verified E6 periodic start (no verdict object: the caller's statement)
    import test_ext_e6_common as E
    case, cfgc, rc = E.lab_result(T=15.0, dt=0.025, phase_rad=0.8, range_mean_m=150.0, A_in=1.0e4)
    pc = ei.propagate(rc, cas.IFChain(lpf=E.LP2), output_tolerance_v=1e-4, initial_state="periodic", period_s=5.0)
    assert pc.waveform_kind == "cw" and pc.periodic_start is None


def test_masked_first_period_is_refused_by_the_accepted_propagator_not_interpolated():
    """Samples ON the repetition boundaries (no delays, aligned grid) are masked by E5; the periodic start needs a mask-free first period: the accepted propagator
    refuses ('unsupported_initial_state'); nothing is interpolated or dropped silently. The 'rest' start of the same record runs (PB1)."""
    mk, kind, model, _ = K.WAVES["saw_noidle"]
    w = mk()
    T_rep = float(w.T_rep)
    cfg = B.scaled_cfg("sawtooth", [B.osc_spec(f=1.0 / T_rep)], wave=w, model="vco", delays=False)
    t = (T_rep / 1024.0) * np.arange(2049)
    r = em.simulate(cfg, t)
    assert np.asarray(r.uncertain).sum() >= 2
    with pytest.raises(ValueError) as ex:
        ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived", initial_state="periodic", period_s=T_rep)
    assert ex.value.details["reason"] == "unsupported_initial_state"
    assert ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived").periodic_start is None


def test_noise_realization_is_labelled_under_the_periodic_start():
    from fmcwsim import receiver as rx
    mk, kind, model, _ = K.WAVES["saw_idle"]
    w = mk()
    T_rep = float(w.T_rep)
    sc = ms.MotionSceneConfig(w, C5.TXC, C5.ANT, 0.3, (B.osc_spec(f=1.0 / T_rep),), phase_model="vco", c=B.C_S)
    cfg = em.ExtendedMixerConfig(sc, rx.ReceiveAntennaConfig(10.0, 3000.0, "constant_aperture"), C5.MIX_MULT, chain=C5.EX_CHAIN,
                                 stage4_noise=C5.noise_cfg(400.0, fc=3000.0), noise=em.NoiseInsertion("rf", 7, stage4_budget=True))
    r = em.simulate(cfg, K.T0 + 2.0 ** -17 * np.arange(2560))                                    # the noise realization needs an EVEN number of uniform instants
    assert r.if_noise_v is not None
    p = ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived", initial_state="periodic", period_s=T_rep)
    assert "NOT periodic" in p.noise_status and p.noise_status.startswith("NOT_CERTIFIED") and "PB6b" in p.noise_status
    assert np.all(np.isnan(np.asarray(p.outputs["real"].output_error_bound_v)) == False)             # the signal bound is finite; the noise has none
    pe = ei.propagate(r, K.CH_LP, output_tolerance_v=100.0, oscillating_swept="derived", initial_state="periodic", period_s=T_rep, noise="exclude")
    assert "EXCLUDED" in pe.noise_status and "PB6b" not in pe.noise_status
    # the periodic signal part is the same with and without the noise realization (linearity: the noise is filtered separately)
    assert np.array_equal(np.asarray(p.outputs["real"].output_v), np.asarray(pe.outputs["real"].output_v), equal_nan=True)
