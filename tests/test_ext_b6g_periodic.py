"""PB6g -- the VERIFIED periodic start (PB6b) of an oscillating swept / stepped scene exposed through the orchestrator `ext_chain` (SUPPORT_MATRIX S-OSC-SWEPT-IF-PERIODIC / R-OSC-SWEPT-IF-PERIODIC,
`Scenario` construction, `run`, `propose_period`). SYNTHETIC; every scene, chain and gain is an EXAMPLE; laboratory values are UNKNOWN; only the 0.2 Hz oscillation is the researcher's case.

What is tested (and what is not): the PHYSICS and the numerical correctness of the periodic start are PB6b's (independent oracle: exact input + exact LTI response started from the periodic steady
state x_0 = (I - expm(A T_p))^-1 x_rest(T_p), scipy.linalg.expm). Here that SAME oracle is applied to the E5 result held by an `ext_chain.run` (so the claim 'verified' is re-checked through the
orchestrator for every verified combination: sawtooth with / without idle, 'reset' phase, triangle, SFCW continuous / coherent / reset, real and I/Q with different chains per branch, a
heterogeneous scene, the lab-class 0.2 Hz sweep), the orchestrator output must be BIT-IDENTICAL to the verified `ext_if.propagate` call with the same arguments (routing adds nothing), and every
refusal that must still fire does fire, by name, with the failed condition. Acceptance of the oracle comparison (DERIVED, stated once in tests/test_ext_b6b_common.check_periodic): |y - y_exact| <=
output_error_bound_v + FOH error of the oracle grid + 1e-9 max|y| (EMPIRICAL rounding of expm and of the E5 samples).
"""
import dataclasses

import numpy as np
import pytest

import test_ext_b1_common as B
import test_ext_b4_common as K4
import test_ext_b6b_common as K
import test_ext_e5_common as C5
import test_ext_e9_common as K9
from fmcwsim import adc
from fmcwsim import ext_chain as ec
from fmcwsim import ext_if as ei
from fmcwsim import ext_if_swept as ifs
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt


def scenario(name, cfg, r, T_p, chain, tol, *, chain_q=None, initial_state="periodic", **kw):
    """The Scenario of the PB6b fixture: the nominal grid t0 + k dt (dt = the fixture's step, exactly the E5 grid of `r`), no ADC."""
    dt = K.WAVES[name][3]
    spec = ec.OscSweptIFSpec(chain, chain_q=chain_q, output_tolerance_v=tol, initial_state=initial_state, period_s=T_p, settling_policy="flag", **kw)
    return ec.Scenario(cfg, 1.0 / dt, r.t_s.size, float(r.t_s[0]), "pb6g", None, spec, None)


def through_chain(name, N, M, chain, tol, *, fb, n_periods=2, iq=None, chain_q=None, multi=False, extra_specs=()):
    """Run the scenario through ext_chain.run and compare with (i) the independent PB6b oracle applied to the run's own E5 result and (ii) the verified ext_if.propagate, bit for bit."""
    cfg, r0, T_p, kind, model = K.case(name, N=N, M=M, n_periods=n_periods, iq=iq, extra_specs=extra_specs)
    sc = scenario(name, cfg, r0, T_p, chain, tol, chain_q=chain_q)
    run = ec.run(sc)
    assert run.mixer.t_s.shape == r0.t_s.shape and np.max(np.abs(np.asarray(run.mixer.t_s) - np.asarray(r0.t_s))) <= 4.0 * K.EPS * float(r0.t_s[-1])
    out = {}
    for bk in (("real",) if iq is None else ("I", "Q")):
        # the oracle is evaluated on the E5 result of THIS run (its own time grid); chain_q is passed to propagate exactly as the orchestrator does
        kw = {} if chain_q is None else {"chain_q": chain_q}
        c = K.check_periodic(cfg, run.mixer, kind, model, chain, T_p, tol, branch=None if iq is None else bk, frac_bound=fb, multi=multi, **kw)
        o = run.if_.outputs[bk]
        assert np.array_equal(np.asarray(o.output_v), np.asarray(c["o"].output_v), equal_nan=True)                       # routing adds nothing: bit-identical to ext_if.propagate
        assert np.array_equal(np.asarray(o.output_error_bound_v), np.asarray(c["o"].output_error_bound_v), equal_nan=True)
        assert o.initial_state_mode == "periodic" and not np.any(np.asarray(o.warm_up))
        out[bk] = c
    v = run.if_.periodic_start
    assert isinstance(v, ifs.PeriodicStart) and v.n_repetitions == N and [x["cycles"] for x in v.oscillation][0] == M
    assert run.if_.bound_status == "DERIVED_CONDITIONAL" and run.certified is False and run.status("if").status == "EVALUATED"
    return run, v, out


# ====================================================================================================== verified combinations THROUGH ext_chain
@pytest.mark.parametrize("chain,tol,fb,label", [(K.CH_LP, 50.0, 0.35, "lowpass4"), (K.CH_HP, 50.0, 0.35, "hpf-gain-lpf"), (K.CH_3S, 50.0, 0.35, "three-sections")])
def test_sawtooth_with_idle_one_repetition_one_oscillation_through_one_and_three_section_chains(chain, tol, fb, label):
    run, v, out = through_chain("saw_idle", 1, 1, chain, tol, fb=fb)
    d = out["real"]
    assert np.max(np.asarray(d["bound"])) <= fb * np.max(np.abs(d["yo"][d["ok"]]))                                          # the bound is informative (DERIVED_CONDITIONAL, not vacuous)
    assert v.waveform_kind == "sawtooth" and v.phase_model == "vco" and v.static_rows == 0


def test_sawtooth_with_idle_three_repetitions_two_oscillations_neither_period_alone():
    """f_m T_rep = 2/3: the common period is T_p = 3 T_rep = 2 T_m (the oscillation period is 1.5 T_rep): the period the orchestrator accepts is the one PB6b verified."""
    run, v, out = through_chain("saw_idle", 3, 2, K.CH_HP, 50.0, fb=0.5, n_periods=1)
    assert v.period_s == pytest.approx(3.0 * v.repetition_s, rel=1e-14)


@pytest.mark.parametrize("name,N,M,chain,fb,n_periods", [("saw_noidle", 1, 1, K.CH_HP, 0.4, 2), ("saw_reset", 1, 1, K.CH_LP, 0.4, 2), ("triangle", 2, 3, K.CH_3S, 0.5, 1)])
def test_sawtooth_without_idle_reset_phase_and_triangle(name, N, M, chain, fb, n_periods):
    run, v, out = through_chain(name, N, M, chain, 50.0, fb=fb, n_periods=n_periods)
    assert v.waveform_kind == ("triangle" if name == "triangle" else "sawtooth") and v.phase_model == K.WAVES[name][2]


@pytest.mark.parametrize("name,chain,fb", [("sfcw_coherent", K.CH_LP, 0.5), ("sfcw_continuous", K.CH_HP, 0.5), ("sfcw_reset", K.CH_3S, 0.6)])
def test_sfcw_three_phase_models(name, chain, fb):
    run, v, out = through_chain(name, 1, 1, chain, 100.0, fb=fb)
    assert v.waveform_kind == "sfcw" and v.phase_model == K.WAVES[name][2]
    if name == "sfcw_coherent":
        assert v.sfcw_step_cycles == pytest.approx(round(v.sfcw_step_cycles), abs=1e-9)                 # C4: df T_p is an integer


def test_iq_branches_with_different_chains_each_start_in_their_own_periodic_steady_state():
    """I through a low-pass, Q through an AC-coupled chain with gain (accepted 5.2 mismatch, DC offsets): each branch against its OWN oracle, the orchestrator output bit-identical."""
    run, v, out = through_chain("saw_idle", 1, 1, K.CH_LP, 100.0, fb=0.6, iq=C5.IQ_BAD, chain_q=K.CH_HP)
    assert set(run.if_.outputs) == {"I", "Q"} and set(v.record_defect_v) == {"I", "Q"}
    assert run.if_.chains["I"] is not run.if_.chains["Q"]


def test_heterogeneous_scene_two_oscillations_a_static_target_and_a_zero_velocity_target():
    T_rep = 5 * 2.0 ** -9
    extra = [B.osc_spec(R=0.8, x=0.02, f=2.0 / T_rep, ph=1.1, refl=0.6), C5.MS(C5.STATIC(0.65), 0.5, 1.0), C5.MS(C5.CV(0.9, 0.0), 0.4, 1.0)]
    run, v, out = through_chain("saw_idle", 1, 1, K.CH_HP, 100.0, fb=0.5, multi=True, extra_specs=extra)
    assert [o["cycles"] for o in v.oscillation] == [1, 2] and v.static_rows == 2


# ====================================================================================================== the researcher's 0.2 Hz at lab-class timing
def test_lab_class_sawtooth_0p2_hz_five_second_period_through_the_orchestrator():
    """Lab-class sweep (2.1475 GHz, 505 MHz, 20 ms, EXAMPLE 1.5 m / 3 mm) with the researcher's 0.2 Hz oscillation: `propose_period` finds T_p = 5 s = 250 repetitions = ONE oscillation, the Scenario
    accepts it, and the run is verified against the PB6b oracle. The RF carrier is never sampled (difference-channel / repetition-local formulation). Record: 5 s at 13 kHz = 65001 samples (<= 2^16: the
    periodic start needs the whole oscillation period, so the record cannot be shorter), 260 samples per repetition, not aligned with the boundaries (no masked sample)."""
    cfg = C5.cfgx(C5.SAW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "vco", mixer=C5.MIX_MULT)
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 1000.0))
    probe = ec.Scenario(cfg, 13000.0, 65001, 0.0123, "lab", None, ec.OscSweptIFSpec(chain, output_tolerance_v=5.0, settling_policy="flag"), None)
    prop = ec.propose_period(probe)
    assert isinstance(prop, ifs.CommonPeriod) and prop.n_repetitions == 250 and prop.period_s == pytest.approx(5.0, rel=1e-14) and prop.oscillation_cycles == {0: 1}
    sc = dataclasses.replace(probe, if_spec=ec.OscSweptIFSpec(chain, output_tolerance_v=5.0, settling_policy="flag", initial_state="periodic", period_s=prop.period_s))
    run = ec.run(sc, with_truth=False)
    c = K.check_periodic(cfg, run.mixer, "sawtooth", "vco", chain, prop.period_s, 5.0, frac_bound=0.5, refine=2)
    o = run.if_.outputs["real"]
    assert np.array_equal(np.asarray(o.output_v), np.asarray(c["o"].output_v), equal_nan=True)
    v = run.if_.periodic_start
    assert v.n_repetitions == 250 and v.oscillation[0]["cycles"] == 1 and v.oscillation[0]["frequency_hz"] == pytest.approx(0.2) and v.record_pairs["real"] == 1
    assert not np.any(np.asarray(o.warm_up)) and run.if_.bound_status == "DERIVED_CONDITIONAL" and np.nanmax(np.abs(np.asarray(o.output_v))) > 0.05
    # one repetition is NOT a period of the 0.2 Hz scene: refused at construction, parameter and condition by name
    with pytest.raises(ec.ExtChainRefusal) as ex:
        dataclasses.replace(probe, if_spec=ec.OscSweptIFSpec(chain, output_tolerance_v=5.0, settling_policy="flag", initial_state="periodic", period_s=float(cfg.scene.waveform.T_rep)))
    assert ex.value.parameter == "if_spec.initial_state" and ex.value.condition == "oscillation_commensurate"


# ====================================================================================================== the orchestrator surface
def test_stage_detail_warning_and_certification_state_of_a_periodic_run():
    cfg, r0, T_p, kind, model = K.case("saw_idle", N=1, M=1)
    run = ec.run(scenario("saw_idle", cfg, r0, T_p, K.CH_LP, 50.0))
    d = run.status("if").detail
    assert "PERIODIC START VERIFIED" in d and "S-OSC-SWEPT-IF-PERIODIC" in d and "DERIVED_CONDITIONAL" in d
    w = [x for x in run.warnings if "S-OSC-SWEPT-IF-PERIODIC" in x]
    assert len(w) == 1 and "commensurate scene only" in w[0] and "never certified" in w[0] and "NOT periodic" in w[0]
    assert run.certified is False and any("oscillating row" in x for x in run.certification_reasons)
    # the rest start of the same scene has no verdict and no periodic statement (its warm-up indicator is the accepted one; the epsilon is the 50 V tolerance here, so it is not asserted)
    rest = ec.run(scenario("saw_idle", cfg, r0, None, K.CH_LP, 50.0, initial_state="rest"))
    assert rest.if_.periodic_start is None and rest.if_.outputs["real"].initial_state_mode == "rest" and "PERIODIC" not in rest.status("if").detail
    assert not any("S-OSC-SWEPT-IF-PERIODIC" in x for x in rest.warnings)


def test_the_periodic_run_feeds_the_adc_and_the_digital_record_does_not_depend_on_the_truth():
    """ESTIMATOR RULE: the digital record built from the periodic IF output is bit-identical with the ground truth computed or absent (the truth is computed AFTER the record)."""
    cfg, r0, T_p, kind, model = K.case("saw_idle", N=1, M=1)
    sc = dataclasses.replace(scenario("saw_idle", cfg, r0, T_p, K.CH_LP, 50.0), adc=ec.ADCSpec(adc.ADCConfig(12, 64.0)))
    a, b = ec.run(sc, with_truth=True), ec.run(sc, with_truth=False)
    assert a.truth is not None and b.truth is None and a.record is not None
    assert np.array_equal(np.asarray(a.record.samples), np.asarray(b.record.samples)) and np.array_equal(np.asarray(a.adc.adc_output.codes), np.asarray(b.adc.adc_output.codes))
    assert a.if_.periodic_start is not None and not np.any(np.asarray(a.if_.outputs["real"].warm_up))


def test_propose_period_values_and_scope():
    cfg, r0, T_p, kind, model = K.case("saw_idle", N=3, M=2, n_periods=1)
    p = ec.propose_period(scenario("saw_idle", cfg, r0, T_p, K.CH_LP, 50.0, initial_state="rest"))
    assert p.n_repetitions == 3 and p.period_s == pytest.approx(T_p, rel=1e-14) and p.oscillation_cycles == {0: 2}
    cfgc, r2, T2, _, _ = K.case("sfcw_coherent_2p3", N=5, M=1)                    # df T_rep = 9.2: C4 needs 5 repetitions (df T_p = 46)
    p2 = ec.propose_period(scenario("sfcw_coherent_2p3", cfgc, r2, T2, K.CH_LP, 100.0, initial_state="rest"))
    assert p2.n_repetitions == 5 and p2.sfcw_step_cycles == pytest.approx(46.0, abs=1e-9)
    # a moving row has no period; a CW scene has none (the CW periodic start is the verified E6 one)
    cfgm, rm, Tm, _, _ = K.case("saw_idle", extra_specs=[C5.MS(C5.CV(0.6, 0.3), 0.7, 1.0)])
    assert ec.propose_period(scenario("saw_idle", cfgm, rm, Tm, K.CH_LP, 50.0, initial_state="rest")) is None
    assert ec.propose_period(K9.lab(K9.ifs(K9.LP1))) is None
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.propose_period(cfg)
    assert ex.value.parameter == "scenario"
    assert "propose_period" in ec.__all__


# ====================================================================================================== the refusal still fires, by name, everywhere else
def _refusal(name, cfg, r0, period, chain=K.CH_LP, tol=50.0):
    with pytest.raises(ec.ExtChainRefusal) as ex:
        scenario(name, cfg, r0, period, chain, tol)
    return ex.value


def test_every_failed_condition_is_refused_at_construction_with_its_parameter_and_condition():
    cfg, r0, T_p, kind, model = K.case("saw_idle", N=1, M=1)
    e = _refusal("saw_idle", cfg, r0, 1.5 * T_p)                                                  # C1: not an integer number of repetitions
    assert (e.parameter, e.condition) == ("if_spec.initial_state", "repetition_commensurate") and "PB1-D7 stays" in str(e) and e.details["ratio"] == pytest.approx(1.5)
    assert isinstance(e.__cause__, ifs.ExtIFPeriodicRefusal) and not str(e).startswith("if_spec.initial_state: initial_state:")
    cfg13, r13, T13, _, _ = K.case("saw_idle", N=1, M=1, cycles_override=1.3)                      # C2: the PB6b counter-example f_m T_rep = 1.3 (6.43 V deviation against a 5.61 V bound)
    e = _refusal("saw_idle", cfg13, r13, T13)
    assert (e.parameter, e.condition) == ("if_spec.initial_state", "oscillation_commensurate") and e.details["cycles"] == pytest.approx(1.3)
    cfgm, rm, Tm, _, _ = K.case("saw_idle", extra_specs=[C5.MS(C5.CV(0.6, 0.3), 0.7, 1.0)])         # C3: a moving row
    e = _refusal("saw_idle", cfgm, rm, Tm)
    assert (e.parameter, e.condition) == ("if_spec.initial_state", "no_moving_row") and e.details["velocity_mps"] == pytest.approx(0.3)
    cfgs, rs, Ts, _, _ = K.case("sfcw_coherent_2p3", N=1, M=1)                                     # C4: df T_rep = 9.2 is not an integer
    e = _refusal("sfcw_coherent_2p3", cfgs, rs, Ts, K.CH_LP, 100.0)
    assert (e.parameter, e.condition) == ("if_spec.initial_state", "sfcw_coherent_phase") and e.details["cycles"] == pytest.approx(9.2)
    e = _refusal("saw_idle", cfg, r0, None)                                                        # a missing period
    assert (e.parameter, e.condition) == ("if_spec.period_s", "period_s")
    e = _refusal("saw_idle", cfg, r0, float("nan"))
    assert e.parameter == "if_spec.period_s"
    # near-commensurate (1 + 1e-6): the PB6b tolerance is 8 eps, a physical mismatch is refused
    cfgn, rn, Tn, _, _ = K.case("saw_idle", N=1, M=1, cycles_override=1.0 + 1.0e-6)
    assert _refusal("saw_idle", cfgn, rn, Tn).condition == "oscillation_commensurate"
    # the non-verified opposite: the scaled catalogue scene of PB4 (T_p = 0.5 s, T_rep = 12.25 ms) keeps its refusal (the matrix probe)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        K4.probe_r_osc_swept_if_periodic()
    assert ex.value.parameter == "if_spec.initial_state" and ex.value.condition == "repetition_commensurate"


def test_the_record_conditions_are_decided_at_run_and_re_raised_with_the_ifspec_parameter():
    cfg, r0, T_p, kind, model = K.case("saw_idle", N=1, M=1, n_periods=2)
    short = dataclasses.replace(scenario("saw_idle", cfg, r0, T_p, K.CH_LP, 50.0), n_samples=int(0.6 * (r0.t_s.size - 1) / 2))          # the record does not contain t_0 + T_p
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.run(short)
    assert ex.value.parameter == "if_spec.initial_state" and ex.value.details["reason"] in ("period_grid_mismatch", "unsupported_initial_state")
    assert isinstance(ex.value.__cause__, ValueError)
    # samples ON the repetition boundaries: masked first period, refused by the accepted propagator ('unsupported_initial_state'), nothing interpolated or dropped
    mk, kind, model, _ = K.WAVES["saw_noidle"]
    w = mk()
    T_rep = float(w.T_rep)
    cfgb = B.scaled_cfg("sawtooth", [B.osc_spec(f=1.0 / T_rep)], wave=w, model="vco", delays=False)
    sc = ec.Scenario(cfgb, 1024.0 / T_rep, 2049, 0.0, "m", None, ec.OscSweptIFSpec(K.CH_LP, output_tolerance_v=50.0, initial_state="periodic", period_s=T_rep, settling_policy="flag"), None)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.run(sc)
    assert ex.value.parameter == "if_spec.initial_state" and ex.value.details["reason"] == "unsupported_initial_state"
    rest = dataclasses.replace(sc, if_spec=ec.OscSweptIFSpec(K.CH_LP, output_tolerance_v=50.0, settling_policy="flag"), masked_policy="placeholder_zero")
    assert ec.run(rest).if_.periodic_start is None                                                  # the 'rest' start of the same record runs (PB1)


def test_a_periodic_refusal_raised_by_the_propagator_is_mapped_without_changing_its_content():
    for par, want in (("initial_state", "if_spec.initial_state"), ("period_s", "if_spec.period_s")):
        orig = ifs.ExtIFPeriodicRefusal("record_periodicity", "the record is not periodic", parameter=par, branch="real", defect_v=1.0, allowance_v=0.1)
        with pytest.raises(ec.ExtChainRefusal) as ex:
            ec._reraise_with_parameter(orig)
        assert ex.value.parameter == want and ex.value.condition == "record_periodicity" and dict(ex.value.details) == {"branch": "real", "defect_v": 1.0, "allowance_v": 0.1}
        assert ex.value.__cause__ is orig and "the record is not periodic" in str(ex.value)
    # any other ValueError without details / parameter is not touched
    ec._reraise_with_parameter(ValueError("plain"))


def test_the_other_modes_and_waveforms_are_unchanged():
    """(a) a plain IFSpec (no opt-in) keeps the E6 refusal 'waveform' first, even with the periodic start; (b) an oscillating CW row keeps the verified E6 periodic start (no verdict object);
    (c) a static swept scene with the periodic start is not an oscillating swept scene (no verdict, no refusal)."""
    cfg, r0, T_p, kind, model = K.case("saw_idle", N=1, M=1)
    dt = K.WAVES["saw_idle"][3]
    plain = ec.Scenario(cfg, 1.0 / dt, r0.t_s.size, float(r0.t_s[0]), "plain", None, ec.IFSpec(K.CH_LP, output_tolerance_v=50.0, initial_state="periodic", period_s=T_p), None)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ec.run(plain)
    assert ex.value.parameter == "waveform"
    cw = ec.run(K9.lab(K9.ifs(K9.LP1), ec.ADCSpec(K9.ADC_DC)))
    assert cw.if_.periodic_start is None and cw.if_.outputs["I"].initial_state_mode == "periodic"
    mk, _, _, _ = K.WAVES["saw_idle"]
    cfg_s = B.scaled_cfg("sawtooth", [C5.MS(C5.STATIC(0.9), 1.0, 1.0)], wave=mk(), model="vco")
    t_rep = float(cfg_s.scene.waveform.T_rep)
    st = ec.Scenario(cfg_s, 2.0 ** 17, 2561, K.T0, "static", None, ec.OscSweptIFSpec(K.CH_LP, output_tolerance_v=50.0, initial_state="periodic", period_s=t_rep, settling_policy="flag"), None)
    rs = ec.run(st)
    assert rs.if_.periodic_start is None and rs.if_.outputs["real"].initial_state_mode == "periodic"


def test_matrix_entries_say_what_is_verified_and_what_is_still_refused():
    e = {x.id: x for x in ec.SUPPORT_MATRIX}
    s, r = e["S-OSC-SWEPT-IF-PERIODIC"], e["R-OSC-SWEPT-IF-PERIODIC"]
    assert (s.status, s.parameter) == ("SUPPORTED", None) and (r.status, r.parameter) == ("REFUSED", "if_spec.initial_state")
    for key in ("C1-C4", "T_p = period_s = N T_rep", "f_m T_p = M", "df T_p an integer", "DERIVED_CONDITIONAL", "never certified", "NOT periodic", "250 repetitions", "propose_period"):
        assert key in s.reason + r.reason + s.combination, key
    for key in ("1.3", "6.43 V", "5.61 V", "RESEARCHER decision", "PB6b-D4", "if_spec.period_s"):
        assert key in r.reason, key
    assert "S-OSC-SWEPT-IF-PERIODIC" in e["S-OSC-SWEPT-IF"].reason                                  # the opt-in entry refers to the verified start
    K4.probe_s_osc_swept_if_periodic()
    assert K4.PROBES["S-OSC-SWEPT-IF-PERIODIC"][1:] == ("SUPPORTED", None) and K4.PROBES["R-OSC-SWEPT-IF-PERIODIC"][1:] == ("REFUSED", "if_spec.initial_state")
