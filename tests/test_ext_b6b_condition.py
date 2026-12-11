"""PB6b -- WHEN is the periodic start of an oscillating swept / stepped scene valid? (1) the DERIVATION (ext_if_swept module docstring, conditions C1-C4) is checked
against the INDEPENDENT oracle of tests/test_ext_b1_common.py (retarded-time root, Stage 1 phase definitions re-derived, exact beat input): the exact input
u(t + T_p) equals u(t) for every t, boundaries and transition intervals included, exactly when C1-C4 hold, and not otherwise; (2) the verdict function
`ext_if_swept.periodic_start`, its refusals (named condition), its record guard and `common_period`.
Tolerances: the periodicity of the exact input is compared to 1e-9 of the peak (EMPIRICAL: rounding of the oracle phases, observed ~1e-13); a mismatch is
'visible' above 1e-3 of the peak (the phase of the oscillation moved by 2 pi (f_m T_p - M) cycles); every other tolerance is stated at the assertion.
"""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

import test_ext_b1_common as B
import test_ext_b6b_common as K
import test_ext_e5_common as C5
from fmcwsim import ext_if as ei
from fmcwsim import ext_if_swept as ifs
from fmcwsim import ext_mixer as em
from fmcwsim import motion_target as mt

EPS = B.EPS
ROUND = 1.0e-9                  # EMPIRICAL: rounding of the oracle phases (observed ~3e-13 of the peak)
VISIBLE = 1.0e-3


def exact_defect(cfg, r, kind, model, T_p, n=40001):
    """(max |u(t + T_p) - u(t)| / max |u|, same restricted to the transition intervals, same outside) of the EXACT oracle input over one period."""
    scn = B.scene_of(cfg, r, kind, model)
    t = np.asarray(r.t_s)
    tt = t[0] + np.linspace(0.0, T_p, n)[:-1]
    u1, u2 = scn.u(tt), scn.u(tt + T_p)
    A = float(np.max(np.abs(u1)))
    d = np.abs(u2 - u1) / A
    inside = np.zeros(tt.shape, bool)
    for a, z in B.oracle_transitions(scn, t[0], t[0] + T_p):
        inside |= (tt >= a) & (tt < z)
    assert inside.any()
    return float(d.max()), float(d[inside].max()), float(d[~inside].max())


# ====================================================================================================== (1) the derivation vs the oracle
@pytest.mark.parametrize("name,N,M", [("saw_idle", 1, 1), ("saw_idle", 3, 2), ("saw_noidle", 1, 1), ("saw_reset", 1, 1), ("triangle", 1, 1), ("triangle", 2, 3),
                                      ("sfcw_coherent", 1, 1), ("sfcw_continuous", 1, 1), ("sfcw_reset", 1, 1), ("sfcw_coherent_2p3", 5, 1),
                                      ("sfcw_continuous_2p3", 1, 1)])
def test_the_exact_input_repeats_with_the_common_period(name, N, M):
    """C1 + C2 (+ C4 for 'coherent'): u(t + T_p) = u(t) for ALL t of one period, also inside the transition intervals (where the LO and the transmit instant are
    in different segments). 'sfcw_coherent_2p3' with N = 5: df T_p = 46 is an integer although df T_rep = 9.2 is not (C4 is about T_p, not about T_rep);
    'sfcw_continuous_2p3' with N = 1 repeats although df T_rep = 9.2: the continuous phase needs no condition."""
    cfg, r, T_p, kind, model = K.case(name, N=N, M=M, n_periods=1)
    allm, inside, outside = exact_defect(cfg, r, kind, model, T_p)
    assert allm <= ROUND and inside <= ROUND and outside <= ROUND, (name, allm)


@pytest.mark.parametrize("name", ["saw_idle", "triangle", "sfcw_continuous"])
def test_a_non_commensurate_oscillation_does_not_repeat(name):
    """f_m T_p = 1.3 (T_p = T_rep): the oscillation phase moved by 0.3 cycle, the exact input differs by a visible fraction of its peak EVERYWHERE (not only at the
    seam): the periodic extension of the first period is not the true past."""
    cfg, r, T_p, kind, model = K.case(name, cycles_override=1.3, x=0.2, n_periods=1)
    allm, inside, outside = exact_defect(cfg, r, kind, model, T_p)
    assert outside >= 0.05, outside
    assert allm >= 1000.0 * ROUND


def test_a_one_per_million_mismatch_is_visible_far_above_the_rounding_tolerance_of_the_condition():
    """f_m T_p = 1 + 1e-6: the exact input differs by >= 1e-8 of its peak, > 1e4 x the rounding (3e-13) and > 1e6 x the 8 eps (1.8e-15 relative) tolerance of the
    condition: the condition tolerance cannot hide a physical mismatch."""
    cfg, r, T_p, kind, model = K.case("saw_idle", cycles_override=1.0 + 1.0e-6, x=0.2, n_periods=1)
    allm, _, _ = exact_defect(cfg, r, kind, model, T_p)
    assert allm >= 1.0e-8 and allm >= 1.0e4 * 3.0e-13


def test_coherent_sfcw_with_a_non_integer_step_phase_breaks_only_inside_the_transition_intervals():
    """C4 counter-example: 'coherent', df T_p = 9.2: a transition pair (k, k - 1) gains 2 pi 0.2 (mod 1) cycles per period; a pair inside ONE dwell is unaffected
    (the same-dwell phase is f_k D). The defect is large (|1 - e^{j 2 pi 0.2}| = 1.18 of the amplitude) inside the intervals and at rounding outside."""
    cfg, r, T_p, kind, model = K.case("sfcw_coherent_2p3", N=1, M=1, n_periods=1)
    allm, inside, outside = exact_defect(cfg, r, kind, model, T_p)
    assert inside >= 0.5 and outside <= ROUND, (inside, outside)


# ====================================================================================================== (2) the verdict
def test_verdict_of_a_commensurate_scene_reports_what_was_checked():
    cfg, r, T_p, kind, model = K.case("saw_idle", N=3, M=2, n_periods=2)
    v = ifs.periodic_start(r, T_p)
    assert isinstance(v, ifs.PeriodicStart) and dataclasses.is_dataclass(v) and v.label == "SYNTHETIC"
    assert v.period_s == T_p and v.n_repetitions == 3 and v.repetition_s == float(cfg.scene.waveform.T_rep) and v.waveform_kind == "sawtooth"
    assert v.phase_model == "vco" and v.static_rows == 0 and len(v.oscillation) == 1
    o = v.oscillation[0]
    assert o["index"] == 0 and o["cycles"] == 2 and abs(o["defect_cycles"]) <= 8.0 * EPS * 2 and o["frequency_hz"] == pytest.approx(2.0 / T_p)
    t = np.asarray(r.t_s)
    assert v.grid_index == int(round(T_p / (t[1] - t[0]))) and v.record_pairs["real"] == t.size - v.grid_index
    # the indicator equals an independent computation on the E5 samples
    u = np.asarray(r.if_signal_v)
    m = v.grid_index
    ref = float(np.nanmax(np.abs(u[m:] - u[:-m])))
    assert v.record_defect_v["real"] == pytest.approx(ref, abs=1e-15 * np.max(np.abs(u)) + 1e-300)
    assert v.record_defect_v["real"] <= 1e-9 * np.max(np.abs(u)) and v.record_defect_v["real"] <= v.record_defect_allowance_v["real"]
    assert set(v.units) >= {"period_s", "record_defect_v"} and set(v.kinds) >= {"record_defect_v", "conditions"}
    assert "PB1-D7" not in v.seam and "NOT a discontinuity" in v.seam and v.basis.startswith("DERIVED_CONDITIONAL")
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.period_s = 1.0


def test_sfcw_verdict_reports_the_step_phase_and_the_model():
    cfg, r, T_p, kind, model = K.case("sfcw_coherent_2p3", N=5, M=1, n_periods=1)
    v = ifs.periodic_start(r, T_p)
    assert v.waveform_kind == "sfcw" and v.phase_model == "coherent" and v.n_repetitions == 5
    assert v.sfcw_step_cycles == pytest.approx(46.0, rel=1e-14) and abs(v.sfcw_step_defect_cycles) <= 8 * EPS * 46
    cfg, r, T_p, kind, model = K.case("sfcw_continuous_2p3", N=1, M=1, n_periods=1)
    v = ifs.periodic_start(r, T_p)
    assert v.phase_model == "continuous" and v.sfcw_step_cycles == pytest.approx(9.2, rel=1e-14) and abs(v.sfcw_step_defect_cycles - (9.2 - 9.0)) < 1e-12


@pytest.mark.parametrize("mode", ["period_s_none", "negative", "nan", "bool", "string"])
def test_missing_or_invalid_period_is_refused_by_name(mode):
    cfg, r, T_p, kind, model = K.case("saw_idle", n_periods=1)
    bad = {"period_s_none": None, "negative": -T_p, "nan": float("nan"), "bool": True, "string": "5"}[mode]
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r, bad)
    assert ex.value.parameter == "period_s" and ex.value.condition == "period_s" and isinstance(ex.value, ei.ExtIFRefusal)


def test_every_failed_condition_is_refused_with_its_name_and_the_pb1_parameter():
    cfg, r, T_p, kind, model = K.case("saw_idle", n_periods=2)
    T_rep = float(cfg.scene.waveform.T_rep)
    # C1: not an integer number of repetitions (the oscillation then also fails; C1 is checked first)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r, 1.5 * T_rep)
    assert ex.value.condition == "repetition_commensurate" and ex.value.parameter == "initial_state" and "PB1-D7" in str(ex.value)
    assert ex.value.details["ratio"] == pytest.approx(1.5)
    # C1 tolerance: 1 + 1e-9 repetitions is refused, 1 + 4 eps is a rounding of the input number and is accepted
    with pytest.raises(ifs.ExtIFPeriodicRefusal):
        ifs.periodic_start(r, T_rep * (1.0 + 1.0e-9))
    ifs.periodic_start(r, T_rep * (1.0 + 4.0 * EPS))
    # C2: the oscillation does not repeat
    cfg2, r2, T2, _, _ = K.case("saw_idle", cycles_override=1.3, n_periods=1)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r2, T2)
    assert ex.value.condition == "oscillation_commensurate" and ex.value.parameter == "initial_state" and ex.value.details["nearest"] == 1
    assert ex.value.details["cycles"] == pytest.approx(1.3)
    # C2 with M = 0: the period is shorter than one oscillation
    cfg3, r3, T3, _, _ = K.case("saw_idle", cycles_override=0.4, n_periods=1)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r3, T3)
    assert ex.value.condition == "oscillation_commensurate"
    # C3: a constant-velocity row; v = 0 constant-velocity and static rows are accepted
    mv = C5.MS(C5.CV(0.6, 0.3), 0.7, 1.0)
    cfg4, r4, T4, _, _ = K.case("saw_idle", extra_specs=[mv], n_periods=1)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r4, T4)
    assert ex.value.condition == "no_moving_row" and ex.value.details["index"] == 1 and ex.value.details["velocity_mps"] == 0.3
    cfg5, r5, T5, _, _ = K.case("saw_idle", extra_specs=[C5.MS(C5.CV(0.6, 0.0), 0.7, 1.0), C5.MS(C5.STATIC(0.9), 0.5, 1.0)], n_periods=1)
    assert ifs.periodic_start(r5, T5).static_rows == 2
    # C4: coherent SFCW, df T_p not an integer
    cfg6, r6, T6, _, _ = K.case("sfcw_coherent_2p3", N=1, M=1, n_periods=1)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r6, T6)
    assert ex.value.condition == "sfcw_coherent_phase" and ex.value.details["cycles"] == pytest.approx(9.2)
    # ... the same waveform with the 'continuous' phase needs no condition
    cfg7, r7, T7, _, _ = K.case("sfcw_continuous_2p3", N=1, M=1, n_periods=1)
    ifs.periodic_start(r7, T7)
    # every refusal is also an ExtIFRefusal of the E6 module
    assert issubclass(ifs.ExtIFPeriodicRefusal, ifs.ExtIFSweptRefusal) and issubclass(ifs.ExtIFSweptRefusal, ei.ExtIFRefusal)


def test_phase_model_without_a_derived_periodicity_is_refused():
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs._phase_model(SimpleNamespace(phase_model="foo"), "sawtooth")
    assert ex.value.condition == "phase_model"
    with pytest.raises(ifs.ExtIFPeriodicRefusal):
        ifs._phase_model(SimpleNamespace(phase_model="vco_x"), "sfcw")
    assert ifs._phase_model(SimpleNamespace(phase_model=None), "sfcw") == "continuous"
    assert ifs._phase_model(SimpleNamespace(phase_model="vco"), "sfcw") == "continuous"
    assert ifs._phase_model(SimpleNamespace(phase_model=None), "triangle") == "vco"
    assert ifs._phase_model(SimpleNamespace(phase_model="reset"), "sawtooth") == "reset"


def test_a_cw_scene_is_not_the_concern_of_this_function():
    case, cfg, rc = ei_lab()
    with pytest.raises(ifs.ExtIFSweptRefusal) as ex:
        ifs.periodic_start(rc, 5.0)
    assert ex.value.parameter == "waveform"


def ei_lab():
    import test_ext_e6_common as E
    return E.lab_result(T=15.0, dt=0.025, phase_rad=0.8, range_mean_m=150.0, A_in=1.0e4)


def test_record_without_the_instant_t0_plus_Tp_is_reported_and_the_accepted_propagator_refuses():
    cfg, r, T_p, kind, model = K.case("saw_idle", n_periods=1)
    short_t = np.asarray(r.t_s)[: int(0.7 * (r.t_s.size - 1))]
    r2 = em.simulate(cfg, short_t)
    v = ifs.periodic_start(r2, T_p)
    assert v.grid_index == -1 and math.isnan(v.record_defect_v["real"]) and v.record_pairs["real"] == 0
    chain = K.CH_LP
    with pytest.raises(ValueError) as ex:
        ei.propagate(r2, chain, output_tolerance_v=5.0, oscillating_swept="derived", initial_state="periodic", period_s=T_p)
    assert ex.value.details["reason"] == "period_grid_mismatch"


def test_the_record_guard_refuses_a_record_that_is_not_periodic_although_the_configuration_is():
    """A time-varying ingredient the derivation does not cover (here a linear drift added to the declared samples) is caught by the record guard: the largest
    |u_{k+m} - u_k| exceeds 2 e_in + 1e-3 U."""
    cfg, r, T_p, kind, model = K.case("saw_idle", n_periods=2)
    d = ei.declared_inputs(r, oscillating_swept="derived")
    dd = d["real"]
    drift = 1.0e-2 * dd.input_sup_v * np.linspace(0.0, 1.0, dd.u_v.size)
    bad = {"real": dataclasses.replace(dd, u_v=np.asarray(dd.u_v) + drift)}
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r, T_p, bad)
    assert ex.value.condition == "record_periodicity" and ex.value.details["defect_v"] > ex.value.details["allowance_v"]
    # below the guard (a drift of 1e-4 U per period: 5e-5 U < 1e-3 U) the same record passes, and the guard widens with the assumed input error
    small = {"real": dataclasses.replace(dd, u_v=np.asarray(dd.u_v) + 1.0e-4 * dd.input_sup_v * np.linspace(0.0, 1.0, dd.u_v.size))}
    assert ifs.periodic_start(r, T_p, small).record_defect_v["real"] <= small["real"].input_sup_v * 1.0e-3
    wide = {"real": dataclasses.replace(dd, u_v=np.asarray(dd.u_v) + drift, input_error_bound_v=1.0)}
    ifs.periodic_start(r, T_p, wide)


def test_a_masked_sample_does_not_hide_a_defect_and_a_nonuniform_pair_is_skipped():
    cfg, r, T_p, kind, model = K.case("saw_idle", n_periods=2)
    d = ei.declared_inputs(r, oscillating_swept="derived")["real"]
    u = np.array(d.u_v)
    u[10] = np.nan
    v = ifs.periodic_start(r, T_p, {"real": dataclasses.replace(d, u_v=u)})
    m = v.grid_index
    assert v.record_pairs["real"] == u.size - m - 1                                     # the NaN sample removes exactly its pair (k = 10 as the earlier sample)
    # a NaN at the later sample of the pair as well
    u2 = np.array(d.u_v)
    u2[10 + m] = np.nan
    assert ifs.periodic_start(r, T_p, {"real": dataclasses.replace(d, u_v=u2)}).record_pairs["real"] == u.size - m - 1


# ====================================================================================================== common_period
def test_common_period_of_the_researchers_lab_case_is_250_repetitions_one_oscillation():
    """0.2 Hz with the 20 ms lab-class repetition: f_m T_rep = 0.004 = 1 / 250, T_p = 5 s = 250 T_rep = ONE oscillation period (EXAMPLE lab values)."""
    cfg = C5.cfgx(C5.SAW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "vco", mixer=C5.MIX_MULT)
    r = em.simulate(cfg, np.array([0.0123, 0.0124]))
    c = ifs.common_period(r)
    assert c.n_repetitions == 250 and c.period_s == pytest.approx(5.0, rel=1e-14) and dict(c.oscillation_cycles) == {0: 1}
    assert math.isnan(c.sfcw_step_cycles) and c.label == "SYNTHETIC"
    cfg2 = C5.cfgx(C5.SFCW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "coherent", mixer=C5.MIX_MULT)
    r2 = em.simulate(cfg2, np.array([0.0123, 0.0124]))
    c2 = ifs.common_period(r2)
    assert c2.n_repetitions == 250 and c2.sfcw_step_cycles == pytest.approx(5.05e6 * 5.0, rel=1e-14)       # df T_p integer (25.25e6)


def test_common_period_lcm_of_several_oscillations_and_the_sfcw_step_phase():
    # f_m T_rep = 2/3 and 5/4 -> N = lcm(3, 4) = 12, M = 8 and 15
    T_rep = 5 * 2.0 ** -9
    specs = [B.osc_spec(f=(2.0 / 3.0) / T_rep), B.osc_spec(R=0.7, f=1.25 / T_rep, ph=1.0)]
    mk = K.WAVES["saw_idle"][0]
    cfg = B.scaled_cfg("sawtooth", specs, wave=mk(), model="vco")
    r = em.simulate(cfg, np.array([K.T0, K.T0 + 1e-3]))
    c = ifs.common_period(r)
    assert c.n_repetitions == 12 and dict(c.oscillation_cycles) == {0: 8, 1: 15} and c.period_s == pytest.approx(12 * T_rep)
    ifs.periodic_start(r, c.period_s)                                      # the candidate is accepted by the verdict
    # denominators with a common factor: 1/4 and 1/6 -> the LEAST common multiple 12 (not the product 24), M = 3 and 2
    rg = em.simulate(B.scaled_cfg("sawtooth", [B.osc_spec(f=0.25 / T_rep), B.osc_spec(R=0.7, f=(1.0 / 6.0) / T_rep)], wave=mk(), model="vco"),
                     np.array([K.T0, K.T0 + 1e-3]))
    cg = ifs.common_period(rg)
    assert cg.n_repetitions == 12 and dict(cg.oscillation_cycles) == {0: 3, 1: 2}
    # SFCW coherent 2.3 ms: f_m = 1 / T_rep alone would give N = 1, but df T_rep = 9.2 = 46 / 5 forces N = 5
    cfg2, r2, T2, _, _ = K.case("sfcw_coherent_2p3", N=1, M=1, n_periods=1)
    c2 = ifs.common_period(r2)
    assert c2.n_repetitions == 5 and dict(c2.oscillation_cycles) == {0: 5} and c2.sfcw_step_cycles == pytest.approx(46.0)
    cfg3, r3, T3, _, _ = K.case("sfcw_continuous_2p3", N=1, M=1, n_periods=1)
    assert ifs.common_period(r3).n_repetitions == 1
    # a scene without an oscillating target
    cfg4 = B.scaled_cfg("sawtooth", [C5.MS(C5.STATIC(0.9), 0.5, 1.0)], wave=mk(), model="vco")
    r4 = em.simulate(cfg4, np.array([K.T0, K.T0 + 1e-3]))
    c4 = ifs.common_period(r4)
    assert c4.n_repetitions == 1 and dict(c4.oscillation_cycles) == {}


def test_common_period_returns_none_where_no_period_exists():
    mk = K.WAVES["saw_idle"][0]
    T_rep = 5 * 2.0 ** -9
    t = np.array([K.T0, K.T0 + 1e-3])
    # moving row
    r = em.simulate(B.scaled_cfg("sawtooth", [B.osc_spec(f=1.0 / T_rep), C5.MS(C5.CV(0.6, 0.3), 0.7, 1.0)], wave=mk(), model="vco"), t)
    assert ifs.common_period(r) is None
    # no rational with a denominator <= max_repetitions
    r = em.simulate(B.scaled_cfg("sawtooth", [B.osc_spec(f=0.123456789 / T_rep)], wave=mk(), model="vco"), t)
    assert ifs.common_period(r) is None
    assert ifs.common_period(r, max_repetitions=10 ** 9) is not None                            # ... 123456789 repetitions exist but are not asked for by default
    # lcm above the limit
    r = em.simulate(B.scaled_cfg("sawtooth", [B.osc_spec(f=(1.0 / 7.0) / T_rep), B.osc_spec(R=0.7, f=(1.0 / 11.0) / T_rep)], wave=mk(), model="vco"), t)
    assert ifs.common_period(r, max_repetitions=50) is None and ifs.common_period(r, max_repetitions=77).n_repetitions == 77
    # CW
    case, cfg, rc = ei_lab()
    assert ifs.common_period(rc) is None


def test_describe_states_the_periodic_status():
    d = ifs.describe()
    assert d["mode_default"] == "refuse" and "VERIFIED for commensurate scenes only" in d["periodic_start"] and ifs.BASIS.startswith("DERIVED_CONDITIONAL")
    assert set(ifs.PERIODIC_CONDITIONS) >= {"repetition_commensurate", "oscillation_commensurate", "no_moving_row", "sfcw_coherent_phase", "phase_model",
                                            "record_periodicity", "period_s"}


# ====================================================================================================== PB6b fix pass: test power (review F1, F2)
def _two_sample(cfg):
    """A two-sample E5 record: enough for the configuration-level verdicts (the record guard then reports grid_index -1, tested elsewhere)."""
    return em.simulate(cfg, np.array([K.T0, K.T0 + 1.0e-3]))


def test_a_constant_velocity_row_is_refused_for_either_sign_of_the_velocity():
    """C3 is v != 0, not v > 0: receding (+) and approaching (-) rows both drift the range, the beat phase and the amplitude, so neither repeats with T_p
    (project sign convention v > 0 receding). Both periodic_start (parameter 'initial_state', condition 'no_moving_row', the signed velocity reported) and
    common_period (None) must agree for both signs; a v = -0.0 row is a static row."""
    for v in (0.15, -0.15, -1.0e-3):
        mv = C5.MS(C5.CV(0.6, v), 0.7, 1.0)
        cfg, r, T_p, _, _ = K.case("saw_idle", extra_specs=[mv], n_periods=1)
        with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
            ifs.periodic_start(r, T_p)
        assert ex.value.parameter == "initial_state" and ex.value.condition == "no_moving_row"
        assert ex.value.details["index"] == 1 and ex.value.details["velocity_mps"] == v
        assert ifs.common_period(r) is None
        with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex2:                                    # the routing of the propagator refuses with the same name
            ei.propagate(r, K.CH_LP, output_tolerance_v=5.0, oscillating_swept="derived", initial_state="periodic", period_s=T_p)
        assert ex2.value.condition == "no_moving_row"
    cfg0, r0, T0_, _, _ = K.case("saw_idle", extra_specs=[C5.MS(C5.CV(0.6, -0.0), 0.7, 1.0)], n_periods=1)
    assert ifs.periodic_start(r0, T0_).static_rows == 1 and ifs.common_period(r0).n_repetitions == 1


@pytest.mark.parametrize("phase", ["coherent"])
@pytest.mark.parametrize("f0", [1000.0, 1000.5])
def test_common_period_and_verdict_use_the_step_frequency_not_the_start_frequency(f0, phase):
    """SFCW 'coherent' with f0 and df of DIFFERENT fractional parts (T_step = 2 ms, N = 8, T_rep = 16 ms, df = 300 Hz): df T_rep = 4.8 = 24 / 5 forces N = 5
    (EXACT: a step pair gains 2 pi df T_p cycles per period), whereas f0 T_rep = 16 (f0 = 1000) or 16.008 = 2001 / 125 (f0 = 1000.5) says nothing about the
    step phase. The oscillation f_m = 1 / T_rep alone would give N = 1. The independent expectation is the exact rational arithmetic of fractions.Fraction on the
    decimal inputs, not the module."""
    from fractions import Fraction
    w = wf_sfcw(f0, 300.0, 8, 2.0e-3)
    f_m = 1.0 / float(w.T_rep)
    r = _two_sample(B.scaled_cfg("sfcw", [B.osc_spec(f=f_m)], wave=w, model=phase))
    exact_df = Fraction("300") * Fraction("0.002") * 8                                           # df T_rep as an exact rational = 24 / 5
    assert exact_df == Fraction(24, 5)
    c = ifs.common_period(r)
    assert c is not None and c.n_repetitions == exact_df.denominator == 5 and dict(c.oscillation_cycles) == {0: 5}
    assert c.sfcw_step_cycles == pytest.approx(float(exact_df * c.n_repetitions), rel=1e-14)       # 24 cycles
    v = ifs.periodic_start(r, c.period_s)
    assert v.n_repetitions == 5 and v.sfcw_step_cycles == pytest.approx(24.0, rel=1e-14)
    # T_p = T_rep: f_m T_p = 1 holds, df T_p = 4.8 does not -> C4 refuses; f0 T_p (an integer for f0 = 1000) must not be what is tested
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r, float(w.T_rep))
    assert ex.value.condition == "sfcw_coherent_phase" and ex.value.details["cycles"] == pytest.approx(4.8, rel=1e-13)
    assert ex.value.details["df_hz"] == 300.0
    # the continuous phase needs no step-phase condition (same scene, same period)
    rc = _two_sample(B.scaled_cfg("sfcw", [B.osc_spec(f=f_m)], wave=w, model="continuous"))
    assert ifs.periodic_start(rc, float(w.T_rep)).phase_model == "continuous" and ifs.common_period(rc).n_repetitions == 1


def wf_sfcw(f0, df, n, t_step):
    from fmcwsim import waveform as wfm
    return wfm.SteppedFrequencyWaveform(f0, df, n, t_step)


@pytest.mark.parametrize("x", [1.0e-9, 1.0e-6, 1.0e-4])
def test_a_tiny_but_non_zero_amplitude_oscillator_is_still_an_oscillator(x):
    """Only an amplitude of EXACTLY zero is a static row. An oscillator with a sub-millimetre amplitude still moves the retarded-time root and the beat phase, so
    a non-commensurate one (f_m T_p = 1.3) is refused by C2 and an f_m T_rep = 1/3 one forces N = 3 in common_period (a static reading would give N = 1)."""
    cfg, r, T_p, _, _ = K.case("saw_idle", cycles_override=1.3, x=x, n_periods=1)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r, T_p)
    assert ex.value.condition == "oscillation_commensurate" and ex.value.details["index"] == 0
    T_rep = float(cfg.scene.waveform.T_rep)
    r3 = _two_sample(B.scaled_cfg("sawtooth", [B.osc_spec(x=x, f=(1.0 / 3.0) / T_rep)], wave=K.WAVES["saw_idle"][0](), model="vco"))
    c = ifs.common_period(r3)
    assert c.n_repetitions == 3 and dict(c.oscillation_cycles) == {0: 1}
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex3:
        ifs.periodic_start(r3, T_rep)
    assert ex3.value.condition == "oscillation_commensurate"


def test_a_zero_amplitude_oscillator_is_a_static_row_with_any_frequency():
    """amplitude = 0 exactly: nothing moves, so the frequency is irrelevant (counted as a static row; N = 1)."""
    cfg, r, T_p, _, _ = K.case("saw_idle", cycles_override=1.3, x=0.0, n_periods=1)
    v = ifs.periodic_start(r, T_p)
    assert v.static_rows == 1 and v.oscillation == () and ifs.common_period(r).n_repetitions == 1


def _lab_like_sawtooth_3p1ms():
    from fmcwsim import waveform as wfm
    return wfm.make_waveform(wfm.ChirpConfig(f0=1.0e3, B=4.0e3, Tc=3.0e-3, T_idle=0.1e-3, waveform="sawtooth", K_v=1.0e3, V0=0.0))


def test_a_large_repetition_count_is_judged_with_a_relative_rounding_tolerance():
    """T_p = N T_rep computed in floating point with N ~ 1e5 and a T_rep that is not a binary fraction (3.1 ms): (N T_rep) / T_rep differs from N by a few 1e-11
    (rounding of the product, relative eps), which is >> 8 eps (1.8e-15) in ABSOLUTE terms but <= 8 eps N in RELATIVE terms. The condition tolerance is
    PERIOD_ULPS eps max(|x|, 1): such a period is a rounding of the input numbers and is ACCEPTED, with the repetition count recovered exactly. N is searched
    deterministically (first N >= 99000 whose float round-trip is inexact) so that the test cannot pass vacuously."""
    w = _lab_like_sawtooth_3p1ms()
    T_rep = float(w.T_rep)
    N = next(n for n in range(99000, 100000) if (n * T_rep) / T_rep != n)
    T_p = N * T_rep
    defect = abs(T_p / T_rep - N)
    assert 1.0e-13 < defect <= ifs.PERIOD_ULPS * EPS * N and defect > ifs.PERIOD_ULPS * EPS            # inexact, absolute > 8 eps, relative <= 8 eps
    r = _two_sample(B.scaled_cfg("sawtooth", [B.osc_spec(f=1.0 / T_p)], wave=w, model="vco"))
    v = ifs.periodic_start(r, T_p)
    assert v.n_repetitions == N and v.oscillation[0]["cycles"] == 1 and v.grid_index == -1
    # a mismatch of 1e-6 repetitions at the same N (relative 1e-11 >> 8 eps) is refused: the tolerance is relative, not unlimited
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ifs.periodic_start(r, (N + 1.0e-6) * T_rep)
    assert ex.value.condition == "repetition_commensurate"


def test_common_period_tolerance_of_a_large_ratio_is_relative():
    """f_m T_rep = m + 1/2 with m ~ 1e3 and a float product (f_m T_rep) that is not exactly m + 1/2 (|error| ~ 1e-13 >> 8 eps absolute, <= 8 eps relative): the
    rational reading 2 m + 1 over 2 is accepted and N = 2. The first inexact m is searched so that the case is not vacuous. (f_m T_rep ~ 1e3 is a configuration
    number only: a 2-sample record; the amplitude 1 um keeps |v| << c.)"""
    w = _lab_like_sawtooth_3p1ms()
    T_rep = float(w.T_rep)
    q = next(m + 0.5 for m in range(1000, 3000) if ((m + 0.5) / T_rep) * T_rep != m + 0.5)
    err = abs(((q / T_rep) * T_rep) - q)
    assert ifs.PERIOD_ULPS * EPS < err <= ifs.PERIOD_ULPS * EPS * q
    r = _two_sample(B.scaled_cfg("sawtooth", [B.osc_spec(x=1.0e-6, f=q / T_rep)], wave=w, model="vco"))
    c = ifs.common_period(r)
    assert c is not None and c.n_repetitions == 2 and dict(c.oscillation_cycles) == {0: int(2 * q)}
