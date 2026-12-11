"""PB4 -- the named reference scenarios (fmcwsim/ext_reference.py): construction, plain-data description, observation / sampling / unwrap CHECKS (independent recomputation), the
SUPPORTED / REFUSED lists read from the live support matrix, the refusals of unbuildable combinations, the estimator rule (the truth is not in the scenario's DSP parameters) and the
bit-for-bit agreement with the PB3 scenes. Nothing is run here except the cheap bit-for-bit comparisons. SYNTHETIC; every value but 0.2 Hz an EXAMPLE.
"""
import json
import math

import numpy as np
import pytest

import test_ext_b3_common as B3
import test_ext_b4_common as K
from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as xr
from fmcwsim import motion_scene as ms

NAMES = xr.names()


def test_catalogue_names_and_refusals_are_consistent():
    rows = xr.catalogue()
    assert len(rows) == 4 * 2 * 2 * 2 * 2 == 64
    built = [r for r in rows if r["buildable"]]
    assert len(NAMES) == len(built) == len(set(NAMES)) == 64 - 8 - 4
    for r in rows:
        if not r["buildable"]:
            with pytest.raises(xr.ExtReferenceRefusal) as ex:
                xr.reference_scenario(r["waveform"], architecture=r["architecture"], scene=r["scene"], scale=r["scale"], with_if=r["with_if"])
            assert ex.value.parameter == r["refused_parameter"] and r["reason"]
    # the two families of unbuildable combinations are exactly the documented ones
    assert {(r["waveform"], r["scale"], r["with_if"]) for r in rows if not r["buildable"]} == {("cw", "scaled", False), ("cw", "scaled", True), ("sfcw", "lab", True)}


def test_argument_validation_names_the_parameter():
    for kw, par in ((dict(waveform="radar"), "waveform"), (dict(waveform="cw", architecture="complex"), "architecture"), (dict(waveform="cw", scene="many"), "scene"),
                    (dict(waveform="cw", scale="huge"), "scale"), (dict(waveform="cw", with_if=1), "with_if"), (dict(waveform="cw", bits=2), "bits"),
                    (dict(waveform="cw", bits=True), "bits"), (dict(waveform="cw", n_periods=-1.0), "n_periods"), (dict(waveform="cw", n_periods=float("nan")), "n_periods")):
        with pytest.raises(xr.ExtReferenceRefusal) as ex:
            xr.reference_scenario(**kw)
        assert ex.value.parameter == par
    with pytest.raises(xr.ExtReferenceRefusal) as ex:
        xr.by_name("ref_nothing")
    assert ex.value.parameter == "name"


@pytest.mark.parametrize("name", NAMES)
def test_every_reference_builds_with_plain_data_checks_and_support(name):
    ref = xr.by_name(name)
    assert ref.name == name and ref.label == "SYNTHETIC" and isinstance(ref.scenario, ec.Scenario) and ref.scenario.name == name
    plain = ref.to_plain()
    assert json.loads(json.dumps(plain)) == plain                                 # plain data only: a UI can serialize it
    assert plain["label"] == "SYNTHETIC" and plain["periods"] >= 5.0 - 1e-9 and plain["checks"] and plain["support"]
    assert not ref.violated, [(c.name, c.value, c.limit) for c in ref.violated]
    assert all(c.status in xr.CHECK_STATUSES for c in ref.checks)
    live = {e.id: e for e in ec.SUPPORT_MATRIX}
    for s in ref.support:                                                          # the lists are read from the LIVE matrix
        assert (s["status"], s["parameter"]) == (live[s["id"]].status, live[s["id"]].parameter)
    assert {"N-OSC-BOUND", "R-CLUTTER", "R-GROUND-TRUTH-ESTIMATOR"} <= {s["id"] for s in ref.support}
    # a REFUSED planned step is described, never placed in the scenario
    in_scenario = {s.name for s in ref.scenario.dsp}
    for st in ref.planned_steps:
        assert (st["status"] == "SUPPORTED") == (st["name"] in in_scenario), st
    assert ref.scenario.n_samples < 2 ** 16 and ref.expected_run["status"] in ("RUNS", "REFUSED_AT_RUN")
    # the estimator rule: no simulation-side object in the DSP parameters (the guard of E3b walks dicts / tuples / dataclasses)
    for s in ref.scenario.dsp:
        ms.reject_ground_truth(dict(s.params), parameter="dsp")
    assert ref.oscillation["f_m_hz"] in (0.2, 2.0) and (ref.oscillation["f_m_hz"] == 0.2) == (ref.scale == "lab" or ref.waveform == "cw")


def test_the_researchers_frequency_is_the_lab_oscillation_and_scaled_variants_are_labelled_as_such():
    for name in NAMES:
        ref = xr.by_name(name)
        if ref.scale == "lab":
            assert ref.oscillation["f_m_hz"] == 0.2 and "researcher" in ref.description["oscillation_note"]
        else:
            assert ref.oscillation["f_m_hz"] == 2.0 and "NOT a laboratory frequency" in ref.description["oscillation_note"]
            assert "EDUCATIONAL" in ref.description["scale_note"]
    assert "carrier" in xr.by_name(NAMES[0]).description["unknowns"]


def independent_checks(name):
    """Re-derive the headline checks of a reference from its Scenario alone (closed forms; independent of ext_reference._checks)."""
    ref = xr.by_name(name)
    sc = ref.scenario
    tr = sc.mixer.scene.targets[0].trajectory
    t_obs = sc.n_samples / sc.fs_hz
    return ref, dict(t_obs=t_obs, periods=tr.frequency_hz * t_obs, resolution=1.0 / t_obs, v_max=TWO_PI * tr.frequency_hz * tr.amplitude_m)


TWO_PI = 2.0 * math.pi


@pytest.mark.parametrize("name", ["ref_cw_iq_single_lab_noif", "ref_sawtooth_iq_single_lab_if", "ref_triangle_real_multi_scaled_noif", "ref_sfcw_iq_multi_lab_noif", "ref_sfcw_iq_single_scaled_if"])
def test_observation_checks_equal_the_independent_closed_forms(name):
    ref, d = independent_checks(name)
    by = {c.name: c for c in ref.checks}
    assert by["observation_periods"].value == pytest.approx(d["periods"], rel=1e-12)
    assert by["frequency_resolution"].value == pytest.approx(d["resolution"], rel=1e-12) and by["frequency_resolution"].limit == ref.oscillation["f_m_hz"]
    # phase step per slow-time sample: 4 pi v_max T_slow / lambda_eff with the slow interval and the nominal effective wavelength of the waveform
    w = ref.scenario.mixer.scene.waveform
    if ref.waveform == "cw":
        t_slow, lam = 1.0 / ref.scenario.fs_hz, B3.C0 / 2.4e9
    elif ref.waveform == "sfcw":
        t_slow, lam = float(w.N) * float(w.T_step), ref.scenario.mixer.scene.c / (float(w.f0) + 0.5 * float(w.N) * float(w.df))
    else:
        keep = ref.scenario.dsp[0].params
        t_slow = float(w.T_rep)
        lam = ref.scenario.mixer.scene.c / float(w.inst_frequency(np.array([0.5 * (keep["t_keep_start_s"] + keep["t_keep_stop_s"])]))[0])
    assert by["unwrap_phase_step"].value == pytest.approx(4.0 * math.pi * d["v_max"] * t_slow / lam, rel=1e-9) and by["unwrap_phase_step"].limit == math.pi
    assert by["slow_time_samples_per_period"].value == pytest.approx((1.0 / ref.oscillation["f_m_hz"]) / t_slow, rel=1e-12)
    assert by["record_length"].value == ref.scenario.n_samples and by["record_length"].status == "OK"


def test_a_short_record_is_reported_as_a_violated_check_not_hidden():
    ref = xr.reference_scenario("cw", n_periods=2.0)
    by = {c.name: c for c in ref.checks}
    assert by["observation_periods"].status == "VIOLATED" and ref.violated and by["observation_periods"].value == pytest.approx(2.0, abs=0.01)
    assert by["frequency_resolution"].status == "MARGINAL"


def test_support_lists_per_combination():
    sid = lambda ref: {s["id"]: s for s in ref.support}                                    # noqa: E731
    a = sid(xr.reference_scenario("sawtooth", with_if=True, scale="scaled"))
    assert a["S-OSC-SWEPT-IF"]["status"] == "SUPPORTED" and a["R-OSC-SWEPT-IF"]["parameter"] == "waveform" and a["R-OSC-SWEPT-IF-PERIODIC"]["parameter"] == "if_spec.initial_state"
    assert "R-IF-BOUND-TOLERANCE" not in a
    b = sid(xr.reference_scenario("sawtooth", scene="multi", with_if=True, scale="lab"))
    assert b["R-IF-BOUND-TOLERANCE"]["parameter"] == "if_spec.output_tolerance_v" and b["S-CV-IF"]["status"] == "SUPPORTED"
    assert xr.reference_scenario("sawtooth", scene="multi", with_if=True, scale="lab").expected_run["status"] == "REFUSED_AT_RUN"
    assert xr.reference_scenario("sawtooth", scene="multi", with_if=True, scale="scaled").expected_run["status"] == "RUNS"
    c = sid(xr.reference_scenario("sfcw", architecture="real"))
    assert c["R-SFCW-DISPLACEMENT-REAL"]["parameter"] == "record" and "S-OSC-SWEPT-NOIF" in c
    d = sid(xr.reference_scenario("sfcw", architecture="iq", with_if=True, scale="scaled"))
    assert d["S-SFCW-DISPLACEMENT"]["status"] == "SUPPORTED" and d["R-SFCW-SETTLING"]["parameter"] == "settling"
    e = sid(xr.reference_scenario("cw", architecture="real"))
    assert e["R-REAL-SIGNED"]["parameter"] == "record"
    st = {s["name"]: s for s in xr.reference_scenario("cw", architecture="real").planned_steps}
    assert st["disp"]["status"] == "REFUSED" and st["side"]["status"] == "SUPPORTED"


def test_the_reference_scenarios_use_the_pb1_opt_in_only_for_swept_waveforms_with_a_chain():
    for name in NAMES:
        ref = xr.by_name(name)
        s = ref.scenario.if_spec
        if not ref.with_if:
            assert s is None
        elif ref.waveform == "cw":
            assert isinstance(s, ec.IFSpec) and not isinstance(s, ec.OscSweptIFSpec)
        else:
            assert isinstance(s, ec.OscSweptIFSpec) and s.oscillating_swept == "derived" and s.initial_state == "rest"


def test_lab_class_scenes_reproduce_the_pb3_scenes_bit_for_bit():
    """The reference lab sawtooth / triangle / SFCW I/Q single-target scenes are the PB3 scenes (same configuration): the digitalized records are bitwise equal."""
    import test_ext_b3_fmcw as F
    ref, run = K.reference_run("sawtooth", "iq", "single", "lab", False, 12)
    r3, _, _ = F.fmcw_run("saw", "single", 12)
    assert np.array_equal(np.asarray(run.record.samples), np.asarray(r3.record.samples)) and np.array_equal(np.asarray(run.t_s), np.asarray(r3.t_s))
    ref, run = K.reference_run("triangle", "iq", "single", "lab", False, 12)
    r3, _, _ = F.fmcw_run("tri", "single", 12)
    assert np.array_equal(np.asarray(run.record.samples), np.asarray(r3.record.samples))
    ref, run = K.reference_run("sfcw", "iq", "single", "lab", False, 12)
    r3, _ = B3.lab_run("single", bits=12)
    assert np.array_equal(np.asarray(run.record.samples), np.asarray(r3.record.samples)) and np.array_equal(np.asarray(run.t_s), np.asarray(r3.record.t_s))


def test_reference_scenarios_are_deterministic():
    a, b = xr.by_name("ref_sfcw_iq_multi_scaled_if"), xr.by_name("ref_sfcw_iq_multi_scaled_if")
    assert a.to_plain() == b.to_plain() and a.scenario.n_samples == b.scenario.n_samples and a.scenario.dsp[0].params["plan"] == b.scenario.dsp[0].params["plan"]



